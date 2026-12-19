# SPDX-License-Identifier: Apache-2.0
"""Engine-local CleanJoint estimates. Inputs are observations made by the Core."""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import count
from math import ceil, exp, expm1, inf, isfinite, log1p
from time import thread_time_ns

import numpy as np
from numba import njit
from numba.cpython.unsafe.numbers import trailing_zeros

from agentinfer.scheduling.clean_joint.core import quadratic_prefill_cost
from agentinfer.scheduling.clean_joint.v9 import PhysicalSeconds, ema

BINS = (0, 0.125, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, inf)


class BurstSurvival:
    """Piecewise exponential pooled tail, with separate event and at-risk weights."""

    def __init__(self, changed=None):
        self._changed = changed
        self.mu_fast = 1.5
        self.means = {}
        self.open = {}
        self.events = [0.5] * (len(BINS) - 1)
        self.exposure = [10.0] * len(self.events)
        self.hazards = [0.05] * len(self.events)
        self.cure = 0.022
        self.fast = 0.80

    def _expose(self, seconds, weight, exposure):
        for i, start in enumerate(BINS[:-1]):
            if seconds <= start:
                break
            exposure[i] += weight * (min(seconds, BINS[i + 1]) - start)

    def refresh(self, now):
        exposure = self.exposure.copy()
        for ref, start in self.open.items():
            age = max(0.0, now - start)
            fast, tail = self._parts(ref, age)
            self._expose(age, tail / (fast + tail + self.cure), exposure)
        self.hazards = [n / t for n, t in zip(self.events, exposure, strict=True)]

    def _mean(self, ref):
        # The pooled component also regularizes sparsely observed programs.
        return 0.8 * self.means.get(ref, self.mu_fast) + 0.2 * self.mu_fast

    def _parts(self, ref, t):
        rate = 1.0 / self._mean(ref)
        integral = 0.0
        for i, h in enumerate(self.hazards):
            integral += h * (min(t, BINS[i + 1]) - BINS[i])
            if t <= BINS[i + 1]:
                break
        return ((1 - self.cure) * self.fast * exp(-rate * t), (1 - self.cure) * (1 - self.fast) * exp(-integral))

    def survival(self, ref, t):
        fast, tail = self._parts(ref, t)
        return fast + tail + self.cure

    def w_burst(self, ref, age):
        fast, tail = self._parts(ref, age)
        return fast / (fast + tail + self.cure)

    def w_event(self, ref, gap):
        fast, tail = self._parts(ref, gap)
        density = fast / self._mean(ref)
        return density / max(1e-300, density + self.hazards[bisect_right(BINS, gap) - 1] * tail)

    def probability(self, ref, age, horizon):
        return max(0.0, 1 - self.survival(ref, age + horizon) / self.survival(ref, age))

    def observe(self, ref, gap, *, returned):
        self.open.pop(ref, None)
        gap = max(0.0, gap)
        if returned:
            weight = self.w_event(ref, gap)
            mu_p = self.means.get(ref, self.mu_fast)
            sample = max(0.05, gap)
            self.fast = max(0.20, min(0.95, 0.98 * self.fast + 0.02 * weight))
            self.mu_fast = max(1.25, min(6.0, self.mu_fast + 0.02 * weight * (sample - self.mu_fast)))
            self.means[ref] = max(1.25, min(6.0, mu_p + 0.2 * weight * (sample - mu_p)))
            tail = 1 - weight
            self.events[bisect_right(BINS, gap) - 1] += tail
        else:
            # Censoring contributes exposure but never a fictitious tail event.
            tail = self._parts(ref, gap)[1] / self.survival(ref, gap)
        self._expose(gap, tail, self.exposure)
        self.cure = max(0.02, min(0.45, 0.99 * self.cure + 0.01 * (not returned)))
        if self._changed is not None:
            self._changed()


@njit(cache=True)
def _integrate_km(observed, lengths, ratios, stop, masks, weights):
    """Accumulate conditional tail ratios at integer breakpoints on the CPU.

    Each bit marks a distinct distance to a death. A word skips up to 64
    empty positions, and simultaneous deaths multiply at the same offset.
    The owner thread reuses scratch space, clearing only occupied entries.
    """
    for age in observed:
        i = np.searchsorted(lengths, age, "right")
        while lengths[i] - age < stop:
            k = lengths[i] - age
            masks[k >> 6] |= np.uint64(1) << (k & 63)
            weights[k] *= ratios[i]
            i += 1
    survival, prev, total = 1.0, 0, 0.0
    for word in range(1 + (stop >> 6)):
        mask = masks[word]
        while mask:
            k = 64 * word + trailing_zeros(mask)
            total += survival * (k - prev)
            survival *= weights[k]
            weights[k] = 1.0
            prev = k
            mask &= mask - np.uint64(1)
        masks[word] = 0
    return total + survival * (stop - prev)


class OutputSurvival:
    """Grouped Kaplan-Meier. Live samples move between risk sets, never accumulate."""

    def __init__(self):
        self.live = {}
        self.events = Counter()
        self.censored = Counter()
        self.completed = 0
        self._curve = None
        self._weights = np.empty(0)

    @staticmethod
    def _bin(n):
        stride = 1 << max(0, n.bit_length() - 5)
        return ((n + stride - 1) // stride) * stride

    def update(self, rid, tokens, *, completed=False):
        end = self._bin(max(1, tokens))
        if not completed and self.live.get(rid) == end:
            return
        self.discard(rid)
        if completed:
            self.completed += 1
            self.events[end] += 1
        else:
            self.live[rid] = end
            self.censored[end] += 1
        self._curve = None

    def discard(self, rid):
        if (old := self.live.pop(rid, None)) is not None:
            self.censored[old] -= 1
            if not self.censored[old]:
                del self.censored[old]
            self._curve = None

    def _fit(self):
        risk = self.completed + len(self.live)
        survival = 1.0
        lengths, probs = [], []
        for n in sorted(self.events.keys() | self.censored.keys()):
            died = self.events[n]
            if died:
                lengths.append(n)
                probs.append(survival * died / risk)
                survival *= 1 - died / risk
            risk -= died + self.censored[n]
        # Restricted mean beyond the final censored bin uses a doubling horizon.
        if survival > 0:
            lengths.append(max(1024, 2 * max(self.live.values(), default=0), 1 + max(lengths, default=0)))
            probs.append(survival)
        tail_p, tail_sum = [0.0] * (len(lengths) + 1), [0.0] * (len(lengths) + 1)
        for i in reversed(range(len(lengths))):
            tail_p[i] = tail_p[i + 1] + probs[i]
            tail_sum[i] = tail_sum[i + 1] + probs[i] * lengths[i]
        self._curve = lengths, tail_p, tail_sum
        self._lengths = np.asarray(lengths, dtype=np.int64)
        self._ratios = np.asarray([tail_p[i + 1] / prob if prob else 0.0 for i, prob in enumerate(tail_p[:-1])])
        self._quantiles = {}

    def quantile(self, q):
        if self._curve is None:
            self._fit()
        if q in self._quantiles:
            return self._quantiles[q]
        lengths, p, _ = self._curve
        n = next((n for i, n in enumerate(lengths) if p[i + 1] <= 1 - q + 1e-10), lengths[-1])
        self._quantiles[q] = max(n, 3072 if q >= 0.99 else 1024) if self.completed < 32 and q >= 0.9 else n
        return self._quantiles[q]

    def residual(self, observed):
        if self._curve is None:
            self._fit()
        lengths, p, sums = self._curve
        i = bisect_right(lengths, observed)
        return max(1.0, sums[i] / p[i] - observed) if p[i] > 1e-12 else max(1, observed, self.quantile(0.9) - observed)

    def expected_min_residual(self, observed_list):
        """Integrate the product of conditional KM tails between shifted deaths."""
        if not observed_list:
            return inf
        if len(observed_list) == 1:
            return self.residual(observed_list[0])
        if self._curve is None:
            self._fit()
        lengths, p, _ = self._curve
        oldest = max(observed_list)
        if p[bisect_right(lengths, oldest)] <= 1e-12:
            return min(map(self.residual, observed_list))
        stop = lengths[-1] - oldest
        if len(self._weights) <= stop:
            size = 1 << stop.bit_length()
            self._weights = np.ones(size)
            self._masks = np.zeros(1 + size // 64, dtype=np.uint64)
        return _integrate_km(
            np.asarray(observed_list, dtype=np.int64), self._lengths, self._ratios, stop, self._masks, self._weights
        )

    def blind_cap(self, request, max_model_len, reserve):
        o = request.num_output_tokens
        return min(max_model_len - request.num_tokens, max(reserve, self.quantile(0.99), 2 * o) - o)


class ForwardModel(PhysicalSeconds):
    def __init__(self, slot_bytes):
        super().__init__(page_bytes=slot_bytes)
        self.decode, self.mixed, self.pure = {}, {}, {}
        self.c_pf = 1e-4
        self.q_pcie_1 = 0.0
        self.has_dma_samples = False
        self.last_flux = None
        self.ema_restore_pages = 0.0
        self.restore_overhead_s = None
        self.restore_samples = 0
        self.restore_pages = 0

    def observe(self, seconds, width, prefill, uniform_decode, marginal=0.0):
        if seconds <= 0:
            return
        if uniform_decode and width:
            table, key = self.decode, width
            # Keep the intercept regression independent of mixed and DMA costs.
            dw, dy = width - self.width, min(seconds, 0.25) - self.step
            self.width, self.step = ema(self.width, width), self.step + 0.1 * dy
            self.variance = 0.9 * self.variance + 0.09 * dw * dw
            self.covariance = 0.9 * self.covariance + 0.09 * dw * dy
            self.cb = max(0.0, min(0.05, self.covariance / max(0.05, self.variance)))
            self.t0 = max(0.001, self.step - self.width * self.cb)
        elif prefill and width:
            table, key = self.mixed, (width, prefill.bit_length())
        elif prefill:
            table, key = self.pure, prefill.bit_length()
        else:
            return
        if prefill >= 512:
            resid = seconds - self.t_pure_decode(width) if width else seconds
            if resid > 0:
                self.c_pf = ema(self.c_pf, max(1e-5, min(2e-3, resid / prefill)))
                if marginal > 0:
                    self.s_pf = ema(self.s_pf, max(1.0, min(100.0, resid / marginal)))
        # Store cost per unit of prefill work within each size bin.
        value = seconds / (quadratic_prefill_cost(prefill) if prefill else 1.0)
        table[key] = ema(table[key], value) if key in table else value

    def prefill(self, tokens):
        return tokens * self.c_pf

    def t_pure_decode(self, b):
        return self.decode.get(b, self.t0 + self.cb * b)

    def t_pure_prefill(self, n):
        return self.pure.get(n.bit_length(), self.s_pf) * quadratic_prefill_cost(n)

    def t_mixed(self, b, n):
        return self.mixed.get((b, n.bit_length()), inf) * quadratic_prefill_cost(n)

    def split(self, b, n, added, *, eligible, age, itl_cap):
        if not (
            eligible
            and b
            and n
            and b + added in self.decode
            and n.bit_length() in self.pure
            and (b, n.bit_length()) in self.mixed
        ):
            return False
        decode = self.t_pure_decode(b + added)
        prefill = self.t_pure_prefill(n)
        return age + prefill + decode <= itl_cap and prefill + b / (b + added) * decode < self.t_mixed(b, n)

    def raw_h2d(self, pages):
        return pages * (self.page_bytes / self.bw_h2d)

    def raw_d2h(self, pages):
        return pages * (self.page_bytes / self.bw_d2h)

    def p3_transfer(self, pages=1):
        return self.raw_h2d(pages) + self.raw_d2h(pages) + pages * self.q_pcie_1

    def delta_first(self, width):
        return min(0.5, max(self.t_pure_decode(max(1, width)), self.raw_h2d(self.ema_restore_pages)))

    def observe_dma(self, direction, byte_count, cuda_ms):
        if byte_count and byte_count > 0 and cuda_ms is not None and isfinite(cuda_ms) and cuda_ms > 0:
            super().observe_dma(direction, byte_count, cuda_ms)
            self.has_dma_samples = True
            self.q_pcie_1 = min(self.q_pcie_1, self.raw_h2d(1))

    def observe_restore_wall(self, wall_s, pages, *, poll_window=0.0, steps_elapsed=None):
        if pages > 0:
            if self.restore_samples:
                self.ema_restore_pages += 0.05 * (pages - self.ema_restore_pages)
            else:
                self.ema_restore_pages = float(pages)
            raw = self.raw_h2d(1)
            overhead = max(0.0, wall_s - pages * raw)
            if self.restore_overhead_s is None:
                self.restore_overhead_s = overhead
            else:
                self.restore_overhead_s += 0.05 * (overhead - self.restore_overhead_s)
            # The measured poll window already accounts for decode latency.
            excess = min(raw, max(0.0, wall_s - poll_window - pages * raw) / pages)
            self.q_pcie_1 += 0.05 * (excess - self.q_pcie_1)
            self.q_pcie_1 = max(0.0, min(raw, self.q_pcie_1))
            self.restore_samples += 1
            self.restore_pages += pages

    def h2d(self, pages):
        return pages * (self.page_bytes / self.bw_h2d + self.q_pcie_1)

    def turnover(self, now, hbm, dram):
        if self.last_flux is None:
            self.last_flux = now
        dt = now - self.last_flux
        if dt >= 0.25:
            decay = -expm1(-dt / 60)
            self.new_flux += decay * (self.new_pages / dt - self.new_flux)
            self.context_flux += decay * (self.context_pages / dt - self.context_flux)
            self.new_pages = self.context_pages = 0
            self.last_flux = now
        return max(4.0, hbm / (self.context_flux + hbm / 20.0)), max(30.0, dram / (self.new_flux + dram / 180))


@dataclass(slots=True)
class Claim:
    need: int
    private: int
    shared: tuple = ()


def banker(work, claims, owners=None):
    """Release each shared slot only at its last participating owner."""
    remaining = owners.copy() if owners else {}
    if owners is None:
        for row in claims:
            for bid in row.shared:
                remaining[bid] = remaining.get(bid, 0) + 1
    for row in sorted(claims, key=lambda r: r.need):
        if work < row.need:
            return False
        work += row.private
        for bid in row.shared:
            remaining[bid] -= 1
            work += remaining[bid] == 0
    return True


def quantiles(samples):
    data = sorted(samples)
    return {
        "count": len(data),
        **{
            k: data[ceil(len(data) * q) - 1] if data else 0
            for k, q in (("p50", 0.5), ("p95", 0.95), ("p99", 0.99), ("p99.9", 0.999), ("max", 1))
        },
    }


class JointV3:
    def __init__(self, slot_bytes, *, refine_limit=16):
        self.physical = ForwardModel(slot_bytes)
        self.outputs = OutputSurvival()
        self.survival = BurstSurvival(self._mark_dirty)
        self._survival_dirty = False
        self._last_refresh = None
        self.h_hbm, self.h_as = 20.0, 180.0
        self.now = 0.0
        self.price_epoch = 0
        self._q_tau = 120.0
        self._q_last = None
        self._q_matured = 128.0
        self._q_redeemed = 64.0
        self.q_restore = 0.5
        self.refine_limit = refine_limit
        self.counters = Counter(
            future_oracle_reads=0,
            p3_evicted_cohorts=0,
            p3_restored_cohorts=0,
            safety_violations=0,
            p4_lb_approximations=0,
            queued_shrink=0,
            hbm_demotion=0,
            orig_cold=0,
        )
        self._expiry = []
        self._cohorts = defaultdict(set)
        self._restored = set()
        self._seq = count()
        self.sched_cpu_ns, self.banker_ns = deque(maxlen=100000), deque(maxlen=100000)
        self.consecutive_decode_deferrals = 0
        self.itl_cap = 0.25
        self.swap_wait_s = 80.0
        self.banker_drain_rid = None
        self.current_step = 0
        self.chunk_wait = {}
        self.forward = {}
        self.last_token = {}
        self.last_completed = None
        self.last_poll_at = None
        self._restore_scale = 64
        self.prefixes = {}

    def _mark_dirty(self):
        self._survival_dirty = True

    def start(self, now, hbm, dram):
        self.now = now
        self._restore_scale = max(64, hbm // 2)
        self.h_hbm, self.h_as = self.physical.turnover(now, hbm, dram)
        if self._last_refresh is None or now - self._last_refresh >= 4.0 or self._survival_dirty:
            self.survival.refresh(now)
            self.price_epoch += 1
            self._last_refresh = now
            self._survival_dirty = False
        self.mature(now)

    def evicted(self, keys):
        if not keys:
            return
        seq = next(self._seq)
        heappush(self._expiry, (self.now + self.h_hbm, seq, keys))
        for key in keys:
            self._cohorts[key].add(seq)
        self.counters["p3_evicted_cohorts"] += 1

    def restored(self, keys, now):
        self.mature(now)
        for key in keys:
            self._restored.update(self._cohorts.get(key, ()))
        self.counters["restored_blocks"] += len(keys)

    def mature(self, now):
        if self._q_last is None:
            self._q_last = now
            self._q_matured = 2.0 * self._restore_scale
            self._q_redeemed = float(self._restore_scale)
        if not self._expiry or self._expiry[0][0] > now:
            return
        dt = max(0.0, now - self._q_last)
        if dt > 0:
            decay = exp(-dt / self._q_tau)
            self._q_matured *= decay
            self._q_redeemed *= decay
            self._q_last = now
        # Aggregate physical slots before updating the ratio so splitting a
        # cohort into smaller batches at the same time cannot change it.
        matured = redeemed = 0
        while self._expiry and self._expiry[0][0] <= now:
            _, seq, keys = heappop(self._expiry)
            restored = seq in self._restored
            w = len(keys)
            matured += w
            redeemed += w * restored
            self.counters["p3_restored_cohorts"] += restored
            self._restored.discard(seq)
            for key in keys:
                group = self._cohorts[key]
                group.discard(seq)
                if not group:
                    del self._cohorts[key]
        self.counters["p3_matured_slots"] += matured
        self.counters["p3_redeemed_slots"] += redeemed
        self._q_matured += matured
        self._q_redeemed += redeemed
        prior = max(32.0, 0.1 * self._restore_scale)
        ratio = (self._q_redeemed + 0.5 * prior) / (self._q_matured + prior)
        self.q_restore = max(0.25, min(0.75, ratio))

    def probability(self, ref, horizon):
        start = self.survival.open.get(ref)
        if start is None:
            return 1.0
        return min(0.99, self.survival.probability(ref, max(0.0, self.now - start), horizon))

    def gain(
        self,
        observed,
        width,
        needed,
        wait,
        *,
        next_complete=inf,
        tier=3,
        aged_cold=False,
        emergency_cold=False,
        host_full=False,
        cliff=0.0,
        load=0.0,
        defer=None,
    ):
        model = self.physical
        horizon = self.h_hbm / model.t_pure_decode(width)
        saving = min(self.outputs.residual(observed), next_complete, horizon) * model.t0 / (width + 1)
        if emergency_cold:
            relief_cap = model.p3_transfer(needed) / (1.0 - self.q_restore) + 1.5 * model.delta_first(max(1, width))
        else:
            relief_cap = (1.0 if aged_cold else 0.5) * model.raw_h2d(needed)
        relief = min(relief_cap, wait / max(1, width))
        if tier == 2 and host_full:
            delay = wait if defer is None else defer
            saving += min(0.5 * cliff, -expm1(-delay / self.h_as) * max(0.0, cliff - load))
        return saving + relief

    def key(self, tier, rem, turns, wait, seq, load=0.0):
        urgency = 1 + 0.25 * log1p(turns) + log1p(wait / max(1.0, self.h_hbm))
        if tier < 2:
            return tier, self.physical.prefill(rem), -urgency, seq
        if tier == 2:
            return tier, (self.physical.prefill(rem) + load) / urgency, seq
        return tier, -turns, rem, seq

    def certify(self, work, claims, owners=None):
        start = thread_time_ns()
        safe = banker(work, claims, owners)
        self.banker_ns.append(thread_time_ns() - start)
        return safe

    def certify_residents(self, work, needs, maximum, release):
        """Lazy Banker. Only visit physical owners if their credit is needed."""
        start = thread_time_ns()
        try:
            if maximum <= work:
                return True
            released = {}
            for req in sorted(needs, key=needs.get):
                if needs[req] > work:
                    return False
                work += release(req, released)
                if work >= maximum:
                    return True
            return True
        finally:
            self.banker_ns.append(thread_time_ns() - start)

    def scheduled(self, output, now, width, prefill, marginal=0.0):
        if output.total_num_scheduled_tokens:
            uniform = all(n == 1 for n in output.num_scheduled_tokens.values())
            if uniform:
                width, prefill = len(output.num_scheduled_tokens), 0
            self.forward[id(output)] = now, width, prefill, uniform, marginal

    def completed(self, output, now):
        sample = self.forward.pop(id(output), None)
        if sample is not None:
            start, width, prefill, uniform, marginal = sample
            begin = max(start, self.last_completed or start)
            if not output.has_sync_kv_loads:
                self.physical.observe(now - begin, width, prefill, uniform, marginal)
            self.last_completed = now

    def report(self, completed_d2h_blocks):
        return {
            **self.counters,
            "completed_d2h_blocks": completed_d2h_blocks,
            "q_restore": self.q_restore,
            "redemption_efficiency": self.counters["restored_blocks"] / max(1, completed_d2h_blocks),
            "sched_cpu_ns": quantiles(self.sched_cpu_ns),
            "banker_ns": quantiles(self.banker_ns),
            "q90": self.outputs.quantile(0.9),
            "q99": self.outputs.quantile(0.99),
            "h_hbm": self.h_hbm,
            "h_as": self.h_as,
            "q_pcie_1": self.physical.q_pcie_1,
            "has_dma_samples": self.physical.has_dma_samples,
            "bw_h2d": self.physical.bw_h2d,
            "bw_d2h": self.physical.bw_d2h,
            "restore_samples": self.physical.restore_samples,
            "restore_overhead_s": self.physical.restore_overhead_s,
            "restore_pages": self.physical.restore_pages,
            "ema_restore_pages": self.physical.ema_restore_pages,
            "c_pf": self.physical.c_pf,
            "s_pf": self.physical.s_pf,
            "mu_fast": self.survival.mu_fast,
            "fast": self.survival.fast,
        }
