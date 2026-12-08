# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Causal estimates and the seconds-valued CleanJoint V9 decision."""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter, deque
from dataclasses import dataclass, field
from itertools import combinations, groupby
from math import inf, isfinite, log2
from statistics import median
from typing import ClassVar

from agentinfer.scheduling.clean_joint.core import quadratic_prefill_cost
from agentinfer.scheduling.clean_joint.v8 import CleanJointV8State, CleanJointV8Strategy
from agentinfer.scheduling.factors import StrategyFactors

PLAN_BUDGET_NS = 700_000
OVERTAKE_LIMIT = 8
TRANSFER_S_PER_TOKEN = 2e-6
TAIL_SHAPE = 1.2
COLD_CLIFF_MARGIN = 0.10


def stratum(turns, hit):
    return min(2, max(0, turns // 2)), min(2, int(3 * hit))


def block_lcp(previous, current):
    """Cumulative hashes agree at a depth exactly when their prefixes agree."""
    lo, hi = 0, min(len(previous), len(current))
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if previous[mid - 1] == current[mid - 1]:
            lo = mid
        else:
            hi = mid - 1
    return lo


@dataclass(frozen=True, slots=True)
class Survival:
    times: tuple[float, ...] = ()
    values: tuple[float, ...] = ()
    cure: float = 0.0
    scale: float = 3.5
    incidence: tuple[float, ...] = ()

    @classmethod
    def fit(cls, spells):
        returns = [age for age, outcome in spells if outcome == "return"]
        terminal = [age for age, outcome in spells if outcome == "terminal"]
        # With no observed exits the prior is still the live-tail model.
        support = max(returns, default=max(terminal, default=0.0))
        scale = max(0.25, median(returns)) if returns else 3.5
        risk, survival, incidence = len(spells), 1.0, 0.0
        times, values, incidences = [], [], []
        for age, rows in groupby(sorted(spells), key=lambda row: row[0]):
            if age > support:
                break
            outcomes = [outcome for _, outcome in rows]
            returning = outcomes.count("return")
            exiting = returning + outcomes.count("terminal")
            if exiting:
                incidence += survival * returning / risk
                survival *= 1 - exiting / risk
                times.append(age)
                values.append(survival)
                incidences.append(incidence)
            risk -= len(outcomes)
        censors = [age - support for age, outcome in spells if outcome == "censor" and age > support]
        cure = survival * sum(1 - (1 + age / scale) ** -TAIL_SHAPE for age in censors) / (len(censors) + 5)
        return cls(tuple(times), tuple(values), cure, scale, tuple(incidences))

    def _at(self, age, shape):
        age = max(0.0, age)
        times = self.times
        if not times or age >= times[-1]:
            end = times[-1] if times else 0.0
            live = (self.values[-1] if times else 1.0) - self.cure
            incidence = self.incidence[-1] if times else 0.0
            remaining = live * (1 + (age - end) / self.scale) ** -shape
            return incidence + live - remaining, self.cure + remaining
        right = bisect_right(times, age)
        left_age = times[right - 1] if right else 0.0
        left_f = self.incidence[right - 1] if right else 0.0
        left_s = self.values[right - 1] if right else 1.0
        fraction = (age - left_age) / (times[right] - left_age)
        return (
            left_f + fraction * (self.incidence[right] - left_f),
            left_s + fraction * (self.values[right] - left_s),
        )

    def at(self, age, shape=TAIL_SHAPE):
        return self._at(age, shape)[1]

    def returns_within(self, age, horizon, shape=TAIL_SHAPE):
        if horizon <= 0:
            return 0.0
        if not self.times and not self.cure:
            return 1 - (1 + horizon / (self.scale + max(0.0, age))) ** -shape
        incidence, survival = self._at(age, shape)
        return min(1.0, max(0.0, (self._at(age + horizon, shape)[0] - incidence) / max(1e-12, survival)))

    def characteristic(self, area, upper):
        """Invert the integrated exit survival on linear knots and the Lomax tail."""
        left, survival = 0.0, 1.0
        for right, next_survival in zip(self.times, self.values, strict=True):
            right = min(right, upper)
            span = right - left
            if span <= 0:
                survival = next_survival
                continue
            end = self.at(right) if right == upper else next_survival
            mass = span * (survival + end) / 2
            if mass >= area:
                slope = (end - survival) / span
                return min(
                    upper,
                    max(2.0, left + 2 * area / max(1e-12, survival + max(0.0, survival**2 + 2 * slope * area) ** 0.5)),
                )
            area -= mass
            left, survival = right, end
            if left == upper:
                return upper
        lo, hi = left, upper
        for _ in range(20):
            mid = (lo + hi) / 2
            span = mid - left
            mass = self.cure * span + (survival - self.cure) * self.scale * (
                1 - (1 + span / self.scale) ** (1 - TAIL_SHAPE)
            ) / (TAIL_SHAPE - 1)
            if mass < area:
                lo = mid
            else:
                hi = mid
        return min(upper, max(2.0, (lo + hi) / 2))


PRIOR_SURVIVAL = Survival()


@dataclass(slots=True)
class Holder:
    tier: str
    owner: object
    boundary: bytes
    pages: int
    start: float
    returned: bool = False
    hashes: tuple = ()
    d_surv: int = field(init=False)

    def __post_init__(self):
        self.d_surv = self.pages


class ProtectionWaste:
    reasons = ("expired_before_return", "shrunk_while_queued", "diverged_lcp", "never_returned_or_terminal")

    def __init__(self):
        self.open = {}
        self._by_boundary = {}
        self._by_owner = {}
        self.expired = Counter()
        self.waste = Counter(dict.fromkeys(self.reasons, 0.0))
        self.redeemed = 0.0
        self.closed = 0.0

    def protect(self, holder):
        key = (holder.owner, holder.boundary, holder.tier)
        if key in self.open:
            return
        self.open[key] = holder
        self._by_owner.setdefault(holder.owner, set()).add(key)
        for depth, boundary in enumerate(holder.hashes or (holder.boundary,), 1 if holder.hashes else holder.pages):
            self._by_boundary.setdefault((boundary, holder.tier), {})[key] = depth

    def arrive(self, owner):
        self.waste["expired_before_return"] += self.expired.pop(owner, 0.0)
        for key in self._by_owner.get(owner, ()):
            self.open[key].returned = True

    def _shrink(self, key, depth, now, reason):
        holder = self.open[key]
        if depth >= holder.d_surv:
            return
        cost = (holder.d_surv - depth) * max(0.0, now - holder.start)
        self.closed += cost
        if reason == "expired_before_return":
            self.expired[holder.owner] += cost
        elif reason:
            self.waste[reason] += cost
        else:
            self.redeemed += cost
        for boundary in holder.hashes[depth : holder.d_surv] if holder.hashes else (holder.boundary,):
            index = (boundary, holder.tier)
            refs = self._by_boundary[index]
            del refs[key]
            if not refs:
                del self._by_boundary[index]
        holder.d_surv = depth
        if not depth:
            del self.open[key]
            keys = self._by_owner[holder.owner]
            keys.remove(key)
            if not keys:
                del self._by_owner[holder.owner]

    def remove(self, boundary, tier, now):
        for key, depth in tuple(self._by_boundary.get((boundary, tier), {}).items()):
            holder = self.open[key]
            self._shrink(
                key,
                depth - 1 if holder.hashes else 0,
                now,
                "shrunk_while_queued" if holder.returned else "expired_before_return",
            )

    def consume(self, owner, covers, now, *, hashes=None, hbm=0, dram=0):
        for key in tuple(self._by_owner.get(owner, ())):
            holder = self.open[key]
            if not holder.returned:
                continue
            if hashes is None or not holder.hashes:
                reason = None if covers(holder.boundary, holder.tier) else "diverged_lcp"
                self._shrink(key, 0, now, reason)
                continue
            depth = block_lcp(holder.hashes, hashes)
            self._shrink(key, depth, now, "diverged_lcp")
            if key in self.open:
                self._shrink(key, hbm if holder.tier == "hbm" else dram, now, "shrunk_while_queued")
            if key in self.open:
                self._shrink(key, 0, now, None)

    def terminal(self, owner, now):
        reason = "never_returned_or_terminal"
        self.waste[reason] += self.expired.pop(owner, 0.0)
        for key in tuple(self._by_owner.get(owner, ())):
            self._shrink(key, 0, now, reason)

    def snapshot(self, now, page_bytes):
        waste = self.waste.copy()
        waste["never_returned_or_terminal"] += sum(self.expired.values()) + sum(
            row.d_surv * max(0.0, now - row.start) for row in self.open.values()
        )
        return {reason: seconds * page_bytes for reason, seconds in waste.items()} if page_bytes else None

    def accounting(self, now, page_bytes):
        waste = self.snapshot(now, page_bytes)
        if waste is None:
            return None
        open_seconds = sum(holder.d_surv * max(0.0, now - holder.start) for holder in self.open.values())
        return dict(waste, redeemed=self.redeemed * page_bytes, total=(self.closed + open_seconds) * page_bytes)


def update_ewma(previous, sample, lower, upper):
    return 0.9 * previous + 0.1 * min(upper, max(lower, sample))


@dataclass(slots=True)
class PhysicalSeconds:
    t_dec_step: float = 0.009
    s_pf: float = 10.0
    bw_h2d: float = 25e9
    bw_d2h: float = 25e9
    page_bytes: int = 0

    def prefill(self, tokens):
        return self.s_pf * quadratic_prefill_cost(tokens)

    def recompute(self, depth, pages, page_size):
        end = depth * page_size
        start = max(0, depth - pages) * page_size
        return self.s_pf * (end - start) * (1e-6 + 1e-10 * (end + start))

    def transfer(self, pages, page_size, direction):
        if self.page_bytes:
            return pages * self.page_bytes / (self.bw_h2d if direction == "h2d" else self.bw_d2h)
        return pages * page_size * TRANSFER_S_PER_TOKEN

    def observe_dma(self, direction, byte_count, cuda_ms):
        if not byte_count or cuda_ms is None or not isfinite(cuda_ms) or cuda_ms <= 0:
            return
        attr = "bw_h2d" if direction == "h2d" else "bw_d2h"
        sample = 1000.0 * byte_count / cuda_ms
        setattr(self, attr, update_ewma(getattr(self, attr), sample, 2e9, 200e9))

    def observe_step(self, dt, busy, prefill, decode, sync_loads, marginal):
        if not busy or sync_loads or dt <= 0:
            return
        if prefill == 0 and decode:
            self.t_dec_step = update_ewma(self.t_dec_step, dt, 0.002, 0.25)
        elif prefill >= 1024:
            sample = max(0.0, dt - (self.t_dec_step if decode else 0.0)) / max(1e-9, marginal)
            self.s_pf = update_ewma(self.s_pf, sample, 1.0, 100.0)


class Turnover:
    def __init__(self):
        self.clock = 0.0
        self.samples = deque()
        self.pending_context = self.pending_new = 0
        self.busy = self.running = self.context = self.new = 0.0

    def observe(self, dt, running_pages):
        start = self.clock
        self.clock += dt
        sample = (start, dt, running_pages, self.pending_context, self.pending_new)
        self.samples.append(sample)
        self.pending_context = self.pending_new = 0
        self._adjust(sample, 1)
        cutoff = self.clock - 60.0
        while self.samples and self.samples[0][0] + self.samples[0][1] <= cutoff:
            self._adjust(self.samples.popleft(), -1)
        if self.samples and self.samples[0][0] < cutoff:
            row = self.samples.popleft()
            self._adjust(row, -1)
            kept = row[0] + row[1] - cutoff
            fraction = kept / row[1]
            row = cutoff, kept, row[2], row[3] * fraction, row[4] * fraction
            self.samples.appendleft(row)
            self._adjust(row, 1)

    def _adjust(self, sample, sign):
        _, dt, running, context, new = sample
        self.busy += sign * dt
        self.running += sign * running * dt
        self.context += sign * context
        self.new += sign * new

    def horizons(self, hbm, dram, survival):
        if not hbm or not self.busy:
            return 10.0, 120.0
        capacity = hbm + dram
        denominator = self.busy + 5.0
        new_flux = (self.new + 5.0 * capacity / 120.0) / denominator
        h_as = min(3600.0, max(30.0, capacity / new_flux))
        effective = max(0.25 * hbm, hbm - self.running / self.busy)
        # At cold start the Che integral uses the same exit prior as pricing.
        scale = PRIOR_SURVIVAL.scale
        prior_area = scale * (1 - (1 + 10.0 / scale) ** (1 - TAIL_SHAPE)) / (TAIL_SHAPE - 1)
        ctx_flux = (self.context + 5.0 * hbm / prior_area) / denominator
        return survival.characteristic(effective / ctx_flux, h_as), h_as


@dataclass(frozen=True, slots=True)
class Victim:
    """An effect on one physical slot, charged once per affected owner and tier."""

    slot: tuple[str, int]
    quotes: tuple[tuple[object, float, Survival, float, float, float], ...] = ()
    # Each quote is (owner, age, survival, realized hit, conditional loss, tier residence).

    def cost(self, event_s, residual):
        return sum(
            hit * loss * (1.0 if age < 0 else survival.returns_within(age, event_s if residual else residence))
            for _, age, survival, hit, loss, residence in self.quotes
        )

    def delayed_cost(self, delay):
        return sum(
            continuation
            * loss
            * (
                1.0
                if age < 0
                else (1 - fit.returns_within(age, delay)) * fit.returns_within(age + delay, max(0.0, horizon - delay))
            )
            for _, age, fit, continuation, loss, horizon in self.quotes
        )


@dataclass(frozen=True, slots=True)
class Closure:
    # A native closed suffix, with prerequisites already inside the group.
    victims: tuple[Victim, ...]
    supply: frozenset[int]
    groups: tuple = field(init=False, compare=False, repr=False)
    slots: frozenset[tuple[str, int]] = field(init=False, compare=False, repr=False)
    first_slot: int = field(init=False, compare=False, repr=False)

    def __post_init__(self):
        groups = {}
        rates = {}
        for victim in self.victims:
            key = id(victim.quotes)
            groups[key] = groups.get(key, 0) + 1
            rates[key] = victim.quotes
        object.__setattr__(self, "groups", tuple((count, rates[key]) for key, count in groups.items()))
        object.__setattr__(self, "slots", frozenset(victim.slot for victim in self.victims))
        object.__setattr__(self, "first_slot", min(self.supply, default=-1))

    def cost(self, delay, residual):
        return sum(count * Victim(("", -1), rates).cost(delay, residual) for count, rates in self.groups)

    def delayed_cost(self, delay):
        return sum(count * Victim(("", -1), rates).delayed_cost(delay) for count, rates in self.groups)


def cover_options(closures, deficit, cost, *, disjoint=False, expired=lambda: False):
    """Density prefix and cheapest residual-completing unit at each prefix.

    Evaluate unions on physical slots. The standard disjoint-unit 2-approximation
    follows by testing the first density prefix and its residual completion.
    Keeping the earlier completions also handles a large first density item.
    """
    if deficit <= 0:
        return ((),)
    available = []
    for unit in closures:
        if expired():
            break
        if unit.supply:
            available.append((unit, cost(unit)))
    available.sort(key=lambda row: (row[1] / len(row[0].supply), row[1], row[0].first_slot))
    supply, selected, prefix, options = set(), set(), [], []
    if len(available) <= 8:
        for (first, _), (second, _) in combinations(available, 2):
            if expired():
                break
            count = len(first.supply) + len(second.supply) if disjoint else len(first.supply | second.supply)
            if count >= deficit:
                options.append((first, second))
    covered = 0
    for unit, _ in available:
        if expired():
            break
        residual = deficit - covered
        if disjoint:
            completions = (row for row in available if id(row[0]) not in selected and len(row[0].supply) >= residual)
        else:
            completions = (row for row in available if len(row[0].supply - supply) >= residual)
        single = min(completions, key=lambda row: (row[1], -len(row[0].supply)), default=None)
        if single is not None:
            options.append((*prefix, single[0]))
        if disjoint:
            covered += len(unit.supply)
            selected.add(id(unit))
        else:
            supply.update(unit.supply)
            covered = len(supply)
        prefix.append(unit)
        if covered >= deficit:
            options.append(tuple(prefix))
            break
    return tuple(options)


def union_victims(cover):
    return {victim.slot: victim for unit in cover for victim in unit.victims}


def cover_loss(cover, residual, event_s, *, disjoint=False):
    later_ids = {id(unit) for unit in residual}
    # The engine enumerates independent leaf suffixes and projected pinned
    # pages. When physical independence is certified, the closure ID serves
    # as the exact intersection key without scanning large slot sets.
    if disjoint:
        return sum(unit.cost(event_s, id(unit) in later_ids) for unit in cover)
    if all(
        one.slots.isdisjoint(other.slots)
        for i, one in enumerate(cover)
        for other in (*cover[i + 1 :], *residual)
        if one is not other
    ) and len({id(unit) for unit in cover}) == len(cover):
        return sum(unit.cost(event_s, id(unit) in later_ids) for unit in cover)
    later = union_victims(residual)
    return sum(victim.cost(event_s, slot in later) for slot, victim in union_victims(cover).items())


@dataclass(frozen=True, slots=True)
class Release:
    delay: float
    children: frozenset[str] = frozenset()
    unused_reserve: int = 0
    garbage: frozenset[int] = frozenset()
    fresh: tuple[Closure, ...] = ()
    ack: bool = False
    backed: frozenset[int] = frozenset()


def release_calendar(events):
    """Build cumulative supply by retiring each child and physical credit once."""
    children, garbage, credited, fresh = set(), set(), set(), []
    unused = 0
    backed = set()
    for delay, rows in groupby(sorted(events, key=lambda event: event.delay), key=lambda event: event.delay):
        ack = False
        for event in rows:
            garbage.update(event.garbage)
            if not event.children or not event.children <= children:
                children.update(event.children)
                unused += event.unused_reserve
                for unit in event.fresh:
                    if unit.supply.isdisjoint(credited):
                        fresh.append(unit)
                        credited.update(unit.supply)
            ack |= event.ack
            backed.update(event.backed)
        yield Release(
            delay, frozenset(children), unused, frozenset(garbage - credited), tuple(fresh), ack, frozenset(backed)
        )


def service_seconds(prompt, cached, chunk, width=0, *, cost=None, beta_kv=0.0):
    """Cost the full prefill and conserve work when the launch size changes."""
    cost = cost or PhysicalSeconds().prefill
    launches = (max(0, prompt - cached) + max(1, chunk) - 1) // max(1, chunk)
    return max(0.0, cost(prompt) - cost(cached)) + 0.004 * launches + max(0, launches - 1) * beta_kv * cached


def decision_gain(delay, service_now, service_later, interference):
    return delay + service_later - service_now - interference


class Latency:
    def __init__(self):
        self.buckets = Counter()
        self.maximum = 0
        self.count = 0

    def observe(self, ns):
        self.buckets[int(log2(max(1, ns)) * 16)] += 1
        self.maximum = max(self.maximum, ns)
        self.count += 1

    def summary(self):
        result = dict.fromkeys(("p50", "p99", "max"), 0)
        result.update(max=self.maximum, count=self.count)
        for name, fraction in (("p50", 0.5), ("p99", 0.99)):
            rank = self.count * fraction
            for bucket, count in sorted(self.buckets.items()):
                rank -= count
                if rank <= 0:
                    result[name] = min(self.maximum, round(2 ** ((bucket + 1) / 16)))
                    break
        return result


@dataclass
class CleanJointV9State(CleanJointV8State):
    future_oracle_reads: ClassVar[int] = 0
    aging_threshold_s: ClassVar[None] = None
    observations: dict = field(default_factory=dict)
    fits: dict = field(default_factory=dict)
    prefixes: dict = field(default_factory=dict)
    continuation: dict = field(default_factory=dict)
    global_continuation: deque = field(default_factory=lambda: deque(maxlen=256))
    global_sum: float = 0.0
    pending_fits: int = 0
    fitted_at: float = -inf
    open_gaps: dict = field(default_factory=dict)
    wasted: ProtectionWaste = field(default_factory=ProtectionWaste)

    def hold_time(self, program, turns):
        return 0.0

    def p_cont(self, ref):
        population = (1.7 + self.global_sum) / (2 + len(self.global_continuation))
        total, count = self.continuation.get(ref, (0.0, 0))
        return max(0.15, (2 * population + total) / (2 + count))

    def observe_prefix(self, ref, hashes):
        previous = self.prefixes.get(ref)
        if previous is None:
            return 0
        depth = block_lcp(previous, hashes)
        score = depth / max(1, len(previous))
        total, count = self.continuation.get(ref, (0.0, 0))
        self.continuation[ref] = total + score, count + 1
        window = self.global_continuation
        if len(window) == window.maxlen:
            self.global_sum -= window[0]
        window.append(score)
        self.global_sum += score
        return depth

    def record_gap(self, ref, program, now, *, outcome):
        key = stratum(program.turns_observed + int(program.native_acting), self.p_cont(ref))
        age = max(0.0, now - program.acting_since)
        self.open_gaps.pop(ref, None)
        for subgroup in (None, key):
            self.observations.setdefault(subgroup, deque(maxlen=256)).append((age, outcome))
        self.pending_fits += 1

    def refit(self, now):
        if self.pending_fits < 4 and not (self.open_gaps and now - self.fitted_at >= 2.0):
            return
        exposures = {}
        for start, bucket in self.open_gaps.values():
            row = (max(0.0, now - start), "censor")
            exposures.setdefault(None, []).append(row)
            exposures.setdefault(bucket, []).append(row)
        for subgroup in self.observations.keys() | exposures.keys() | {None}:
            self.fits[subgroup] = Survival.fit([*self.observations.get(subgroup, ()), *exposures.get(subgroup, ())])
        self.pending_fits, self.fitted_at = 0, now

    def survival(self, ref, turns, continuation=None):
        key = stratum(turns, self.p_cont(ref) if continuation is None else continuation)
        if len(self.observations.get(key, ())) >= 8 and key in self.fits:
            return self.fits[key]
        return self.fits.get(None, PRIOR_SURVIVAL)


class CleanJointV9Strategy(CleanJointV8Strategy):
    """Reuse the native queue lifecycle with V9 gap observations and no hot hold."""

    def on_request_arrived(self, factors, event):
        state = factors.global_factors
        if (program := factors.for_program(event.program)) is not None and program.acting_since is not None:
            state.record_gap(event.program, program, event.occurred_at_monotonic_s, outcome="return")
            program.open_tool_gap = False
        state.wasted.arrive(event.program)
        super().on_request_arrived(factors, event)

    def on_program_released(self, factors, event):
        state = factors.global_factors
        if (program := factors.for_program(event.program)) is not None and program.acting_since is not None:
            state.record_gap(event.program, program, event.occurred_at_monotonic_s, outcome="terminal")
            program.open_tool_gap = False
        state.wasted.terminal(event.program, event.occurred_at_monotonic_s)
        state.prefixes.pop(event.program, None)
        state.continuation.pop(event.program, None)
        super().on_program_released(factors, event)


def build_v9_strategy(config):
    from agentinfer.scheduling.clean_joint.v8 import CleanJointV8Components

    return CleanJointV8Components(CleanJointV9Strategy(config), StrategyFactors(CleanJointV9State()))


def best_residual(units, deficit, delay, *, disjoint=False, expired=lambda: False):
    """Choose the minimum remaining full-horizon loss at a release event."""
    costs = {}

    def delayed(unit):
        key = id(unit)
        if key not in costs:
            costs[key] = unit.delayed_cost(delay)
        return costs[key]

    def loss(cover):
        if disjoint:
            return sum(delayed(unit) for unit in cover)
        return sum(victim.delayed_cost(delay) for victim in union_victims(cover).values())

    return min(
        cover_options(units, deficit, delayed, disjoint=disjoint, expired=expired),
        key=loss,
        default=None,
    )


def best_action(units, deficit, alternatives, *, disjoint=False, expired=lambda: False):
    """Maximize the worst contrast against the short funded calendar."""
    alternatives = tuple(alternatives)
    horizon = alternatives[0][0] if alternatives else inf

    def rank(cover):
        if alternatives:
            return min(
                gain - cover_loss(cover, residual, delay, disjoint=disjoint) for delay, gain, residual in alternatives
            )
        return -cover_loss(cover, (), horizon, disjoint=disjoint)

    def layout_cost(unit):
        if not alternatives:
            return unit.cost(horizon, False)
        return max(cover_loss((unit,), residual, delay, disjoint=disjoint) for delay, _, residual in alternatives)

    covers = cover_options(units, deficit, layout_cost, disjoint=disjoint, expired=expired)
    best = None
    for cover in covers:
        if best is not None and expired():
            break
        score = rank(cover)
        if best is None or score > best[0]:
            best = score, cover
    return best
