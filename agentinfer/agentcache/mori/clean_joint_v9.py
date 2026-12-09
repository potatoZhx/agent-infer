# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Native reclaim, admission, and release projections for CleanJoint V9.1."""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict, deque
from dataclasses import dataclass
from heapq import heapify, heappop, heappush, nsmallest
from itertools import chain, combinations, count, islice
from math import ceil, inf
from statistics import median
from time import monotonic, perf_counter_ns

from vllm.utils.math_utils import round_up
from vllm.v1.request import RequestStatus

from agentinfer.agentcache.mori.programs import request_program
from agentinfer.scheduling.clean_joint.v8 import WAITING_SCORE_AGE_S, DrainWitness
from agentinfer.scheduling.clean_joint.v9 import (
    COLD_CLIFF_MARGIN,
    OVERTAKE_LIMIT,
    PLAN_BUDGET_NS,
    PRIOR_SURVIVAL,
    TAIL_SHAPE,
    Holder,
    Latency,
    PhysicalSeconds,
    Release,
    Turnover,
    decision_gain,
    release_calendar,
    service_seconds,
    stratum,
)

_MAX_RELEASE_EVENTS = 3
_REPLAN_INTERVAL_S = 0.125
_MIN_COMMIT_HEADROOM_NS = 100_000
_DEAD = object()


@dataclass(frozen=True, slots=True)
class AdmissionMiss:
    revision: tuple
    free: int
    unused: int
    room: int
    host: int
    limit: int
    wake: float

    def covers(self, revision, free, unused, room, host, limit, now):
        return (
            self.revision == revision
            and free <= self.free
            and unused <= self.unused
            and room <= self.room
            and host <= self.host
            and limit <= self.limit
            and now < self.wake
        )


class _BucketHeap:
    """A mutable leaf heap with a read-only best-first iterator for quotes."""

    def __init__(self):
        self.heap = []
        self.members = {}

    def add(self, page, sequence):
        row = page.accessed, next(sequence), page
        self.members[page] = row
        heappush(self.heap, row)

    def discard(self, page):
        self.members.pop(page, None)
        if len(self.heap) > 2 * len(self.members) + 64:
            self.heap = list(self.members.values())
            heapify(self.heap)

    def ordered(self):
        rows = self.heap
        if not rows:
            return
        pending = [(rows[0], 0)]
        while pending:
            row, index = heappop(pending)
            accessed, sequence, page = row
            if index >= 0:
                for child in (2 * index + 1, 2 * index + 2):
                    if child < len(rows):
                        heappush(pending, (rows[child], child))
                if self.members.get(page) is not row:
                    continue
            if accessed != page.accessed:
                heappush(pending, ((page.accessed, sequence, page), -1))
                continue
            yield page


class TierVictimIndex:
    def __init__(self, policy):
        self.policy = policy
        self.device_index = {}
        self.host_index = {}
        self.keys = ({}, {})
        self.sequence = count()
        self.base = {}

    def refresh(self, page, tier):
        membership = self.keys[int(tier.host)]
        old = membership.get(page)
        leaf = page in tier.leaves
        if old is None and not leaf:
            return
        key = None
        if leaf:
            bucket = self.policy.index.by_node.get(page)
            if bucket is not None and self.policy.index.released(page):
                bucket = _DEAD
            key = (bucket,) if tier.host else (bucket, bool(page.host) and bucket is not _DEAD)
            if old == key:
                return
        table = self.host_index if tier.host else self.device_index
        if old is not None:
            heap = table[old]
            heap.discard(page)
            if not heap.members:
                del table[old]
            del membership[page]
        if leaf:
            heap = table.get(key)
            if heap is None:
                heap = table[key] = _BucketHeap()
            heap.add(page, self.sequence)
            membership[page] = key
        self.base.pop(tier.host, None)

    def ordered(self, host):
        table = self.host_index if host else self.device_index
        ranks = []
        for key, heap in table.items():
            bucket = key[0]
            action = "host" if host else "backed" if key[1] else "unbacked"
            ranks.append((self.policy.bucket_cost(bucket, action), next(self.sequence), heap.ordered()))
        ranks.sort()
        for _, _, pages in ranks:
            yield from pages

    def stream(self, host):
        if host not in self.base:
            self.base[host] = [], self.ordered(host)
        rows, source = self.base[host]
        i = 0
        while True:
            if i == len(rows):
                page = next(source, None)
                if page is None:
                    return
                rows.append(page)
            yield rows[i]
            i += 1


@dataclass(slots=True)
class TierPrice:
    owners: tuple
    restore: float
    recompute: float
    write: float
    h_hbm: float
    h_as: float
    now_weights: tuple | None = None

    def cost(self, action, delay=0.0, *, ack=False, fresh=False, weights=None):
        if action == "dead":
            return 0.0
        if action == "store" and ack:
            action = "backed"
        hbm = action in ("backed", "store")
        loss = self.restore if hbm else self.recompute
        if action == "host":
            loss = max(0.0, loss - self.restore)
        if not delay and not fresh and self.now_weights is not None:
            return self.now_weights[int(not hbm)] * loss + (self.write if action == "store" else 0.0)
        horizon = self.h_hbm if hbm else self.h_as
        key = id(self.owners), horizon, fresh
        factors = weights.get(key) if weights is not None else None
        if factors is None:
            returning = 0.0
            remaining = 0.0 if self.owners else 1.0
            span = max(0.0, horizon - delay)
            for _, age, fit, p_cont in self.owners:
                if age < 0:
                    returning += p_cont
                    remaining = 1.0
                elif fresh:
                    returning += p_cont * fit.returns_within(0.0, span)
                    remaining = 1.0
                else:
                    survival = 1 - fit.returns_within(age, delay)
                    remaining = max(remaining, survival)
                    returning += p_cont * survival * fit.returns_within(age + delay, span)
            factors = returning, remaining
            if weights is not None:
                weights[key] = factors
        returning, remaining = factors
        return returning * loss + (remaining * self.write if action == "store" else 0.0)

    @property
    def running(self):
        return any(age < 0 for _, age, _, _ in self.owners)


@dataclass(slots=True)
class ReclaimAction:
    discard: tuple
    stores: tuple
    cold: tuple
    host: tuple
    action: str
    price: TierPrice
    host_prices: tuple = ()
    backing: int | None = None

    @property
    def pages(self):
        return len(self.discard) + len(self.stores)

    def cost(self, delay=0.0, *, ack=False, weights=None):
        # An ACK upgrades only the corresponding HBM store.
        loss = self.price.cost(self.action, delay, ack=ack, weights=weights)
        for price in self.host_prices:
            loss += price.cost("host", delay, weights=weights)
        return loss


@dataclass(frozen=True, slots=True)
class ReleaseCover:
    supply: frozenset
    prices: tuple
    first_slot: int
    fresh: bool = True

    def cost(self, delay, expired, weights):
        cost = 0.0
        for action, price in self.prices:
            if expired():
                return inf
            cost += price.cost(action, delay, fresh=self.fresh, weights=weights)
        return cost


@dataclass(slots=True)
class IdleQuote:
    key: tuple
    request_id: str
    source: object
    plan: object


class NativeV9:
    def __init__(self, tree, index):
        self.tree = tree
        self.index = index
        self.state = index.factors.global_factors
        self.physical = PhysicalSeconds()
        self.turnover = Turnover()
        self.h_hbm, self.h_as = 10.0, 120.0
        self.next_horizon = 0.0
        self.victims = TierVictimIndex(self)
        self.prices = {}
        self.owner_prices = {}
        self.program_prices = {}
        self.weights = {}
        self.page_transfers = None
        self.quote_plans = {}
        self.base_actions = None
        self.idle_quote = None
        self.idle_expired = None
        self.idle_resumes = 0
        self.quote_revision = None
        self.backlog = 0.0
        self.plan_ns = Latency()
        self.step_ns = Latency()
        self.sched_cpu_ns = Latency()
        self.inline_dma_ns = Latency()
        self.native_quote_ns = Latency()
        self.pressured_sched_cpu_ns = Latency()
        self.pressured_native_quote_ns = Latency()
        self.step_started = self.inline_dma_elapsed = self.quote_elapsed = 0
        self.pressured = False
        self.commit_cpu_ns = 200_000
        self.miss = None
        self.miss_hits = self.replans = self.budget_stops = 0
        self.overtaken = 0
        self.head = None
        self.output_lengths = deque(maxlen=128)
        self.output_estimate = 128
        self.tier_lives = {"hbm": deque(maxlen=128), "dram": deque(maxlen=128)}
        self.residence = {"hbm": 10.0, "dram": 60.0}
        self.boundaries = {}
        self.foregone = {}
        self.boundary_refs = {}
        self.previous_forward = False
        self.last_forward = None
        self.forward_steps = {}

    def begin(self, now):
        self.state.refit(now)
        if now >= self.next_horizon:
            self.h_hbm, self.h_as = self.turnover.horizons(
                self.tree.device.pool.num_gpu_blocks - 1,
                self.tree.host.pool.num_gpu_blocks - 1,
                self.state.fits.get(None, PRIOR_SURVIVAL),
            )
            self.next_horizon = now + 0.25
        if now != self.index.now:
            self.victims.base.clear()
            self.owner_prices.clear()
            self.program_prices.clear()
            self.weights.clear()
            self.page_transfers = None
            self.prices.clear()
            self.quote_plans.clear()
            self.base_actions = None
            controller = self.tree.cache_controller
            inflight = getattr(controller, "inflight_h2d_pages", len(self.tree.issued_load_destinations))
            self.backlog = self.physical.transfer(inflight, self.tree.page_size, "h2d")

    def start_step(self):
        self.step_started = perf_counter_ns()
        self.inline_dma_elapsed = self.quote_elapsed = 0
        self.pressured = False

    def finish_step(self):
        elapsed = perf_counter_ns() - self.step_started
        cpu = max(0, elapsed - self.inline_dma_elapsed)
        self.step_ns.observe(elapsed)
        self.sched_cpu_ns.observe(cpu)
        self.inline_dma_ns.observe(self.inline_dma_elapsed)
        self.native_quote_ns.observe(self.quote_elapsed)
        if self.pressured:
            self.pressured_sched_cpu_ns.observe(cpu)
            self.pressured_native_quote_ns.observe(self.quote_elapsed)

    def deadline(self):
        return self.step_started + PLAN_BUDGET_NS + self.inline_dma_elapsed

    def scheduled_forward(self, output, prefill, decode, marginal, running_pages):
        forward = bool(prefill or decode)
        if forward:
            self.forward_steps[id(output)] = (
                self.previous_forward,
                prefill,
                decode,
                output.has_sync_kv_loads,
                marginal,
                running_pages,
            )
        self.previous_forward = forward

    def completed_forward(self, output, now):
        row = self.forward_steps.pop(id(output), None)
        if row is None:
            return
        busy, prefill, decode, sync_loads, marginal, running_pages = row
        if busy and self.last_forward is not None:
            dt = now - self.last_forward
            if dt > 0:
                self.physical.observe_step(dt, busy, prefill, decode, sync_loads, marginal)
                self.turnover.observe(dt, running_pages)
        self.last_forward = now

    def changed(self, ref, program):
        self.miss = None
        self.prices.clear()
        self.owner_prices.clear()
        self.program_prices.clear()
        self.weights.clear()
        self.page_transfers = None
        self.quote_plans.clear()
        self.base_actions = None
        self.idle_quote = None
        self.victims.base.clear()
        if program is None:
            self.state.open_gaps.pop(ref, None)
            self.foregone.pop(ref, None)
            self._forget_boundary(ref)
        elif program.acting_since is not None:
            turns = program.turns_observed + int(program.native_acting)
            self.state.open_gaps[ref] = (program.acting_since, stratum(turns, self.state.p_cont(ref)))
        else:
            self.state.open_gaps.pop(ref, None)

    def _forget_boundary(self, ref):
        prior = self.boundaries.pop(ref, None)
        if prior:
            refs = self.boundary_refs[prior[0]]
            refs.discard(ref)
            if not refs:
                del self.boundary_refs[prior[0]]

    def note_arrival(self, request):
        ref = request_program(request)
        depth = request.num_prompt_tokens // self.tree.page_size
        lcp = self.state.observe_prefix(ref, request.block_hashes[:depth]) if ref is not None else 0
        self.turnover.pending_new += max(0, depth - lcp)

    def note_completion(self, ref, request, now):
        p = self.tree.page_size
        depth = request.num_tokens // p
        self.turnover.pending_context += depth
        self.turnover.pending_new += request.num_output_tokens // p
        if request.num_output_tokens:
            self.output_lengths.append(request.num_output_tokens)
            self.output_estimate = median(self.output_lengths)
        if ref is None:
            return
        self.state.prefixes[ref] = tuple(request.block_hashes[:depth])
        self._forget_boundary(ref)
        depth = min(depth, (request.num_computed_tokens - request.num_in_flight_tokens) // p, len(request.block_hashes))
        if depth > 0:
            boundary = request.block_hashes[depth - 1]
            self.boundaries[ref] = (boundary, depth, now)
            self.boundary_refs.setdefault(boundary, set()).add(ref)

    def note_use(self, request, offer, now):
        ref = request_program(request)
        if ref is not None and offer.tokens:
            local, host = map(len, offer.protection.match)
            self.state.wasted.consume(
                ref,
                None,
                now,
                hashes=request.block_hashes,
                hbm=local,
                dram=max(local + host, request.num_computed_tokens // self.tree.page_size),
            )

    def removed(self, page, tier):
        refs = self.boundary_refs.get(page.key)
        waste = self.state.wasted
        if refs or (page.key, tier) in waste._by_boundary:
            now = monotonic()
            waste.remove(page.key, tier, now)
            if refs:
                for ref in refs:
                    self.tier_lives[tier].append(max(0.001, now - self.boundaries[ref][2]))
                self.residence[tier] = median(self.tier_lives[tier])

    def report(self, page_bytes):
        fits = {
            str(key): {
                "n": len(self.state.observations.get(key, ())),
                "support_s": fit.times[-1] if fit.times else 0.0,
                "cure": fit.cure,
                "lomax_scale_s": fit.scale,
                "tail_return_60s_at_828s": {
                    shape: fit.returns_within(828, 60, shape) for shape in (0.8, TAIL_SHAPE, 2)
                },
            }
            for key, fit in self.state.fits.items()
        }
        now = monotonic()
        return {
            "future_oracle_reads": self.state.future_oracle_reads,
            "plan_ns": self.plan_ns.summary(),
            "step_ns": self.step_ns.summary(),
            "sched_cpu_ns": self.sched_cpu_ns.summary(),
            "inline_dma_ns": self.inline_dma_ns.summary(),
            "native_quote_ns": self.native_quote_ns.summary(),
            "pressured_sched_cpu_ns": self.pressured_sched_cpu_ns.summary(),
            "pressured_native_quote_ns": self.pressured_native_quote_ns.summary(),
            "miss_cache_hits": self.miss_hits,
            "replans": self.replans,
            "anytime_budget_stops": self.budget_stops,
            "idle_quote_resumes": self.idle_resumes,
            "survival": fits,
            "turnover_horizon_s": {"hbm": self.h_hbm, "dram": self.h_as},
            "calibration": {
                "t_dec_step": self.physical.t_dec_step,
                "s_pf": self.physical.s_pf,
                "bw_h2d": self.physical.bw_h2d,
                "bw_d2h": self.physical.bw_d2h,
            },
            "tier_residence_s": self.residence,
            "unredeemed_protection_byte_seconds": self.state.wasted.snapshot(now, page_bytes),
            "protection_byte_seconds": self.state.wasted.accounting(now, page_bytes),
        }

    def reclaim_batch_pages(self):
        blocks = self.tree.device.pool.num_gpu_blocks - 1
        page_bytes = self.physical.page_bytes
        if not page_bytes:
            return min(256, max(1, blocks // 64))
        target = min(128 << 20, max(16 << 20, blocks * page_bytes // 64))
        return max(1, min(256, target // page_bytes))

    def _program_price(self, ref):
        if ref not in self.program_prices:
            program = self.index.factors.for_program(ref)
            row = None
            if program is not None and self.tree.placement.has_program(ref):
                age = -1.0 if program.acting_since is None else max(0.0, self.index.now - program.acting_since)
                p_cont = self.state.p_cont(ref)
                fit = self.state.survival(ref, program.turns_observed + int(program.native_acting), p_cont)
                row = ref, age, fit, p_cont
            self.program_prices[ref] = row
        return self.program_prices[ref]

    def _owners(self, bucket):
        owners = self.owner_prices.get(bucket)
        if owners is not None:
            return owners
        owners = []
        if bucket is not None and bucket is not _DEAD:
            for ref in bucket.owners:
                if (row := self._program_price(ref)) is not None:
                    owners.append(row)
        if not owners and (bucket is None or bucket is not _DEAD and None in bucket.owners):
            owners.append((None, 0.0, self.state.fits.get(None, PRIOR_SURVIVAL), self.state.p_cont(None)))
        result = self.owner_prices[bucket] = tuple(owners)
        return result

    def _weights(self, owners):
        key = id(owners)
        cached = self.weights.get(key)
        if cached is None:
            hbm, active = 0.0, 0.0
            for _, age, fit, p_cont in owners:
                hbm += p_cont * (1.0 if age < 0 else fit.returns_within(age, self.h_hbm))
                active += p_cont * (1.0 if age < 0 else fit.returns_within(age, self.h_as))
            cached = self.weights[key] = owners, (hbm, active)
        return cached[1]

    def _transfers(self):
        if self.page_transfers is None:
            model, p = self.physical, self.tree.page_size
            self.page_transfers = model.transfer(1, p, "h2d") + self.backlog, model.transfer(1, p, "d2h")
        return self.page_transfers

    def _price(self, depth, owners):
        restore, write = self._transfers()
        return TierPrice(
            owners,
            restore,
            (1 + COLD_CLIFF_MARGIN) * self.physical.recompute(depth, 1, self.tree.page_size),
            write,
            self.h_hbm,
            self.h_as,
            self._weights(owners),
        )

    def bucket_cost(self, bucket, action):
        key = bucket, action
        result = self.prices.get(key)
        if result is None:
            owners = self._owners(bucket)
            hbm, active = self._weights(owners)
            restore, write = self._transfers()
            if action == "backed":
                result = hbm * restore
            else:
                depth = max((self.boundaries[ref][1] for ref, *_ in owners if ref in self.boundaries), default=1)
                recompute = (1 + COLD_CLIFF_MARGIN) * self.physical.recompute(depth, 1, self.tree.page_size)
                result = (
                    active * max(0.0, recompute - restore)
                    if action == "host"
                    else min(write + hbm * restore, active * recompute)
                )
            self.prices[key] = result
        return result

    def retention(self, bucket, host):
        return int(bool(self._owners(bucket))), self.bucket_cost(bucket, "host" if host else "backed")

    def _actions(self, context, released_pins, expired, *, pausable=False):
        tree = self.tree
        controller = tree.cache_controller
        inflight = controller._in_flight_store_gpu_blocks if controller else set()
        held = context.device | inflight
        host_held = set(context.host)
        host_free = tree.host.free_uncached()
        host_removed, device_removed, pending = set(), set(), set()
        removed_children = defaultdict(int)
        released_clean, released_blocked = set(), set()
        projected = {tree.device.by_id[block] for block in released_pins if block in tree.device.by_id}
        watched = tree.device.pool._reuse_watchers
        promoted, host_promoted = [], []
        order = count()
        leaves = chain(self.victims.stream(False), (page for page in projected if not page.device_children))
        host_leaves = self.victims.stream(True)
        seen = set()
        host_candidate = None

        def rank(page, host=False):
            return self.bucket_cost(
                self.index.by_node.get(page), "host" if host else "backed" if page.host else "unbacked"
            )

        def ordered_next(base, extra, head, host=False):
            if head is None:
                head = next(base, None)
            if extra and (head is None or extra[0][0] <= rank(head, host)):
                return heappop(extra)[2], head
            return head, None

        def peek_host():
            nonlocal host_candidate, host_head
            if host_candidate is None:
                while True:
                    if expired():
                        if not pausable:
                            return None
                        yield None
                        continue
                    victim, host_head = ordered_next(host_leaves, host_promoted, host_head, True)
                    if victim is None:
                        break
                    ids = victim.host.keys() - host_removed
                    if (
                        ids
                        and ids.isdisjoint(host_held)
                        and victim not in tree._loading
                        and all(tree.host.pool.is_idle_cached_block(block) for block in ids)
                    ):
                        price = self._price(victim.depth, self._owners(self.index.by_node.get(victim)))
                        host_candidate = victim, tuple(sorted(ids)), price
                        break
            return host_candidate

        def remove_host(victim, ids):
            nonlocal host_free
            host_free += len(ids)
            host_removed.update(ids)
            parent = victim.parent
            if (
                parent.host.keys() - host_removed
                and not parent.device
                and all(not child.device and child.host.keys() <= host_removed for child in parent.children.values())
            ):
                heappush(host_promoted, (rank(parent, True), next(order), parent))

        head = host_head = None
        while True:
            if expired():
                if not pausable:
                    break
                yield None
                continue
            page, head = ordered_next(leaves, promoted, head)
            if page is None:
                break
            if page in seen or page in tree._loading:
                continue
            seen.add(page)
            ids = tuple(
                block
                for block in page.device
                if block not in held
                and block not in watched
                and (block in tree.device.ready or block in released_pins)
                and page.device[block].block_hash is not None
            )
            if not ids:
                continue
            complete = len(ids) == len(page.device)
            price = self._price(page.depth, self._owners(self.index.by_node.get(page)))
            action, stores, hosts, host_prices, released = "dead", (), (), (), None
            backed, destination = None, None
            if complete:
                if not price.owners and self.index.released(page):
                    released = tree._v8_released_suffix(page, host_held, host_removed, released_clean, released_blocked)
                    if released is None:
                        released_blocked.add(page)
                if released is not None:
                    hosts = tuple(released[0])
                else:
                    backed = tree._v8_backing(
                        page,
                        page.device[ids[0]],
                        host_removed,
                        lambda parent: self.index.path(parent, self.index.paths, None)[1],
                    )
                    if backed is not None:
                        action = "backed"
                    else:
                        can_cold = not page.host and all(
                            not child.host and child not in pending and child.device.keys() <= device_removed
                            for child in page.children.values()
                        )
                        can_store = bool(controller) and not page.host
                        if can_store and not host_free:
                            destination = yield from peek_host()
                            if not pausable and expired():
                                break
                            can_store = destination is not None and destination[0] is not page.parent
                        store_cost = price.cost("store") + (destination[2].cost("host") if destination else 0.0)
                        if can_store and (not can_cold or store_cost < price.cost("cold")):
                            action, stores = "store", ids[-1:]
                            if destination:
                                _, hosts, host_price = destination
                                host_prices = (host_price,)
                        elif can_cold:
                            action = "cold"
                        elif len(ids) > 1:
                            ids = ids[:-1]
                            complete = False
                        else:
                            continue
            cold = ids if complete and action in ("cold", "dead") else ()
            reclaim = ReclaimAction(
                ids[: len(ids) - len(stores)], stores, cold, hosts, action, price, host_prices, backed
            )
            if backed is not None:
                host_held.add(backed)
                if host_candidate is not None and backed in host_candidate[1]:
                    host_candidate = None
            if stores:
                if destination is not None:
                    remove_host(destination[0], hosts)
                    host_candidate = None
                host_free -= 1
                pending.add(page)
            elif released is not None:
                host_removed.update(hosts)
                host_free += len(hosts)
                released_clean.update(released[1])
                released_clean.add(page)
                if host_candidate is not None and not host_removed.isdisjoint(host_candidate[1]):
                    host_candidate = None
            device_removed.update(ids)
            if complete:
                parent = page.parent
                removed_children[parent] += 1
                if parent.device and removed_children[parent] == parent.device_children:
                    heappush(promoted, (rank(parent), next(order), parent))
            yield reclaim

    @staticmethod
    def _add_action(plan, action):
        plan.actions.append(action)
        plan.discard.extend(action.discard)
        plan.stores.extend(action.stores)
        plan.cold.update(action.cold)
        plan.host_victims.extend(action.host)

    def _idle_quote(self, offer, immediate, needed, expired):
        """Resume proposal-only work while the idle physical snapshot holds."""
        from agentinfer.agentcache.mori.hiradix import _EvictionPlan

        self.pressured = True
        self.idle_expired = expired
        context = offer.protection
        key = (
            self.index.revision,
            self.state.revision,
            self.state.fitted_at,
            self.tree.device.free_uncached(),
            self.tree.host.free_uncached(),
            needed,
            context.device,
            context.host,
        )
        cursor = self.idle_quote
        if cursor is None or cursor.key != key:
            source = self._actions(context, frozenset(), lambda: self.idle_expired(), pausable=True)
            cursor = self.idle_quote = IdleQuote(key, offer.request.request_id, source, _EvictionPlan())
        else:
            self.idle_resumes += 1
        plan = cursor.plan
        remaining = needed - len(plan.discard) - len(plan.stores)
        if remaining <= 0:
            return plan
        for action in cursor.source:
            if action is None:
                return None
            self._add_action(plan, action)
            remaining -= action.pages
            if remaining <= 0:
                return plan
        self.idle_quote = None
        return self._take_plan(plan.actions, immediate) if needed > immediate else None

    @staticmethod
    def _take_plan(actions, shortage, extra_batch=0):
        from agentinfer.agentcache.mori.hiradix import _EvictionPlan

        plan = _EvictionPlan()
        if shortage <= 0:
            return plan
        first_cost = None
        for action in actions:
            if shortage <= 0 and (action.price.running or action.cost() / action.pages > 2 * first_cost):
                break
            if first_cost is None:
                first_cost = action.cost() / action.pages
            NativeV9._add_action(plan, action)
            shortage -= action.pages
            if shortage <= -extra_batch:
                break
        return plan if shortage <= 0 else None

    def plan(self, shortage, context, *, released_pins=frozenset(), extra_batch=0, expired=lambda: False):
        self.pressured |= shortage > 0
        actions = self._actions(context, released_pins, expired)
        return self._take_plan(actions, shortage, extra_batch)

    def _shared_actions(self, expired):
        from agentinfer.agentcache.mori.hiradix import V8Protection

        if self.base_actions is None:
            self.base_actions = [], self._actions(V8Protection(protect_hot=False), frozenset(), expired)
        rows, source = self.base_actions
        i = 0
        while not expired():
            if i == len(rows):
                action = next(source, None)
                if action is None:
                    return
                rows.append(action)
            yield rows[i]
            i += 1

    def _native_quote(self, offer, needed, *, expired=lambda: False):
        if not needed:
            return self._take_plan((), 0)
        self.pressured = True
        if self.quote_revision != self.index.revision:
            self.quote_revision = self.index.revision
            self.quote_plans.clear()
            self.base_actions = None
        context = offer.protection
        key = needed, context.device, context.host
        cached = self.quote_plans.get(key)
        if cached is not None:
            return cached

        conflict = False

        def eligible_prefix():
            nonlocal conflict
            for action in self._shared_actions(expired):
                if not context.device.isdisjoint(chain(action.discard, action.stores)) or not context.host.isdisjoint(
                    action.host
                ):
                    conflict = True
                    return
                yield action

        plan = self._take_plan(eligible_prefix(), needed)
        if conflict and not expired():
            plan = self.plan(needed, context, expired=expired)
        if plan is not None:
            self.quote_plans[key] = plan
        return plan

    def _project_finishes(self, ledger, rid):
        model = self.physical
        rows = []
        for child, request in ledger.requests.items():
            if child == rid or request.status != RequestStatus.RUNNING:
                continue
            remaining = max(16, min(request.max_tokens, self.output_estimate) - request.num_output_tokens)
            cached = min(request.num_computed_tokens, request.num_prompt_tokens)
            delay = model.t_dec_step * remaining + model.prefill(request.num_prompt_tokens) - model.prefill(cached)
            rows.append((delay, child, remaining))
        return sorted(rows)

    def _calendar(self, ledger, offer, forecasts, *, needed, expired=lambda: False):
        tree = self.tree
        events, seen = [], set()
        held = offer.protection.device
        pool = tree.device.pool
        managers = ledger.manager.coordinator.single_type_managers
        for delay, rid, *_ in islice(forecasts, _MAX_RELEASE_EVENTS):
            if expired():
                break
            request = ledger.requests[rid]
            ref = request_program(request)
            program = self.index.factors.for_program(ref)
            turns = (program.turns_observed + 1) if program else 1
            owners = ((ref, 0.0, self.state.survival(ref, turns), self.state.p_cont(ref)),)
            depth = (
                min(
                    request.num_prompt_tokens + request.max_tokens,
                    request.num_prompt_tokens + ceil(max(request.num_output_tokens, self.output_estimate)),
                )
                // tree.page_size
            )
            priced, garbage = set(), set()
            backed_pages, recompute = 0, 0.0
            scan = ceil(max(0, needed - ledger.outstanding[rid]) / max(1, len(managers)))
            for manager in managers:
                if not scan:
                    break
                attached = manager.req_to_blocks.get(rid, ())
                for position in range(len(attached) - 1, max(-1, len(attached) - scan - 1), -1):
                    if expired():
                        break
                    block = attached[position]
                    slot = block.block_id
                    if block.is_null or slot in seen:
                        continue
                    if block.ref_cnt != 1 or slot in held or slot in pool._reuse_watchers:
                        break
                    if position >= depth and block.block_hash is None:
                        garbage.add(slot)
                    else:
                        page = tree.device.by_id.get(slot)
                        backed = (
                            page is not None
                            and page.host
                            and tree._v8_backing(
                                page, block, (), lambda parent: self.index.path(parent, self.index.paths, None)[1]
                            )
                            is not None
                        )
                        if backed:
                            backed_pages += 1
                        else:
                            recompute += self.physical.recompute(
                                page.depth if page else position + 1, 1, tree.page_size
                            )
                        priced.add(slot)
                    seen.add(slot)
            fresh = ()
            if priced:
                prices = []
                if recompute:
                    loss = TierPrice(owners, 0.0, (1 + COLD_CLIFF_MARGIN) * recompute, 0.0, self.h_hbm, self.h_as)
                    prices.append(("cold", loss))
                if backed_pages:
                    loss = TierPrice(owners, backed_pages * self._transfers()[0], 0.0, 0.0, self.h_hbm, self.h_as)
                    prices.append(("backed", loss))
                fresh = (ReleaseCover(frozenset(priced), tuple(prices), min(priced)),)
            events.append(Release(delay, frozenset({rid}), ledger.outstanding[rid], frozenset(garbage), fresh))
        controller = tree.cache_controller
        if controller is not None:
            ack = frozenset(controller._eviction_store_gpu_ids) - held
            copies = controller._in_flight_store_gpu_blocks
            backing = copies - ack - held
            priced = {}
            for slot in backing:
                if expired():
                    break
                page = tree.device.by_id.get(slot)
                if page is None or page.device_children or pool.blocks[slot].ref_cnt != 1:
                    continue
                priced[slot] = ("backed", self._price(page.depth, self._owners(self.index.by_node.get(page))))
            fresh = (
                (ReleaseCover(frozenset(priced), tuple(priced.values()), min(priced), fresh=False),) if priced else ()
            )
            if ack or fresh:
                events.append(Release(0.015, garbage=ack, fresh=fresh, ack=True, backed=frozenset(priced)))
        return release_calendar(events)

    def _expected(self, offer, forecasts, unused):
        p = self.tree.page_size
        request = offer.request
        cached = request.num_computed_tokens + sum(map(len, offer.protection.match)) * p
        rem = max(0, request.num_prompt_tokens - cached)
        demand = min(offer.demand, offer.host_pages + ceil((rem + min(request.max_tokens, self.output_estimate)) / p))
        immediate = max(0, offer.issue - offer.repins - unused)
        return immediate, demand, cached, max(immediate, sum(row[3] for row in forecasts) + demand - unused)

    def _crowding(self, offer, avail, demand, service, delay, expired, running_refs):
        if avail >= demand and (not self.boundaries or avail >= demand + self.tree.device.pool.num_gpu_blocks - 1):
            return 0.0
        ref = request_program(offer.request)
        midpoint, endpoint = 0.0, 0.0
        holder_pages_sum, holder_count = 0, 0
        for owner, (boundary, depth, _) in self.boundaries.items():
            if expired():
                return inf
            if owner == ref or owner in running_refs:
                continue
            gap = self.state.open_gaps.get(owner)
            page = self.tree.pages.get(boundary)
            if gap is None or page is None or not page.device or not self.index.path(page, self.index.paths, None)[0]:
                continue
            age = max(0.0, self.index.now - gap[0])
            program = self.index.factors.for_program(owner)
            if program is None:
                continue
            holder_pages_sum += depth
            holder_count += 1
            fit = self.state.survival(owner, program.turns_observed + int(program.native_acting))
            weight = depth * self.state.p_cont(owner) * (1 - fit.returns_within(age, delay))
            midpoint += weight * fit.returns_within(age + delay, service / 2)
            endpoint += weight * fit.returns_within(age + delay, service)

        if holder_count == 0:
            return 0.0
        mean_ret_pages = holder_pages_sum / holder_count

        def extra(load):
            return max(0.0, load - avail + demand) - max(0.0, load - avail)

        return service * (extra(0.0) + 4 * extra(midpoint) + extra(endpoint)) / (6 * max(1.0, mean_ret_pages))

    def _compare(self, offer, ledger, forecasts, expected, avail, plan, expired, *, idle_available=True):
        _, demand, cached, need = expected
        prompt = offer.request.num_prompt_tokens
        beta_kv = self.physical.s_pf * 2e-10 * self.tree.page_size
        base = service_seconds(prompt, cached, offer.tokens, cost=self.physical.prefill, beta_kv=beta_kv)
        launches = max(1, ceil(max(0, prompt - cached) / max(1, offer.tokens)))
        running = {request_program(ledger.requests[row[1]]) for row in forecasts} if self.boundaries else ()

        def service(width):
            return base * (1 + 0.025 * width)

        def interference(delay):
            steps = delay / self.physical.t_dec_step
            return sum(min(launches, max(0, row[2] - steps)) for row in forecasts) * base / launches

        now_service = service(len(forecasts))
        crowd = self._crowding(offer, avail, demand, now_service, 0.0, expired, running)
        if expired():
            return None, base
        if not need and crowd == 0:
            transfer = self.physical.transfer(offer.host_pages, self.tree.page_size, "h2d")
            short_decode_interference = len(forecasts) * self.physical.t_dec_step
            return -base - transfer - short_decode_interference, base
        self.pressured = True
        if plan is None and need:
            return None, base
        actions = plan.actions if plan else ()
        loss = sum(action.cost() for action in actions)
        if not forecasts:
            return (-loss - crowd if idle_available else None), base
        calendar = self._calendar(ledger, offer, forecasts, needed=need, expired=expired)
        now_interference = interference(0.0)
        scores = []
        now_room = avail - offer.demand - offer.repins - offer.watermark
        for event in calendar:
            if expired():
                break
            deficit = max(0, need - len(event.garbage) - event.unused_reserve)
            if now_room + event.unused_reserve + len(event.garbage) + sum(len(unit.supply) for unit in event.fresh) < 0:
                continue
            # The reclaim stream is a prefix-constrained sequence. Each prefix
            # has a running full-horizon cost; fresh released suffixes are disjoint.
            delay = event.delay
            prefix = [(0, 0.0)]
            weights = {}
            for action in actions if deficit else ():
                if expired():
                    break
                pages, cumulative = prefix[-1]
                acked = bool(event.backed) and all(block in event.backed for block in action.stores)
                cost = action.cost(delay, ack=acked, weights=weights)
                prefix.append((pages + action.pages, cumulative + cost))
                if pages + action.pages >= deficit:
                    break
            best_later = inf
            # With nonnegative costs, the cheapest fitting prefix is the
            # shortest one. Use the same full-horizon price for fresh suffixes.
            fresh = [(len(unit.supply), unit.cost(delay, expired, weights)) for unit in event.fresh]
            options = chain.from_iterable(combinations(fresh, width) for width in range(len(fresh) + 1))
            for option in options:
                if expired():
                    break
                needed = max(0, deficit - sum(supply for supply, _ in option))
                pos = bisect_left(prefix, (needed, -inf))
                if pos < len(prefix):
                    best_later = min(best_later, prefix[pos][1] + sum(cost for _, cost in option))
            if len(prefix) == len(actions) + 1:
                best_later = min(best_later, prefix[-1][1])
            if best_later == inf or expired():
                continue
            later = service(max(0, len(forecasts) - len(event.children)))
            future_crowd = self._crowding(
                offer, avail + event.unused_reserve + len(event.garbage), demand, later, delay, expired, running
            )
            gain = decision_gain(delay, now_service, later, max(0.0, now_interference - interference(delay)))
            if not expired():
                scores.append(gain - max(0.0, loss - best_later) - max(0.0, crowd - future_crowd))
        if not scores and not expired():
            delay = forecasts[-1][0]
            gain = decision_gain(delay, now_service, service(0), max(0.0, now_interference - interference(delay)))
            future_crowd = self._crowding(
                offer,
                avail + sum(ledger.outstanding[row[1]] for row in forecasts),
                demand,
                service(0),
                delay,
                expired,
                running,
            )
            if not expired():
                scores.append(gain - loss - max(0.0, crowd - future_crowd))
        if not scores or min(scores) <= 0:
            return None, base
        return min(scores), base

    def _protect(self, plan, now, expired):
        for action in plan.actions:
            if expired():
                break
            for ref, *_ in action.price.owners:
                bound = self.boundaries.get(ref)
                if bound is None or ref in self.foregone:
                    continue
                boundary, depth, _ = bound
                page = self.tree.pages.get(boundary)
                hashes = self.state.prefixes.get(ref)
                if page is None or hashes is None:
                    continue
                tier = "hbm" if page.device else "dram"
                self.state.wasted.protect(Holder(tier, ref, boundary, depth, now, hashes=hashes[:depth]))
                self.foregone[ref] = now

    def _apply(self, offer, plan, needed):
        if not needed:
            return True
        from agentinfer.agentcache.mori.hiradix import _EvictionPlan

        immediate = _EvictionPlan()
        shortage = needed
        for action in plan.actions:
            immediate.discard.extend(action.discard)
            immediate.stores.extend(action.stores)
            immediate.host_victims.extend(action.host)
            immediate.cold.update(action.cold)
            needed -= action.pages
            if needed <= 0:
                break
        return needed <= 0 and self.tree.stage_v8(shortage, offer.protection, plan=immediate) == ()

    def admissions(self, scheduler, selected, waiting, holding, ledger, batch):
        tree, index, state = self.tree, self.index, self.state
        now = index.now
        started = perf_counter_ns()
        dma_before = self.inline_dma_elapsed
        deadline = self.deadline()
        commit_headroom = 0
        quote_headroom = 0

        def expired():
            return perf_counter_ns() + max(commit_headroom, quote_headroom) >= deadline

        def limit_now():
            return min(
                selected.remaining(scheduler._prefill_step_budget()),
                scheduler.max_prefill_tokens
                - sum(round_up(n, scheduler.block_size) for n in batch.token_caps.values()),
            )

        limit = limit_now()
        if limit <= 0:
            return True
        free, unused, host = (
            tree.device.pool.get_num_free_blocks(),
            tree.device.free_uncached(),
            tree.host.free_uncached(),
        )
        revision = index.revision, state.revision, len(waiting), len(holding), len(ledger.requests), index.drain
        if self.miss is not None and self.miss.covers(revision, free, unused, free - ledger.pages, host, limit, now):
            self.miss_hits += 1
            return False
        self.miss = None
        self.replans += 1
        ready, holding_ids = [], set()
        head = None
        for is_holding, request in chain(((True, row) for row in holding), ((False, row) for row in waiting)):
            if expired():
                break
            rid = request.request_id
            if rid not in state.queued:
                state.enqueue(rid, now, request_program(request))
            if not scheduler._v8_ready(request):
                continue
            if is_holding:
                holding_ids.add(rid)
            elif head is None:
                head = rid
            cached, on_host, blocked = tree.peek_prefix(request, cache=True)
            if not blocked:
                matched = max(request.num_computed_tokens, (cached + on_host) * tree.page_size)
                prefill = max(0.0, self.physical.prefill(request.num_prompt_tokens) - self.physical.prefill(matched))
                score = prefill + self.physical.transfer(on_host, tree.page_size, "h2d")
                ready.append((score, len(ready), request))
        if self.head != head:
            self.head, self.overtaken = head, 0
            index.drain = None
        if index.drain is not None:
            index.drain = index.drain.retire(set(ledger.requests))
        candidates = [row[2] for row in nsmallest(6, ready)]
        head_request = next((row[2] for row in ready if row[2].request_id == head), None)
        aged_head = head is not None and (
            self.overtaken >= OVERTAKE_LIMIT or now - state.queued[head].queued_since >= WAITING_SCORE_AGE_S
        )
        if head_request is not None:
            if aged_head and head_request in candidates:
                candidates.remove(head_request)
            if head_request not in candidates:
                candidates.insert(0, head_request)
        if self.idle_quote is not None:
            if ledger.requests or tree.v8_transfers_pending() or tree.has_inflight_stores() or scheduler.deferred_frees:
                self.idle_quote = None
            else:
                resuming = next((row for row in candidates if row.request_id == self.idle_quote.request_id), None)
                if resuming is not None:
                    candidates.remove(resuming)
                    candidates.insert(0, resuming)
        admitted = False
        failures = []
        deferred = None
        while candidates and limit > 0 and not expired():
            free, unused = tree.device.pool.get_num_free_blocks(), tree.device.free_uncached()
            best = None
            stop_quotes = False
            if ledger.requests:
                commit_headroom = _MIN_COMMIT_HEADROOM_NS
            for request in candidates:
                if stop_quotes or expired():
                    break
                quote_started = perf_counter_ns()
                rid = request.request_id
                is_holding = rid in holding_ids
                if index.drain is not None and index.drain.child != rid and not is_holding:
                    continue
                if len(ledger.requests) + ledger.external_slots >= scheduler.max_num_active_reqs and not is_holding:
                    continue
                if scheduler.lora_config is not None and (lora := request.lora_request) is not None:
                    active = {row.lora_request.lora_int_id for row in ledger.requests.values() if row.lora_request}
                    if lora.lora_int_id not in active and len(active) >= scheduler.lora_config.max_loras:
                        continue
                offer, blocked = scheduler._v8_offer(request, ledger, limit, bypass=True)
                if offer is None:
                    self.quote_elapsed += perf_counter_ns() - quote_started
                    if blocked == "native_prompt_limit":
                        scheduler.failed_decodes.add(rid)
                    continue
                forecasts = [
                    (
                        *row,
                        ceil(
                            (
                                max(
                                    0,
                                    ledger.requests[row[1]].num_prompt_tokens
                                    - ledger.requests[row[1]].num_computed_tokens,
                                )
                                + row[2]
                            )
                            / tree.page_size
                        ),
                    )
                    for row in self._project_finishes(ledger, rid)
                ]
                resident = ledger.pages - ledger.outstanding.get(rid, 0)
                for trial in self._chunks(scheduler, request, ledger, offer, limit, forecasts, unused, resident):
                    if expired():
                        break
                    reason, _, _ = scheduler._v8_fit(trial, resident, check_reclaim=False)
                    if reason:
                        if aged_head and rid == head and ledger.requests and index.drain is None and not expired():
                            witness = DrainWitness(rid, frozenset(ledger.requests))
                            if scheduler._v8_drain_fits(trial, ledger, witness, expired=expired):
                                index.drain = witness
                        if request not in failures:
                            failures.append(request)
                        continue
                    expected = self._expected(trial, forecasts, unused)
                    immediate, _, _, need = expected
                    busy = bool(forecasts)
                    idle_available = not (
                        tree.v8_transfers_pending() or tree.has_inflight_stores() or scheduler.deferred_frees
                    )
                    if need and not busy and not idle_available:
                        continue
                    # A contender can consume the rest of this tick when idle.
                    # During decode, preserve part of the measured native commit
                    # time for installing an eligible pressured action.
                    quote_headroom = min(200_000, self.commit_cpu_ns // 2) if need and busy else 0
                    quote_deadline = deadline - max(commit_headroom, quote_headroom)
                    if need and not busy:
                        plan = self._idle_quote(trial, immediate, need, expired)
                    else:
                        plan = self._native_quote(trial, need, expired=expired)
                    if plan is None:
                        quote_headroom = 0
                        if need and busy and perf_counter_ns() >= quote_deadline:
                            stop_quotes = True
                            break
                        continue
                    score, _ = self._compare(
                        trial,
                        ledger,
                        forecasts,
                        expected,
                        free - resident,
                        plan,
                        expired,
                        idle_available=idle_available,
                    )
                    quote_headroom = 0
                    if score is not None:
                        rank = score, is_holding
                        if best is None or rank > best[0]:
                            best = rank, trial, plan, immediate, is_holding
                            # Preserve time for the winning native allocation and
                            # prefix updates inside the same step budget.
                            touched = ceil(trial.tokens / tree.page_size) + immediate + trial.repins + trial.host_pages
                            commit_headroom = min(400_000, _MIN_COMMIT_HEADROOM_NS + 2_500 * touched)
                    elif not expired():
                        if aged_head and rid == head and ledger.requests and index.drain is None:
                            witness = DrainWitness(rid, frozenset(ledger.requests))
                            if scheduler._v8_drain_fits(trial, ledger, witness, expired=expired):
                                index.drain = witness
                        if plan.actions and deferred is None:
                            deferred = plan
                    if need and busy and perf_counter_ns() >= quote_deadline:
                        stop_quotes = True
                        break
                self.quote_elapsed += perf_counter_ns() - quote_started
            if best is None:
                if deferred is not None and not expired():
                    self._protect(deferred, now, expired)
                break
            rank, offer, plan, immediate, is_holding = best
            commit_headroom = 0
            request = offer.request
            rid = request.request_id
            candidates.remove(request)
            commit_started, commit_dma = perf_counter_ns(), self.inline_dma_elapsed
            if not self._apply(offer, plan, immediate):
                break
            self.quote_plans.clear()
            self.base_actions = None
            self.idle_quote = None
            queue = scheduler.kv_holding_waiting if is_holding else scheduler.waiting
            blocked = scheduler._v8_try(selected, queue, request, offer, ledger, batch, holding=is_holding)
            if immediate:
                cpu = perf_counter_ns() - commit_started - (self.inline_dma_elapsed - commit_dma)
                self.commit_cpu_ns = (7 * self.commit_cpu_ns + max(0, cpu)) // 8
            if blocked is not None:
                continue
            self.note_use(request, offer, now)
            self.foregone.pop(request_program(request), None)
            admitted = True
            if not is_holding and rid != head:
                self.overtaken += 1
            if (trace := scheduler.policy_trace) is not None:
                trace.emit("v9_action", request=rid, delta_j=rank[0], chunk=offer.tokens, victims=len(plan.actions))
            if immediate > 0:
                break
            limit = limit_now()
            deadline = self.deadline()
        quote_headroom = commit_headroom = 0
        deadline = self.deadline()
        if expired():
            self.budget_stops += 1
        elif (
            not admitted
            and not ledger.requests
            and failures
            and not (tree.v8_transfers_pending() or tree.has_inflight_stores() or scheduler.deferred_frees)
        ):
            scheduler._v8_retry_reclaim(selected, failures, ledger, batch)
        self.plan_ns.observe(max(0, perf_counter_ns() - started - (self.inline_dma_elapsed - dma_before)))
        if (
            not admitted
            and not expired()
            and ready
            and all(row[2].status != RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR for row in ready)
        ):
            revision = index.revision, state.revision, len(waiting), len(holding), len(ledger.requests), index.drain
            wake = inf if index.drain is not None and index.drain.blockers else now + _REPLAN_INTERVAL_S
            self.miss = AdmissionMiss(revision, free, unused, free - ledger.pages, host, limit, wake)
        return True

    def _chunks(self, scheduler, request, ledger, offer, limit, forecasts, unused, resident):
        yield offer
        if not scheduler.scheduler_config.enable_chunked_prefill:
            return
        if (
            not self._expected(offer, forecasts, unused)[-1]
            and not scheduler._v8_fit(offer, resident, check_reclaim=False)[0]
        ):
            return
        block = scheduler.block_size
        floor = max(block, min(2048, request.num_prompt_tokens - self._expected(offer, forecasts, unused)[2]))
        smaller = max(round_up(floor, block), offer.tokens // (2 * block) * block)
        if smaller < offer.tokens:
            chunk, _ = scheduler._v8_offer(
                request,
                ledger,
                min(limit, smaller),
                bypass=True,
                match=offer.protection.match,
            )
            if chunk is not None:
                yield chunk
