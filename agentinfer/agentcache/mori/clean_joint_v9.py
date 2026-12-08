# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Dense HiRadix quotes, release projections, and native actuation for V9."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from itertools import islice
from math import ceil, inf
from statistics import median
from time import monotonic, perf_counter_ns

from vllm.utils.math_utils import round_up
from vllm.v1.request import RequestStatus

from agentinfer.agentcache.mori.programs import request_program
from agentinfer.scheduling.clean_joint.core import quadratic_prefill_cost
from agentinfer.scheduling.clean_joint.v8 import DrainWitness
from agentinfer.scheduling.clean_joint.v9 import (
    COLD_CLIFF_MARGIN,
    OVERTAKE_LIMIT,
    PLAN_BUDGET_NS,
    TAIL_SHAPE,
    TRANSFER_S_PER_TOKEN,
    Closure,
    Holder,
    Latency,
    Release,
    Victim,
    best_action,
    best_residual,
    decision_gain,
    release_calendar,
    service_seconds,
    stratum,
)

_MAX_RELEASE_EVENTS = 3
_MAX_LEAVES = 16
_MAX_COMPLETE_COVERS = 3
_MAX_PRESSURE_QUOTES = 4
_PLAN_CHECKPOINT_NS = 850_000
_REPLAN_INTERVAL_S = 0.125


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


@dataclass(slots=True)
class PhysicalQuote:
    closure: Closure
    discard: tuple[int, ...]
    host_victims: tuple[int, ...] = ()
    stores: tuple[int, ...] = ()
    unbacked: tuple[int, ...] = ()


class NativeV9:
    def __init__(self, tree, index):
        self.tree = tree
        self.index = index
        self.state = index.factors.global_factors
        self.plan_ns = Latency()
        self.step_ns = Latency()
        self.native_quote_ns = Latency()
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
        self.device_leaves = {}

    def changed(self, ref, program):
        self.miss = None
        if program is None:
            self.state.open_gaps.pop(ref, None)
            self.foregone.pop(ref, None)
            self._forget_boundary(ref)
        elif program.acting_since is not None:
            turns = program.turns_observed + int(program.native_acting)
            key = stratum(turns, self.state.hits.get(ref, 0.5))
            self.state.open_gaps[ref] = (program.acting_since, key)
        else:
            self.state.open_gaps.pop(ref, None)

    def _forget_boundary(self, ref):
        prior = self.boundaries.pop(ref, None)
        if prior:
            refs = self.boundary_refs[prior[0]]
            refs.discard(ref)
            if not refs:
                del self.boundary_refs[prior[0]]

    def note_completion(self, ref, request, now):
        if request.num_output_tokens:
            self.output_lengths.append(request.num_output_tokens)
            self.output_estimate = median(self.output_lengths)
        depth = min(request.num_computed_tokens - request.num_in_flight_tokens, request.num_tokens)
        depth //= self.tree.page_size
        if depth and depth <= len(request.block_hashes):
            self._forget_boundary(ref)
            boundary = request.block_hashes[depth - 1]
            self.boundaries[ref] = (boundary, depth, now)
            self.boundary_refs.setdefault(boundary, set()).add(ref)

    def note_use(self, request, offer, now):
        ref = request_program(request)
        if ref is None:
            return
        local, host = map(len, offer.protection.match)
        if offer.tokens:
            consumed = max(local + host, request.num_computed_tokens // self.tree.page_size)
            self.state.wasted.consume(
                ref,
                lambda boundary, tier: boundary in request.block_hashes[: local if tier == "hbm" else consumed],
                now,
            )
            self.state.hits[ref] = min(1.0, consumed * self.tree.page_size / max(1, request.num_prompt_tokens))

    def removed(self, page, tier):
        refs = self.boundary_refs.get(page.key)
        if refs or self.state.wasted.open:
            now = monotonic()
            self.state.wasted.remove(page.key, tier, now)
            if refs:
                for ref in refs:
                    self.tier_lives[tier].append(max(0.001, now - self.boundaries[ref][2]))
                self.residence[tier] = median(self.tier_lives[tier])

    def report(self, page_bytes):
        fits = {
            str(key): {
                "n": len(self.state.observations[key]),
                "support_s": fit.times[-1],
                "km_cure_upper": fit.values[-1],
                "cure": fit.cure,
                "lomax_scale_s": fit.scale,
                "tail_return_60s_at_828s": {
                    shape: fit.returns_within(828, 60, shape) for shape in (0.8, TAIL_SHAPE, 2)
                },
            }
            for key, fit in self.state.fits.items()
        }
        return {
            "future_oracle_reads": self.state.future_oracle_reads,
            "plan_ns": self.plan_ns.summary(),
            "step_ns": self.step_ns.summary(),
            "native_quote_ns": self.native_quote_ns.summary(),
            "miss_cache_hits": self.miss_hits,
            "replans": self.replans,
            "anytime_budget_stops": self.budget_stops,
            "survival": fits,
            "tier_residence_s": self.residence,
            "unredeemed_protection_byte_seconds": self.state.wasted.snapshot(monotonic(), page_bytes),
        }

    def _project_finishes(self, scheduler, ledger):
        candidates = []
        for rid, request in ledger.requests.items():
            if request.status != RequestStatus.RUNNING:
                continue
            # The requested cap and generated length are already visible. A
            # past-completions median estimates remaining work, never EOS.
            output = request.num_output_tokens
            remaining = min(max(1, request.max_tokens - output), max(16, self.output_estimate - output))
            prefill = max(0, request.num_prompt_tokens - request.num_computed_tokens)
            delay = 0.009 * remaining + quadratic_prefill_cost(prefill)
            candidates.append((delay, rid))
        return sorted(candidates)[:_MAX_RELEASE_EVENTS]

    def _ret_wait(self, finishes, room, restore, commitment):
        def wait(available):
            if available >= restore:
                return 0.0
            for delay, released in finishes:
                if available + released >= restore:
                    return delay
            # Extrapolate one observed decode-length scale for an unfunded
            # request. Both counterfactuals use the same service rate.
            return (finishes[-1][0] if finishes else 0.0) + 0.009 * self.output_estimate * (
                (restore - available - (finishes[-1][1] if finishes else 0)) / max(1, restore)
            )

        return max(0.0, wait(room - commitment) - wait(room))

    def _quotes(self, owners, tier, room, commitment, finishes, *, tokens_now=None):
        parity = self.tree.page_size
        quotes = []
        backlog = int(self.tree.v8_transfers_pending()) * 0.005
        for ref in owners:
            if not self.tree.placement.has_program(ref):
                continue
            program = self.index.factors.for_program(ref)
            if program is None:
                continue
            tokens = max(parity, program.last_tokens if tokens_now is None else tokens_now)
            age = (
                0.0
                if tokens_now is not None
                else -1.0
                if program.acting_since is None
                else max(0.0, self.index.now - program.acting_since)
            )
            survival = self.state.survival(
                ref, program.turns_observed + int(program.native_acting or tokens_now is not None)
            )
            # Per-page marginalization permits exact physical-set accounting
            # when two suffixes share part of a prefix.
            restore = max(1, tokens // parity)
            wait = self._ret_wait(finishes, room, restore, commitment)
            loss = (
                tokens * TRANSFER_S_PER_TOKEN + backlog
                if tier == "dram"
                else (1 + COLD_CLIFF_MARGIN) * quadratic_prefill_cost(tokens)
            )
            hit = self.state.hits.get(ref, 0.5)
            quotes.append(
                (ref, age, survival, hit, (loss + wait) / restore, self.residence["dram" if tier == "cold" else "hbm"])
            )
        return tuple(quotes)

    def retention(self, bucket, host):
        if bucket is None:
            return 0, 0.0
        quote = self._quotes(bucket.owners, "cold" if host else "dram", 0, 0, ())
        return int(bool(quote)), Victim(("hbm", -1), quote).cost(0.0, False)

    def _physical_quotes(self, offer, needed, room, finishes):
        """Quote native leaf suffixes. Each option names exact HBM and DRAM slots."""
        if needed <= 0:
            return []
        tree = self.tree
        context = offer.protection
        controller = tree.cache_controller
        unavailable = context.device | (controller._in_flight_store_gpu_blocks if controller else set())
        quotes, risk = [], {}
        leaves = sorted(
            islice(self.device_leaves, _MAX_LEAVES),
            key=lambda page: (self.retention(self.index.by_node.get(page), False), page.accessed, page.key),
        )
        # Materialize at most a few chunks of physical slots. Stopping an
        # unfinished walk by wall clock would repeatedly fall through to a
        # full native-tree quote for long prefixes.
        remaining = _MAX_COMPLETE_COVERS * needed
        for leaf in leaves:
            if remaining <= 0:
                break
            page = leaf
            discard, unbacked, victims = [], [], []
            removed = set()
            while page is not tree.root and remaining > 0:
                remaining -= 1
                ids = page.device.keys()
                if not ids or not ids.isdisjoint(unavailable) or not ids <= tree.device.ready or page in tree._loading:
                    break
                owner = self.index.by_node.get(page)
                # _v8_backing checks matching hashes, idle ACKed bytes, and
                # an accessible path to the previous prefix position.
                backed = tree._v8_backing(
                    page,
                    next(iter(page.device.values())),
                    (),
                    lambda parent: self.index.path(parent, self.index.paths, None)[1],
                )
                tier = "dram" if backed is not None and not unbacked else "cold"
                if tier == "cold":
                    # An unbacked ancestor cannot strand another branch or
                    # leave a lower DRAM copy whose prefix is now missing.
                    if any(child.device.keys() - removed or child.host for child in page.children.values()):
                        break
                    if page.host:
                        break
                    unbacked.extend(ids)
                key = owner, tier
                if key not in risk:
                    risk[key] = self._quotes(
                        owner.owners if owner else (), tier, room, offer.demand + offer.repins, finishes
                    )
                victims.extend(Victim(("hbm", block), risk[key]) for block in sorted(ids))
                discard.extend(sorted(ids))
                removed.update(ids)
                if len(discard) >= needed:
                    break
                parent = page.parent
                if parent.device_children > 1:
                    break
                page = parent
            if discard:
                quotes.append(
                    PhysicalQuote(
                        Closure(tuple(victims), frozenset(discard)),
                        tuple(discard),
                        (),
                        (),
                        tuple(unbacked),
                    )
                )
        return quotes

    def _native_quote(self, offer, needed, room, finishes):
        tree = self.tree
        plan = tree.plan_v8(needed, offer.protection)
        if plan is None:
            return None
        risk = {}
        victims = []
        pending = set(plan.stores)
        for physical_tier, ids, index in (
            ("hbm", plan.discard, tree.device),
            ("hbm", plan.stores, tree.device),
            ("dram", plan.host_victims, tree.host),
        ):
            for block_id in ids:
                page = index.by_id[block_id]
                owner = self.index.by_node.get(page)
                backed = physical_tier == "hbm" and block_id not in plan.cold and block_id not in pending
                tier = "dram" if backed else "cold"
                key = owner, tier
                if key not in risk:
                    risk[key] = self._quotes(
                        owner.owners if owner else (), tier, room, offer.demand + offer.repins, finishes
                    )
                victims.append(Victim((physical_tier, block_id), risk[key]))
        return PhysicalQuote(
            Closure(tuple(victims), frozenset((*plan.discard, *plan.stores))),
            tuple(plan.discard),
            tuple(plan.host_victims),
            tuple(plan.stores),
            tuple(plan.cold),
        )

    def _calendar(self, ledger, offer, forecasts, room, needed):
        tree = self.tree
        events, seen = [], set()
        held = offer.protection.device
        pool = tree.device.pool
        (manager,) = ledger.manager.coordinator.single_type_managers
        for delay, rid in forecasts:
            request = ledger.requests[rid]
            ref = request_program(request)
            projected = request.num_prompt_tokens + max(request.num_output_tokens, self.output_estimate)
            tokens = min(request.num_prompt_tokens + request.max_tokens, ceil(projected))
            depth = tokens // tree.page_size
            attached = manager.req_to_blocks.get(rid, ())
            priced, garbage = set(), set()
            # Only a demand-sized suffix can contribute to this cover. A pin
            # or surviving branch terminates the quote, so it never creates
            # fictitious free slots for shared ancestors.
            stop = max(-1, len(attached) - needed - 1)
            for position in range(len(attached) - 1, stop, -1):
                block = attached[position]
                slot = block.block_id
                if block.is_null or slot in seen:
                    continue
                if block.ref_cnt != 1 or slot in held or slot in pool._reuse_watchers:
                    break
                if position >= depth and block.block_hash is None:
                    garbage.add(slot)
                else:
                    priced.add(slot)
                seen.add(slot)
            loss = self._quotes((ref,), "cold", room, offer.demand + offer.repins, (), tokens_now=request.num_tokens)
            fresh = (
                (Closure(tuple(Victim(("hbm", block), loss) for block in priced), frozenset(priced)),) if priced else ()
            )
            events.append(Release(delay, frozenset({rid}), ledger.outstanding[rid], frozenset(garbage), fresh))
        controller = tree.cache_controller
        if tree.v8_transfers_pending():
            ack = frozenset(controller._eviction_store_gpu_ids) - offer.protection.device
            events.append(Release(0.015, garbage=ack, ack=True))
        return release_calendar(events)

    def _compare(self, offer, ledger, need, room, quotes, calendar, expired):
        matched = sum(map(len, offer.protection.match)) * self.tree.page_size
        request = offer.request
        prompt = request.num_tokens
        width = len(ledger.requests)
        service = service_seconds(prompt, matched, offer.tokens, width)
        interference = max(0.0, quadratic_prefill_cost(matched + offer.tokens) - quadratic_prefill_cost(matched))
        interference *= width
        alternatives = []
        units = tuple(quote.closure for quote in quotes)
        for event in calendar:
            if expired():
                break
            if room + event.unused_reserve + len(event.garbage) + sum(len(unit.supply) for unit in event.fresh) < 0:
                continue
            residual = best_residual(
                (*units, *event.fresh), need - len(event.garbage), event.delay, disjoint=True, expired=expired
            )
            if residual is None:
                if event.ack:
                    alternatives.append((event.delay, -inf, ()))
                continue
            later = service_seconds(prompt, matched, offer.tokens, max(0, width - len(event.children)))
            gain = decision_gain(event.delay, service, later, interference)
            alternatives.append((event.delay, gain, residual))
        if expired():
            return None, alternatives, service
        action = best_action(units, need, alternatives, disjoint=True, expired=expired)
        if action is None:
            return None, alternatives, service
        return action, alternatives, service

    def _protect(self, quotes, now):
        for quote in quotes:
            for victim in quote.closure.victims:
                for ref, *_ in victim.quotes:
                    bound = self.boundaries.get(ref)
                    if bound is None or ref in self.foregone:
                        continue
                    boundary, depth, _ = bound
                    page = self.tree.pages.get(boundary)
                    if page is None:
                        continue
                    tier = "hbm" if page.device else "dram"
                    self.state.wasted.protect(Holder(tier, ref, boundary, depth, now))
                    self.foregone[ref] = now

    def _preback(self, quotes, need):
        tree = self.tree
        controller = tree.cache_controller
        if controller is None or tree.v8_transfers_pending() or need <= 0:
            return
        # A quote is a suffix in prefix order after reversal. Only a full
        # candidate copy receives credit, and only after native publication.
        room = tree.host.free_uncached()
        options = [
            quote
            for quote in quotes
            if 0 < len(quote.unbacked) <= room
            and not quote.host_victims
            and any(rates for _, rates in quote.closure.groups)
        ]
        if not options:
            return
        quote = min(options, key=lambda row: (len(row.unbacked), row.unbacked))
        gpu = list(reversed(quote.unbacked))
        if not all(tree.device.pool.is_idle_cached_block(block) for block in gpu):
            return
        destinations = controller.reserve_host_pages(len(gpu))
        destinations.reverse()
        controller.queue_writeback(gpu, destinations, retire=False)
        if (trace := tree.policy_trace) is not None:
            trace.emit("v9_preback", pages=len(gpu), shortfall=need)
        return True

    def _apply(self, offer, quotes, cover):
        from agentinfer.agentcache.mori.hiradix import _EvictionPlan

        by_closure = {id(quote.closure): quote for quote in quotes}
        selected = tuple(by_closure[id(unit)] for unit in cover)
        host = list(dict.fromkeys(block for quote in selected for block in quote.host_victims))
        stores = list(dict.fromkeys(block for quote in selected for block in quote.stores))
        discard = list(dict.fromkeys(block for quote in selected for block in quote.discard))
        plan = _EvictionPlan(discard, stores, host)
        needed = max(0, offer.issue - offer.repins - self.tree.device.free_uncached())
        return not needed or self.tree.stage_v8(needed, offer.protection, plan=plan) == ()

    def admissions(self, scheduler, selected, waiting, holding, ledger, batch):
        tree, index, state = self.tree, self.index, self.state
        now = index.now
        limit = selected.remaining(scheduler._prefill_step_budget())
        if batch.tokens:
            limit = min(
                limit,
                scheduler.max_prefill_tokens
                - sum(round_up(n, scheduler.block_size) for n in batch.token_caps.values()),
            )
            if scheduler.scheduler_config.enable_chunked_prefill:
                limit -= limit % scheduler.block_size
        if limit <= 0:
            return True
        free, unused = tree.device.pool.get_num_free_blocks(), tree.device.free_uncached()
        host = tree.host.free_uncached()
        revision = index.revision, state.revision, len(waiting), len(holding), len(ledger.requests), index.drain
        room = free - ledger.pages
        if self.miss is not None and self.miss.covers(revision, free, unused, room, host, limit, now):
            self.miss_hits += 1
            return False
        self.miss = None
        self.replans += 1
        ready = [row for row in (*holding, *waiting) if scheduler._v8_ready(row)]
        if not ready:
            return True
        holding_ids = {row.request_id for row in holding}
        head = next((row.request_id for row in ready if row.request_id not in holding_ids), None)
        if self.head != head:
            self.head, self.overtaken = head, 0
            index.drain = None
        if index.drain is not None:
            index.drain = index.drain.retire(set(ledger.requests))
        if self.overtaken >= OVERTAKE_LIMIT and head is not None and index.drain is None and ledger.requests:
            index.drain = DrainWitness(head, frozenset(ledger.requests))

        plan_elapsed = 0
        offers_quoted = pressure_quotes = 0
        forecasts = self._project_finishes(scheduler, ledger)
        cumulative, finishes = 0, []
        for delay, rid in forecasts:
            cumulative += ledger.outstanding[rid] + ledger.manager.v8_attached(rid)
            finishes.append((delay, cumulative))
        best, deferred = None, None
        for request in ready:
            if (plan_elapsed >= _PLAN_CHECKPOINT_NS and (best is not None or ledger.requests)) or (
                best is not None and offers_quoted >= 8
            ):
                break
            rid = request.request_id
            is_holding = rid in holding_ids
            if self.overtaken >= OVERTAKE_LIMIT and head is not None and rid != head and not is_holding:
                continue
            if len(ledger.requests) + ledger.external_slots >= scheduler.max_num_active_reqs and not is_holding:
                continue
            if scheduler.lora_config is not None and (lora := request.lora_request) is not None:
                active = {row.lora_request.lora_int_id for row in ledger.requests.values() if row.lora_request}
                if lora.lora_int_id not in active and len(active) >= scheduler.lora_config.max_loras:
                    continue
            started = perf_counter_ns()
            offer, blocked = scheduler._v8_offer(request, ledger, limit, bypass=True)
            offers_quoted += 1
            self.native_quote_ns.observe(perf_counter_ns() - started)
            if offer is None:
                if blocked == "native_prompt_limit":
                    scheduler.failed_decodes.add(rid)
                continue
            resident = ledger.pages - ledger.outstanding.get(rid, 0)
            reason, _, _ = scheduler._v8_fit(offer, resident, check_reclaim=False)
            if reason:
                continue
            for trial in self._chunks(scheduler, request, ledger, offer, limit):
                if plan_elapsed >= _PLAN_CHECKPOINT_NS and (best is not None or ledger.requests):
                    break
                need = max(0, trial.issue - trial.repins - unused)
                if need and pressure_quotes >= _MAX_PRESSURE_QUOTES and (best is not None or ledger.requests):
                    continue
                pressure_quotes += bool(need)
                now_room = room - trial.demand - trial.repins - trial.watermark
                quote_start = perf_counter_ns()
                quotes = self._physical_quotes(trial, need, room, finishes)
                if need and sum(len(row.closure.supply) for row in quotes) < need:
                    native = self._native_quote(trial, need, room, finishes)
                    quotes = [native] if native else []
                calendar = tuple(self._calendar(ledger, trial, forecasts, now_room, need)) if need else ()
                self.native_quote_ns.observe(perf_counter_ns() - quote_start)
                started = perf_counter_ns()
                deadline = started + max(0, _PLAN_CHECKPOINT_NS - plan_elapsed)

                def expired(deadline=deadline):
                    return perf_counter_ns() >= deadline

                result, alternatives, service = self._compare(trial, ledger, need, now_room, quotes, calendar, expired)
                if need == 0:
                    # No holder is displaced. Schedule progress and use the
                    # estimated service change to choose the request and chunk.
                    width = len(ledger.requests)
                    matched = sum(map(len, trial.protection.match)) * tree.page_size
                    interference = width * (
                        quadratic_prefill_cost(matched + trial.tokens) - quadratic_prefill_cost(matched)
                    )
                    score = -service - interference - trial.host_pages * tree.page_size * TRANSFER_S_PER_TOKEN
                    result = score, ()
                    alternatives = ()
                plan_elapsed += perf_counter_ns() - started
                if result is not None and (result[0] > 0 or not alternatives):
                    rank = (result[0], is_holding)
                    if best is None or rank > best[0]:
                        best = rank, trial, quotes, result[1], is_holding
                elif quotes:
                    deferred = quotes, need, result[1] if result is not None else ()

        self.plan_ns.observe(plan_elapsed)
        if plan_elapsed >= PLAN_BUDGET_NS:
            self.budget_stops += 1
        if best is not None:
            _, offer, quotes, cover, is_holding = best
            rid = offer.request.request_id
            need = max(0, offer.issue - offer.repins - unused)
            selected_ids = {id(unit) for unit in cover}
            selected_quotes = [quote for quote in quotes if id(quote.closure) in selected_ids]
            if self._preback(selected_quotes, need):
                return True
            if self._apply(offer, quotes, cover):
                queue = scheduler.kv_holding_waiting if is_holding else scheduler.waiting
                if scheduler._v8_try(selected, queue, offer.request, offer, ledger, batch, holding=is_holding) is None:
                    self.note_use(offer.request, offer, now)
                    self.foregone.pop(request_program(offer.request), None)
                    if not is_holding and rid != head:
                        self.overtaken += 1
                    if (trace := scheduler.policy_trace) is not None:
                        trace.emit("v9_action", request=rid, delta_j=best[0][0], chunk=offer.tokens, victims=len(cover))
                    return True
        elif deferred is not None:
            quotes, need, rejected = deferred
            if rejected:
                rejected_ids = {id(unit) for unit in rejected}
                protected = [quote for quote in quotes if id(quote.closure) in rejected_ids]
                self._protect(protected, now)
            self._preback(quotes, need)
        if not ledger.requests and not tree.v8_transfers_pending() and not scheduler.deferred_frees:
            scheduler._v8_retry_reclaim(selected, ready, ledger, batch)
        wake = now + _REPLAN_INTERVAL_S if deferred or tree.v8_transfers_pending() else inf
        if all(request.status != RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR for request in waiting):
            revision = index.revision, state.revision, len(waiting), len(holding), len(ledger.requests), index.drain
            self.miss = AdmissionMiss(revision, free, unused, room, host, limit, wake)
        return True

    @staticmethod
    def _chunks(scheduler, request, ledger, offer, limit):
        yield offer
        if (
            scheduler.scheduler_config.enable_chunked_prefill
            and ledger.requests
            and offer.tokens > scheduler.block_size
        ):
            smaller = max(scheduler.block_size, offer.tokens // (2 * scheduler.block_size) * scheduler.block_size)
            chunk, _ = scheduler._v8_offer(
                request, ledger, min(limit, smaller), bypass=True, match=offer.protection.match
            )
            if (
                chunk is not None
                and not scheduler._v8_fit(
                    chunk, ledger.pages - ledger.outstanding.get(request.request_id, 0), check_reclaim=False
                )[0]
            ):
                yield chunk
