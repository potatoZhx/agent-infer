# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Opt-in owner-thread measurements for paired MORI experiments."""

from collections import Counter
from itertools import chain
from json import dumps
from os import environ
from time import monotonic_ns, time_ns

from agentinfer.scheduling.domain import ProgramStatus
from agentinfer.scheduling.mori.ledger import BUFFER_PER_PROGRAM, SHARED_PREFIX_ACTIVE_WINDOW_SECONDS

TRACE_ENV = "AGENTINFER_POLICY_TRACE_PATH"
TRACE_VERSION_ENV = "AGENTINFER_POLICY_TRACE_VERSION"
TRACE_HEADER = "x-agentinfer-trace-request-id"


_V8_CANDIDATE_COLUMNS = (
    "request",
    "attempt",
    "program",
    "F",
    "U",
    "H",
    "age_s",
    "reason",
    "mode",
    "deficit",
    "spendable",
    "commitments",
    "overlap",
    "drain",
    "blockers",
    "device_match_pages",
    "host_match_pages",
    "blocked_copy",
    "hbm_hit_tokens",
    "dram_hit_tokens",
    "tokens",
    "horizon",
    "horizon_capped",
    "repins",
    "destinations",
    "issue",
    "watermark",
    "async_reserve",
)


def program_key(ref):
    return [ref.program_id, ref.generation] if ref is not None else None


def native_v9_report(policy):
    stat = ("plan_ns", "sched_cpu_ns", "inline_dma_ns", "pressured_sched_cpu_ns")
    res = {k: getattr(policy, k) for k in ("loser_plans", "max_winner_plans", "pos")}
    res.update({k: getattr(policy, k).summary() for k in stat}, quote_ns=policy.native_quote_ns.summary())
    res.update(future_oracle_reads=policy.state.future_oracle_reads, plan_rejections=policy.rejected)
    res["winner_plans"], res["winner_plans_total"] = policy.max_winner_plans, policy.total_winner_plans
    res["turnover_horizon_s"] = {"hbm": policy.h_hbm, "dram": policy.h_as}
    res["calibration"] = {k: getattr(policy.physical, k) for k in ("t0", "cb", "s_pf", "bw_h2d", "bw_d2h")}
    return res


class PolicyTrace:
    """One append-only writer on the EngineCore owner. No file when disabled."""

    @classmethod
    def from_environment(cls, strategy):
        path = environ.get(TRACE_ENV)
        if path and strategy in {"mori", "clean_joint", "clean_joint_v8", "clean_joint_v9"}:
            return cls(
                path,
                strategy,
                extended=strategy in {"clean_joint_v8", "clean_joint_v9"} or environ.get(TRACE_VERSION_ENV) == "2",
            )
        return None

    def __init__(self, path, strategy, *, extended=True):
        self.stream = open(path, "a", encoding="utf-8", buffering=65536)
        self.strategy = strategy
        self.extended = extended
        self.sequence = 0
        self.requests = {}
        self.client_ids = {}
        self.holder = None
        self.backfill_programs = set()
        self.forward = set()
        self.counters = Counter()
        self.pending_loads = {}
        self.pending_stores = {}
        self.store_sequence = 0
        self.page_bytes = None
        self.owner = None
        self.dma_timer = None
        if strategy in {"clean_joint_v8", "clean_joint_v9"}:
            self.v8_candidates = []
            self._v8_signature = frozenset()
            self._v8_drain = None
        self.emit(
            "start",
            schema=3 if strategy in {"clean_joint_v8", "clean_joint_v9"} else 2 if extended else 1,
            strategy=strategy,
            wall_time_ns=time_ns(),
        )

    def emit(self, event, **fields):
        self.sequence += 1
        if self.strategy in {"clean_joint_v8", "clean_joint_v9"}:
            fields.setdefault("schema", 3)
        self.stream.write(
            dumps({"seq": self.sequence, "t_ns": monotonic_ns(), "event": event, **fields}, separators=(",", ":"))
            + "\n"
        )

    def close(self):
        if not self.stream.closed:
            self.emit("shutdown")
            self.stream.close()

    def arrival(self, attempt, request, client_id=None, ingress_ns=None):
        arrived = monotonic_ns()
        self.requests.setdefault(attempt, (arrived, request))
        if client_id is not None:
            self.client_ids[attempt] = client_id
        request._mori_trace_attempt = attempt
        self.emit(
            "attempt_start",
            attempt=attempt,
            client_request_id=client_id,
            ingress_ns=ingress_ns,
            core_arrival_ns=arrived,
        )

    def end_attempt(self, attempt, status):
        self.requests.pop(attempt, None)
        self.client_ids.pop(attempt, None)
        self.emit("attempt_end", attempt=attempt, status=status)

    def transition(self, request, *, atomic=False):
        if self.extended:
            if request.reason == "mori_safe_protected_backfill":
                self.backfill_programs.add(request.program)
            elif request.placement is not None or request.kind.value == "release":
                self.backfill_programs.discard(request.program)
        self.emit(
            "transition",
            program=program_key(request.program),
            kind=request.kind.value,
            placement=request.placement.value if request.placement else None,
            reason=request.reason,
            atomic=atomic,
        )

    def atomic(self, requests, status, residue=False):
        self.emit(
            "atomic",
            status=status,
            residue=residue,
            operations=[[program_key(req.program), req.kind.value, req.reason] for req in requests],
        )

    def _pool(self):
        owner = self.owner
        if owner is None:
            return None
        tree = owner.tree_cache
        result = {}
        for name, tier in (("hbm", tree.device), ("dram", tree.host)):
            pool = tier.pool
            total = pool.num_gpu_blocks - 1
            result[name] = {
                "total_pages": total,
                "free_pages": pool.get_num_free_blocks(),
                "indexed_ready_pages": len(tier.ready) if tree.hybrid is None else pool.get_num_free_blocks(),
                "uncached_pages": tier.free_uncached(),
            }
        result["page_tokens"] = tree.page_size
        result["loading_pages"] = len(tree._loading)
        result["evictions_pending"] = tree.evictions_pending()
        return result

    def check_native_capacity(self):
        self.counters["native_capacity_checks"] += 1
        tree = self.owner.tree_cache
        for name, tier in (("hbm", tree.device), ("dram", tree.host)):
            counts = (
                tier.free_uncached(),
                len(tier.ready) if tree.hybrid is None else tier.pool.get_num_free_blocks(),
                tier.pool.get_num_free_blocks(),
                tier.pool.num_gpu_blocks - 1,
            )
            uncached, indexed, free, total = counts
            if not 0 <= uncached <= indexed <= free <= total:
                self.counters["native_capacity_violations"] += 1
                self.emit("capacity_violation", tier=name, page_counts=counts)

    def _native_feasibility(self, request, pools, victims):
        """Read-only sufficient first-step check. Leave unresolved plans unclassified."""
        owner = self.owner
        if request is None or pools is None:
            return {"state": "unverified", "reason": "no_native_request"}
        tree = owner.tree_cache
        if tree.hybrid is not None:
            hit = tree.hybrid.lookup(request)
            return {"state": "unverified", "hbm_prefix_tokens": hit.L, "mixed_prefix_tokens": hit.T}
        device, host = tree.request_match(request, touch=False)
        page = tree.page_size
        repins = sum(block.ref_cnt == 0 for block in device)
        # Full ISL is an upper bound on the first chunk's allocation.
        uncached = max(1, request.num_tokens - len(device) * page)
        watermark = owner.kv_cache_manager.watermark_blocks if owner.running else 0
        pages = (uncached + owner.num_lookahead_tokens + page - 1) // page + repins + watermark
        free = pools["hbm"]["free_pages"]
        slots = owner.max_num_active_reqs - len(owner.running) - owner.num_waiting_for_streaming_input
        chunk = owner.scheduler_config.enable_chunked_prefill
        budget = owner._prefill_step_budget()
        reason = None
        if not owner._ready(request) or slots <= 0 or budget <= 0 or (not chunk and uncached > budget):
            reason = "scheduler_budget"
        elif pools["evictions_pending"] or host or tree.waits_for_load(device, host):
            reason = "inflight_copy"
        elif pages > free:
            reason = "allocator"
        elif pages > pools["hbm"]["uncached_pages"] + repins:
            # With cold relief enabled, complete unpinned leaves with no
            # suffix dependency (or a known Host copy) can be reclaimed.
            # Count only independent leaves; never credit their ancestors.
            protected = {block.block_id for block in device}
            reclaimable = sum(
                block_id not in protected and tree.device.pool.is_idle_cached_block(block_id)
                for leaf in tree.device.leaves
                if not leaf.children
                and (
                    tree._cold_page(leaf)
                    or leaf.program in victims
                    and not leaf.shared
                    or tree.backed_cold_leaf(leaf, frozenset(), audit=True)
                )
                for block_id in leaf.device
            )
            if pages > pools["hbm"]["uncached_pages"] + reclaimable + repins:
                reason = "unverified_reclaim"
        return {
            "state": "feasible" if reason is None else "unverified",
            "reason": reason,
            "pages": pages,
            "repins": repins,
            "slots": slots,
            "batch_tokens": budget,
            "hbm_hit_tokens": len(device) * page,
            "host_match_tokens": len(host) * page,
        }

    def native_enqueue(self, request, queued_at, ref):
        attempt = getattr(request, "_mori_trace_attempt", request.request_id)
        self.emit(
            "native_enqueue",
            attempt=attempt,
            request=request.request_id,
            program=program_key(ref),
            client_request_id=self.client_ids.get(attempt),
            queued_ns=int(queued_at * 1e9),
        )

    def v8_candidate(self, request, age, mode, blocked, offer, audit, deficit, overlap, commitments, drain):
        ref = getattr(request, "_mori_program_ref", None)
        attempt = getattr(request, "_mori_trace_attempt", request.request_id)
        free, unused, hot, (device, host, copying) = audit
        hits = getattr(request, "_mori_trace_hits", (0, 0)) if blocked is None else (0, 0)
        if blocked is not None:
            self.blocked(request, blocked)
        self.v8_candidates.append(
            (
                request.request_id,
                attempt,
                program_key(ref),
                free,
                unused,
                hot,
                age,
                blocked,
                mode,
                deficit,
                None if deficit is None else max(0, -deficit),
                commitments,
                overlap,
                drain.child if drain is not None else None,
                sorted(drain.blockers) if drain is not None else (),
                device,
                host,
                copying,
                *hits,
                offer.tokens if blocked is None else 0,
                offer.horizon if offer else None,
                bool(offer and offer.capped),
                offer.repins if offer else None,
                offer.host_pages if offer else None,
                offer.issue if offer else None,
                offer.watermark if offer else None,
                offer.reserve if offer else None,
            )
        )

    def v8_step(self, *, free, unused, hot, outstanding, debt, tokens, drain=None, admissions_skipped=False):
        signature = (
            self._v8_signature
            if admissions_skipped
            else frozenset((row[0], row[7], row[8]) for row in self.v8_candidates)
        )
        admitted = any(reason is None for _, reason, _ in signature) if not admissions_skipped else False
        if not admitted and drain == self._v8_drain and debt <= 0 and signature == self._v8_signature:
            self.v8_candidates.clear()
            return
        self.emit(
            "v8_step",
            F=free,
            U=unused,
            H=hot,
            outstanding=outstanding,
            debt=debt,
            tokens=tokens,
            drain=drain.child if drain is not None else None,
            blockers=sorted(drain.blockers) if drain is not None else (),
            candidate_columns=_V8_CANDIDATE_COLUMNS if self.v8_candidates else None,
            candidates=self.v8_candidates,
        )
        self._v8_signature = signature
        self._v8_drain = drain
        self.v8_candidates.clear()

    def _observe_v8(self, admission, boundary):
        state = admission.v8_factors.global_factors
        fields = {}
        if self.owner is not None:
            tree = self.owner.tree_cache
            pool = tree.device.pool
            free = pool.get_num_free_blocks()
            if (hybrid := tree.hybrid) is None:
                unused = tree.device.free_uncached()
                hot = tree.v8.hot_count(free, unused, pool.num_gpu_blocks - 1)
            else:
                unused = hybrid.free_uncached(0)
                protected = hybrid.hot_slots(tree.v8, chain(self.owner.waiting, self.owner.kv_holding_waiting))
                hot = hybrid.hot_ready_count(tree.v8, protected)
            fields = {"F": free, "U": unused, "H": hot}
        self.emit(
            "snapshot",
            boundary=boundary,
            queued_children=len(state.queued),
            hbm_room=None,
            h2=None,
            future_oracle_reads=state.future_oracle_reads,
            **fields,
        )

    def observe(self, admission, boundary, snapshot=None):
        if self.strategy in {"clean_joint_v8", "clean_joint_v9"}:
            self._observe_v8(admission, boundary)
            return
        runtime = admission.runtime
        snapshot = runtime._snapshot() if snapshot is None else snapshot
        if self.strategy == "clean_joint":
            self._observe_clean_joint(admission, boundary, snapshot)
            return
        state = runtime.strategy_factors.global_factors
        now = snapshot.observed_at_monotonic_s
        factors = runtime.strategy_factors
        views = {view.ref: view for view in snapshot.programs}
        active = [ref for ref in state.active if ref in views]
        reasoning = sum(views[ref].status is ProgramStatus.REASONING for ref in active)
        shared = Counter()
        victims = []
        for ref in active:
            p = factors.for_program(ref)
            acting = p.acting_since
            if views[ref].status is ProgramStatus.REASONING or (
                acting is not None and now - acting < SHARED_PREFIX_ACTIVE_WINDOW_SECONDS
            ):
                shared[p.prefix_group] += 1
            if views[ref].status is ProgramStatus.ACTING and acting is not None and p.future_credit is None:
                age = max(0.0, now - acting)
                last = p.reasoning_history[-1] if p.reasoning_history else 0.0
                if age > 0 and age >= last:
                    victims.append((ref, p.tokens))
        credit = sum((count - 1) * state.prefix_lengths.get(group, 0) for group, count in shared.items())
        hbm = snapshot.total_kv_tokens
        hbm_room = (
            None
            if hbm is None
            else hbm + credit - sum(factors.for_program(ref).tokens + BUFFER_PER_PROGRAM for ref in active)
        )
        dram_room = (snapshot.total_dram_kv_tokens or 0) - sum(state.warm.values())
        ready = []
        for ref in views:
            if ref in state.active or views[ref].status is not ProgramStatus.REASONING:
                continue
            p = factors.for_program(ref)
            if p is None:
                continue
            tokens = p.tokens
            if p.reasoning_since is None and p.context_chars:
                tokens = int(p.context_chars / state.char_to_token_ratio)
            for attempt in runtime._program_requests.get(ref, ()):
                arrived, request = self.requests.get(attempt, (None, None))
                if runtime.request_pool.get(attempt) is not None:
                    ready.append((ref, attempt, tokens + BUFFER_PER_PROGRAM, arrived, request))
        pools = self._pool()
        h2 = bool(
            snapshot.backend_healthy
            and ready
            and victims
            and hbm_room is not None
            and 0 <= hbm_room < min(row[2] for row in ready)
            and 0 <= dram_room < min(v for _, v in victims)
        )
        # This lower reclaim credit cannot overcount pages shared with a
        # surviving active Program of the same logical prefix group.
        relief = sum(
            tokens
            + BUFFER_PER_PROGRAM
            - (
                state.prefix_lengths.get(factors.for_program(ref).prefix_group, 0)
                if shared[factors.for_program(ref).prefix_group] > 1
                else 0
            )
            for ref, tokens in victims
        )
        if h2:
            self.counters["h2_observations"] += 1
        cold_victims = frozenset(ref for ref, _ in victims) if h2 else frozenset()
        ready_rows = [
            {
                "program": program_key(ref),
                "attempt": attempt,
                "demand_tokens": need,
                "queued_ns": arrived,
                "h2_feasibility": self._native_feasibility(request, pools, cold_victims)
                if h2 and need <= hbm_room + relief
                else None,
            }
            for ref, attempt, need, arrived, request in ready
        ]
        holder = getattr(state, "drain_holder", None)
        if holder != self.holder:
            self.holder_change(holder, state)
        self.emit(
            "snapshot",
            boundary=boundary,
            ready=ready_rows,
            active_reasoning=reasoning,
            gpu_inflight=len(self.forward),
            h2=h2,
            h2_victims=[[program_key(ref), n] for ref, n in victims] if h2 else [],
            hbm_room_tokens=hbm_room,
            dram_room_tokens=dram_room,
            native=pools,
            pending_placement_ops=len(admission._operations),
            atomic_rejections=getattr(state, "atomic_rejections", 0),
        )

    def _observe_clean_joint(self, admission, boundary, snapshot):
        runtime = admission.runtime
        factors = runtime.strategy_factors
        state = factors.global_factors
        hbm_room = state.hbm_room(snapshot) if snapshot.total_kv_tokens is not None else None
        dram_room = state.dram_room(snapshot)
        pools = self._pool()
        ready = []
        for ref in state.ready:
            demand = factors.for_program(ref).demand_tokens
            for attempt in runtime._program_requests.get(ref, ()):
                if runtime.request_pool.get(attempt) is not None:
                    arrived, request = self.requests.get(attempt, (None, None))
                    ready.append((ref, attempt, demand, arrived, request))
        victims = runtime.strategy.eligible_acting(factors, snapshot.observed_at_monotonic_s) if ready else []
        h2 = bool(
            snapshot.backend_healthy
            and ready
            and victims
            and hbm_room is not None
            and hbm_room < min(row[2] for row in ready)
            and dram_room < min(state.active[ref] for ref in victims)
        )
        if h2:
            self.counters["h2_observations"] += 1
        relief = sum(state.active[ref] for ref in victims) if h2 else 0
        cold_victims = frozenset(victims) if h2 else frozenset()
        self.emit(
            "snapshot",
            boundary=boundary,
            ready=[
                {
                    "program": program_key(ref),
                    "attempt": attempt,
                    "demand_tokens": demand,
                    "queued_ns": arrived,
                    "h2_feasibility": self._native_feasibility(request, pools, cold_victims)
                    if h2 and demand <= hbm_room + relief
                    else None,
                }
                for ref, attempt, demand, arrived, request in ready
            ],
            active_reasoning=state.active_reasoning,
            gpu_inflight=len(self.forward),
            h2=h2,
            h2_victims=[[program_key(ref), state.active[ref]] for ref in sorted(victims)] if h2 else [],
            hbm_room_tokens=hbm_room,
            dram_room_tokens=dram_room,
            native=pools,
            pending_placement_ops=len(admission._operations),
            atomic_rejections=state.atomic_rejections,
            future_oracle_reads=state.future_oracle_reads,
        )

    def holder_change(self, holder, state):
        previous, self.holder = self.holder, holder
        self.emit(
            "holder",
            program=program_key(holder),
            previous=program_key(previous),
            queued_s=state.queued_since.get(holder) if holder is not None else None,
        )

    def blocked(self, request, reason):
        if getattr(request, "_mori_trace_blocker", None) != reason:
            request._mori_trace_blocker = reason
            self.emit(
                "native_blocked",
                request=request.request_id,
                attempt=getattr(request, "_mori_trace_attempt", None),
                reason=reason,
            )

    def preemption(self, request):
        if not self.extended:
            return
        owner = self.owner
        tree = owner.tree_cache
        decode = owner._decode_requests([request, *(peer for peer in owner.running if not peer.is_prefill_chunk)])
        holder = self.holder
        controller = tree.cache_controller
        self.emit(
            "preemption",
            request=request.request_id,
            attempt=getattr(request, "_mori_trace_attempt", None),
            program=program_key(getattr(request, "_mori_program_ref", None)),
            required_decode_pages=owner._decode_pages(decode),
            victim_decode_pages=owner._decode_pages([request]) if request in decode else 0,
            immediately_available_hbm_pages=tree.device.free_uncached(),
            allocator_free_hbm_pages=tree.device.pool.get_num_free_blocks(),
            pending_free_pages=len({block.block_id for _, blocks in owner.deferred_frees for block in blocks}),
            pending_writeback_pages=len(controller._in_flight_store_gpu_blocks) if controller is not None else 0,
            pending_eviction_writeback_pages=len(controller._eviction_store_gpu_ids) if controller is not None else 0,
            drain_holder=program_key(holder),
            victim_protected_backfill=getattr(request, "_mori_trace_protected_backfill", False),
            other_active_protected_backfill=any(
                getattr(peer, "_mori_trace_protected_backfill", False) for peer in owner.running if peer is not request
            ),
        )
        self.counters["preemption_events"] += 1

    def first_step(self, request, tokens, local, external):
        attempt = getattr(request, "_mori_trace_attempt", request.request_id)
        if not getattr(request, "_mori_trace_first", False):
            request._mori_trace_first = True
            ref = getattr(request, "_mori_program_ref", None)
            supplemental = {}
            if self.extended:
                request._mori_trace_protected_backfill = ref in self.backfill_programs or getattr(
                    request, "_mori_trace_native_backfill", False
                )
                supplemental["protected_backfill"] = request._mori_trace_protected_backfill
            self.emit(
                "native_first_step",
                attempt=attempt,
                request=request.request_id,
                program=program_key(ref),
                client_request_id=self.client_ids.get(attempt),
                tokens=tokens,
                holder=self.holder is not None and self.holder == ref,
                prompt_tokens=request.num_prompt_tokens,
                hbm_hit_tokens=local,
                dram_hit_tokens=external,
                **supplemental,
            )

    def scheduled(self, output, decode):
        tokens = output.num_scheduled_tokens
        self.counters["preempted_requests"] += len(output.preempted_req_ids or ())
        if not tokens:
            return
        if not self.forward:
            self.emit("native_busy", busy=True)
        self.forward.add(id(output))
        self.counters["forward_batches"] += 1
        self.counters["scheduled_tokens"] += sum(tokens.values())
        for request_id, count in tokens.items():
            request = self.owner.requests.get(request_id)
            if request is None:
                continue
            end = request.num_computed_tokens
            prior = getattr(request, "_mori_trace_high_water", 0)
            if request.num_preemptions:
                self.counters["recompute_tokens"] += max(0, min(prior, end) - (end - count))
            request._mori_trace_high_water = max(end, prior)
        decoded = sum(request.request_id in tokens for request in decode)
        self.counters["decode_sequences"] += decoded
        self.counters["decode_batches"] += bool(decoded)

    def completed(self, output):
        if id(output) in self.forward:
            self.forward.remove(id(output))
            self.counters["completed_forwards"] += 1
            if not self.forward:
                self.emit("native_busy", busy=False)

    def issue_load(self, event, pages, request_pages):
        self.pending_loads[event] = (pages, request_pages.copy())
        self.emit(
            "dma_issue",
            direction="h2d",
            copy_id=event,
            pages=pages,
            bytes=None if self.page_bytes is None else pages * self.page_bytes,
        )

    def ack_load(self, event, request_id):
        entry = self.pending_loads.get(event)
        if entry is not None:
            pages, remaining = entry
            remaining.pop(request_id, None)
            if not remaining:
                del self.pending_loads[event]
                self.dma_ack("h2d", event, pages, event)

    def issue_store(self, gpu_ids):
        self.store_sequence += 1
        self.pending_stores[tuple(gpu_ids)] = self.store_sequence
        self.emit(
            "dma_issue",
            direction="d2h",
            copy_id=self.store_sequence,
            pages=len(gpu_ids),
            bytes=None if self.page_bytes is None else len(gpu_ids) * self.page_bytes,
        )

    def ack_store(self, gpu_ids):
        key = tuple(gpu_ids)
        if key not in self.pending_stores:
            # Inline eviction does not pass through build_connector_meta.
            self.issue_store(gpu_ids)
        self.dma_ack("d2h", self.pending_stores.pop(key), len(gpu_ids), key)

    def dma_ack(self, direction, copy_id, pages, worker_key):
        cuda_ms = self.dma_timer(direction, worker_key) if self.dma_timer is not None else None
        self.counters[f"{direction}_timed_copies"] += cuda_ms is not None
        self.counters[f"{direction}_pages"] += pages
        self.counters[f"{direction}_copies"] += 1
        self.emit(
            "dma_ack",
            direction=direction,
            copy_id=copy_id,
            pages=pages,
            cuda_ms=cuda_ms,
            bytes=None if self.page_bytes is None else pages * self.page_bytes,
        )

    def summary(self, admission):
        self.observe(admission, "checkpoint")
        stats = dict(self.counters)
        if self.extended:
            for counter in (
                "evicted_hbm_cold_leaves",
                "evicted_already_backed",
                "unbacked_with_same_class_backed_alt",
                "avoidable_d2h_pages",
                "preemption_events",
            ):
                stats.setdefault(counter, 0)
            stats["avoidable_d2h_bytes"] = (
                None if self.page_bytes is None else stats["avoidable_d2h_pages"] * self.page_bytes
            )
        for direction in ("h2d", "d2h"):
            pages = stats.get(f"{direction}_pages", 0)
            stats[f"{direction}_bytes"] = None if self.page_bytes is None else pages * self.page_bytes
        row = {
            "stats": stats,
            "page_bytes": self.page_bytes,
            "pending_h2d": len(self.pending_loads),
            "pending_d2h": len(self.pending_stores),
            "last_seq": self.sequence + 1,
            "gpu_inflight": len(self.forward),
            "native": self._pool(),
        }
        if self.strategy in {"clean_joint", "clean_joint_v8", "clean_joint_v9"}:
            row["future_oracle_reads"] = admission.runtime.strategy_factors.global_factors.future_oracle_reads
        if self.strategy == "clean_joint_v9" and self.owner is not None:
            row["v9"] = self.owner.tree_cache.v8.v9.report(self.page_bytes)
        self.emit("summary", **row)
        self.stream.flush()
        return row
