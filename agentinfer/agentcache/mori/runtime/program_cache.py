# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""EngineCore-local Program cache operations on the scheduler's two HiRadix tiers."""

from itertools import chain

from vllm.utils.math_utils import round_up
from vllm.v1.request import RequestStatus

from agentinfer.agentcache.mori.engine.kv.hiradix import HiRadix
from agentinfer.agentcache.mori.runtime.controller import BackendObservation, ProgramOperation
from agentinfer.scheduling.domain import ProgramRef
from agentinfer.scheduling.mori.safe.fairness import PlainWaiter
from agentinfer.scheduling.transitions import ProgramPlacement


class HiRadixProgramCache:
    def __init__(self, tree: HiRadix):
        self.tree = tree

    def first_step_tokens(self, request) -> int:
        tree = self.tree
        device, _ = tree.request_match(request, touch=False)
        # A pinned shared hit does not consume another free page. Charge
        # evictable hits again because admitting this request pins them.
        pinned = sum(block.ref_cnt > 0 for block in device)
        return round_up(request.num_prompt_tokens, tree.page_size) - pinned * tree.page_size

    def observe_backend(self) -> BackendObservation:
        tree = self.tree
        # Each native pool reserves one null page.
        return BackendObservation(
            True,
            (tree.device.pool.num_gpu_blocks - 1) * tree.page_size,
            (tree.host.pool.num_gpu_blocks - 1) * tree.page_size,
        )

    def apply_program_ops(self, operations: tuple[ProgramOperation, ...]) -> None:
        placement = self.tree.placement
        for operation in operations:
            if operation.placement is None:
                placement.release(operation.program)
            else:
                placement.mark(operation.program, operation.placement.value)
            self.tree.forced_cold_programs.discard(operation.program)

    def apply_program_ops_atomic(self, operations: tuple[ProgramOperation, ...]) -> None:
        marks = []
        for operation in operations:
            if operation.placement is None:
                raise ValueError("Atomic MORI placement cannot include a release")
            marks.append((operation.program, operation.placement.value))
        self.tree.placement.mark_atomic(tuple(marks))
        for operation in operations:
            if operation.force_cold:
                self.tree.forced_cold_programs.add(operation.program)
            else:
                self.tree.forced_cold_programs.discard(operation.program)

    def snapshot(self) -> dict:
        """Inspect physical page ownership on demand, outside the scheduling hot path."""
        owners: dict[ProgramRef, dict[str, int]] = {}
        for page in self.tree.pages.values():
            ref = page.program
            if isinstance(ref, ProgramRef):
                row = owners.setdefault(ref, {"hbm_pages": 0, "dram_pages": 0, "shared_pages": 0})
                row["hbm_pages"] += len(page.device)
                row["dram_pages"] += len(page.host)
                row["shared_pages"] += int(page.shared)
        return {
            "placements": self.tree.placement.placements(),
            "owners": [
                {"program_id": ref.program_id, "generation": ref.generation, **row}
                for ref, row in sorted(owners.items())
            ],
            "page_size": self.tree.page_size,
        }


class HybridAdmissionTransaction:
    """One owner-thread view of native commitments and the current grant batch."""

    def __init__(self, cache, active):
        self.cache = cache
        self.budget = cache.scheduler.hybrid_budget
        manager = cache.scheduler.kv_cache_manager
        self.capacity = manager.block_pool.get_num_free_blocks() - cache.scheduler.d2h_runway()
        self.watermark = manager.watermark_blocks
        claimed_sparse = set()
        incumbents, self.native_by_program = cache._core_quotes(claimed_sparse=claimed_sparse)
        self.candidates = {}
        self.quotes = {}
        # Provisional and queued children are outside the native scheduler and
        # own no resident rows. All sparse credits belong to the incumbents above.
        provisional = (self._child(ref, grants_only=True) for ref in active)
        self.committed = self.budget.combine(chain(incumbents.values(), (q for q in provisional if q is not None)))

    def _request_quote(self, request):
        if request not in self.quotes:
            self.quotes[request] = self.cache._core_quote(request)
        return self.quotes[request]

    def _child(self, ref, *, grants_only=False):
        if grants_only or ref not in self.candidates:
            quotes = (self._request_quote(request) for request in self.cache._pending(ref, grants_only=grants_only))
            child = min(quotes, key=self.budget.blocks, default=None)
            if grants_only:
                return child
            self.candidates[ref] = child
        return self.candidates[ref]

    def need(self, ref):
        child = self._child(ref)
        if child is not None:
            return self.budget.blocks(child) + self.watermark
        native = self.native_by_program.get(ref)
        return None if native is None else native + self.watermark

    def room(self):
        return self.capacity - self.budget.blocks(self.committed)

    def fits(self, ref):
        return self.free_threshold(ref) <= self.capacity

    def grant(self, ref):
        self.committed = self.budget.combine((self.committed, self._child(ref)))

    def free_threshold(self, ref):
        child = self._child(ref)
        if child is None:
            return float("inf")
        return self.budget.aggregate((self.committed, child)) + self.watermark


class HybridProgramCache:
    """Track logical placement while native group pools own prefix residency."""

    def __init__(self, scheduler, kv_layout):
        self.scheduler = scheduler
        self.kv_layout = kv_layout
        self.placements: dict[ProgramRef, ProgramPlacement] = {}
        self.pending_requests = None
        self.fairness = None
        self._hold_peer_ids = None
        self.cheapest_parked_blocks = None
        self.wake_on_any_capacity = False
        self._prefix_epoch = None
        self._prefix_quotes = {}
        self._rank_epoch = None
        self._rank_cuts = {}

    @property
    def soft_bundles(self):
        return self.scheduler._use_soft_kv

    def transaction(self, active):
        return HybridAdmissionTransaction(self, active)

    def _core_prefix(self, request):
        cache = self.scheduler.kv_cache_manager
        if request.num_computed_tokens or request.skip_reading_prefix_cache or not request.block_hashes:
            return cache.empty_kv_cache_blocks.blocks, request.num_computed_tokens
        epoch = self.scheduler.hybrid_occupancy.prefix_epoch
        if self._prefix_epoch != epoch:
            self._prefix_epoch = epoch
            self._prefix_quotes.clear()
        limit = request.num_tokens - 1
        pages = min(len(request.block_hashes), limit // self.kv_layout.block_size)
        anchor = request.block_hashes[pages - 1] if pages else None
        key = (anchor, pages, limit)
        if (cached := self._prefix_quotes.get(key)) is None:
            local, matched, _ = cache.coordinator.find_longest_cache_hit(request.block_hashes, limit)
            cached = local, matched
            # Bound quote memory when unrelated arrivals share a stable cache epoch.
            if len(self._prefix_quotes) >= 128:
                self._prefix_quotes.clear()
            self._prefix_quotes[key] = cached
        return cached

    def _core_quote(self, request, *, claimed_sparse=None):
        local, matched = self._core_prefix(request)
        return self.scheduler.hybrid_budget.continuation(
            request,
            self.scheduler.kv_cache_manager,
            local=local,
            matched=matched if not request.num_computed_tokens else 0,
            claimed_sparse=claimed_sparse,
        )

    def _core_quotes(self, *, resources_only=False, excluded=(), claimed_sparse=None):
        if claimed_sparse is None:
            claimed_sparse = set()
        budget = self.scheduler.hybrid_budget
        capacity = self.scheduler.kv_cache_manager.block_pool.num_gpu_blocks - 1
        quotes = {}
        by_program = {}
        requests = self.scheduler.requests
        if resources_only:
            ids = (
                self.scheduler.hybrid_occupancy.resident_children() | self.scheduler.hybrid_offload.active_remote_lanes
            )
            candidates = (requests[req_id] for req_id in ids if req_id in requests)
        else:
            candidates = requests.values()
        for request in candidates:
            if request in excluded or request.is_finished():
                continue
            started = self._holds_native_resources(request)
            owner = getattr(request, "_mori_program_ref", None)
            if not started and (resources_only or owner is None):
                continue
            quote = self._core_quote(request, claimed_sparse=claimed_sparse)
            need = budget.blocks(quote)
            if owner is not None:
                by_program[owner] = min(need, by_program.get(owner, need))
            if started or need <= capacity:
                quotes[request] = quote
        return quotes, by_program

    def reserve_blocks(self, request):
        if self.soft_bundles:
            return self.scheduler.hybrid_budget.blocks(self._core_quote(request))
        quotes, claims = self._native_quotes()
        return quotes[request] if request in quotes else self._quote(request, claims)

    def _quote(self, request, claims):
        if self.soft_bundles:
            return self.reserve_blocks(request)
        return self.scheduler.hybrid_budget.request_reserve(
            request, self.scheduler.kv_cache_manager, protected_claims=claims
        )

    def _pending(self, ref, *, grants_only=False, include_unborn: bool = False):
        if self.pending_requests is None:
            return ()
        return self.pending_requests(ref, grants_only=grants_only, include_unborn=include_unborn)

    def _holds_native_resources(self, request):
        scheduler = self.scheduler
        return bool(
            any(scheduler.hybrid_occupancy.child_groups(request.request_id))
            or scheduler.hybrid_offload.has_active_remote_lane(request.request_id)
        )

    def _native_quotes(self, *, resources_only=False):
        scheduler = self.scheduler
        pool = scheduler.kv_cache_manager.block_pool
        capacity = pool.num_gpu_blocks - 1
        quotes = {}
        claims = set()
        for request in scheduler.requests.values():
            if request.is_finished():
                continue
            started = self._holds_native_resources(request)
            if not started and (resources_only or getattr(request, "_mori_program_ref", None) is None):
                continue
            candidate_claims = claims.copy()
            need = self._quote(request, candidate_claims)
            # A dispatched but unstarted quote can lose its hits. Its stale
            # promise must not prevent a feasible Program from being queued.
            if started or need <= capacity:
                quotes[request] = need
                claims = candidate_claims
        return quotes, claims

    def _cheapest_child(self, ref, claims, *, grants_only=False):
        best = None
        for request in self._pending(ref, grants_only=grants_only):
            candidate_claims = claims.copy()
            need = self._quote(request, candidate_claims)
            if best is None or need < best[0]:
                best = need, candidate_claims
        return best

    def _provisional_quotes(self, active, claims, exclude=None):
        for ref in active:
            if ref != exclude and (quote := self._cheapest_child(ref, claims, grants_only=True)) is not None:
                need, selected_claims = quote
                claims.update(selected_claims)
                yield need

    def admission_room(self, active):
        if self.soft_bundles:
            return self.transaction(active).room()
        scheduler = self.scheduler
        pool = scheduler.kv_cache_manager.block_pool
        free = scheduler.hybrid_occupancy.free_blocks(pool)
        quotes, claims = self._native_quotes()
        return free - scheduler.d2h_runway() - sum(quotes.values()) - sum(self._provisional_quotes(active, claims))

    def admission_need(self, ref, active=()):
        if self.soft_bundles:
            return self.transaction(active).need(ref)
        _, claims = self._native_quotes()
        for _ in self._provisional_quotes(active, claims, exclude=ref):
            pass
        quote = self._cheapest_child(ref, claims)
        if quote is not None:
            need = quote[0]
        else:
            need = min(
                (
                    self.reserve_blocks(request)
                    for request in self.scheduler.requests.values()
                    if not request.is_finished() and getattr(request, "_mori_program_ref", None) == ref
                ),
                default=None,
            )
        return None if need is None else need + self.scheduler.kv_cache_manager.watermark_blocks

    def is_hot_return(self, ref, request):
        occupancy = self.scheduler.hybrid_occupancy
        bundle = occupancy.bundle(ref)
        if not bundle or request.skip_reading_prefix_cache:
            return False
        cache = self.scheduler.kv_cache_manager
        if self.soft_bundles:
            hits, tokens = self._core_prefix(request)
            return tokens > 0 and any(
                block.block_id in bundle for group in self.scheduler._full_groups for block in hits[group]
            )
        hits, tokens, _ = cache.coordinator.find_longest_cache_hit(request.block_hashes, request.num_tokens - 1)
        return tokens > 0 and any(
            occupancy.key_for(cache.block_pool, block.block_id) in bundle for group in hits for block in group
        )

    def arrival_need(self, ref, default):
        request = next(iter(self._pending(ref)), None)
        return (
            default
            if request is None
            else self.reserve_blocks(request) + self.scheduler.kv_cache_manager.watermark_blocks
        )

    def arriving_hot_return(self, ref):
        return any(getattr(request, "_mori_hot_return", False) for request in self._pending(ref))

    def capacity_crossed(self, before, after):
        if self.wake_on_any_capacity and after > before:
            return True
        threshold = self.cheapest_parked_blocks
        return threshold is not None and before < threshold <= after

    def _rank_cut(self, request):
        tree = self.scheduler.hybrid_tree
        limit = request.num_tokens - 1
        if not self.soft_bundles:
            return tree.lookup(request.block_hashes, limit)
        occupancy = self.scheduler.hybrid_occupancy
        epoch = occupancy.prefix_epoch, occupancy.host_epoch
        if epoch != self._rank_epoch:
            self._rank_epoch = epoch
            self._rank_cuts.clear()
        pages = min(len(request.block_hashes), max(0, limit) // self.kv_layout.block_size)
        key = (pages, request.block_hashes[pages - 1] if pages else None)
        if (cut := self._rank_cuts.get(key)) is None:
            cut = tree.lookup(request.block_hashes, limit)
            if len(self._rank_cuts) >= 128:
                self._rank_cuts.clear()
            self._rank_cuts[key] = cut
        return cut

    def admission_rank(self, ref):
        cuts = (self._rank_cut(request) for request in self._pending(ref) if not request.skip_reading_prefix_cache)
        cut = max(cuts, key=lambda cut: (cut.hbm, cut.mixed, -cut.mixed_host_blocks), default=None)
        if cut is not None and cut.divergent:
            self.scheduler.hybrid_counters["divergent_state_quotes"] += 1
        return (-cut.hbm, -cut.mixed, cut.mixed_host_blocks) if cut is not None else (0, 0, 0)

    def can_dispatch(self, request):
        scheduler = self.scheduler
        cache = scheduler.kv_cache_manager
        if self.soft_bundles:
            return self._core_fits(request, resources_only=False)
        quotes, claims = self._native_quotes()
        demand = quotes.pop(request) if request in quotes else self._quote(request, claims)
        return scheduler.hybrid_budget.fits(
            demand,
            cache.watermark_blocks,
            scheduler.d2h_runway() + sum(quotes.values()),
            scheduler.hybrid_occupancy.free_blocks(cache.block_pool),
        )

    def _native_input_quote(self, request, *, quantum=None):
        cache = self.scheduler.kv_cache_manager
        coordinator = cache.coordinator
        local = cache.empty_kv_cache_blocks.blocks
        matched = request.num_computed_tokens
        if not matched and not request.skip_reading_prefix_cache:
            if self.soft_bundles:
                local, matched = self._core_prefix(request)
            else:
                local, matched, _ = coordinator.find_longest_cache_hit(request.block_hashes, request.num_tokens - 1)
            if cache.retained_hit_group_ids:
                pages = self.kv_layout.sequence_blocks(matched)
                local = tuple(
                    blocks[:pages] if group in cache.retained_hit_group_ids else blocks
                    for group, blocks in enumerate(local)
                )
        tokens = min(request.num_tokens if quantum is None else matched + quantum, cache.max_model_len)
        return coordinator.get_num_blocks_to_allocate(
            request_id=request.request_id,
            num_tokens=tokens,
            new_computed_blocks=local,
            num_encoder_tokens=0,
            total_computed_tokens=matched,
            num_local_computed_tokens=matched,
            num_tokens_main_model=tokens,
            apply_admission_cap=quantum is None,
            prefill_end=max(request.num_prompt_tokens, request.num_tokens - 1),
        )

    def _core_incumbents(self, claimant, *, resources_only, claimed_sparse=None):
        excluded = {claimant}
        if self.is_borrowing_peer(claimant):
            hold_id, _ = self._hold_peer_ids
            excluded.add(self.scheduler.requests.get(hold_id))
        quotes, _ = self._core_quotes(resources_only=resources_only, excluded=excluded, claimed_sparse=claimed_sparse)
        return quotes

    def _core_fits(self, request, *, resources_only):
        scheduler = self.scheduler
        budget = scheduler.hybrid_budget
        cache = scheduler.kv_cache_manager
        free = cache.block_pool.get_num_free_blocks() - cache.watermark_blocks - scheduler.d2h_runway()
        claimed_sparse = set()
        incumbents = self._core_incumbents(request, resources_only=resources_only, claimed_sparse=claimed_sparse)
        quote = self._core_quote(request, claimed_sparse=claimed_sparse)
        if budget.aggregate(chain(incumbents.values(), (quote,))) > free:
            return False
        return self._native_input_quote(request) + budget.aggregate(incumbents.values()) <= free

    def _running_reservations(self, claimant):
        if self.soft_bundles:
            quotes = self._core_incumbents(claimant, resources_only=True)
            return self.scheduler.d2h_runway() + self.scheduler.hybrid_budget.aggregate(quotes.values()), set()
        quotes, claims = self._native_quotes(resources_only=True)
        quotes.pop(claimant, None)
        if self.is_borrowing_peer(claimant):
            hold_id, _ = self._hold_peer_ids
            quotes.pop(self.scheduler.requests.get(hold_id), None)
        return self.scheduler.d2h_runway() + sum(quotes.values()), claims

    def can_start(self, request):
        hold = self.fairness.holding if self.fairness is not None else None
        if isinstance(hold, PlainWaiter):
            if request.request_id != hold.request_id and not self.is_borrowing_peer(request):
                hold_request = self._native_hold(hold)
                if hold_request is None or self._peer_quote(hold_request, request) is None:
                    return False
                self._hold_peer_ids = (hold_request.request_id, request.request_id)
        elif hold is not None and getattr(request, "_mori_program_ref", None) is None:
            return False
        return self._native_capacity_fits(request)

    def plain_waiter_eligible(self, request, total_kv_tokens: int | None = None) -> bool:
        if request is None or getattr(request, "_mori_program_ref", None) is not None or request.is_finished():
            return False
        if request.status == RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR:
            structured_output = request.structured_output_request
            grammar = structured_output.grammar if structured_output is not None else None
            if grammar is None or isinstance(grammar, Exception):
                return False
        cache = self.scheduler.kv_cache_manager
        capacity = cache.block_pool.num_gpu_blocks - 1 if total_kv_tokens is None else total_kv_tokens
        return self.reserve_blocks(request) + cache.watermark_blocks <= capacity

    def plain_waiters(self, total_kv_tokens: int):
        scheduler = self.scheduler
        # During native allocation, requests skipped earlier in this batch
        # are temporarily out of both queues until vLLM restores them.
        deferred = scheduler.deferred_waiting if scheduler._step_budget is not None else ()
        for request in dict.fromkeys(chain(scheduler.waiting, scheduler.kv_holding_waiting, deferred)):
            if self.plain_waiter_eligible(request, total_kv_tokens):
                yield PlainWaiter(request.request_id)

    def plain_waiter_fits(self, request_id: str) -> bool:
        request = self.scheduler.requests.get(request_id)
        return request is not None and not request.is_finished() and self._native_capacity_fits(request)

    def _native_capacity_fits(self, request):
        scheduler = self.scheduler
        cache = scheduler.kv_cache_manager
        if self.is_borrowing_peer(request):
            hold_id, _ = self._hold_peer_ids
            if scheduler.requests[hold_id] not in scheduler.running:
                return False
        if self.soft_bundles:
            return self._core_fits(request, resources_only=True)
        reserve, claims = self._running_reservations(request)
        demand = max(self._native_input_quote(request), self._quote(request, claims))
        return scheduler.hybrid_budget.fits(
            demand,
            cache.watermark_blocks,
            reserve,
            scheduler.hybrid_occupancy.free_blocks(cache.block_pool),
        )

    def native_reserves(self, claimant):
        reserve, _ = self._running_reservations(claimant)
        return reserve

    def _peer_quote(self, hold, peer):
        scheduler = self.scheduler
        cache = scheduler.kv_cache_manager
        quantum = scheduler.hold_peer_quantum(hold)
        if not quantum:
            return None
        if self.soft_bundles:
            demand = max(self.reserve_blocks(peer), self._native_input_quote(peer))
            usable = cache.block_pool.num_gpu_blocks - 1
            return demand if demand + cache.watermark_blocks <= usable else None
        reserved, claims = self._running_reservations(hold)
        demand = max(self._quote(peer, claims), self._native_input_quote(peer))
        if scheduler.hybrid_budget.fits(
            demand + self._native_input_quote(hold, quantum=quantum),
            cache.watermark_blocks,
            reserved,
            scheduler.hybrid_occupancy.free_blocks(cache.block_pool),
        ):
            return demand
        return None

    def _native_hold(self, ref):
        if isinstance(ref, PlainWaiter):
            return self.scheduler.requests.get(ref.request_id)
        return next((r for r in self.scheduler.requests.values() if getattr(r, "_mori_program_ref", None) == ref), None)

    def hold_peer_need(self, ref, peer_ref):
        hold = self._native_hold(ref)
        if hold is None:
            return None
        return min(
            (need for peer in self._pending(peer_ref) if (need := self._peer_quote(hold, peer)) is not None),
            default=None,
        )

    def dispatch_hold_peer(self, ref, request):
        hold = self._native_hold(ref)
        if hold is None or self._peer_quote(hold, request) is None:
            return False
        self._hold_peer_ids = (hold.request_id, request.request_id)
        return True

    def is_borrowing_peer(self, request):
        if request is None or self._hold_peer_ids is None:
            return False
        hold_id, peer_id = self._hold_peer_ids
        hold = self.scheduler.requests.get(hold_id)
        return request.request_id == peer_id and hold is not None and not hold.is_finished()

    def peer_runway(self, request):
        if self._hold_peer_ids is not None and request.request_id == self._hold_peer_ids[0]:
            peer = self.scheduler.requests.get(self._hold_peer_ids[1])
            if peer is not None and not peer.is_finished() and self._holds_native_resources(peer):
                return self._quote(peer, set())
        return 0

    def can_lease_finished_bundle(self, blocks, *, owner: ProgramRef | None = None):
        if self.soft_bundles:
            # Marking a refcount-zero block changes eviction order only.
            return True
        scheduler = self.scheduler
        cache = scheduler.kv_cache_manager
        pool = cache.block_pool
        occupancy = scheduler.hybrid_occupancy
        before = set(occupancy.protected_bundle_keys())
        replacement = {occupancy.key_for(pool, block.block_id) for block in blocks} - {None}
        after = occupancy.protected_bundle_keys(excluding_owner=owner) | replacement
        if after == before:
            return True
        before_room = pool.num_gpu_blocks - 1 - len(before) - cache.watermark_blocks
        after_room = before_room + len(before) - len(after)
        # A new idle lease must leave a path to admission once incumbent
        # work and DMA settle. Matching waiters can use the same lease.
        need = scheduler.hybrid_budget.request_reserve
        seen = set()
        for waiter in chain(scheduler.requests.values(), self._pending(None, include_unborn=True)):
            if waiter.request_id in seen:
                continue
            seen.add(waiter.request_id)
            if waiter.is_finished() or self._holds_native_resources(waiter):
                continue
            if need(waiter, cache, settled_bundles=after) > after_room and (
                need(waiter, cache, settled_bundles=before) <= before_room
            ):
                return False
        return True

    def first_step_blocks(self, request) -> int:
        if self.soft_bundles:
            return self.reserve_blocks(request)
        from agentinfer.agentcache.mori.engine.hybrid import conservative_request_blocks

        return conservative_request_blocks(self.scheduler.kv_cache_manager, self.kv_layout, request)

    def first_step_tokens(self, request) -> int:
        # The Program event field retains its historical name.
        return self.first_step_blocks(request)

    def observe_backend(self) -> BackendObservation:
        gpu = self.scheduler.kv_cache_manager.block_pool
        cpu = self.scheduler.hybrid_offload.cpu_block_pool
        return BackendObservation(True, gpu.num_gpu_blocks - 1, cpu.num_gpu_blocks - 1)

    def apply_program_ops(self, operations: tuple[ProgramOperation, ...]) -> None:
        for operation in operations:
            scheduler = self.scheduler
            if self.soft_bundles:
                scheduler.hybrid_occupancy.set_placement(operation.program, operation.placement)
            elif operation.placement is not ProgramPlacement.INTERACTIVE:
                scheduler.hybrid_occupancy.protect_bundle(operation.program, scheduler.kv_cache_manager.block_pool, ())
            if operation.placement is None:
                self.placements.pop(operation.program, None)
            else:
                self.placements[operation.program] = operation.placement

    def apply_program_ops_atomic(self, operations: tuple[ProgramOperation, ...]) -> None:
        if any(operation.placement is None for operation in operations):
            raise ValueError("Atomic MORI placement cannot include a release")
        self.apply_program_ops(operations)

    def snapshot(self) -> dict:
        return {
            "placements": {ref.program_id: placement.value for ref, placement in self.placements.items()},
            "block_size": self.kv_layout.block_size,
            "counters": {
                **self.scheduler.hybrid_counters,
                "reconciliation_drift": self.scheduler.hybrid_occupancy.reconciliation_drift,
                "p0_garbage_nominations": self.scheduler.hybrid_tree.p0_garbage_nominations,
                "shadow_cut_mismatches": self.scheduler.hybrid_tree.shadow_cut_mismatches,
            },
            "trace": [
                {**entry, "holder": str(entry["holder"]) if entry["holder"] is not None else None}
                for entry in self.scheduler.hybrid_trace
            ],
        }
