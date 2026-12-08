# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""EngineCore-local Program cache operations on the scheduler's two HiRadix tiers."""

from itertools import chain

from vllm.utils.math_utils import round_up

from agentinfer.agentcache.mori.engine.kv.hiradix import HiRadix
from agentinfer.agentcache.mori.runtime.controller import BackendObservation, ProgramOperation
from agentinfer.scheduling.domain import ProgramRef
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


class HybridProgramCache:
    """Track logical placement while native group pools own prefix residency."""

    def __init__(self, scheduler, kv_layout):
        self.scheduler = scheduler
        self.kv_layout = kv_layout
        self.placements: dict[ProgramRef, ProgramPlacement] = {}
        self.pending_requests = None
        self.fairness = None
        self._hold_peer_ids = None

    def reserve_blocks(self, request):
        quotes, claims = self._native_quotes()
        return quotes[request] if request in quotes else self._quote(request, claims)

    def _quote(self, request, claims):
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
        scheduler = self.scheduler
        pool = scheduler.kv_cache_manager.block_pool
        free = scheduler.hybrid_occupancy.free_blocks(pool)
        quotes, claims = self._native_quotes()
        return free - scheduler.d2h_runway() - sum(quotes.values()) - sum(self._provisional_quotes(active, claims))

    def admission_need(self, ref, active=()):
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
        hits, tokens, _ = cache.coordinator.find_longest_cache_hit(request.block_hashes, request.num_tokens - 1)
        return tokens > 0 and any(
            occupancy.key_for(cache.block_pool, block.block_id) in bundle for group in hits for block in group
        )

    def admission_rank(self, ref):
        tree = self.scheduler.hybrid_tree
        cache = self.scheduler.kv_cache_manager
        cuts = [
            tree.compare_native(request, cache.coordinator)
            for request in self._pending(ref)
            if not request.skip_reading_prefix_cache
        ]
        cut = max(cuts, key=lambda cut: (cut.hbm, cut.mixed, -cut.mixed_host_blocks), default=None)
        if cut is not None and cut.divergent:
            self.scheduler.hybrid_counters["divergent_state_quotes"] += 1
        return (-cut.hbm, -cut.mixed, cut.mixed_host_blocks) if cut is not None else (0, 0, 0)

    def can_dispatch(self, request):
        scheduler = self.scheduler
        cache = scheduler.kv_cache_manager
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

    def _running_reservations(self, claimant):
        quotes, claims = self._native_quotes(resources_only=True)
        quotes.pop(claimant, None)
        if self.is_borrowing_peer(claimant):
            hold_id, _ = self._hold_peer_ids
            quotes.pop(self.scheduler.requests.get(hold_id), None)
        return self.scheduler.d2h_runway() + sum(quotes.values()), claims

    def can_start(self, request):
        scheduler = self.scheduler
        cache = scheduler.kv_cache_manager
        if (
            getattr(request, "_mori_program_ref", None) is None
            and self.fairness is not None
            and self.fairness.holding is not None
        ):
            return False
        if self.is_borrowing_peer(request):
            hold_id, _ = self._hold_peer_ids
            if scheduler.requests[hold_id] not in scheduler.running:
                return False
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
            if operation.placement is not ProgramPlacement.INTERACTIVE:
                scheduler = self.scheduler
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
