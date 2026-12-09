# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""EngineCore-local Program cache operations on HiRadix and HybridHiRadix."""

from vllm.utils.math_utils import round_up

from agentinfer.agentcache.mori.engine.kv.hiradix import HiRadix
from agentinfer.agentcache.mori.runtime.controller import BackendObservation, ProgramOperation
from agentinfer.scheduling.domain import ProgramRef, ProgramStatus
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


class HybridHiRadixProgramCache:
    """Adapt faithful MORI Program placement and physical slot accounting to HybridHiRadix."""

    def __init__(self, tree, scheduler, kv_layout):
        self.tree = tree
        self.scheduler = scheduler
        self.kv_layout = kv_layout
        self.pending_requests = None
        self._rank_epoch = None
        self._rank_cuts = {}

    def first_step_tokens(self, request) -> int:
        """Return first-step physical HBM blocks required by this request."""
        cache = self.scheduler.kv_cache_manager
        budget = self.scheduler.hybrid_budget
        lookup = self.tree.lookup_executable(request)
        return budget.blocks(budget.continuation(request, cache, lookup=lookup))

    def observe_backend(self) -> BackendObservation:
        tree = self.tree
        return BackendObservation(
            True,
            tree.device.pool.num_gpu_blocks - 1,
            tree.host.pool.num_gpu_blocks - 1,
        )

    def apply_program_ops(self, operations: tuple[ProgramOperation, ...]) -> None:
        tree = self.tree
        placement = tree.placement
        for operation in operations:
            if operation.placement is None:
                placement.release(operation.program)
                tree.forced_cold_programs.discard(operation.program)
                if operation.force_cold:
                    tree.release_program_checkpoints(operation.program)
                else:
                    tree.refresh_program_checkpoints(operation.program)
            else:
                placement.mark(operation.program, operation.placement.value)
                self._update_checkpoints(operation.program, operation.placement, force_cold=operation.force_cold)

    def apply_program_ops_atomic(self, operations: tuple[ProgramOperation, ...]) -> None:
        tree = self.tree
        marks = []
        for operation in operations:
            if operation.placement is None:
                raise ValueError("Atomic MORI placement cannot include a release")
            marks.append((operation.program, operation.placement.value))
        tree.placement.mark_atomic(tuple(marks))
        for operation in operations:
            self._update_checkpoints(operation.program, operation.placement, force_cold=operation.force_cold)

    def _update_checkpoints(self, program: ProgramRef, placement: ProgramPlacement, *, force_cold: bool) -> None:
        tree = self.tree
        if force_cold:
            tree.forced_cold_programs.add(program)
        else:
            tree.forced_cold_programs.discard(program)
        tree.update_program_checkpoints(program, placement, force_cold=force_cold)

    def _pending(self, ref: ProgramRef):
        if self.pending_requests is None:
            return ()
        return self.pending_requests(ref)

    def _active_continuation(self):
        cache = self.scheduler.kv_cache_manager
        budget = self.scheduler.hybrid_budget
        claimed_sparse = set()
        quotes = []
        by_program = {}
        for request in self.scheduler.requests.values():
            if request.is_finished():
                continue
            q = budget.continuation(request, cache, claimed_sparse=claimed_sparse)
            quotes.append(q)
            owner = getattr(request, "_mori_program_ref", None)
            if owner is not None:
                need = budget.blocks(q)
                by_program[owner] = min(need, by_program.get(owner, need))
        return quotes, by_program

    def admission_room(self, active) -> int:
        cache = self.scheduler.kv_cache_manager
        budget = self.scheduler.hybrid_budget
        free = cache.block_pool.get_num_free_blocks() - cache.watermark_blocks
        quotes, by_program = self._active_continuation()
        room = free - budget.aggregate(quotes)
        admission = getattr(self.scheduler, "program_admission", None)
        runtime = getattr(admission, "runtime", None)
        if runtime is None:
            return room
        for ref in active:
            if ref in by_program:
                continue
            factors = runtime.strategy_factors.for_program(ref)
            if factors is None or getattr(factors, "native_teardown_pending", False):
                continue
            program = runtime.registry.get(ref)
            idle = (
                program.status is ProgramStatus.ACTING if program is not None else ref in self.tree.active_checkpoints
            )
            if idle:
                room -= self.kv_layout.hbm_hit_bundle_blocks(factors.tokens) + self.kv_layout.buffer_blocks
        return room

    def admission_need(self, ref: ProgramRef, active=()) -> int | None:
        cache = self.scheduler.kv_cache_manager
        budget = self.scheduler.hybrid_budget
        reqs = tuple(self._pending(ref))
        if reqs:
            return (
                min(budget.blocks(budget.continuation(r, cache, lookup=self.tree.lookup_executable(r))) for r in reqs)
                + cache.watermark_blocks
            )
        _, by_program = self._active_continuation()
        native = by_program.get(ref)
        return None if native is None else native + cache.watermark_blocks

    def admission_rank(self, ref: ProgramRef) -> tuple[int, int, int]:
        epoch = self.tree.epoch, self.tree.device.pool.prefix_epoch, self.tree.host.pool.prefix_epoch
        if epoch != self._rank_epoch:
            self._rank_epoch = epoch
            self._rank_cuts.clear()
        best = None
        for request in self._pending(ref):
            if request.skip_reading_prefix_cache:
                continue
            limit = request.num_tokens - 1
            pages = min(len(request.block_hashes), max(0, limit) // self.tree.page_size)
            key = (pages, request.block_hashes[pages - 1] if pages else None)
            cut = self._rank_cuts.get(key)
            if cut is None:
                cut = self.tree.lookup_executable(request)
                if len(self._rank_cuts) >= 256:
                    self._rank_cuts.clear()
                self._rank_cuts[key] = cut
            score = (-cut.hbm_tokens, -cut.mixed_tokens, cut.missing_host_blocks)
            if best is None or score < best:
                best = score
        return best if best is not None else (0, 0, 0)

    def snapshot(self) -> dict:
        tree = self.tree
        return {
            "placements": tree.placement.placements(),
            "block_size": self.kv_layout.block_size,
            "checkpoints": sum(len(branches) for branches in tree.active_checkpoints.values()),
            "pages": len(tree.pages),
            "counters": dict(self.scheduler.hybrid_counters),
        }
