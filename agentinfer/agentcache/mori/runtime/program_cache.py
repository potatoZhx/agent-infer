# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""EngineCore-local Program cache operations on the scheduler's two HiRadix tiers."""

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
            "counters": dict(self.scheduler.hybrid_counters),
            "trace": [
                {**entry, "holder": str(entry["holder"]) if entry["holder"] is not None else None}
                for entry in self.scheduler.hybrid_trace
            ],
        }
