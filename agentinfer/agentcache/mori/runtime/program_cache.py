# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""EngineCore-local Program cache operations on the shared HiRadix."""

from vllm.utils.math_utils import round_up

from agentinfer.agentcache.mori.engine.kv.hiradix import HiRadix
from agentinfer.agentcache.mori.runtime.controller import BackendObservation, ProgramOperation
from agentinfer.scheduling.domain import ProgramRef
from agentinfer.scheduling.mori.config import MoriHybridKVLayout


class HiRadixProgramCache:
    def __init__(self, tree: HiRadix, kv_layout: MoriHybridKVLayout | None = None, manager=None):
        self.tree = tree
        self.kv_layout = kv_layout
        self.manager = manager

    def full_attachments(self, ref: ProgramRef, request_ids: set[str], acting: bool, pages: int) -> set[int]:
        """Report physical Full slots, using native attachments for running requests."""
        tree = self.tree
        ids: set[int] = set()
        if acting:
            for node, group in tree.retained_full_sections(ref):
                if node.depth <= pages and node.device_groups[group]:
                    ids.add(next(iter(node.device_groups[group])))
        elif self.manager is not None:
            for group in tree.full:
                native = self.manager.coordinator.single_type_managers[group]
                for request_id in sorted(request_ids):
                    row = native.req_to_blocks.get(request_id, ())
                    ids.update(
                        block.block_id
                        for block in row[:pages]
                        if not block.is_null and block.ref_cnt and not tree.device.pool.dma_pins[block.block_id]
                    )
        # A Program's commitment covers one sequence extent per Full group.
        limit = pages * len(tree.full)
        return ids if len(ids) <= limit else set(sorted(ids)[:limit])

    def retained_sections(self, ref: ProgramRef) -> tuple[set[tuple[object, int]], int]:
        tree = self.tree
        full = tree.retained_full_sections(ref)
        sparse = {pair for cp in tree.program_checkpoints(ref) for pair in cp.sparse_deps}
        local_turn_sparse = {
            (node, group)
            for cp in tree.active_checkpoints.get(ref, {}).values()
            for node, group in cp.sparse_deps
            if node.device_groups[group]
        }
        return full | sparse, len(local_turn_sparse)

    def first_step_tokens(self, request) -> int:
        tree = self.tree
        if self.kv_layout is not None:
            return self.kv_layout.hbm_working_set_blocks(request.num_prompt_tokens, steady_swa=True)
        device, _ = tree.request_match(request, touch=False)
        # A pinned shared hit does not consume another free page. Charge
        # evictable hits again because admitting this request pins them.
        pinned = sum(block.ref_cnt > 0 for block in device)
        return round_up(request.num_prompt_tokens, tree.page_size) - pinned * tree.page_size

    def observe_backend(self) -> BackendObservation:
        tree = self.tree
        # Each native pool reserves one null page.
        units = tree.page_size if self.kv_layout is None else 1
        return BackendObservation(
            True,
            (tree.device.pool.num_gpu_blocks - 1) * units,
            (tree.host.pool.num_gpu_blocks - 1) * units,
        )

    def apply_program_ops(self, operations: tuple[ProgramOperation, ...]) -> None:
        placement = self.tree.placement
        for operation in operations:
            if operation.placement is None:
                placement.release(operation.program)
                if self.kv_layout is not None:
                    if operation.force_cold:
                        self.tree.release_program_checkpoints(operation.program)
                    else:
                        self.tree.drop_checkpoint_history(operation.program)
                        self.tree.refresh_program_checkpoints(operation.program)
            else:
                placement.mark(operation.program, operation.placement.value)
                if self.kv_layout is not None:
                    self.tree.update_program_checkpoints(
                        operation.program, operation.placement, force_cold=operation.force_cold
                    )
            self.tree.forced_cold_programs.discard(operation.program)

    def apply_program_ops_atomic(self, operations: tuple[ProgramOperation, ...]) -> None:
        marks = []
        for operation in operations:
            if operation.placement is None:
                raise ValueError("Atomic MORI placement cannot include a release")
            marks.append((operation.program, operation.placement.value))
        self.tree.placement.mark_atomic(tuple(marks))
        for operation in operations:
            if self.kv_layout is not None:
                self.tree.update_program_checkpoints(
                    operation.program, operation.placement, force_cold=operation.force_cold
                )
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
                row["hbm_pages"] += sum(map(len, page.device_groups))
                row["dram_pages"] += sum(map(len, page.host_groups))
                row["shared_pages"] += int(page.shared)
        return {
            "placements": self.tree.placement.placements(),
            "owners": [
                {"program_id": ref.program_id, "generation": ref.generation, **row}
                for ref, row in sorted(owners.items())
            ],
            "page_size": self.tree.page_size,
        }
