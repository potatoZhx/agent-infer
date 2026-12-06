# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""EngineCore-local Program cache operations on the scheduler's two HiRadix tiers."""

from vllm.utils.math_utils import round_up

from agentinfer.agentcache.mori.admission import BackendObservation, ProgramOperation
from agentinfer.agentcache.mori.hiradix import HiRadix
from agentinfer.agentcache.mori.scheduler import prefill_output_reserve
from agentinfer.scheduling.domain import ProgramRef


class HiRadixProgramCache:
    def __init__(self, tree: HiRadix):
        self.tree = tree

    @property
    def page_size(self) -> int:
        return self.tree.page_size

    def admission_tokens(self, request, *, output_cap: int | None = None) -> tuple[int, int]:
        """Page-rounded prefix and first-step demand used by the native scheduler."""
        page = self.page_size
        prompt = request.num_prompt_tokens
        # Native MORI tests remaining + output with a strict inequality.
        demand = round_up(prompt + prefill_output_reserve(request, max_new_tokens=output_cap) + 1, page)
        return round_up(prompt, page), demand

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
        self.tree.placement.mark_atomic(tuple((op.program, op.placement.value) for op in operations))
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
