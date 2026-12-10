# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""EngineCore-local Program cache operations on the scheduler's two HiRadix tiers."""

from collections import defaultdict
from itertools import chain

from vllm.utils.math_utils import round_up

from agentinfer.agentcache.mori.admission import BackendObservation, ProgramOperation
from agentinfer.agentcache.mori.hiradix import HiRadix
from agentinfer.agentcache.mori.scheduler import prefill_output_reserve
from agentinfer.scheduling.domain import ProgramRef


class HiRadixProgramCache:
    def __init__(self, tree: HiRadix):
        self.tree = tree

    def activate_v8(self, ref: ProgramRef) -> None:
        if self.tree.placement.register(ref) != ref:
            raise ValueError("stale CleanJoint V8 activation")

    def retire_v8(self, ref: ProgramRef) -> None:
        self.tree.placement.release(ref)
        if self.tree.v8 is not None:
            self.tree.v8.retire(ref)

    def admission_tokens(self, request) -> tuple[int, int]:
        """Page-rounded prefix and first-step demand used by the native scheduler."""
        page = self.tree.page_size
        prompt = request.num_prompt_tokens
        # Native MORI tests remaining + output with a strict inequality.
        demand = round_up(prompt + prefill_output_reserve(request) + 1, page)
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
        tree = self.tree
        if (hybrid := tree.hybrid) is not None:
            bindings = {tier: defaultdict(set) for tier in ("hbm_pages", "dram_pages")}
            refs_by_hash = defaultdict(set)
            for tip in chain(hybrid.tips.values(), hybrid.waiting_tips):
                ref = tip.program
                if not isinstance(ref, ProgramRef) or not tree.placement.has_program(ref):
                    continue
                for tier, pages in enumerate(bindings.values()):
                    for block in hybrid.owned_blocks(tip, tier):
                        pages[ref].add(block.block_id)
                        refs_by_hash[block.block_hash].add(ref)
            for ref in bindings["hbm_pages"].keys() | bindings["dram_pages"].keys():
                owners[ref] = {field: len(pages.get(ref, ())) for field, pages in bindings.items()}
                owners[ref]["shared_pages"] = 0
            for refs in refs_by_hash.values():
                if len(refs) > 1:
                    for ref in refs:
                        owners[ref]["shared_pages"] += 1
        for page in tree.pages.values():
            if tree.v8 is not None:
                bucket = tree.v8.by_node.get(page)
                refs = [ref for ref in bucket.owners if tree.placement.has_program(ref)] if bucket else []
                shared = len(refs) > 1
            else:
                refs = [page.program] if isinstance(page.program, ProgramRef) else []
                shared = page.shared
            for ref in refs:
                row = owners.setdefault(ref, {"hbm_pages": 0, "dram_pages": 0, "shared_pages": 0})
                row["hbm_pages"] += len(page.device)
                row["dram_pages"] += len(page.host)
                row["shared_pages"] += int(shared)
        return {
            "placements": self.tree.placement.placements(),
            "owners": [
                {"program_id": ref.program_id, "generation": ref.generation, **row}
                for ref, row in sorted(owners.items())
            ],
            "page_size": self.tree.page_size,
        }
