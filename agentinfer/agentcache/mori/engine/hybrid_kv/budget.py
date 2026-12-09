# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""Unified physical-slot capacity budgeting across Full, SWA, and Mamba groups."""

from __future__ import annotations

from dataclasses import dataclass

from vllm.utils.math_utils import cdiv
from vllm.v1.kv_cache_interface import FullAttentionSpec, SlidingWindowSpec

from agentinfer.scheduling.mori.config import MoriHybridKVLayout


@dataclass(frozen=True, slots=True)
class Continuation:
    """Remaining unallocated physical slots after crediting live owned/pinned slots."""

    base: int
    swa_extra: tuple[int, ...]
    prefilling: int


@dataclass(frozen=True, slots=True)
class HybridKVAdmissionBudget:
    layout: MoriHybridKVLayout
    max_in_flight_tokens: int = 0

    @staticmethod
    def fits(demand: int, watermark: int, reserved: int, free: int) -> bool:
        return demand + watermark + reserved <= free

    def combine(self, quotes) -> Continuation:
        extra = [0] * len(self.layout.swa_window_blocks)
        base = prefilling = 0
        for quote in quotes:
            base += quote.base
            prefilling += quote.prefilling
            for g, blocks in enumerate(quote.swa_extra):
                extra[g] += blocks
        return Continuation(base, tuple(extra), prefilling)

    def blocks(self, quote: Continuation) -> int:
        limit = self.layout.sequence_blocks(self.max_in_flight_tokens) + quote.prefilling
        return quote.base + sum(min(limit, demand) for demand in quote.swa_extra)

    def aggregate(self, quotes) -> int:
        return self.blocks(self.combine(quotes))

    def continuation(
        self,
        request,
        cache,
        *,
        lookup=None,
        matched: int | None = None,
        computed: int | None = None,
        claimed_sparse: set[int] | None = None,
    ) -> Continuation:
        layout = self.layout
        horizon = min(cache.max_model_len, request.num_prompt_tokens + (request.max_tokens or 0))
        pages = layout.sequence_blocks(max(horizon, min(cache.max_model_len, request.num_tokens)))
        local = lookup.hbm_blocks if lookup is not None else ()
        if matched is None:
            matched = lookup.hbm_tokens if lookup is not None else 0
        if computed is None:
            computed = max(matched, request.num_computed_tokens - getattr(request, "num_in_flight_tokens", 0))
        remaining = max(0, request.num_prompt_tokens - computed)
        own = (
            cache.coordinator.get_blocks(request.request_id)
            if request.request_id in cache.coordinator.single_type_managers[0].req_to_blocks
            else ()
        )

        base = 0
        extra = []
        pinned_full = lookup.pinned_full if lookup is not None else ()
        mamba = iter(layout.mamba_active_blocks)
        for g, group in enumerate(cache.kv_cache_config.kv_cache_groups):
            spec = group.kv_cache_spec
            owned_blocks = own[g] if g < len(own) else ()
            if isinstance(spec, FullAttentionSpec):
                if owned_blocks:
                    held = len(owned_blocks)
                elif g < len(pinned_full):
                    held = pinned_full[g]
                elif local and g < len(local):
                    held = sum(block.ref_cnt > 0 for block in local[g] if not block.is_null)
                else:
                    held = 0
                base += max(0, pages - held)
            elif isinstance(spec, SlidingWindowSpec):
                held = 0
                if owned_blocks:
                    for idx in range(len(owned_blocks) - 1, -1, -1):
                        blk = owned_blocks[idx]
                        if blk.is_null:
                            break
                        if claimed_sparse is None:
                            held += 1
                        else:
                            bid = blk.block_id
                            if bid not in claimed_sparse:
                                held += 1
                                claimed_sparse.add(bid)
                window = spec.sliding_window - 1 + spec.extra_retained_tokens
                steady = min(pages, cdiv(window + 2, layout.block_size) + 1)
                transient = min(
                    pages, cdiv(window + min(self.max_in_flight_tokens, remaining + 2), layout.block_size) + 1
                )
                base += max(0, steady - held)
                extra.append(max(0, transient - max(steady, held)) if remaining else 0)
            else:
                if owned_blocks:
                    if claimed_sparse is not None:
                        held = 0
                        for blk in owned_blocks:
                            if not blk.is_null and blk.block_id not in claimed_sparse:
                                held += 1
                                claimed_sparse.add(blk.block_id)
                    else:
                        held = sum(1 for blk in owned_blocks if not blk.is_null)
                else:
                    held = 0
                base += max(0, min(pages, next(mamba)) - held)
        return Continuation(base, tuple(extra), int(remaining > 0))
