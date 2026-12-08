# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""Native-order physical capacity gates and outstanding KV commitments."""

from dataclasses import dataclass

from vllm.utils.math_utils import cdiv
from vllm.v1.kv_cache_interface import FullAttentionSpec, SlidingWindowSpec

from agentinfer.agentcache.mori.engine.hybrid_kv.occupancy import HybridOccupancy
from agentinfer.scheduling.mori.config import MoriHybridKVLayout


@dataclass(frozen=True, slots=True)
class Continuation:
    """Unbacked slots, excluding the union already charged by the native pool."""

    base: int
    swa_extra: tuple[int, ...]
    prefilling: int


@dataclass(frozen=True, slots=True)
class HybridKVAdmissionBudget:
    layout: MoriHybridKVLayout
    occupancy: HybridOccupancy
    max_in_flight_tokens: int = 0

    @property
    def soft_bundles(self):
        return getattr(self.occupancy, "soft_bundles", False)

    @staticmethod
    def fits(demand, watermark, reserved, free):
        return demand + watermark + reserved <= free

    @classmethod
    def admits(cls, *, isl, step, watermark, isl_reserved, step_reserved, before, after):
        return cls.fits(isl, watermark, isl_reserved, before) and cls.fits(step, watermark, step_reserved, after)

    def hit_bundle(self, pages):
        return self.layout.hbm_hit_bundle_blocks(pages * self.layout.block_size)

    def combine(self, quotes):
        extra = [0] * len(self.layout.swa_window_blocks)
        base = prefilling = 0
        for quote in quotes:
            base += quote.base
            prefilling += quote.prefilling
            for g, blocks in enumerate(quote.swa_extra):
                extra[g] += blocks
        return Continuation(base, tuple(extra), prefilling)

    def blocks(self, quote):
        limit = self.layout.sequence_blocks(self.max_in_flight_tokens) + quote.prefilling
        return quote.base + sum(min(limit, demand) for demand in quote.swa_extra)

    def aggregate(self, quotes):
        return self.blocks(self.combine(quotes))

    def continuation(self, request, cache, *, local=(), matched=0, computed=None, claimed_sparse=None):
        layout = self.layout
        horizon = min(cache.max_model_len, request.num_prompt_tokens + (request.max_tokens or 0))
        pages = layout.sequence_blocks(max(horizon, min(cache.max_model_len, request.num_tokens)))
        if computed is None:
            computed = max(matched, request.num_computed_tokens - getattr(request, "num_in_flight_tokens", 0))
        remaining = max(0, request.num_prompt_tokens - computed)
        own = self.occupancy.child_groups(request.request_id)
        dedup_sparse = claimed_sparse is not None and self.occupancy.shared_sparse_refs
        base = 0
        extra = []
        mamba = iter(layout.mamba_active_blocks)
        for g, group in enumerate(cache.kv_cache_config.kv_cache_groups):
            spec = group.kv_cache_spec
            held = len(own[g]) if own else 0
            if held and dedup_sparse and not isinstance(spec, FullAttentionSpec):
                # Sparse working sets can diverge even when their current rows overlap.
                held = len(own[g] - claimed_sparse)
                claimed_sparse.update(own[g])
            if isinstance(spec, FullAttentionSpec):
                if not held and local:
                    # Refcount-zero cache hits still consume a free slot when adopted.
                    held = sum(block.ref_cnt > 0 for block in local[g] if not block.is_null)
                base += max(0, pages - held)
            elif isinstance(spec, SlidingWindowSpec):
                window = spec.sliding_window - 1 + spec.extra_retained_tokens
                steady = min(pages, cdiv(window + 2, layout.block_size) + 1)
                transient = min(
                    pages, cdiv(window + min(self.max_in_flight_tokens, remaining + 2), layout.block_size) + 1
                )
                base += max(0, steady - held)
                extra.append(max(0, transient - max(steady, held)) if remaining else 0)
            else:
                base += max(0, min(pages, next(mamba)) - held)
        return Continuation(base, tuple(extra), int(remaining > 0))

    def request_reserve(self, request, cache, *, local=None, protected_claims=None, settled_bundles=None):
        """Reserve the child's unmaterialized lifetime, crediting shared Full and exclusive sparse hits."""
        if self.soft_bundles:
            matched = 0
            if local is None and not request.num_computed_tokens and not request.skip_reading_prefix_cache:
                local, matched, _ = cache.coordinator.find_longest_cache_hit(
                    request.block_hashes, request.num_tokens - 1
                )
            return self.blocks(self.continuation(request, cache, local=local or (), matched=matched))
        layout = self.layout
        limit = min(cache.max_model_len, request.num_prompt_tokens + (request.max_tokens or 0))
        pages = layout.sequence_blocks(max(limit, request.num_tokens))
        if local is None and not request.num_computed_tokens and not request.skip_reading_prefix_cache:
            local, _, _ = cache.coordinator.find_longest_cache_hit(request.block_hashes, request.num_tokens - 1)
        own = self.occupancy.child_groups(request.request_id)
        protected = self.occupancy.protected_bundle_keys() if settled_bundles is None else settled_bundles
        if protected_claims is None:
            protected_claims = set()
        # Layout bounds are by type, while native group order is independent.
        full = iter([pages] * layout.full_groups)
        swa = iter(layout.swa_window_blocks)
        mamba = iter(layout.mamba_active_blocks)
        demand = 0
        for g, group in enumerate(cache.kv_cache_config.kv_cache_groups):
            spec = group.kv_cache_spec
            is_full = isinstance(spec, FullAttentionSpec)
            bound = next(full if is_full else swa if isinstance(spec, SlidingWindowSpec) else mamba)
            held = own[g] if own else ()
            credits = len(held)
            if not held and local:
                hits = {
                    self.occupancy.key_for(cache.block_pool, block.block_id): block
                    for block in local[g]
                    if not block.is_null
                }
                if is_full and settled_bundles is None:
                    # A bundle lease also increments native ref_cnt. Only a
                    # resident row makes an overlapping lease shareable.
                    pinned = {
                        key
                        for key, block in hits.items()
                        if block.ref_cnt > 0 and (key not in protected or self.occupancy.has_resident_row(key))
                    }
                    credits += len(pinned)
                    for key in pinned:
                        del hits[key]
                for key in hits:
                    if credits >= min(pages, bound):
                        break
                    if (
                        key in protected
                        and key not in protected_claims
                        and (settled_bundles is not None or is_full or not self.occupancy.has_resident_row(key))
                    ):
                        protected_claims.add(key)
                        credits += 1
            demand += max(0, min(pages, bound) - credits)
        return demand
