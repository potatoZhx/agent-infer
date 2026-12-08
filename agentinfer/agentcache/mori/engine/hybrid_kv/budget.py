# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""Native-order physical capacity gates and outstanding KV commitments."""

from dataclasses import dataclass

from vllm.v1.kv_cache_interface import FullAttentionSpec, SlidingWindowSpec

from agentinfer.agentcache.mori.engine.hybrid_kv.occupancy import HybridOccupancy
from agentinfer.scheduling.mori.config import MoriHybridKVLayout


@dataclass(frozen=True, slots=True)
class HybridKVAdmissionBudget:
    layout: MoriHybridKVLayout
    occupancy: HybridOccupancy

    @staticmethod
    def fits(demand, watermark, reserved, free):
        return demand + watermark + reserved <= free

    @classmethod
    def admits(cls, *, isl, step, watermark, isl_reserved, step_reserved, before, after):
        return cls.fits(isl, watermark, isl_reserved, before) and cls.fits(step, watermark, step_reserved, after)

    def hit_bundle(self, pages):
        return self.layout.hbm_hit_bundle_blocks(pages * self.layout.block_size)

    def request_reserve(self, request, cache, *, local=None, protected_claims=None, settled_bundles=None):
        """Reserve the child's unmaterialized lifetime, crediting shared Full and exclusive sparse hits."""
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
