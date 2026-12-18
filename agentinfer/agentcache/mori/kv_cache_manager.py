# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""Scheduler-side vLLM overrides for MORI cache placement."""

from __future__ import annotations

from bisect import bisect_left
from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass
from operator import itemgetter
from typing import TYPE_CHECKING

from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_utils import KVCacheBlock, make_block_hash_with_group_id
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import get_mamba_prefill_checkpoint_position
from vllm.v1.request import Request, RequestStatus

from agentinfer.agentcache.mori.block_pool import MoriBlockPool
from agentinfer.agentcache.mori.hiradix import HiRadix, HybridPrefix, HybridRadix
from agentinfer.agentcache.mori.programs import request_program

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig

    from agentinfer.agentcache.mori.connector import MoriCPUOffloadConnector

logger = init_logger("vllm.agentinfer.mori.kv_cache_manager")


@dataclass(slots=True)
class HybridOffer:
    prefix: HybridPrefix
    native: KVCacheBlocks
    local: int
    boundary: int
    mixed: tuple[list[KVCacheBlock], ...] | None
    epoch: int

    @property
    def total(self):
        return self.prefix.T if self.mixed is not None else self.local

    @property
    def device_tables(self):
        return self.native.blocks if self.mixed is None else self.mixed


class ResidentPins:
    """Incremental device ownership. An unscoped pin is an external fence.

    Repeated references by one resident (e.g. an SWA lease) are released
    together. Only blocks actually shared between residents need a last-owner
    check. A deferred free immediately becomes an external fence.
    """

    def __init__(self, pool, counts):
        self.pool = pool
        self.counts = counts
        self.active = None
        self.owners = {}
        self._singletons = {}
        self.shared = {}
        self.contested = {}
        self.blocked = {}

    def _refresh(self, bid, refs, owners):
        external = len(owners) < refs
        for rid in owners:
            if refs >= 2:
                self.shared[rid].add(bid)
            else:
                self.shared[rid].discard(bid)
            if external:
                self.blocked[rid].add(bid)
            else:
                self.blocked[rid].discard(bid)
            if not external and self.counts[rid][bid] != refs:
                self.contested[rid].add(bid)
            else:
                self.contested[rid].discard(bid)

    def add(self, block):
        bid, refs, rid = block.block_id, block.ref_cnt, self.active
        if refs == 2:
            self.pool.multi_ref.add(bid)
        if rid is not None:
            if rid not in self.counts:
                self._singletons[rid] = (rid,)
                self.counts[rid] = {}
                self.shared[rid] = set()
                self.contested[rid] = set()
                self.blocked[rid] = set()
            counts = self.counts[rid]
            counts[bid] = counts.get(bid, 0) + 1
            # Thousands of newly attached prefix blocks usually have the
            # same single owner. Allocate a mutable list only on sharing.
            owners = self.owners.get(bid)
            if owners is None:
                self.owners[bid] = self._singletons[rid]
            elif isinstance(owners, tuple):
                self.owners[bid] = [owners[0], rid]
            else:
                owners.append(rid)
        if refs > 1 and bid in self.owners:
            self._refresh(bid, refs, self.owners[bid])

    def remove(self, block):
        bid, refs = block.block_id, block.ref_cnt
        if refs == 1:
            self.pool.multi_ref.discard(bid)
        if (rid := self.active) is not None:
            counts = self.counts[rid]
            counts[bid] -= 1
            owners = self.owners[bid]
            if isinstance(owners, tuple):
                del self.owners[bid]
            else:
                owners.remove(rid)
                if not owners:
                    del self.owners[bid]
            if not counts[bid]:
                del counts[bid]
                self.shared[rid].discard(bid)
                self.contested[rid].discard(bid)
                self.blocked[rid].discard(bid)
        if bid in self.owners:
            self._refresh(bid, refs, self.owners[bid])

    def detach(self, rid):
        # The physical pins stay in the pool until the reuse fence fires.
        if (counts := self.counts.pop(rid, None)) is None:
            return
        for bid in counts:
            if bid not in self.shared[rid]:
                del self.owners[bid]
                continue
            remaining = [owner for owner in self.owners[bid] if owner != rid]
            if remaining:
                self.owners[bid] = remaining
                self._refresh(bid, self.pool.blocks[bid].ref_cnt, remaining)
            else:
                del self.owners[bid]
        del self._singletons[rid], self.shared[rid], self.contested[rid], self.blocked[rid]

    def credit(self, rid, hits):
        counts = self.counts.get(rid)
        if not counts:
            return 0, ()
        # Private plus sole-owner multi-pins, less outstanding DMA fences.
        blocked, contested = self.blocked[rid], self.contested[rid]
        if hits:
            contested = contested | ((counts.keys() & hits) - blocked)
        return len(counts) - len(blocked) - len(contested), contested


class MoriKVCacheManager(KVCacheManager):
    hiradix: HiRadix | None = None
    mori_batch_loads = False
    skip_native_cascade_prefix = False
    release_replaced_hiradix_blocks: Callable[[list[KVCacheBlock], int], None] | None = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._radix_depth: dict[str, int] = {}
        self._replayed_prefill_tokens: dict[str, int] = {}
        self._hiradix_block_table_updates: set[str] = set()
        self._unpublished_batch_loads: set[str] = set()
        self._eviction_stores: dict[str, tuple[int, ...]] = {}
        self._observed_allocation: tuple[str, int] | None = None
        self._native_capacity_check = None
        self._hybrid_offers = OrderedDict()
        self._hybrid_checkpoint_retries: set[str] = set()
        self.hybrid_admission_quote = None
        self._resident_block_counts: dict[str, dict[int, int]] = {}
        self._swa_leases = {}
        self._swa_milestones = {}
        self._swa_retirement = []

    def bind_hiradix(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        connector: MoriCPUOffloadConnector,
        *,
        page_size: int,
        dense: bool,
        use_v2_model_runner: bool,
        share_issued_loads: bool,
        release_replaced: Callable[[list[KVCacheBlock], int], None],
    ) -> None:
        """Build the sole HiRadix and connect it to native pools and transfers."""
        if self.hiradix is not None:
            raise RuntimeError("MORI KV manager can bind only one HiRadix")
        gpu = self.block_pool
        if not isinstance(gpu, MoriBlockPool):
            raise RuntimeError("MORI HiRadix requires its own GPU block pool")
        tree = HiRadix.with_controller(
            gpu, page_size, vllm_config, kv_cache_config, connector.cpu_capacity_per_rank, gpu.hash_block_size
        )
        self.hiradix = tree
        controller = tree.cache_controller
        assert controller is not None
        try:
            if controller._lazy_mode or not controller._mori_cpu_backend:
                raise ValueError("MORI HiRadix requires non-lazy CPU copies")
            if dense:
                gpu.bind_hiradix_index(tree.device, authoritative=True)
                tree.host.pool.bind_hiradix_index(tree.host, authoritative=True)
                self._install_hiradix_capacity_check()
            else:
                from agentinfer.agentcache.mori.vllm_compat import _require_kv_layout

                _require_kv_layout(vllm_config, kv_cache_config)
                tree.hybrid = HybridRadix(tree, self.coordinator.single_type_managers, gpu.hash_block_size)
                self._guard_short_swa_windows(tree.hybrid)
                for tier in tree.hybrid.indexes:
                    tier.pool.bind_hybrid_index(tier)
                controller.bind_hybrid(tree.hybrid, connector.slot_bytes, connector.writeback_bytes, self.hybrid_offer)
                self._install_hiradix_capacity_check()
            # MRV2 consumes native block-table updates before attention.
            self.skip_native_cascade_prefix = use_v2_model_runner
            if dense and use_v2_model_runner and not gpu.enable_kv_cache_events:
                self.release_replaced_hiradix_blocks = release_replaced
            if dense and connector.mori_batch_loads:
                controller.mori_batch_loads = self.mori_batch_loads = True
                if not gpu.enable_kv_cache_events and not controller.enable_kv_cache_events:
                    tree.share_batch_loads = True
                    tree.share_issued_loads = share_issued_loads
                    controller.publish_batch_load = self.publish_batch_load
            connector.bind_controller(controller)
        except BaseException:
            self.close_hiradix(connector)
            raise

    def close_hiradix(self, connector: MoriCPUOffloadConnector) -> None:
        tree = self.hiradix
        if tree is None:
            return
        controller = tree.cache_controller
        try:
            tree.close_transfers()
        finally:
            if tree.hybrid is not None:
                for tier in tree.hybrid.indexes:
                    tier.pool.unbind_hybrid_index(tier)
            tree.device.pool.unbind_hiradix_index(tree.device)
            tree.host.pool.unbind_hiradix_index(tree.host)
            if self._native_capacity_check is not None:
                self.coordinator.get_num_blocks_to_allocate = self._native_capacity_check
                self._native_capacity_check = None
            self.mori_batch_loads = False
            self.skip_native_cascade_prefix = False
            self.release_replaced_hiradix_blocks = None
            self._observed_allocation = None
            self._eviction_stores.clear()
            self._hybrid_offers.clear()
            self._hybrid_checkpoint_retries.clear()
            for manager, retire in self._swa_retirement:
                manager.remove_skipped_blocks = retire
            self._swa_retirement.clear()
            for rid in tuple(self._swa_leases):
                self._release_swa_lease(rid)
            self._swa_milestones.clear()
            self._resident_block_counts.clear()
            self.block_pool.resident_pins = None
            self.block_pool.multi_ref.clear()
            self._radix_depth.clear()
            self._replayed_prefill_tokens.clear()
            self._hiradix_block_table_updates.clear()
            self._unpublished_batch_loads.clear()
            self.hiradix = None
            if controller is not None:
                connector.unbind_controller(controller)

    def _install_hiradix_capacity_check(self) -> None:
        """Observe the native capacity check before it touches prefix hits or allocates."""
        original = self.coordinator.get_num_blocks_to_allocate

        def check_capacity(*args, **kwargs):
            count = original(*args, **kwargs)
            allocation = self._observed_allocation
            if allocation is not None and not kwargs.get("apply_admission_cap"):
                request_id, reserved = allocation
                hybrid = self.hiradix.hybrid
                if hybrid is not None:
                    pool = self.block_pool
                    if count:
                        hot, free = pool.hybrid_protected, pool.get_num_free_blocks()
                        if count + reserved > free:
                            return count
                        hits = frozenset(
                            b.block_id
                            for group in kwargs["new_computed_blocks"]
                            for b in group
                            if b is not None and b.pool is pool and not b.is_null and not b.ref_cnt
                        )
                        protected = hybrid.hot_ready_count(self.hiradix.v8, hot) if hot else 0
                        if count + reserved + protected - len(hits & hot & hybrid.ready[0]) > free:
                            return free + 1
                        if pool.hybrid_tier_index.prepared is None and not self._prepare_hybrid(
                            max(0, count - len(hits)), hits
                        ):
                            return free + 1
                elif self._preserve_evictions(request_id, count, kwargs["new_computed_blocks"], reserved):
                    return self.block_pool.get_num_free_blocks() + 1
            return count

        self._native_capacity_check = original
        self.coordinator.get_num_blocks_to_allocate = check_capacity

    def offer_spans(self, offer):
        """The SWA head is null padding. Iterate only the physical suffix."""
        hybrid = self.hiradix.hybrid
        tables = offer.device_tables
        if hybrid.joint is None or hybrid.mamba:
            return tables
        return tuple(group[-hybrid.windows[g] :] if g in hybrid.windows else group for g, group in enumerate(tables))

    def immediate_slots(self, request, tokens, lookahead, offer=None):
        return sum(self.immediate_groups(request, tokens, lookahead, offer))

    def immediate_groups(self, request, tokens, lookahead, offer=None):
        """Mirror the native count, including CoW, without installing a Mamba checkpoint."""
        hybrid = self.hiradix.hybrid
        rid = request.request_id
        if offer is not None and offer.mixed is not None:
            # The restore transaction attaches a fresh destination per external page.
            return [
                sum(not b.is_null and (b.pool is not self.block_pool or not b.ref_cnt) for b in group)
                for group in self.offer_spans(offer)
            ]
        hits = offer.native.blocks if offer else self.empty_kv_cache_blocks.blocks
        start = request.num_computed_tokens + (offer.local if offer else 0)
        end = start + tokens
        # vLLM's align manager writes _checkpoints and materializes empty tables
        # even on a sizing query. Restore both maps on all exits.
        snapshots = [
            (m, m._checkpoints.get(rid), rid in m.req_to_blocks) for m in hybrid.managers if hasattr(m, "_checkpoints")
        ]
        try:
            prefill_end = (
                max(request.num_prompt_tokens, request.num_tokens - 1)
                if self.coordinator.retention_interval == 0
                else 0
            )
            return [
                m.get_num_blocks_to_allocate(
                    rid, min(self.max_model_len, end + lookahead), group, start, start, end, prefill_end=prefill_end
                )
                for m, group in zip(hybrid.managers, hits, strict=True)
            ]
        finally:
            for manager, checkpoint, attached in snapshots:
                if checkpoint is None:
                    manager._checkpoints.pop(rid, None)
                else:
                    manager._checkpoints[rid] = checkpoint
                if not attached:
                    manager.req_to_blocks.pop(rid, None)

    def prefix_growth(self, request, prefix, tokens, lookahead):
        """New slots beyond an aligned local prefix, before any re-pins."""
        hybrid = self.hiradix.hybrid
        rid = request.request_id
        start = prefix.L
        end = start + tokens
        stop = min(self.max_model_len, end + lookahead)
        growth = []
        for g, manager in enumerate(hybrid.managers):
            size = manager.block_size
            if not hybrid.mamba or g == hybrid.full_group:
                growth.append(cdiv(stop, size) - start // size)
                continue
            # Aligned Mamba attaches the final checkpoint only. Query the
            # native checkpoint rule without allocating the preceding holes.
            if start:
                state = prefix.local.sparse_deps[g, start // size - 1][0]
                if state.block_hash in manager.cached_blocks_this_step:
                    return None
            pos = get_mamba_prefill_checkpoint_position(end, hybrid.hash_size, manager.drop_eagle_checkpoint_block)
            prefill_end = (
                max(request.num_prompt_tokens, request.num_tokens - 1)
                if self.coordinator.retention_interval == 0
                else 0
            )
            exists = rid in manager.req_to_blocks
            try:
                checkpoint = pos > 0 and manager._needs_internal_checkpoint(rid, start, end, pos, prefill_end)
            finally:
                if not exists:
                    manager.req_to_blocks.pop(rid, None)
            speculative = manager.num_speculative_blocks
            growth.append(min(cdiv(end, size) - start // size, 1 + int(checkpoint)) + speculative)
        return growth

    def hybrid_occupancy(self, rid):
        """Distinct resident pages per group, including leases detached by SWA retirement."""
        hybrid = self.hiradix.hybrid
        counts = []
        for g, manager in enumerate(hybrid.managers):
            table = manager.req_to_blocks.get(rid, ())
            if g == hybrid.full_group:
                counts.append(len(table))
            elif hybrid.mamba:
                counts.append(sum(not b.is_null for b in table))
            else:
                first = bisect_left(table, True, key=lambda b: not b.is_null)
                counts.append(len(table) - first + self.swa_detached_blocks(rid, g, table, first_live=first))
        return counts

    def enable_resident_tracking(self):
        pool = self.block_pool
        pool.resident_pins = ResidentPins(pool, self._resident_block_counts)

    def resident_credit(self, rid, hits=frozenset()):
        return self.block_pool.resident_pins.credit(rid, hits)

    def _resident_allocate(self, request, *args, **kwargs):
        pins = self.block_pool.resident_pins
        if pins is None:
            return super().allocate_slots(request, *args, **kwargs)
        pins.active = request.request_id
        try:
            return super().allocate_slots(request, *args, **kwargs)
        finally:
            pins.active = None

    def remove_skipped_blocks(self, request_id, processed_computed_tokens, num_prompt_tokens=None):
        # Remote-load completion also retires slots outside allocate_slots.
        pins = self.block_pool.resident_pins
        if pins is not None:
            pins.active = request_id
        try:
            super().remove_skipped_blocks(request_id, processed_computed_tokens, num_prompt_tokens)
        finally:
            if pins is not None:
                pins.active = None

    def _update_lease(self, rid, *, release=(), acquire=()):
        pool = self.block_pool
        pins = pool.resident_pins
        if pins is not None:
            pins.active = rid
        try:
            if release:
                pool.free_blocks(release)
            if acquire:
                pool.touch(acquire)
        finally:
            if pins is not None:
                pins.active = None

    def hybrid_releasable(self, rid):
        """Include duplicate lease references, excluding DMA-only pins from owner credits."""
        pages = {}
        for manager in self.hiradix.hybrid.managers:
            for b in manager.req_to_blocks.get(rid, ()):
                if not b.is_null:
                    pages[b.block_id] = pages.get(b.block_id, 0) + 1
        for lease in self._swa_leases.get(rid, {}).values():
            for _, b in lease:
                pages[b.block_id] = pages.get(b.block_id, 0) + 1
        return pages

    def completion_peak(self, request, frontier, *, chunk, overlap, matched=0):
        """Peak live slots, not a second reservation of already allocated slots."""
        hybrid = self.hiradix.hybrid
        start = max(request.num_computed_tokens, matched)
        remaining = max(0, request.num_tokens - start)
        peaks = []
        for g, manager in enumerate(hybrid.managers):
            size = manager.block_size
            end = cdiv(frontier, size)
            if g == hybrid.full_group:
                peaks.append(end)
            elif hybrid.mamba:
                peaks.append(min(end, 3 if overlap else 2))
            else:
                # The band can lag retirement by at most flush-1. One partial
                # tail and up to two adjacent chunks may coexist across a fence.
                leases = self._swa_leases.get(request.request_id, {}).get(g, ())
                band = max(len(leases), hybrid.bands[g] + 3)
                live = band + 1
                in_flight = request.num_in_flight_tokens if overlap else 0
                transient = min(remaining, chunk * (1 + int(overlap)))
                if in_flight:
                    transient = max(transient, in_flight + min(remaining, chunk))
                window = band + cdiv(transient + start % size, size)
                peaks.append(min(end, max(live, window)))
        return peaks

    def _prepare_hybrid(self, count, repins=frozenset()):
        if not count:
            return True
        hybrid = self.hiradix.hybrid
        policy, credit = self.hybrid_admission_quote or (None, None)
        plan = hybrid.plan_eviction(
            0,
            count,
            protected=self.block_pool.hybrid_protected,
            policy=policy,
            repins=repins,
            max_price=credit,
            max_priority=4 if credit is not None else None,
        )
        if plan is None or (credit is not None and credit <= plan.price):
            return False
        hybrid.prepare(plan)
        return True

    def get_computed_blocks(self, request: Request) -> tuple[KVCacheBlocks, int, int]:
        tree = self.hiradix
        if tree is None:
            return super().get_computed_blocks(request)
        if not self.prefix_cache_lookup_enabled(request):
            return self.empty_kv_cache_blocks, 0, 0
        if tree.hybrid is not None:
            offer = self.hybrid_offer(request)
            return offer.native, offer.local, offer.boundary
        device, _ = tree.match_for_native_admission(request)
        matched = len(device) * tree.page_size
        return KVCacheBlocks((device,)), matched, 0

    def get_num_common_prefix_blocks(self, running_request_id: str) -> list[int]:
        if self.skip_native_cascade_prefix:
            return [0] * len(self.coordinator.single_type_managers)
        return super().get_num_common_prefix_blocks(running_request_id)

    def _indexed_swa(self, request, prefix):
        """A matched hash path has exactly one native table in this layout."""
        hybrid = self.hiradix.hybrid
        if (
            hybrid.joint is None
            or hybrid.mamba
            or not self.prefix_cache_lookup_enabled(request)
            or self.enable_kv_cache_events
            or not prefix.path
            or hybrid.stride != 1
            or request.request_id in hybrid.restore_mismatches
            or any(hybrid.replicas)
            or any(index.invalid for index in hybrid.indexes)
            or any(group.use_eagle for group in self.coordinator.attention_groups)
        ):
            return False
        end = max(prefix.T, prefix.full_boundary) // hybrid.hash_size
        if not end or end > len(request.block_hashes):
            return False
        for node in prefix.path:
            stop = min(node.end, end)
            if any(node.aliased_count) or node.keys[: stop - node.start] != request.block_hashes[node.start : stop]:
                return False
            if stop == end:
                return True
        return False

    def _valid_mixed_tables(self, request, prefix, tables):
        hybrid, pool, host = self.hiradix.hybrid, self.block_pool, self.hiradix.host.pool
        # Only canonical, same-revision contiguous tables qualify. Untrusted
        # inputs and divergent copies are validated block by block below.
        cached = hybrid.cache.get(request.request_id)
        if (
            cached
            and cached[0] == hybrid.revision
            and cached[3] is prefix
            and prefix.T > prefix.L
            and self._indexed_swa(request, prefix)
            and tables == hybrid._swa_tables(prefix, mixed=True, omit_nulls=False)
        ):
            return True
        has_host = False
        for g, group in enumerate(tables):
            manager = hybrid.managers[g]
            n = cdiv(prefix.T, manager.block_size)
            if g in hybrid.windows:
                start = max(0, n - hybrid.windows[g])
            else:
                start = manager.get_num_skipped_tokens(prefix.T) // manager.block_size
            if len(group) != n:
                return False
            for i, block in enumerate(group):
                if block is None or block.is_null != (i < start):
                    return False
                if block.is_null:
                    continue
                key, tokens = hybrid.block_key(request.block_hashes, g, i)
                if block.pool not in (pool, host) or block.block_hash != key or block.block_hash_num_tokens != tokens:
                    return False
                has_host |= block.pool is host
        return has_host

    def hybrid_offer(self, request):
        hybrid = self.hiradix.hybrid
        prefix = hybrid.lookup(request)
        rid, revision = request.request_id, hybrid.revision
        disabled = rid in hybrid.restore_disabled
        cached = self._hybrid_offers.get(rid)
        if cached is not None:
            offer, was_disabled = cached
            if offer.prefix is prefix and offer.epoch == revision and was_disabled == disabled:
                self._hybrid_offers.move_to_end(rid)
                return offer

        if self._indexed_swa(request, prefix):
            local = hybrid._swa_tables(prefix, mixed=False, omit_nulls=False)
            native = self.create_kv_cache_blocks(local)
            tokens = prefix.L
            boundary = prefix.full_boundary if prefix.full_boundary > tokens else 0
        else:
            native, tokens, boundary = super().get_computed_blocks(request)
        if revision != hybrid.revision:
            return HybridOffer(prefix, native, tokens, boundary, None, revision)
        local = hybrid.tables(prefix)
        # Matching block tables can skip the identity checks for divergent replicas.
        if tokens != prefix.L or any(
            len(found) != len(expected)
            or found != expected
            and any(
                a is None
                or a.is_null != b.is_null
                or a.block_hash != b.block_hash
                or a.block_hash_num_tokens != b.block_hash_num_tokens
                for a, b in zip(found, expected, strict=True)
            )
            for found, expected in zip(local, native.blocks, strict=True)
        ):
            hybrid.restore_mismatches[rid] = revision
        else:
            hybrid.restore_mismatches.pop(rid, None)
        mixed = None
        if hybrid.can_restore(request, prefix):
            tables = hybrid.tables(prefix, mixed=True)
            if self._valid_mixed_tables(request, prefix, tables):
                mixed = tables
            else:
                hybrid.restore_mismatches[rid] = revision
        offer = HybridOffer(prefix, native, tokens, boundary, mixed, revision)
        self._hybrid_offers[rid] = offer, disabled
        self._hybrid_offers.move_to_end(rid)
        if len(self._hybrid_offers) > 256:
            self._hybrid_offers.popitem(last=False)
        return offer

    def _allocate_hybrid_restore(self, request, offer, kwargs):
        tree, rid = self.hiradix, request.request_id
        hybrid = tree.hybrid
        controller = tree.cache_controller
        pool, host = self.block_pool, tree.host.pool
        tables = offer.mixed
        if (
            tables is None
            or offer.epoch != hybrid.revision
            or request.num_computed_tokens
            or rid in controller._reqs_to_load
            or rid in controller._abandoned_reqs_to_load
            or any(manager.req_to_blocks.get(rid) for manager in hybrid.managers)
            or kwargs.get("num_new_computed_tokens", 0) != offer.local
            or kwargs["num_external_computed_tokens"] != offer.total - offer.local
            or not hybrid.can_restore(request, offer.prefix)
        ):
            return None
        spans = self.offer_spans(offer)
        sources = [
            (g, i, b, b.block_hash)
            for g, group in enumerate(spans)
            for i, b in enumerate(group, len(tables[g]) - len(group))
            if b.pool is host
        ]
        host_pages = [source for _, _, source, _ in sources]
        local_pages = [b for group in spans for b in group if not b.is_null and b.pool is pool]
        watermark = self.watermark_blocks if kwargs.get("has_scheduled_reqs") else 0
        reserved = kwargs.get("reserved_blocks", 0)
        preserved = (pool.hybrid_protected & hybrid.ready[0]) - {b.block_id for b in local_pages}
        issue = len(host_pages) + sum(b.ref_cnt == 0 for b in local_pages) + reserved + watermark + len(preserved)
        if issue > pool.get_num_free_blocks():
            return None
        repins = frozenset(b.block_id for b in local_pages if not b.ref_cnt)
        host_protection = host.hybrid_protected
        host.hybrid_protected = host_protection.union(b.block_id for b in host_pages)
        destinations = []
        host_refs = [(block, block.ref_cnt) for block in host_pages]
        local_refs = [(block, block.ref_cnt) for block in local_pages]
        new_id_counts = [len(manager.new_block_ids) for manager in hybrid.managers]
        committed = False
        try:
            if not self._prepare_hybrid(len(host_pages), repins):
                return None
            host.touch(host_pages)
            pool.touch(local_pages)
            destinations = pool.get_new_blocks(len(host_pages))
            computed = tuple(group.copy() for group in tables)
            for (g, i, _, _), target in zip(sources, destinations, strict=True):
                computed[g][i] = target
            self._observed_allocation = rid, reserved + watermark
            result = self._resident_allocate(
                request,
                0,
                num_new_computed_tokens=offer.total,
                new_computed_blocks=KVCacheBlocks(computed),
                delay_cache_blocks=True,
                full_sequence_must_fit=kwargs.get("full_sequence_must_fit", False),
                reserved_blocks=reserved,
                has_scheduled_reqs=kwargs.get("has_scheduled_reqs", True),
            )
            if result is None:
                return None
            grouped = self.get_blocks(rid).blocks
            for (g, i, source, key), target in zip(sources, destinations, strict=True):
                if (
                    i >= len(grouped[g])
                    or grouped[g][i] is not target
                    or source.block_hash != key
                    or source.block_hash_num_tokens != (i + 1) * hybrid.managers[g].block_size
                ):
                    raise RuntimeError(
                        "MORI hybrid restore attached a different (group, position, destination, source)"
                    )
            controller.bind_hybrid_load(request, destinations, host_pages)
            committed = True
            return result
        finally:
            host.hybrid_protected = host_protection
            pool.hybrid_tier_index.clear()
            self._observed_allocation = None
            try:
                if not committed:
                    for manager, count in zip(hybrid.managers, new_id_counts, strict=True):
                        del manager.new_block_ids[count:]
                    if rid in controller._reqs_to_load:
                        controller._cleanup_load_request(rid)
                    else:
                        pool.free_blocks(reversed(destinations))
                        host.free_blocks(block for block, refs in reversed(host_refs) if block.ref_cnt > refs)
                    if pool.resident_pins is not None:
                        pool.resident_pins.detach(rid)
                    super().free(request)
            finally:
                pool.free_blocks(block for block, refs in reversed(local_refs) if block.ref_cnt > refs)

    def _swa_block(self, request, tables, group, i):
        hybrid = self.hiradix.hybrid
        key, tokens = hybrid.block_key(request.block_hashes, group, i)
        block = tables[group][i] if i < len(tables[group]) else self.block_pool.null_block
        if block.block_hash == key and block.block_hash_num_tokens == tokens:
            return block
        return self.block_pool.get_exact_cached_block(
            request.block_hashes[tokens // hybrid.hash_size - 1], group, tokens
        )

    def _release_swa_lease(self, rid):
        if (leases := self._swa_leases.pop(rid, None)) is not None:
            self._update_lease(rid, release=(block for lease in leases.values() for _, block in lease))

    def swa_detached_blocks(self, rid, group, table, *, first_live=None):
        leases = self._swa_leases.get(rid)
        if leases is None or not (lease := leases[group]):
            return 0
        # Native SWA retirement replaces a leading range with null blocks.
        # Lease positions may have gaps, but are always ordered.
        if first_live is None:
            first_live = bisect_left(table, True, key=lambda block: not block.is_null)
        detached = bisect_left(lease, first_live, key=itemgetter(0))
        if lease[-1][0] >= len(table):
            detached += len(lease) - bisect_left(lease, len(table), key=itemgetter(0))
        return detached

    def _guard_short_swa_windows(self, hybrid):
        stride = self.hiradix.page_size
        for g, window in hybrid.windows.items():
            if window * stride == hybrid.decode_confirm_stride:
                continue
            manager = hybrid.managers[g]
            retire = manager.remove_skipped_blocks
            # A shorter group can retire private blocks before the longest
            # window's confirmation boundary. Keep those slots until hashed.
            retain = manager.sliding_window + stride - 2

            def retire_confirmed(
                request_id, processed_computed_tokens, num_prompt_tokens=None, *, retire=retire, retain=retain
            ):
                confirmed = hybrid.confirmed.get(request_id, 0)
                retire(request_id, min(processed_computed_tokens, confirmed + retain), num_prompt_tokens)

            self._swa_retirement.append((manager, retire))
            manager.remove_skipped_blocks = retire_confirmed

    def _swa_publish_entries(self, request, tables, start, end, spans):
        hybrid = self.hiradix.hybrid
        groups = (*hybrid.full_groups, *hybrid.sparse_groups)
        sparse_floors = {g: end - hybrid.bands[g] for g in hybrid.sparse_groups}
        invalid0 = hybrid.indexes[0].invalid
        n_spans = len(spans)
        s_idx = 0
        cached_idx = -1
        span_arrays = ()
        base_i = 0
        for i in range(start, end):
            while s_idx < n_spans and i >= spans[s_idx][1]:
                s_idx += 1
            in_span = s_idx < n_spans and spans[s_idx][0] <= i
            if in_span and s_idx != cached_idx:
                base_i, _, edge = spans[s_idx]
                span_arrays = tuple(hybrid._arrays(edge, g, 0) for g in groups)
                cached_idx = s_idx
            for g_idx, g in enumerate(groups):
                table = tables[g]
                cand = table[i] if i < len(table) else None
                if cand is None or cand.is_null:
                    if (floor := sparse_floors.get(g)) is not None and i < floor:
                        continue
                elif in_span:
                    if (
                        span_arrays[g_idx][i - base_i] is cand
                        and cand.block_id not in invalid0
                        and cand.block_hash is not None
                    ):
                        continue
                if (block := self._swa_block(request, tables, g, i)) is not None:
                    yield g, i, block

    def _swa_writeback_entries(self, request, tables, u, spans):
        hybrid = self.hiradix.hybrid
        invalid0 = hybrid.indexes[0].invalid
        n_spans = len(spans)
        for g in (*hybrid.sparse_groups, *hybrid.full_groups):
            table = tables[g]
            tlen = len(table)
            s_idx = 0
            for i in range(max(0, u - hybrid.bands.get(g, u)), u):
                while s_idx < n_spans and i >= spans[s_idx][1]:
                    s_idx += 1
                if i < tlen:
                    cand = table[i]
                    if (
                        not cand.is_null
                        and s_idx < n_spans
                        and spans[s_idx][0] <= i
                        and hybrid._arrays(spans[s_idx][2], g, 0)[i - spans[s_idx][0]] is cand
                        and cand.block_id not in invalid0
                        and cand.block_hash is not None
                    ):
                        yield g, i, cand
                        continue
                if (block := self._swa_block(request, tables, g, i)) is not None:
                    yield g, i, block

    def _confirm_swa(self, request, processed, *, restored=False):
        tree, rid = self.hiradix, request.request_id
        hybrid, stride = tree.hybrid, tree.page_size
        endpoint = min(processed, request.num_tokens, len(request.block_hashes) * hybrid.hash_size) // stride * stride
        previous = hybrid.confirmed.get(rid, 0)
        prompt = request.num_prompt_tokens // stride * stride
        program = request_program(request)
        normal_finish = request.status in (RequestStatus.FINISHED_STOPPED, RequestStatus.FINISHED_LENGTH_CAPPED)
        milestones = self._swa_milestones.get(rid, 0)
        need_prompt_tip = program is not None and 0 < prompt <= endpoint and not milestones & 4
        # Keep the early replayable backup and extend it when the full prompt is confirmed.
        replay = (request.num_prompt_tokens - 1) // stride * stride
        backup_prompt = prompt if program is not None and prompt <= endpoint else replay
        at_prompt = (
            not restored
            and 0 < backup_prompt <= endpoint
            and (not milestones & 1 or need_prompt_tip and backup_prompt > replay)
        )
        at_finish = normal_finish and endpoint > 0 and not milestones & 2
        if endpoint <= previous and not (at_prompt or at_finish or need_prompt_tip):
            return
        if (
            not (restored or normal_finish or at_prompt or need_prompt_tip)
            and previous >= prompt
            and endpoint - previous < hybrid.decode_confirm_stride
        ):
            # A full window of committed decode blocks can accumulate before
            # the first unpublished block ages out of native attention.
            if (leases := self._swa_leases.get(rid)) is not None:
                end = endpoint // stride
                for g, lease in leases.items():
                    floor = max(0, end - hybrid.bands[g])
                    if lease and lease[0][0] + (4 if hybrid.joint is not None else 16) <= floor:
                        evict = []
                        while lease and lease[0][0] < floor:
                            evict.append(lease.popleft()[1])
                        self._update_lease(rid, release=evict)
            return

        tables = self.get_blocks(rid).blocks
        start, end = previous // stride, endpoint // stride
        if end > start:
            # Native retention=0 advances the cursor even for masked-out SWA slots.
            # Cache the completed delta directly, before native retirement can null it.
            for g, manager in enumerate(hybrid.managers):
                stop = min(end, len(tables[g]))
                mask = [block.block_hash is None for block in tables[g][start:stop]]
                if mask:
                    self.block_pool.cache_full_blocks(request, tables[g], start, stop, stride, g, block_mask=mask)
                manager.num_cached_block[rid] = max(manager.num_cached_block.get(rid, 0), stop)
            units = endpoint // hybrid.hash_size
            path = hybrid.insert(request.block_hashes, units)
            hstride = hybrid.stride
            spans = [(e.start // hstride, min(e.end, units) // hstride, e) for e in path]
            hybrid.publish_swa(
                request.block_hashes,
                endpoint,
                self._swa_publish_entries(request, tables, start, end, spans),
                program=program,
                path=path,
            )
            hybrid.confirmed[rid] = endpoint

        if need_prompt_tip:
            hybrid.claim_prompt(program, request.block_hashes, prompt)
            milestones |= 4
        controller = tree.cache_controller
        for crossed, bit, boundary in ((at_prompt, 1, backup_prompt), (at_finish, 2, endpoint)):
            if crossed:
                u = boundary // stride
                wb_spans = hybrid.find_path(request.block_hashes, boundary // hybrid.hash_size)
                controller.queue_swa_writeback(
                    request, boundary, self._swa_writeback_entries(request, tables, u, wb_spans)
                )
                milestones |= bit
        if at_prompt or at_finish or need_prompt_tip:
            self._swa_milestones[rid] = milestones

        if end > start and not normal_finish:
            # Keep the divergence band readable after vLLM retires its attention window.
            leases = self._swa_leases.get(rid)
            if leases is None:
                leases = self._swa_leases[rid] = {g: deque() for g in hybrid.sparse_groups}
            to_free, to_touch = [], []
            for g, lease in leases.items():
                floor = max(0, end - hybrid.bands[g])
                while lease and lease[0][0] < floor:
                    _, block = lease.popleft()
                    to_free.append(block)
                first = max(floor, lease[-1][0] + 1 if lease else floor, start if start and not restored else 0)
                for i in range(first, end):
                    if (block := self._swa_block(request, tables, g, i)) is not None:
                        to_touch.append(block)
                        lease.append((i, block))
            self._update_lease(rid, release=to_free, acquire=to_touch)

    def _confirm_hybrid(self, request, processed, *, restored=False):
        tree = self.hiradix
        hybrid = tree.hybrid
        if not hybrid.mamba:
            self._confirm_swa(request, processed, restored=restored)
            return
        stride = tree.page_size
        prompt_endpoint = request.num_prompt_tokens // stride * stride
        endpoint = processed if restored else processed // stride * stride
        rid = request.request_id
        confirmed = hybrid.confirmed.get(rid, 0)
        retries = self._hybrid_checkpoint_retries
        controller = tree.cache_controller
        if endpoint <= confirmed:
            if not restored and endpoint == confirmed == prompt_endpoint and rid in retries:
                prefix = hybrid.probe(request.block_hashes, endpoint)
                if prefix.T != endpoint or controller.queue_hybrid_checkpoint(
                    request, prefix.mixed, hybrid.tables(prefix, mixed=True)
                ):
                    retries.discard(rid)
            return
        if endpoint > len(request.block_hashes) * hybrid.hash_size:
            return
        tables = self.get_blocks(rid).blocks
        exact_finish = processed == endpoint == request.num_tokens and request.status in (
            RequestStatus.FINISHED_STOPPED,
            RequestStatus.FINISHED_LENGTH_CAPPED,
        )
        if not restored and endpoint > prompt_endpoint and not exact_finish:
            # Inspect the recorded identity before native cache_blocks can add
            # a hash. The running state can include tokens past this boundary.
            for g in hybrid.sparse_groups:
                n = endpoint // hybrid.managers[g].block_size
                key, tokens = hybrid.block_key(request.block_hashes, g, n - 1)
                if len(tables[g]) < n or (
                    tables[g][n - 1].block_hash != key or tables[g][n - 1].block_hash_num_tokens != tokens
                ):
                    return
        super().cache_blocks(request, endpoint)
        required = []
        for g, manager in enumerate(hybrid.managers):
            n = endpoint // manager.block_size
            start = 0 if g in hybrid.full_groups else n - 1
            group = tables[g][start:n]
            invalid = self.block_pool.hybrid_tier_index.invalid
            if len(tables[g]) < n or not group or any(block.is_null or block.block_id in invalid for block in group):
                return
            required.append([self.block_pool.null_block] * start + group)
        if (
            not restored
            and endpoint < prompt_endpoint
            and any(not block.is_null and block.block_hash is None for group in required for block in group)
        ):
            return
        if restored or endpoint >= prompt_endpoint:
            for g, group in enumerate(required):
                for i, block in enumerate(group):
                    if not block.is_null and block.block_hash is None:
                        key, tokens = hybrid.block_key(request.block_hashes, g, i)
                        self.block_pool._insert_block_hash(key, block, tokens)
                manager = hybrid.managers[g]
                manager.num_cached_block[rid] = max(manager.num_cached_block.get(rid, 0), len(group))
        cp = hybrid.publish(request, endpoint, required)
        hybrid.confirmed[rid] = endpoint
        hybrid.note_checkpoint(request, cp, prompt=endpoint == prompt_endpoint)
        if endpoint == prompt_endpoint and not restored:
            retries.add(rid)
            if controller.queue_hybrid_checkpoint(request, cp, required):
                retries.discard(rid)

    def finish_hybrid(self, request: Request) -> None:
        hybrid = self.hiradix.hybrid
        processed = request.num_computed_tokens - request.num_in_flight_tokens
        self._confirm_hybrid(request, processed)
        if hybrid.mamba:
            hybrid.finish_turn(request, completed=True)
            hybrid.retry_backups(request, self.hiradix.cache_controller)

    def allocate_slots(self, request: Request, num_new_tokens: int, *args, **kwargs) -> KVCacheBlocks | None:
        if (tree := self.hiradix) is not None and getattr(tree, "hybrid", None) is not None:
            offer = kwargs.pop("hybrid_offer", None)
            if kwargs.get("num_external_computed_tokens"):
                return self._allocate_hybrid_restore(request, offer or self.hybrid_offer(request), kwargs)
            # Only a processed forward can create an executable checkpoint.
            kwargs["delay_cache_blocks"] = True
            reserved = kwargs.get("reserved_blocks", 0)
            if request.status in (RequestStatus.WAITING, RequestStatus.PREEMPTED) and kwargs.get(
                "has_scheduled_reqs", True
            ):
                reserved += self.watermark_blocks
            self._observed_allocation = (request.request_id, reserved)
            try:
                return self._resident_allocate(request, num_new_tokens, *args, **kwargs)
            finally:
                self._observed_allocation = None
                self.block_pool.hybrid_tier_index.clear()
        if (
            self.mori_batch_loads
            and request.status == RequestStatus.RUNNING
            and num_new_tokens == 1
            and not args
            and len(kwargs) == 1
            and kwargs.get("num_lookahead_tokens") == 0
            and self._has_private_decode_slot(request)
        ):
            return self.empty_kv_cache_blocks
        starts_batch_load = False
        borrowed_block = None
        tree = self.hiradix
        if self.mori_batch_loads:
            starts_batch_load = kwargs.get("num_external_computed_tokens", 0) > 0
            hits = kwargs.get("new_computed_blocks")
            assert tree is not None
            if hits is not None and (tree.batch_load_destinations or tree.issued_load_destinations):
                borrowed_block = next(
                    (
                        block.block_id
                        for group in hits.blocks
                        for block in group
                        if tree.shares_load_destination(block.block_id)
                    ),
                    None,
                )
        pending_batch_load = starts_batch_load or borrowed_block is not None
        if pending_batch_load or self.mori_batch_loads and request.request_id in self._unpublished_batch_loads:
            kwargs["delay_cache_blocks"] = True
        waiting = request.status in (RequestStatus.WAITING, RequestStatus.PREEMPTED)
        # vLLM would hash all full pages during allocate_slots, before the
        # decode result. Keep decode-only pages private until retirement.
        replaying = waiting and request.num_output_tokens > 0 and tree is not None
        if (
            not waiting
            and request.num_output_tokens > 0
            and tree is not None
            and request.num_computed_tokens >= self._prefill_token_limit(request)
        ):
            kwargs["delay_cache_blocks"] = True
        if (
            self._native_capacity_check is not None
            and (waiting or request.status == RequestStatus.RUNNING)
            and not args
        ):
            request_id = request.request_id
            reserved = kwargs.get("reserved_blocks", 0)
            if waiting and kwargs.get("has_scheduled_reqs", True):
                reserved += self.watermark_blocks
            self._observed_allocation = (request_id, reserved)
        try:
            blocks = super().allocate_slots(request, num_new_tokens, *args, **kwargs)
        finally:
            self._observed_allocation = None
        if blocks is not None and self.enable_caching:
            if (
                waiting
                and tree is not None
                and not args
                and not request.num_computed_tokens
                and not kwargs.get("num_external_computed_tokens", 0)
                and not pending_batch_load
                and (local_tokens := kwargs.get("num_new_computed_tokens", 0))
                and (hits := kwargs.get("new_computed_blocks")) is not None
                and self.block_pool.hiradix_index is tree.device
                and len(self.coordinator.single_type_managers) == 1
            ):
                (native,) = self.coordinator.single_type_managers
                (local_blocks,) = hits.blocks
                # FullAttentionManager pins and appends whole local hits unchanged.
                # A partial hit can redirect the tail through native copy-on-write.
                if (
                    type(native) is FullAttentionManager
                    and native.block_size == tree.page_size
                    and local_tokens == len(local_blocks) * tree.page_size
                    and native.num_cached_block.get(request.request_id, 0) >= len(local_blocks)
                    and native.req_to_blocks[request.request_id][len(local_blocks) - 1] is local_blocks[-1]
                ):
                    tree.record_attached_hbm_prefix(request.request_id, local_blocks)
            if replaying:
                # SGLang considers already generated tokens part of fill_ids
                # when a retracted request is prefilling again.
                self._replayed_prefill_tokens[request.request_id] = request.num_tokens
            if pending_batch_load:
                self._unpublished_batch_loads.add(request.request_id)
            if borrowed_block is not None:
                assert tree is not None
                if borrowed_block in tree.issued_load_destinations:
                    logger.info_once("MORI borrower reuses H2D pages from the previous forward")
                else:
                    logger.info_once("MORI borrowers share a single H2D transfer within the prefill batch")
            self._eviction_stores.pop(request.request_id, None)
        return blocks

    def _has_private_decode_slot(self, request: Request) -> bool:
        """A single dense decode token can append to its existing private page."""
        request_id = request.request_id
        position = request.num_computed_tokens
        if (
            not request.num_output_tokens
            or position < self._prefill_token_limit(request)
            or position >= self.max_model_len
            or request_id in self._unpublished_batch_loads
            or request_id in self._eviction_stores
        ):
            return False
        (manager,) = self.coordinator.single_type_managers
        if type(manager) is not FullAttentionManager or request_id not in manager.num_cached_block:
            return False
        # Older compatible managers may not expose pending copy-on-write state.
        partial_hits = getattr(manager, "_partial_hit_reqs", None)
        if partial_hits is None or request_id in partial_hits:
            return False
        index, offset = divmod(position, manager.block_size)
        blocks = manager.req_to_blocks.get(request_id, ())
        if not offset or index >= len(blocks):
            return False
        block = blocks[index]
        return not block.is_null and block.ref_cnt == 1 and block.block_hash is None

    def v8_attached(self, request_id: str) -> int:
        (manager,) = self.coordinator.single_type_managers
        return len(manager.req_to_blocks.get(request_id, ()))

    def v8_count(self, request, frontier, lookahead, local=0, external=0, hits=None, *, admission=False):
        """Use the native pure count without the allocation-side staging wrapper."""
        count = self._native_capacity_check or self.coordinator.get_num_blocks_to_allocate
        computed = request.num_computed_tokens + local
        return count(
            request_id=request.request_id,
            num_tokens=min(frontier + lookahead, self.max_model_len),
            new_computed_blocks=self.empty_kv_cache_blocks.blocks if hits is None else (hits,),
            num_encoder_tokens=0,
            total_computed_tokens=computed + external,
            num_local_computed_tokens=computed,
            num_tokens_main_model=frontier,
            apply_admission_cap=admission,
            prefill_end=max(request.num_prompt_tokens, request.num_tokens - 1),
        )

    def _preserve_v8_evictions(self, count, hits, reserved):
        tree = self.hiradix
        index = tree.v8
        context = index.protection
        if context is None:
            raise RuntimeError("CleanJoint V8 native allocation requires a physical plan")
        unused = tree.device.free_uncached()
        if count <= unused or count + reserved > self.block_pool.get_num_free_blocks():
            return False
        protected = frozenset(
            block.block_id for group in hits for block in group if not block.is_null and not block.ref_cnt
        )
        if protected - context.device:
            raise RuntimeError("CleanJoint V8 native prefix changed during allocation")
        shortage = count - len(protected) - unused
        return shortage > 0 and (
            tree.stage_v8(shortage, context) != () or count - len(protected) > tree.device.free_uncached()
        )

    def _preserve_evictions(
        self, request_id: str, count: int, hits: tuple[list[KVCacheBlock], ...], reserved: int
    ) -> bool:
        tree = self.hiradix
        assert tree is not None
        if getattr(tree, "v8", None) is not None:
            return self._preserve_v8_evictions(count, hits, reserved)
        if request_id in self._eviction_stores:
            if tree.eviction_blocks_pending(self._eviction_stores[request_id]):
                return True
            del self._eviction_stores[request_id]
        if count == 0 or count + reserved > self.block_pool.get_num_free_blocks():
            return False
        # Native demand includes idle prefix hits. If even that upper bound
        # fits in unused HBM, allocating cannot evict any matched page.
        if count <= tree.device.free_uncached():
            return False
        protected = frozenset(
            block.block_id for group in hits for block in group if not block.is_null and not block.ref_cnt
        )
        staged = tree.stage_evictions(count - len(protected), protected)
        if staged is None:
            return True
        if staged:
            self._eviction_stores[request_id] = staged
        return bool(staged)

    def _prefill_token_limit(self, request: Request) -> int:
        if request.num_output_tokens:
            return self._replayed_prefill_tokens.get(request.request_id, request.num_prompt_tokens)
        return request.num_prompt_tokens

    def _cache_and_publish(self, request: Request, num_computed_tokens: int, *, refresh_existing: bool = False) -> None:
        super().cache_blocks(request, num_computed_tokens)
        self.publish_hiradix(request, num_computed_tokens, refresh_existing=refresh_existing)
        if (tree := self.hiradix) is not None:
            tree.release_load(request.request_id)

    def cache_blocks(self, request: Request, num_computed_tokens: int, *, refresh_existing: bool = False) -> None:
        # AsyncScheduler invokes this after each decode result, including the
        # terminal result before the scheduler retires the request.
        tree = self.hiradix
        if tree is not None and getattr(tree, "hybrid", None) is not None:
            restored = request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
            processed = min(num_computed_tokens, request.num_computed_tokens - request.num_in_flight_tokens)
            self._confirm_hybrid(request, processed, restored=restored)
            return
        if tree is not None:
            num_computed_tokens = min(num_computed_tokens, self._prefill_token_limit(request))
            # Native AsyncScheduler calls this on every decode result. Once both
            # the dense block table and the tree cover the eligible prompt, only
            # the transfer reservation still needs its normal release.
            if self.mori_batch_loads and request.num_output_tokens > 1 and not refresh_existing:
                request_id = request.request_id
                pages = num_computed_tokens // tree.page_size
                if pages <= self._radix_depth.get(request_id, 0):
                    (manager,) = self.coordinator.single_type_managers
                    if pages <= manager.num_cached_block.get(request_id, 0):
                        tree.release_load(request_id)
                        return
        self._cache_and_publish(request, num_computed_tokens, refresh_existing=refresh_existing)

    def confirm_hiradix(self, request: Request, confirmed_tokens: int, *, refresh_existing: bool = False) -> None:
        if self.hiradix is not None and getattr(self.hiradix, "hybrid", None) is not None:
            self._confirm_hybrid(request, confirmed_tokens)
            return
        confirmed_tokens = min(confirmed_tokens, self._prefill_token_limit(request))
        if self.mori_batch_loads and request.request_id in self._unpublished_batch_loads:
            self._cache_and_publish(request, confirmed_tokens, refresh_existing=refresh_existing)
            self._unpublished_batch_loads.remove(request.request_id)
        else:
            self.publish_hiradix(request, confirmed_tokens, refresh_existing=refresh_existing)

    def stash_hiradix_chunk(self, request: Request, *, latest_forward: bool = False) -> None:
        """Expose the previous local forward's full prefill pages to LPM."""
        # The local V2 runner has dispatched the writer on its compute stream.
        # Native block references retain the pages and subsequent forwards
        # run on the same stream. Mixed chunks require a completed DMA event.
        if self.hiradix is not None and getattr(self.hiradix, "hybrid", None) is not None:
            return
        request_id = request.request_id
        tokens = min(self._prefill_token_limit(request), request.num_computed_tokens)
        if request_id in self._unpublished_batch_loads:
            if not latest_forward or not self._certify_stashed_load(request, tokens):
                return
            # The DMA is complete. Normal ACK still owns transfer cleanup.
            super().cache_blocks(request, tokens)
        previous_depth = self._radix_depth.get(request_id, 0)
        self.publish_hiradix(request, tokens, refresh_existing=False)
        if self._radix_depth.get(request_id, 0) > previous_depth:
            logger.debug_once("MORI stashes local chunked prefill KV before the previous forward's output arrives")

    def _certify_stashed_load(self, request: Request, tokens: int) -> bool:
        tree = self.hiradix
        assert tree is not None
        controller = tree.cache_controller
        if controller is None or (transfer := controller.completed_local_load(request)) is None:
            return False
        (manager,) = self.coordinator.single_type_managers
        pages = tokens // tree.page_size
        prefix = manager.req_to_blocks.get(request.request_id, ())[:pages]
        cached = manager.num_cached_block.get(request.request_id, 0)
        loaded = cached + len(transfer.gpu_block_ids)
        if (
            not cached < loaded <= pages <= len(request.block_hashes)
            or len(prefix) != pages
            or len(transfer.cpu_block_ids) != loaded - cached
            or [block.block_id for block in prefix[cached:loaded]] != transfer.gpu_block_ids
        ):
            return False
        for index, block in enumerate(prefix):
            if block.is_null or not block.ref_cnt:
                return False
            in_transfer = cached <= index < loaded
            if (block.block_id in tree.issued_load_destinations) != in_transfer:
                return False
            if index >= cached and block.block_hash is not None:
                return False
            if index < loaded:
                source = tree.host.pool.blocks[transfer.cpu_block_ids[index - cached]] if in_transfer else block
                expected_hash = make_block_hash_with_group_id(request.block_hashes[index], manager.kv_cache_group_id)
                if (
                    not source.ref_cnt
                    or source.block_hash != expected_hash
                    or source.block_hash_num_tokens != (index + 1) * tree.page_size
                ):
                    return False
        return True

    def publish_batch_load(
        self,
        request: Request,
        gpu_ids: list[int],
        cpu_ids: list[int],
        invalid_ids: set[int],
    ) -> None:
        """Publish acknowledged shared pages even when their DMA owner was canceled."""
        pool = self.block_pool
        tree = self.hiradix
        assert tree is not None
        (manager,) = self.coordinator.single_type_managers
        owned = manager.req_to_blocks.get(request.request_id, ())
        for gpu_id, cpu_id in zip(gpu_ids, cpu_ids, strict=True):
            if gpu_id in invalid_ids:
                break
            source = tree.host.pool.blocks[cpu_id]
            target = pool.blocks[gpu_id]
            page = tree.host.by_id[cpu_id]
            assert source.block_hash is not None and source.block_hash_num_tokens is not None
            assert target.block_hash is None or target.block_hash == source.block_hash
            pool._insert_block_hash(source.block_hash, target, num_tokens=source.block_hash_num_tokens)
            assert page.parent is not None
            parent_key = page.parent.key if page.parent is not tree.root else None
            tree.publish(target, page.key, parent_key, page.program, claim=False)
            depth = source.block_hash_num_tokens // tree.page_size
            if depth <= len(owned) and owned[depth - 1] is target:
                manager.num_cached_block[request.request_id] = max(
                    manager.num_cached_block.get(request.request_id, 0), depth
                )

    def publish_hiradix(self, request: Request, confirmed_tokens: int, *, refresh_existing: bool) -> None:
        tree = self.hiradix
        if tree is None:
            return
        start = depth = self._radix_depth.get(request.request_id, 0)
        end = min(confirmed_tokens // tree.page_size, len(request.block_hashes))
        if end <= start and not refresh_existing:
            return
        keys = request.block_hashes
        if end > start:
            depth = max(start, min(end, tree.attached_hbm_prefixes.pop(request.request_id, 0)))
        if end > depth:
            (blocks,) = self.coordinator.get_blocks(request.request_id)
            program_id = request_program(request)
            release_replaced = self.release_replaced_hiradix_blocks
            rebind = release_replaced is not None and not request.is_finished()
            replaced = []
            for index in range(depth, min(end, len(blocks))):
                block = blocks[index]
                if block.is_null or block.block_hash_num_tokens != (index + 1) * tree.page_size:
                    break
                parent = keys[index - 1] if index else None
                if tree.v8 is None:
                    tree.publish(block, keys[index], parent, program_id)
                else:
                    tree.publish(
                        block, keys[index], parent, program_id, granted=getattr(request, "_mori_v8_granted", False)
                    )
                if rebind:
                    canonical = next(iter(tree.pages[keys[index]].device.values()))
                    if canonical is not block and canonical.block_hash == block.block_hash:
                        self.block_pool.touch([canonical])
                        blocks[index] = canonical
                        replaced.append(block)
                depth = index + 1
            if replaced:
                assert release_replaced is not None
                self._hiradix_block_table_updates.add(request.request_id)
                release_replaced(replaced, request.last_sched_seq)
                logger.info_once("MORI rebinds confirmed HiRadix pages through native V2 block-table updates")
        if depth > start:
            self._radix_depth[request.request_id] = depth
        if (depth > start or refresh_existing) and (published := min(end, depth)) > 0:
            tree.touch_prefix(keys, published)

    def take_hiradix_block_table_updates(self, scheduled_requests: dict[str, int]) -> dict[str, tuple[list[int], ...]]:
        # The model runner may skip applying metadata on an empty forward.
        ready = self._hiradix_block_table_updates.intersection(scheduled_requests)
        self._hiradix_block_table_updates.difference_update(ready)
        return {request_id: self.get_block_ids(request_id) for request_id in ready}

    def _retire_hiradix(self, request: Request) -> None:
        if self.hiradix is not None and (hybrid := getattr(self.hiradix, "hybrid", None)) is not None:
            if request.status in (RequestStatus.FINISHED_STOPPED, RequestStatus.FINISHED_LENGTH_CAPPED):
                self.finish_hybrid(request)
            elif hybrid.mamba:
                hybrid.finish_turn(request, completed=False)
            self._release_swa_lease(request.request_id)
            if self.block_pool.resident_pins is not None:
                self.block_pool.resident_pins.detach(request.request_id)
                hybrid.admission_miss = None
            self._hybrid_offers.pop(request.request_id, None)
            self._hybrid_checkpoint_retries.discard(request.request_id)
            hybrid.confirmed.pop(request.request_id, None)
            hybrid.forget_request(request.request_id)
            if request.is_finished():
                self._swa_milestones.pop(request.request_id, None)
                hybrid.restore_disabled.discard(request.request_id)
                self.hiradix.forget_v8_child(request.request_id)
            return
        if self.hiradix is not None and getattr(self.hiradix, "v8", None) is not None and request.is_finished():
            self.hiradix.forget_v8_child(request.request_id)
        if self.hiradix is not None and request.status in (
            RequestStatus.FINISHED_STOPPED,
            RequestStatus.FINISHED_LENGTH_CAPPED,
        ):
            # Only a normal finish inserts private generated pages. Physical
            # retirement still follows the native request's reuse fence.
            self._cache_and_publish(
                request,
                min(request.num_tokens, request.num_computed_tokens - request.num_in_flight_tokens),
                refresh_existing=True,
            )
        self._replayed_prefill_tokens.pop(request.request_id, None)
        if self.mori_batch_loads:
            self._unpublished_batch_loads.discard(request.request_id)
        if self.release_replaced_hiradix_blocks is not None:
            self._hiradix_block_table_updates.discard(request.request_id)
        if (tree := self.hiradix) is not None:
            tree.attached_hbm_prefixes.pop(request.request_id, None)
            tree.release_load(request.request_id)
        self._radix_depth.pop(request.request_id, None)

    def free(self, request: Request) -> None:
        self._retire_hiradix(request)
        self._eviction_stores.pop(request.request_id, None)
        super().free(request)

    def pop_blocks_for_free(self, request: Request) -> list[KVCacheBlock]:
        self._retire_hiradix(request)
        self._eviction_stores.pop(request.request_id, None)
        return super().pop_blocks_for_free(request)
