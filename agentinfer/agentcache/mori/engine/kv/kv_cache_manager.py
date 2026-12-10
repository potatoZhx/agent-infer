# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""Scheduler-side vLLM overrides for MORI cache placement."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from typing import TYPE_CHECKING

from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.core.kv_cache_utils import KVCacheBlock, make_block_hash_with_group_id
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
from vllm.v1.request import Request, RequestStatus

from agentinfer.agentcache.mori.engine.kv.block_pool import MoriBlockPool
from agentinfer.agentcache.mori.engine.kv.hiradix import HiRadix, HybridLookupResult, HybridRestorePlan
from agentinfer.agentcache.mori.engine.kv.programs import request_program
from agentinfer.scheduling.domain import ProgramRef
from agentinfer.scheduling.mori.sections import EMPTY_SECTIONS, SectionBitmap, SectionSet

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig

    from agentinfer.agentcache.mori.engine.connector import MoriCPUOffloadConnector

logger = init_logger("vllm.agentinfer.mori.kv_cache_manager")


class MoriKVCacheManager(KVCacheManager):
    hiradix: HiRadix | None = None
    dense_kv = True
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
        self._native_full: dict[tuple[str, int], tuple[list[KVCacheBlock], int, SectionBitmap]] = {}
        self._group_depth: dict[tuple[str, int], int] = {}
        self._turn_prompt_pages: dict[str, int] = {}
        self._fork_boundaries: dict[str, int] = {}
        self._staged_publish: dict[str, dict[tuple[int, int], KVCacheBlock]] = defaultdict(dict)
        self._active_restore: tuple[str, HybridRestorePlan] | None = None
        self._native_alloc_computed = None
        self._native_coordinator_cache_blocks = None
        self._lookup_epoch: tuple[int, int, int] | None = None
        self._lookup_cache: dict[tuple[str, int], HybridLookupResult] = {}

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
        self.dense_kv = dense
        tree = HiRadix.with_controller(
            gpu, page_size, vllm_config, kv_cache_config, connector.cpu_capacity_per_rank, dense=dense
        )
        self.hiradix = tree
        controller = tree.cache_controller
        assert controller is not None
        try:
            if controller._lazy_mode or not controller._mori_cpu_backend:
                raise ValueError("MORI HiRadix requires non-lazy CPU copies")
            gpu.bind_hiradix_index(tree.device, authoritative=True)
            tree.host.pool.bind_hiradix_index(tree.host, authoritative=True)
            # MRV2 consumes native block-table updates before attention.
            self.skip_native_cascade_prefix = use_v2_model_runner
            if dense and use_v2_model_runner and not gpu.enable_kv_cache_events:
                self.release_replaced_hiradix_blocks = release_replaced
            self._install_hiradix_capacity_check()
            if not dense:
                self._install_restore_coordinator_hooks()
                self._install_staged_publication()
            if connector.mori_batch_loads:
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
            tree.device.pool.unbind_hiradix_index(tree.device)
            tree.host.pool.unbind_hiradix_index(tree.host)
            if self._native_capacity_check is not None:
                self.coordinator.get_num_blocks_to_allocate = self._native_capacity_check
                self._native_capacity_check = None
            if not self.dense_kv:
                if self._native_alloc_computed is not None:
                    self.coordinator.allocate_new_computed_blocks = self._native_alloc_computed
                    self._native_alloc_computed = None
                if self._native_coordinator_cache_blocks is not None:
                    self.coordinator.cache_blocks = self._native_coordinator_cache_blocks
                    self._native_coordinator_cache_blocks = None
                self._active_restore = None
                self._staged_publish.clear()
                self._group_depth.clear()
                self._turn_prompt_pages.clear()
                self._fork_boundaries.clear()
                self._lookup_cache.clear()
            self.mori_batch_loads = False
            self.skip_native_cascade_prefix = False
            self.release_replaced_hiradix_blocks = None
            self._observed_allocation = None
            self._eviction_stores.clear()
            self._radix_depth.clear()
            self._replayed_prefill_tokens.clear()
            self._hiradix_block_table_updates.clear()
            self._unpublished_batch_loads.clear()
            self.hiradix = None
            if controller is not None:
                connector.unbind_controller(controller)

    def _install_hiradix_capacity_check(self) -> None:
        original = self.coordinator.get_num_blocks_to_allocate

        def check_capacity(*args, **kwargs):
            req_id = kwargs.get("request_id", args[0] if args else None)
            restore = self._active_restore
            if restore is not None and restore[0] == req_id:
                plan = restore[1]
                num_tokens = kwargs.get("num_tokens", args[1] if len(args) > 1 else plan.target_tokens)
                apply_cap = bool(kwargs.get("apply_admission_cap"))
                count = len(plan.missing_copies) + self._extra_blocks_above_restore(
                    plan, num_tokens, apply_cap=apply_cap
                )
                count += sum(1 for block in plan.gpu_deps if not block.is_null and block.ref_cnt == 0)
                hits = (list(plan.gpu_deps),)
            else:
                count = original(*args, **kwargs)
                hits = kwargs["new_computed_blocks"] if self._observed_allocation is not None else ()
            allocation = self._observed_allocation
            if allocation is not None and not kwargs.get("apply_admission_cap"):
                request_id, reserved = allocation
                if self._preserve_evictions(request_id, count, hits, reserved):
                    return self.block_pool.get_num_free_blocks() + 1
            return count

        self._native_capacity_check = original
        self.coordinator.get_num_blocks_to_allocate = check_capacity

    def get_computed_blocks(self, request: Request) -> tuple[KVCacheBlocks, int, int]:
        if not self.dense_kv:
            return self._get_group_computed_blocks(request)
        tree = self.hiradix
        if tree is None:
            return super().get_computed_blocks(request)
        if not self.prefix_cache_lookup_enabled(request):
            return self.empty_kv_cache_blocks, 0, 0
        device, _ = tree.match_for_native_admission(request)
        matched = len(device) * tree.page_size
        return KVCacheBlocks((device,)), matched, 0

    def get_num_common_prefix_blocks(self, running_request_id: str) -> list[int]:
        if self.skip_native_cascade_prefix:
            return [0] * len(self.coordinator.single_type_managers)
        return super().get_num_common_prefix_blocks(running_request_id)

    def allocate_slots(self, request: Request, num_new_tokens: int, *args, **kwargs) -> KVCacheBlocks | None:
        if not self.dense_kv:
            return self._allocate_group_slots(request, num_new_tokens, *args, **kwargs)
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

    def _preserve_evictions(
        self, request_id: str, count: int, hits: tuple[list[KVCacheBlock], ...], reserved: int
    ) -> bool:
        if not self.dense_kv:
            return self._preserve_group_evictions(request_id, count, hits, reserved)
        tree = self.hiradix
        assert tree is not None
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
        if not self.dense_kv:
            super().cache_blocks(request, num_computed_tokens)
            return
        # AsyncScheduler invokes this after each decode result, including the
        # terminal result before the scheduler retires the request.
        tree = self.hiradix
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
        if not self.dense_kv:
            self._confirm_groups(request, confirmed_tokens, stamp=refresh_existing)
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
            tree.publish(target, page.key, parent_key, page.program)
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
                tree.publish(block, keys[index], keys[index - 1] if index else None, program_id)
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
        if not self.dense_kv:
            self._retire_groups(request)
            return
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

    def lookup_cached(self, request: Request) -> HybridLookupResult:
        tree = self.hiradix
        assert tree is not None
        epoch = (tree.epoch, tree.device.pool.prefix_epoch, tree.host.pool.prefix_epoch)
        if self._lookup_epoch != epoch:
            self._lookup_epoch = epoch
            self._lookup_cache.clear()
        limit = max(0, request.num_tokens - 1)
        pages = min(len(request.block_hashes), limit // tree.page_size)
        cache_key = (request.request_id, pages)
        if (result := self._lookup_cache.get(cache_key)) is None:
            result = tree.lookup_executable(request, touch=False, include_blocks=False, build_restore=False)
            if len(self._lookup_cache) >= 256:
                self._lookup_cache.clear()
            self._lookup_cache[cache_key] = result
        if request_program(request) is not None:
            self._fork_boundaries.setdefault(
                request.request_id, result.full_mixed_tokens if result.full_mixed_tokens > result.mixed_tokens else 0
            )
        return result

    def limit_to_fork_boundary(self, request: Request, computed: int, tokens: int) -> int:
        boundary = self._fork_boundaries.get(request.request_id, 0)
        tree = self.hiradix
        if computed < boundary < computed + tokens and (
            tree.mamba
            or any(
                computed + tokens > boundary + tree.specs[group].sliding_window - tree.page_size for group in tree.swa
            )
        ):
            return boundary - computed
        return tokens

    def _extra_blocks_above_restore(self, plan, num_tokens: int, *, apply_cap: bool = False) -> int:
        tree = self.hiradix
        assert tree is not None
        req_pages = cdiv(num_tokens, tree.page_size)
        if req_pages <= plan.target_pages:
            return 0
        extra = 0
        for g, manager in enumerate(self.coordinator.single_type_managers):
            if g in tree._full_groups:
                extra += req_pages - plan.target_pages
            elif g in tree.swa:
                target = min(req_pages, manager.max_admission_blocks_per_request) if apply_cap else req_pages
                kept = sum(1 for blk in plan.gpu_rows[g] if blk is None or not blk.is_null)
                extra += min(req_pages - plan.target_pages, max(0, target - kept))
            else:
                extra += min(req_pages - plan.target_pages, 2)
        return extra

    def _install_restore_coordinator_hooks(self) -> None:
        original = self.coordinator.allocate_new_computed_blocks
        managers = self.coordinator.single_type_managers
        pool = self.block_pool

        def allocate_restored(
            request_id: str,
            new_computed_blocks,
            num_local_computed_tokens: int,
            num_external_computed_tokens: int,
        ) -> None:
            restore = self._active_restore
            if restore is None or restore[0] != request_id:
                original(request_id, new_computed_blocks, num_local_computed_tokens, num_external_computed_tokens)
                return
            plan = restore[1]
            # Phase 1 (#33775 safe): lock all existing GPU dependencies BEFORE allocating destination slots.
            if plan.gpu_deps:
                pool.touch(plan.gpu_deps)
            # Phase 2: allocate exact destination slots for missing Host-only (group, idx) pairs.
            gpu_dsts = pool.get_new_blocks(len(plan.missing_copies))
            rows = [list(row) for row in plan.gpu_rows]
            for (g, idx, _node, _cpu), dst in zip(plan.missing_copies, gpu_dsts, strict=True):
                assert rows[g][idx] is None
                rows[g][idx] = dst
            for g, manager in enumerate(managers):
                req_blocks = manager.req_to_blocks[request_id]
                assert len(req_blocks) == 0
                req_blocks.extend(rows[g])
                manager.num_cached_block[request_id] = plan.target_pages
                self._group_depth[request_id, g] = plan.target_pages

        self._native_alloc_computed = original
        self.coordinator.allocate_new_computed_blocks = allocate_restored

    def _install_staged_publication(self) -> None:
        """Capture newly hashed blocks on allocation, exposing them to HiRadix only after confirm."""
        coordinator = self.coordinator
        managers = coordinator.single_type_managers
        native_cache = coordinator.cache_blocks

        def staged_cache_blocks(request: Request, num_computed_tokens: int) -> None:
            req_id = request.request_id
            starts = tuple(m.num_cached_block.get(req_id, 0) for m in managers)
            native_cache(request, num_computed_tokens)
            ends = tuple(m.num_cached_block.get(req_id, 0) for m in managers)
            if starts == ends:
                return
            staged = self._staged_publish[req_id]
            for g, (m, s, e) in enumerate(zip(managers, starts, ends, strict=True)):
                row = m.req_to_blocks.get(req_id, ())
                for idx in range(s, min(e, len(row))):
                    blk = row[idx]
                    if not blk.is_null and blk.block_hash is not None:
                        staged[g, idx] = blk

        self._native_coordinator_cache_blocks = native_cache
        coordinator.cache_blocks = staged_cache_blocks

    def _preserve_group_evictions(
        self, request_id: str, count: int, hits: tuple[list[KVCacheBlock], ...], reserved: int
    ) -> bool:
        tree = self.hiradix
        assert tree is not None
        if count <= 0 or count + reserved > self.block_pool.get_num_free_blocks():
            return False
        protected = frozenset(
            block.block_id for group in hits for block in group if not block.is_null and not block.ref_cnt
        )
        device = tree.device
        protected_reclaimable = sum(bid in device.unused or bid in device.reclaimable_sparse for bid in protected)
        new_need = max(0, count - len(protected))
        if new_need + reserved <= device.free_reclaimable() - protected_reclaimable:
            self._eviction_stores.pop(request_id, None)
            return False
        if request_id in self._eviction_stores:
            if tree.cache_controller is not None and tree.cache_controller.eviction_blocks_pending(
                self._eviction_stores[request_id]
            ):
                return True
            del self._eviction_stores[request_id]
        staged = tree.stage_evictions(new_need + protected_reclaimable, protected, reserved_hbm=reserved)
        if staged is None:
            return True
        if staged:
            self._eviction_stores[request_id] = staged
        return bool(staged)

    def _get_group_computed_blocks(self, request: Request) -> tuple[KVCacheBlocks, int, int]:
        tree = self.hiradix
        if tree is None:
            return super().get_computed_blocks(request)
        if not self.prefix_cache_lookup_enabled(request):
            return self.empty_kv_cache_blocks, 0, 0
        summary = self.lookup_cached(request)
        boundary = self._fork_boundaries.get(request.request_id, 0)
        if summary.hbm_tokens <= 0:
            return self.empty_kv_cache_blocks, 0, boundary
        result = tree.lookup_executable(request, touch=True, include_blocks=True, build_restore=False)
        return KVCacheBlocks(result.hbm_blocks), result.hbm_tokens, boundary

    def get_computed_blocks_for_connector(self, request: Request) -> tuple[KVCacheBlocks, int, int, bool]:
        blocks, num_local, boundary = self.get_computed_blocks(request)
        return blocks, num_local, boundary, False

    def _allocate_group_slots(self, request: Request, num_new_tokens: int, *args, **kwargs) -> KVCacheBlocks | None:
        tree = self.hiradix
        waiting = request.status in (RequestStatus.WAITING, RequestStatus.PREEMPTED)
        restore_plan = None
        if tree is not None and not args and kwargs.get("num_external_computed_tokens", 0) > 0:
            ctrl = tree.cache_controller
            if ctrl is not None:
                restore_plan = ctrl.peek_pending_restore(request.request_id)
        if restore_plan is not None:
            self._active_restore = (request.request_id, restore_plan)
        if (
            self._native_capacity_check is not None
            and tree is not None
            and (waiting or request.status == RequestStatus.RUNNING)
            and not args
        ):
            reserved = kwargs.get("reserved_blocks", 0)
            if waiting and kwargs.get("has_scheduled_reqs", True):
                reserved += self.watermark_blocks
            self._observed_allocation = (request.request_id, reserved)
        try:
            blocks = super().allocate_slots(request, num_new_tokens, *args, **kwargs)
        finally:
            self._observed_allocation = None
            self._active_restore = None
        if blocks is not None:
            self._eviction_stores.pop(request.request_id, None)
            if waiting:
                self._seed_existing_cached_depth(request)
        return blocks

    def _seed_existing_cached_depth(self, request: Request) -> None:
        tree = self.hiradix
        if tree is None:
            return
        req_id = request.request_id
        for g, manager in enumerate(self.coordinator.single_type_managers):
            depth = manager.num_cached_block.get(req_id, 0)
            if depth > self._group_depth.get((req_id, g), 0):
                self._group_depth[req_id, g] = depth

    def _confirm_groups(self, request: Request, confirmed_tokens: int, *, stamp: bool = False) -> None:
        """Publish newly confirmed cached blocks (all groups) into HiRadix."""
        tree = self.hiradix
        if tree is None:
            return
        req_id = request.request_id
        staged = self._staged_publish.get(req_id)
        program_id = request_program(request)
        confirmed_pages = min(max(0, confirmed_tokens) // tree.page_size, len(request.block_hashes))
        boundary = self._fork_boundaries.get(req_id, 0)
        # The native per-step Mamba set still includes the just-confirmed hash
        # when EngineCore delivers this forward before the next schedule pass.
        fork_index = boundary // tree.page_size - 1 if 0 < boundary <= confirmed_tokens else -1
        keys = request.block_hashes
        managers = self.coordinator.single_type_managers

        if staged:
            ready_keys = [
                (g, idx)
                for (g, idx), block in list(staged.items())
                if idx < confirmed_pages
                and not block.is_null
                and block.block_hash is not None
                and (idx == fork_index or block.block_hash not in getattr(managers[g], "cached_blocks_this_step", ()))
            ]
            ready_keys.sort(key=lambda pair: (pair[1], pair[0]))
            for g, idx in ready_keys:
                block = staged.pop((g, idx))
                if block.block_hash_num_tokens != (idx + 1) * tree.page_size:
                    continue
                if idx > 0 and keys[idx - 1] not in tree.pages:
                    tree.extend_path(keys[:idx])
                tree.publish(block, keys[idx], keys[idx - 1] if idx else None, program_id, group_id=g)
                self._group_depth[req_id, g] = max(self._group_depth.get((req_id, g), 0), idx + 1)
            if not staged:
                self._staged_publish.pop(req_id, None)

        # Also check any non-staged newly cached Full/SWA/Mamba blocks up to confirmed_pages
        for g, manager in enumerate(managers):
            depth = self._group_depth.get((req_id, g), 0)
            limit = min(confirmed_pages, manager.num_cached_block.get(req_id, 0))
            if limit <= depth:
                continue
            row = manager.req_to_blocks.get(req_id, ())
            dirty = getattr(manager, "cached_blocks_this_step", ())
            for idx in range(depth, min(limit, len(row))):
                block = row[idx]
                if (
                    block.is_null
                    or block.block_hash is None
                    or (idx != fork_index and block.block_hash in dirty)
                    or block.block_hash_num_tokens != (idx + 1) * tree.page_size
                ):
                    continue
                if idx > 0 and keys[idx - 1] not in tree.pages:
                    tree.extend_path(keys[:idx])
                tree.publish(block, keys[idx], keys[idx - 1] if idx else None, program_id, group_id=g)
            self._group_depth[req_id, g] = limit

        if program_id is not None and fork_index >= 0:
            if tree.stamp_checkpoint(program_id, keys, boundary, role="fork", turn_id=req_id):
                self._fork_boundaries[req_id] = 0

        if stamp and confirmed_pages > 0 and keys[0] in tree.pages:
            tree.touch_prefix(keys, confirmed_pages)

        if stamp and program_id is not None and not request.is_finished():
            self._stamp_prompt_checkpoint(tree, request, program_id, confirmed_tokens)

    def _stamp_prompt_checkpoint(
        self, tree: HiRadix, request: Request, program_id: str | ProgramRef, confirmed: int
    ) -> None:
        replay_pages = min(confirmed, max(0, request.num_prompt_tokens - 1)) // tree.page_size
        if replay_pages > 0 and tree.stamp_checkpoint(
            program_id,
            request.block_hashes,
            replay_pages * tree.page_size,
            role="turn_prompt",
            turn_id=request.request_id,
        ):
            self._turn_prompt_pages[request.request_id] = replay_pages

    def full_attachments(self, request_id: str) -> SectionSet:
        """Snapshot the append-only native Full block tables by their current extent."""
        slots = EMPTY_SECTIONS
        for group in self.hiradix.full:
            key = (request_id, group)
            row = self.coordinator.single_type_managers[group].req_to_blocks.get(request_id)
            if not row:
                self._native_full.pop(key, None)
                continue
            cached_row, extent, bitmap = self._native_full.get(key, (None, 0, None))
            if cached_row is not row or len(row) < extent:
                extent, bitmap = 0, SectionBitmap()
            if extent != len(row):
                for block in row[extent:]:
                    if not block.is_null:
                        bitmap.set(block.block_id, True)
                self._native_full[key] = (row, len(row), bitmap)
            slots = slots.union(bitmap.snapshot())
        return slots

    def _retire_groups(self, request: Request) -> None:
        tree = self.hiradix
        req_id = request.request_id
        if tree is not None:
            for group in tree.full:
                self._native_full.pop((req_id, group), None)
            program_id = request_program(request)
            if request.status in (RequestStatus.FINISHED_STOPPED, RequestStatus.FINISHED_LENGTH_CAPPED):
                confirmed = min(request.num_tokens, request.num_computed_tokens - request.num_in_flight_tokens)
                self.confirm_hiradix(request, confirmed)
                if program_id is not None:
                    if req_id not in self._turn_prompt_pages:
                        self._stamp_prompt_checkpoint(tree, request, program_id, confirmed)
                    tree.stamp_checkpoint(program_id, request.block_hashes, confirmed, role="turn_end", turn_id=req_id)
                    if (ref := tree.placement.register(program_id)) is not None:
                        tree.finish_checkpoint_turn(ref, request.block_hashes, confirmed, req_id)
            elif isinstance(program_id, ProgramRef):
                tree.cancel_checkpoint_turn(program_id, req_id)
        self._turn_prompt_pages.pop(req_id, None)
        self._fork_boundaries.pop(req_id, None)
        self._staged_publish.pop(req_id, None)
        self._eviction_stores.pop(req_id, None)
        for key in [k for k in self._group_depth if k[0] == req_id]:
            del self._group_depth[key]

    def resident_block_demand(self, request: Request, tokens: int, lookahead: int = 0) -> int:
        """Count upcoming slots without mutating Mamba checkpoint bookkeeping."""
        computed = request.num_computed_tokens
        main_model = min(computed + tokens, self.max_model_len)
        prefill_end = (
            max(request.num_prompt_tokens, request.num_tokens - 1) if self.coordinator.retention_interval == 0 else 0
        )
        return sum(
            native.get_num_blocks_to_allocate(
                request.request_id,
                min(main_model + lookahead, self.max_model_len),
                (),
                computed,
                computed,
                main_model,
                # Mamba treats this flag as a dry run. SWA must count every
                # slot in the step, including slots beyond its admission cap.
                apply_admission_cap=isinstance(native, MambaManager),
                prefill_end=prefill_end,
            )
            for native in self.coordinator.single_type_managers
        )

    def trim_group_prefill(self, request: Request) -> None:
        """Recycle obsolete sliding-window blocks at the native safe chunk boundary."""
        tree = self.hiradix
        assert tree is not None
        if tree.swa:
            confirmed = max(0, request.num_computed_tokens - request.num_in_flight_tokens)
            for group in tree.swa:
                self.coordinator.single_type_managers[group].remove_skipped_blocks(
                    request.request_id, confirmed, request.num_prompt_tokens
                )

    def group_prefill_demand(self, request: Request, local: int, tokens: int, rows) -> int:
        original = self._native_capacity_check
        assert original is not None
        return original(
            request_id=request.request_id,
            num_tokens=local + tokens,
            new_computed_blocks=rows or self.empty_kv_cache_blocks.blocks,
            num_encoder_tokens=0,
            total_computed_tokens=local,
            num_local_computed_tokens=local,
            num_tokens_main_model=local + tokens,
            apply_admission_cap=True,
            prefill_end=max(request.num_prompt_tokens, request.num_tokens - 1),
        )
