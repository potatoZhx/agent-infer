# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""Authoritative Hybrid MORI KV cache manager preserving native single-group mechanics."""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
from vllm.v1.request import Request, RequestStatus

from agentinfer.agentcache.mori.engine.hybrid_kv.block_pool import HybridMoriBlockPool
from agentinfer.agentcache.mori.engine.hybrid_kv.hiradix import HybridHiRadix, HybridLookupResult
from agentinfer.agentcache.mori.engine.kv.programs import request_program

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from vllm.v1.kv_cache_interface import KVCacheConfig

    from agentinfer.agentcache.mori.engine.hybrid_connector import HybridMoriCPUOffloadConnector
    from agentinfer.scheduling.domain import ProgramRef

logger = init_logger("vllm.agentinfer.mori.hybrid_kv_cache_manager")


class HybridMoriKVCacheManager(KVCacheManager):
    """Wrap vLLM's KVCacheManager so HybridHiRadix owns prefix lookup, confirmation, and eviction."""

    hiradix: HybridHiRadix | None = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._radix_depth: dict[tuple[str, int], int] = {}
        self._turn_prompt_pages: dict[str, int] = {}
        self._staged_publish: dict[str, dict[tuple[int, int], KVCacheBlock]] = defaultdict(dict)
        self._eviction_stores: dict[str, tuple[int, ...]] = {}
        self._observed_allocation: tuple[str, int] | None = None
        self._active_restore: tuple[str, object] | None = None
        self._native_capacity_check = None
        self._native_alloc_computed = None
        self._native_coordinator_cache_blocks = None
        self._lookup_epoch: tuple[int, int, int] | None = None
        self._lookup_cache: dict[tuple[str, int], HybridLookupResult] = {}

    def bind_hiradix(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        connector: HybridMoriCPUOffloadConnector,
        *,
        page_size: int,
    ) -> None:
        if self.hiradix is not None:
            raise RuntimeError("Hybrid MORI KV manager can bind only one HybridHiRadix")
        gpu = self.block_pool
        if not isinstance(gpu, HybridMoriBlockPool):
            raise RuntimeError("HybridHiRadix requires HybridMoriBlockPool")
        tree = HybridHiRadix.with_controller(
            gpu, page_size, vllm_config, kv_cache_config, connector.cpu_capacity_per_rank
        )
        self.hiradix = tree
        controller = tree.cache_controller
        assert controller is not None
        try:
            gpu.bind_hiradix_index(tree.device, authoritative=True)
            tree.host.pool.bind_hiradix_index(tree.host, authoritative=True)
            self._install_hiradix_capacity_check()
            self._install_restore_coordinator_hooks()
            self._install_staged_publication()
            connector.bind_controller(controller)
        except BaseException:
            self.close_hiradix(connector)
            raise

    def close_hiradix(self, connector: HybridMoriCPUOffloadConnector | None) -> None:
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
            if self._native_alloc_computed is not None:
                self.coordinator.allocate_new_computed_blocks = self._native_alloc_computed
                self._native_alloc_computed = None
            if self._native_coordinator_cache_blocks is not None:
                self.coordinator.cache_blocks = self._native_coordinator_cache_blocks
                self._native_coordinator_cache_blocks = None
            self._observed_allocation = None
            self._active_restore = None
            self._eviction_stores.clear()
            self._staged_publish.clear()
            self._radix_depth.clear()
            self._turn_prompt_pages.clear()
            self._lookup_cache.clear()
            self.hiradix = None
            if controller is not None and connector is not None:
                connector.unbind_controller(controller)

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
            result = tree.lookup_executable(request, touch=False, include_blocks=False)
            if len(self._lookup_cache) >= 256:
                self._lookup_cache.clear()
            self._lookup_cache[cache_key] = result
        return result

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
                extra += max(0, target - kept)
            else:
                extra += min(req_pages - plan.target_pages, 2)
        return extra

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
                hits = kwargs["new_computed_blocks"]
            allocation = self._observed_allocation
            if allocation is not None and not kwargs.get("apply_admission_cap"):
                request_id, reserved = allocation
                if self._preserve_evictions(request_id, count, hits, reserved):
                    return self.block_pool.get_num_free_blocks() + 1
            return count

        self._native_capacity_check = original
        self.coordinator.get_num_blocks_to_allocate = check_capacity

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
                self._radix_depth[request_id, g] = plan.target_pages

        self._native_alloc_computed = original
        self.coordinator.allocate_new_computed_blocks = allocate_restored

    def _install_staged_publication(self) -> None:
        """Capture newly hashed blocks on allocation, exposing them to HybridHiRadix only after confirm."""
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

    def _preserve_evictions(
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
        if new_need <= device.free_reclaimable() - protected_reclaimable:
            self._eviction_stores.pop(request_id, None)
            return False
        if request_id in self._eviction_stores:
            if tree.cache_controller is not None and tree.cache_controller.eviction_blocks_pending(
                self._eviction_stores[request_id]
            ):
                return True
            del self._eviction_stores[request_id]
        staged = tree.stage_evictions(new_need + protected_reclaimable, protected)
        if staged is None:
            return True
        if staged:
            self._eviction_stores[request_id] = staged
        return bool(staged)

    def get_computed_blocks(self, request: Request) -> tuple[KVCacheBlocks, int, int]:
        tree = self.hiradix
        if tree is None:
            return super().get_computed_blocks(request)
        if not self.prefix_cache_lookup_enabled(request):
            return self.empty_kv_cache_blocks, 0, 0
        summary = self.lookup_cached(request)
        if summary.hbm_tokens <= 0:
            return self.empty_kv_cache_blocks, 0, 0
        result = tree.lookup_executable(request, touch=True, include_blocks=True)
        return KVCacheBlocks(result.hbm_blocks), result.hbm_tokens, 0

    def get_computed_blocks_for_connector(self, request: Request) -> tuple[KVCacheBlocks, int, int, bool]:
        blocks, num_local, boundary = self.get_computed_blocks(request)
        return blocks, num_local, boundary, False

    def allocate_slots(self, request: Request, num_new_tokens: int, *args, **kwargs) -> KVCacheBlocks | None:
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
            if depth > self._radix_depth.get((req_id, g), 0):
                self._radix_depth[req_id, g] = depth

    def confirm_hiradix(self, request: Request, confirmed_tokens: int, *, stamp: bool = False) -> None:
        """Publish newly confirmed cached blocks (all groups) into HybridHiRadix."""
        tree = self.hiradix
        if tree is None:
            return
        req_id = request.request_id
        staged = self._staged_publish.get(req_id)
        program_id = request_program(request)
        confirmed_pages = min(max(0, confirmed_tokens) // tree.page_size, len(request.block_hashes))
        keys = request.block_hashes
        managers = self.coordinator.single_type_managers

        if staged:
            ready_keys = [
                (g, idx)
                for (g, idx), block in list(staged.items())
                if idx < confirmed_pages
                and not block.is_null
                and block.block_hash is not None
                and block.block_hash not in getattr(managers[g], "cached_blocks_this_step", ())
            ]
            ready_keys.sort(key=lambda pair: (pair[1], pair[0]))
            for g, idx in ready_keys:
                block = staged.pop((g, idx))
                if block.block_hash_num_tokens != (idx + 1) * tree.page_size:
                    continue
                if idx > 0 and keys[idx - 1] not in tree.pages:
                    tree.extend_path(keys[:idx])
                tree.publish(block, keys[idx], keys[idx - 1] if idx else None, g, program_id)
                self._radix_depth[req_id, g] = max(self._radix_depth.get((req_id, g), 0), idx + 1)
            if not staged:
                self._staged_publish.pop(req_id, None)

        # Also check any non-staged newly cached Full/SWA/Mamba blocks up to confirmed_pages
        for g, manager in enumerate(managers):
            depth = self._radix_depth.get((req_id, g), 0)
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
                    or block.block_hash in dirty
                    or block.block_hash_num_tokens != (idx + 1) * tree.page_size
                ):
                    continue
                if idx > 0 and keys[idx - 1] not in tree.pages:
                    tree.extend_path(keys[:idx])
                tree.publish(block, keys[idx], keys[idx - 1] if idx else None, g, program_id)
            self._radix_depth[req_id, g] = limit

        if confirmed_pages > 0 and keys[0] in tree.pages:
            tree.touch_prefix(keys, confirmed_pages)

        if stamp and program_id is not None and not request.is_finished():
            self._stamp_prompt_checkpoint(tree, request, program_id, confirmed_tokens)

    def _stamp_prompt_checkpoint(
        self, tree: HybridHiRadix, request: Request, program_id: str | ProgramRef, confirmed: int
    ) -> None:
        replay_pages = min(confirmed, max(0, request.num_prompt_tokens - 1)) // tree.page_size
        if replay_pages > 0:
            tree.stamp_checkpoint(program_id, request.block_hashes, replay_pages * tree.page_size)
            self._turn_prompt_pages[request.request_id] = replay_pages

    def _retire_hiradix(self, request: Request) -> None:
        tree = self.hiradix
        req_id = request.request_id
        if tree is not None and request.status in (
            RequestStatus.FINISHED_STOPPED,
            RequestStatus.FINISHED_LENGTH_CAPPED,
        ):
            confirmed = min(request.num_tokens, request.num_computed_tokens - request.num_in_flight_tokens)
            self.confirm_hiradix(request, confirmed)
            program_id = request_program(request)
            if program_id is not None:
                if req_id not in self._turn_prompt_pages:
                    self._stamp_prompt_checkpoint(tree, request, program_id, confirmed)
                tree.stamp_checkpoint(
                    program_id, request.block_hashes, confirmed, preserve_min_depth=self._turn_prompt_pages.get(req_id)
                )
        self._turn_prompt_pages.pop(req_id, None)
        self._staged_publish.pop(req_id, None)
        self._eviction_stores.pop(req_id, None)
        for key in [k for k in self._radix_depth if k[0] == req_id]:
            del self._radix_depth[key]

    def free(self, request: Request) -> None:
        self._retire_hiradix(request)
        super().free(request)

    def pop_blocks_for_free(self, request: Request) -> list[KVCacheBlock]:
        self._retire_hiradix(request)
        return super().pop_blocks_for_free(request)
