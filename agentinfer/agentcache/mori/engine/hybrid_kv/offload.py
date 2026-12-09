# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""Execute selective D2H and direct (node, group) H2D retrieval for HybridHiRadix."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.logger import init_logger
from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.simple_kv_offload.manager import (
    BlockStoreMeta,
    LoadRequestState,
    SimpleCPUOffloadScheduler,
    TransferMeta,
)

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.kv_cache_utils import BlockHashWithGroupId, KVCacheBlock
    from vllm.v1.outputs import KVConnectorOutput
    from vllm.v1.request import Request

    from agentinfer.agentcache.mori.engine.hybrid_kv.hiradix import HybridHiRadix, HybridRadixNode, HybridRestorePlan

logger = init_logger("vllm.agentinfer.mori.hybrid_offload")


class HybridMoriHiCacheController(SimpleCPUOffloadScheduler):
    """Manage CPU slots, selective D2H, and direct block-level H2D retrieval for HybridHiRadix."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._tree: HybridHiRadix | None = None
        self.gpu_cache_manager = None
        self.scheduler = None
        self._eviction_store_gpu_ids: set[int] = set()
        self._pending_restore: dict[str, tuple[HybridRestorePlan, tuple[KVCacheBlock, ...]]] = {}
        self._active_restore_pairs: dict[str, tuple[tuple[HybridRadixNode, int, KVCacheBlock, KVCacheBlock], ...]] = {}

    def bind_tree(self, tree: HybridHiRadix) -> None:
        if self._tree is not None and self._tree is not tree:
            raise RuntimeError("Hybrid MORI transfer controller already bound")
        self._tree = tree

    def unbind_tree(self, tree: HybridHiRadix) -> None:
        if self._tree is tree:
            self._tree = None

    def bind_kv_cache_manager(self, kv_cache_manager) -> None:
        self.gpu_cache_manager = kv_cache_manager

    def has_pending_evictions(self) -> bool:
        return bool(self._eviction_store_gpu_ids)

    def eviction_blocks_pending(self, blocks: tuple[int, ...]) -> bool:
        return not self._eviction_store_gpu_ids.isdisjoint(blocks)

    def has_pending_prefetches(self) -> bool:
        return bool(self._active_restore_pairs)

    def has_draining_prefetches(self) -> bool:
        return any(
            (state := self._reqs_to_load.get(req_id)) is not None and state.finished
            for req_id in self._active_restore_pairs
        )

    def peek_pending_restore(self, req_id: str) -> HybridRestorePlan | None:
        pending = self._pending_restore.get(req_id)
        return pending[0] if pending is not None else None

    def reserve_host_pages(self, count: int) -> list[KVCacheBlock]:
        return self.cpu_block_pool.get_new_blocks(count)

    def writeback_inflight(self, gpu_id: int) -> bool:
        return gpu_id in self._in_flight_store_gpu_blocks

    def queue_writeback(
        self, gpu_ids: list[int], cpu_blocks: list[KVCacheBlock], *, evict_on_complete: bool = True
    ) -> None:
        assert len(gpu_ids) == len(cpu_blocks)
        if not gpu_ids:
            return
        pool = self._gpu_block_pool
        cpu_pool = self.cpu_block_pool
        assert pool is not None
        gpu_blocks = [pool.blocks[bid] for bid in gpu_ids]
        pool.touch(gpu_blocks)
        pool.pin_dma(gpu_ids, 1)
        cpu_ids = [block.block_id for block in cpu_blocks]
        cpu_pool.pin_dma(cpu_ids, 1)
        self._in_flight_store_gpu_blocks.update(gpu_ids)
        if evict_on_complete:
            self._eviction_store_gpu_ids.update(gpu_ids)
        self._pending_finished_stores.append(
            TransferMeta(
                gpu_ids,
                cpu_ids,
                [{} for _ in gpu_ids] if self.enable_kv_cache_events else None,
            )
        )

    def _prepare_eager_store_specs(
        self, scheduler_output: SchedulerOutput
    ) -> tuple[
        list[int],
        list[int],
        list[str],
        list[dict[BlockHashWithGroupId, BlockStoreMeta]] | None,
    ]:
        # Selective eviction-driven + checkpoint D2H only; disable eager scan of transient SWA/Full.
        return [], [], [], [] if self.enable_kv_cache_events else None

    def _queue_finished_eager_store(self, request: Request, block_ids: tuple[list[int], ...]) -> None:
        return

    def prepare_store_specs(self, scheduler_output: SchedulerOutput):
        tree = self._tree
        if tree is not None and not self._active_restore_pairs and not self._in_flight_store_gpu_blocks:
            headroom = max(16, tree.device.pool.num_gpu_blocks // 32)
            limit = min(256, tree.device.free_reclaimable() - headroom)
            if limit > 0:
                self._queue_idle_checkpoint_stores(limit=limit)
        return super().prepare_store_specs(scheduler_output)

    def _queue_idle_checkpoint_stores(self, *, limit: int) -> None:
        tree = self._tree
        gpu_pool = self._gpu_block_pool
        cpu_pool = self.cpu_block_pool
        if tree is None or gpu_pool is None:
            return
        budget = min(limit, max(16, gpu_pool.num_gpu_blocks // 32), tree.host.free_reclaimable())
        if budget <= 0:
            return
        from agentinfer.agentcache.mori.engine.kv.programs import CacheClass

        selected_gpu: list[int] = []
        seen_gpu: set[int] = set()
        for ref, branches in tree.active_checkpoints.items():
            if tree.placement.type_for_id(ref) is not CacheClass.IDLE:
                continue
            for cp in branches.values():
                path: list[HybridRadixNode] = []
                node = cp.tip
                while node is not None and node is not tree.root:
                    path.append(node)
                    node = node.parent
                path.reverse()
                for n in path:
                    for g in tree.full:
                        if not n.host_groups[g] and n.device_groups[g]:
                            blk = next(iter(n.device_groups[g].values()))
                            bid = blk.block_id
                            if (
                                bid not in seen_gpu
                                and not self.writeback_inflight(bid)
                                and gpu_pool.is_idle_cached_block(bid)
                            ):
                                seen_gpu.add(bid)
                                selected_gpu.append(bid)
                                if len(selected_gpu) >= budget:
                                    break
                    if len(selected_gpu) >= budget:
                        break
                if len(selected_gpu) < budget:
                    for n, g in cp.sparse_deps:
                        if not n.host_groups[g] and n.device_groups[g]:
                            blk = next(iter(n.device_groups[g].values()))
                            bid = blk.block_id
                            if (
                                bid not in seen_gpu
                                and not self.writeback_inflight(bid)
                                and gpu_pool.is_idle_cached_block(bid)
                            ):
                                seen_gpu.add(bid)
                                selected_gpu.append(bid)
                                if len(selected_gpu) >= budget:
                                    break
                if len(selected_gpu) >= budget:
                    break
            if len(selected_gpu) >= budget:
                break

        if selected_gpu:
            cpu_blocks = tree._reserve_host_pages(len(selected_gpu), frozenset())
            if len(cpu_blocks) == len(selected_gpu):
                self.queue_writeback(selected_gpu, cpu_blocks, evict_on_complete=False)
            elif cpu_blocks:
                cpu_pool.free_blocks(cpu_blocks)

    def _free_pending_restore(self, req_id: str) -> None:
        pending = self._pending_restore.pop(req_id, None)
        if pending is not None and pending[1]:
            self.cpu_block_pool.free_blocks(reversed(pending[1]))

    def release_unused_hits(self) -> None:
        if not self._pending_restore:
            return
        for _plan, cpu_pins in self._pending_restore.values():
            if cpu_pins:
                self.cpu_block_pool.free_blocks(reversed(cpu_pins))
        self._pending_restore.clear()

    def get_num_new_matched_tokens(self, request: Request, num_computed_tokens: int) -> tuple[int | None, bool]:
        """Return exact external tokens from Host DRAM (including divergent GPU Full + DRAM State)."""
        tree = self._tree
        if tree is None:
            return super().get_num_new_matched_tokens(request, num_computed_tokens)

        self._free_pending_restore(request.request_id)
        if request.skip_reading_prefix_cache:
            return 0, False

        result = tree.lookup_executable(request, touch=False, mark_load=True, include_blocks=False)
        plan = result.restore_plan
        if plan is None or not plan.missing_copies or plan.target_tokens <= num_computed_tokens:
            return 0, False

        if any(tree.has_loading_pair(node, g) for g, _idx, node, _cpu in plan.missing_copies):
            return None, False

        cpu_srcs = tuple(cpu_blk for _, _, _, cpu_blk in plan.missing_copies)
        self.cpu_block_pool.touch(cpu_srcs)
        self._pending_restore[request.request_id] = (plan, cpu_srcs)
        return plan.target_tokens - num_computed_tokens, True

    def update_state_after_alloc(self, request: Request, blocks: KVCacheBlocks, num_external_tokens: int) -> None:
        req_id = request.request_id
        pending = self._pending_restore.pop(req_id, None)
        if pending is None:
            if num_external_tokens == 0:
                return
            super().update_state_after_alloc(request, blocks, num_external_tokens)
            return

        plan, temp_cpu_pins = pending
        tree = self._tree
        gpu_pool = self._gpu_block_pool
        cpu_pool = self.cpu_block_pool
        if num_external_tokens <= 0 or tree is None or gpu_pool is None:
            if temp_cpu_pins:
                cpu_pool.free_blocks(reversed(temp_cpu_pins))
            return

        pairs: list[tuple[HybridRadixNode, int, KVCacheBlock, KVCacheBlock]] = []
        gpu_dsts: list[KVCacheBlock] = []
        gpu_dst_ids: list[int] = []
        cpu_srcs: list[KVCacheBlock] = []
        cpu_src_ids: list[int] = []
        block_grid = blocks.blocks
        for g, idx, node, cpu_blk in plan.missing_copies:
            dst = block_grid[g][idx]
            assert not dst.is_null
            pairs.append((node, g, dst, cpu_blk))
            gpu_dsts.append(dst)
            gpu_dst_ids.append(dst.block_id)
            cpu_srcs.append(cpu_blk)
            cpu_src_ids.append(cpu_blk.block_id)

        # Pin Host sources & GPU destinations for DMA transfer lifecycle (matching SimpleCPUOffloadScheduler refs).
        cpu_pool.touch(cpu_srcs)
        cpu_pool.pin_dma(cpu_src_ids, 1)
        if temp_cpu_pins:
            cpu_pool.free_blocks(reversed(temp_cpu_pins))

        gpu_pool.touch(gpu_dsts)
        gpu_pool.pin_dma(gpu_dst_ids, 1)

        assert req_id not in self._reqs_to_load
        self._active_restore_pairs[req_id] = tuple(pairs)
        tree.reserve_load([(node, g, dst.block_id, src.block_id) for node, g, dst, src in pairs])
        self._reqs_to_load[req_id] = LoadRequestState(
            request=request,
            transfer_meta=TransferMeta(gpu_dst_ids, cpu_src_ids),
        )

    def _cleanup_load_request(self, req_id: str) -> int:
        pairs = self._active_restore_pairs.pop(req_id, None)
        if pairs is not None:
            gpu_pool = self._gpu_block_pool
            if self._tree is not None:
                self._tree.release_load_pairs([(node, g) for node, g, _dst, _src in pairs])
            if gpu_pool is not None:
                gpu_pool.pin_dma([dst.block_id for _, _, dst, _ in pairs], -1)
            self.cpu_block_pool.pin_dma([src.block_id for _, _, _, src in pairs], -1)
        return super()._cleanup_load_request(req_id)

    def update_connector_output(self, connector_output: KVConnectorOutput) -> None:
        tree = self._tree
        gpu_pool = self._gpu_block_pool
        if tree is None or gpu_pool is None:
            super().update_connector_output(connector_output)
            return

        finished_recving = connector_output.finished_recving or ()
        failed_recving = set(connector_output.failed_recving or ())
        invalid = set(connector_output.invalid_block_ids or ())

        for req_id in finished_recving:
            pairs = self._active_restore_pairs.get(req_id)
            if pairs is None:
                continue
            state = self._reqs_to_load.get(req_id)
            if state is None or state.finished or req_id in failed_recving:
                continue
            for node, gid, gpu_dst, cpu_src in pairs:
                if gpu_dst.block_id in invalid or cpu_src.block_hash is None:
                    continue
                key = make_block_hash_with_group_id(node.key, gid)
                if gpu_dst.block_hash is None:
                    gpu_pool._insert_block_hash(key, gpu_dst, num_tokens=node.depth * tree.page_size)
                parent_key = node.parent.key if node.parent is not tree.root else None
                tree.publish(gpu_dst, node.key, parent_key, gid, node.program)
            if state.request.block_hashes:
                plan_pages = max((node.depth for node, _, _, _ in pairs), default=0)
                if plan_pages > 0:
                    tree.touch_prefix(state.request.block_hashes, plan_pages)

        super().update_connector_output(connector_output)

    def _process_store_completion(
        self,
        gpu_block_ids: list[int],
        cpu_block_ids: list[int],
        block_meta: list[dict[BlockHashWithGroupId, BlockStoreMeta]] | None = None,
    ) -> None:
        tree = self._tree
        eviction_sources = self._eviction_store_gpu_ids.intersection(gpu_block_ids)
        gpu_pool = self._gpu_block_pool
        if tree is not None:
            tree.register_writeback_replicas(gpu_block_ids, cpu_block_ids)
        if gpu_pool is not None:
            gpu_pool.pin_dma(gpu_block_ids, -1)
        self.cpu_block_pool.pin_dma(cpu_block_ids, -1)
        # Native completion publishes hashes and frees both cpu_block_ids and gpu_block_ids once.
        super()._process_store_completion(gpu_block_ids, cpu_block_ids, block_meta)
        self._eviction_store_gpu_ids.difference_update(eviction_sources)
        if tree is not None:
            tree.retire_writeback_sources(eviction_sources)

    def _release_transfer_refs(self, transfer: TransferMeta) -> None:
        gpu_pool = self._gpu_block_pool
        if gpu_pool is not None:
            gpu_pool.pin_dma(transfer.gpu_block_ids, -1)
        self.cpu_block_pool.pin_dma(transfer.cpu_block_ids, -1)
        self._eviction_store_gpu_ids.difference_update(transfer.gpu_block_ids)
        super()._release_transfer_refs(transfer)

    def request_finished_all_groups(self, request: Request, block_ids: tuple[list[int], ...]):
        self._free_pending_restore(request.request_id)
        return super().request_finished_all_groups(request, block_ids)

    def reset(self) -> bool:
        self.release_unused_hits()
        # Native reset invokes our cleanup for unsent loads and defers issued loads until ACK.
        return super().reset()
