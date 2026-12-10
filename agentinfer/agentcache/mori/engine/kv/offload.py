# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""Execute host KV transfers selected by MORI HiRadix."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from vllm.distributed.kv_events import MEDIUM_CPU
from vllm.logger import init_logger
from vllm.v1.core.kv_cache_utils import BlockHashWithGroupId, make_block_hash_with_group_id
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.simple_kv_offload.metadata import (
    SimpleCPUOffloadMetadata,
)

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from vllm.v1.request import Request

    from agentinfer.agentcache.mori.engine.kv.hiradix import HiRadix, HybridRestorePlan, RadixNode
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import RequestStatus
from vllm.v1.simple_kv_offload.manager import (
    BlockStoreMeta,
    LoadRequestState,
    SimpleCPUOffloadScheduler,
    TransferMeta,
)

logger = init_logger("vllm.agentinfer.mori.offload")


class MoriHiCacheController(SimpleCPUOffloadScheduler):
    """Manage CPU slots and native transfers for one HiRadix cache."""

    inline_eviction_writeback: Callable[[list[int], list[int]], object] | None = None
    inline_retired_writeback: Callable[[list[int], list[int]], object] | None = None
    inline_writeback_fence: Callable[[], None] | None = None
    local_load_completed: Callable[[int], bool] | None = None
    _tree: HiRadix | None = None
    mori_batch_loads = False
    publish_batch_load: Callable[[Request, list[int], list[int], set[int]], None] | None = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._mori_cpu_backend = self.kv_event_medium == MEDIUM_CPU
        self._eviction_store_gpu_ids: set[int] = set()
        self._inline_store_events: deque[tuple[Any, list[TransferMeta]]] = deque()
        self._prefetch_pins: dict[str, list[KVCacheBlock]] = {}
        self._pending_restore: dict[str, tuple[HybridRestorePlan, tuple[KVCacheBlock, ...]]] = {}
        self._active_restore_pairs: dict[str, tuple[tuple[RadixNode, int, KVCacheBlock, KVCacheBlock], ...]] = {}

    def bind_tree(self, tree: HiRadix) -> None:
        if self._tree is not None and self._tree is not tree:
            raise RuntimeError("MORI transfer controller is already bound")
        self._tree = tree

    def unbind_tree(self, tree: HiRadix) -> None:
        if self._tree is tree:
            self._tree = None
            self.local_load_completed = None

    def completed_local_load(self, request: Request) -> TransferMeta | None:
        completed = self.local_load_completed
        if completed is None:
            return None
        state = self._reqs_to_load.get(request.request_id)
        if (
            state is None
            or state.request is not request
            or state.finished
            or state.load_event is None
            or state.load_event < 0
            or not completed(state.load_event)
        ):
            return None
        return state.transfer_meta

    def has_pending_evictions(self) -> bool:
        return bool(self._eviction_store_gpu_ids)

    def eviction_blocks_pending(self, blocks: tuple[int, ...]) -> bool:
        return not self._eviction_store_gpu_ids.isdisjoint(blocks)

    def reserve_host_pages(self, count: int) -> list[KVCacheBlock]:
        return self.cpu_block_pool.get_new_blocks(count)

    def writeback_queue_position(self) -> int:
        return len(self._pending_finished_stores)

    def writeback_inflight(self, gpu_id: int) -> bool:
        return gpu_id in self._in_flight_store_gpu_blocks

    def queue_writeback(self, gpu_ids: list[int], cpu_blocks: list[KVCacheBlock]) -> None:
        assert len(gpu_ids) == len(cpu_blocks)
        if not gpu_ids:
            return
        pool = self._gpu_block_pool
        cpu_pool = self.cpu_block_pool
        assert pool is not None
        gpu_blocks = [pool.blocks[bid] for bid in gpu_ids]
        pool.touch(gpu_blocks)
        cpu_ids = [block.block_id for block in cpu_blocks]
        if self._tree is not None and not self._tree.dense_kv:
            pool.pin_dma(gpu_ids, 1)
            cpu_pool.pin_dma(cpu_ids, 1)
        self._in_flight_store_gpu_blocks.update(gpu_ids)
        self._eviction_store_gpu_ids.update(gpu_ids)
        self._pending_finished_stores.append(
            TransferMeta(
                gpu_ids,
                cpu_ids,
                [{} for _ in gpu_ids] if self.enable_kv_cache_events else None,
            )
        )

    def flush_inline_writeback(self, first_store: int, gpu_ids: list[int], *, retired: bool) -> bool:
        writeback = self.inline_eviction_writeback
        if writeback is None:
            return False
        if retired and self.inline_retired_writeback is not None:
            writeback = self.inline_retired_writeback
        stores = self._pending_finished_stores[first_store:]
        cpu_ids = [block_id for store in stores for block_id in store.cpu_block_ids]
        try:
            done = writeback(gpu_ids, cpu_ids)
        except Exception:
            if self.inline_writeback_fence is None:
                raise
            # If the stream itself cannot be fenced, keep the DMA pins until
            # teardown. A successful fence permits retry from unchanged HBM.
            self.inline_writeback_fence()
            del self._pending_finished_stores[first_store:]
            self._discard_inline_stores(stores)
            logger.warning("MORI hybrid inline writeback failed; retained device copies", exc_info=True)
            return True
        del self._pending_finished_stores[first_store:]
        if self._tree is not None and not self._tree.dense_kv and hasattr(done, "query"):
            self._inline_store_events.append((done, stores))
            self.poll_inline_writebacks()
        else:
            self._finish_inline_stores(stores)
        return True

    def poll_inline_writebacks(self, *, wait: bool = False) -> None:
        """Retire completed local stores in copy-stream order, keeping all DMA refs until the ACK."""
        while self._inline_store_events:
            done, stores = self._inline_store_events[0]
            if not done.query():
                if not wait:
                    break
                done.synchronize()
            self._inline_store_events.popleft()
            self._finish_inline_stores(stores)
            if wait:
                break

    def drain_inline_writebacks(self) -> None:
        while self._inline_store_events:
            self.poll_inline_writebacks(wait=True)

    def _discard_inline_stores(self, stores: list[TransferMeta]) -> None:
        for store in stores:
            self._in_flight_store_gpu_blocks.difference_update(store.gpu_block_ids)
            self._release_transfer_refs(store)

    def _finish_inline_stores(self, stores: list[TransferMeta]) -> None:
        for store in stores:
            self._in_flight_store_gpu_blocks.difference_update(store.gpu_block_ids)
            self._process_store_completion(store.gpu_block_ids, store.cpu_block_ids, store.block_meta)

    def prefetch(self, request: Request, device: list[KVCacheBlock], host: list[KVCacheBlock]) -> None:
        """Use the native DMA queue for a restore even if the extend cannot run."""
        key = f"mori-prefetch-{uuid4().hex}"
        pool = self._gpu_block_pool
        destinations = pool.get_new_blocks(len(host))
        pool.touch(device)
        self.cpu_block_pool.touch(host)
        transfer = TransferMeta([block.block_id for block in destinations], [block.block_id for block in host])
        self._prefetch_pins[key] = device
        self._reqs_to_load[key] = LoadRequestState(request=request, transfer_meta=transfer)
        self._project_load(key, transfer)
        logger.debug_once("MORI restores a DRAM prefix before its waiting request can extend")

    def _project_load(self, request_id: str, transfer: TransferMeta) -> None:
        if self._tree is not None:
            self._tree.reserve_load(request_id, transfer.gpu_block_ids, transfer.cpu_block_ids)

    def _cleanup_load_request(self, req_id: str) -> int:
        if self._tree is not None and not self._tree.dense_kv:
            self._release_group_load(req_id)
        if self._tree is not None:
            self._tree.discard_load_intent(req_id)
        if (ancestors := self._prefetch_pins.pop(req_id, None)) is not None:
            if self._tree is not None:
                self._tree.release_load(req_id)
            self._gpu_block_pool.free_blocks(reversed(ancestors))
        return super()._cleanup_load_request(req_id)

    def get_num_new_matched_tokens(self, request: Request, num_computed_tokens: int) -> tuple[int | None, bool]:
        if self._tree is not None and not self._tree.dense_kv:
            return self._match_group_restore(request, num_computed_tokens)
        tree = self._tree
        if tree is None:
            return super().get_num_new_matched_tokens(request, num_computed_tokens)
        stale = self._pending_cpu_hits.pop(request.request_id, None)
        if stale:
            self._free_pending_cpu_hit(stale)
        host = tree.lookup_restore(request, num_computed_tokens)
        if host is None:
            return None, False
        if not host:
            return 0, False
        self.cpu_block_pool.touch(host)
        matched = len(host) * self.block_size
        self._pending_cpu_hits[request.request_id] = ([host], matched, num_computed_tokens)
        return matched, not self.mori_batch_loads

    def update_state_after_alloc(self, request: Request, blocks: KVCacheBlocks, num_external_tokens: int) -> None:
        if self._tree is not None and not self._tree.dense_kv:
            self._allocate_group_restore(request, blocks, num_external_tokens)
            return
        super().update_state_after_alloc(request, blocks, num_external_tokens)
        if self._tree is not None and num_external_tokens:
            state = self._reqs_to_load.get(request.request_id)
            if state is not None:
                self._project_load(request.request_id, state.transfer_meta)

    def release_unused_hits(self) -> None:
        if self._tree is not None and not self._tree.dense_kv:
            for request_id in tuple(self._pending_restore):
                self._free_pending_restore(request_id)
        # A deferred allocation did not claim these lookup-only pins.
        for hit in self._pending_cpu_hits.values():
            self._free_pending_cpu_hit(hit)
        self._pending_cpu_hits.clear()

    def build_connector_meta(self, scheduler_output: SchedulerOutput) -> SimpleCPUOffloadMetadata:
        tree = self._tree
        if tree is not None:
            tree.drain_exclusive_loads()
        metadata = super().build_connector_meta(scheduler_output)
        if tree is not None:
            tree.submit_batch_loads(metadata.load_gpu_blocks)
            if metadata.load_gpu_blocks and self._prefetch_pins:
                # Worker handles this exactly like other same-step prefill
                # loads, including the layer dependencies and native ACK.
                scheduler_output.has_sync_kv_loads = True
        return metadata

    def _prepare_eager_store_specs(
        self, scheduler_output: SchedulerOutput
    ) -> tuple[
        list[int],
        list[int],
        list[str],
        list[dict[BlockHashWithGroupId, BlockStoreMeta]] | None,
    ]:
        # MORI copies the exact pages selected by HiRadix eviction.
        return [], [], [], [] if self.enable_kv_cache_events else None

    def update_connector_output(self, connector_output: KVConnectorOutput) -> None:
        if self._tree is not None and not self._tree.dense_kv:
            self._publish_group_loads(connector_output)
            super().update_connector_output(connector_output)
            return
        tree = self._tree
        if tree is None:
            super().update_connector_output(connector_output)
            return
        if not connector_output.finished_recving:
            super().update_connector_output(connector_output)
            tree.drain_exclusive_loads()
            return

        publish = self.publish_batch_load
        invalid = connector_output.invalid_block_ids
        loaded: dict[int, BlockHashWithGroupId] = {}
        for request_id in connector_output.finished_recving:
            state = self._reqs_to_load.get(request_id)
            if state is None or state.load_event is None:
                continue
            transfer = state.transfer_meta
            if publish is not None:
                publish(state.request, transfer.gpu_block_ids, transfer.cpu_block_ids, invalid)
                tree.release_load(request_id)
            if state.finished and (
                not self.mori_batch_loads
                or state.request.status not in (RequestStatus.FINISHED_STOPPED, RequestStatus.FINISHED_LENGTH_CAPPED)
            ):
                continue
            tree.collect_restored_host(request_id, transfer.gpu_block_ids, transfer.cpu_block_ids, invalid, loaded)
        super().update_connector_output(connector_output)
        if self.mori_batch_loads:
            # Native promotion applies only to requests parked for a transfer.
            connector_output.finished_recving = None
        tree.release_restored_host(loaded, published=publish is not None)

    def _process_store_completion(
        self,
        gpu_block_ids: list[int],
        cpu_block_ids: list[int],
        block_meta: list[dict[BlockHashWithGroupId, BlockStoreMeta]] | None = None,
    ) -> None:
        """Publish copied Host replicas before releasing native transfer refs."""
        tree = self._tree
        eviction_sources = self._eviction_store_gpu_ids.intersection(gpu_block_ids)
        if tree is not None:
            tree.register_writeback_replicas(gpu_block_ids, cpu_block_ids)
        if tree is not None and not tree.dense_kv:
            assert self._gpu_block_pool is not None
            self._gpu_block_pool.pin_dma(gpu_block_ids, -1)
            self.cpu_block_pool.pin_dma(cpu_block_ids, -1)
        # Native completion publishes hashes and events, then drops transfer refs.
        super()._process_store_completion(gpu_block_ids, cpu_block_ids, block_meta)
        self._eviction_store_gpu_ids.difference_update(eviction_sources)
        if tree is not None:
            tree.retire_writeback_sources(eviction_sources)

    def _release_transfer_refs(self, transfer: TransferMeta) -> None:
        if not self._eviction_store_gpu_ids.isdisjoint(transfer.gpu_block_ids):
            if self._tree is not None and not self._tree.dense_kv:
                assert self._gpu_block_pool is not None
                self._gpu_block_pool.pin_dma(transfer.gpu_block_ids, -1)
                self.cpu_block_pool.pin_dma(transfer.cpu_block_ids, -1)
            self._eviction_store_gpu_ids.difference_update(transfer.gpu_block_ids)
        super()._release_transfer_refs(transfer)

    def request_finished(self, request: Request, block_ids: list[int]) -> tuple[bool, dict[str, Any] | None]:
        if self._tree is not None:
            self._tree.release_load(request.request_id)
        return super().request_finished(request, block_ids)

    def request_finished_all_groups(
        self, request: Request, block_ids: tuple[list[int], ...]
    ) -> tuple[bool, dict[str, Any] | None]:
        if self._tree is not None and not self._tree.dense_kv:
            self._free_pending_restore(request.request_id)
            return super().request_finished_all_groups(request, block_ids)
        result = self.request_finished(request, block_ids=[])
        if self._tree is not None:
            self._tree.drain_exclusive_loads()
        return result

    def reset(self) -> bool:
        if self._tree is not None and not self._tree.dense_kv:
            while self._inline_store_events:
                done, stores = self._inline_store_events[0]
                done.synchronize()
                self._inline_store_events.popleft()
                self._discard_inline_stores(stores)
        self.release_unused_hits()
        if self._tree is not None:
            self._tree.reset_loads()
        return super().reset()

    def has_draining_prefetches(self) -> bool:
        return bool(self._prefetch_pins) or any(state.finished for state in self._reqs_to_load.values())

    def has_pending_push_work(self) -> bool:
        return (
            self.has_pending_evictions()
            or bool(self._prefetch_pins)
            or (not self.mori_batch_loads and bool(self._reqs_to_load))
        )

    def peek_pending_restore(self, req_id: str) -> HybridRestorePlan | None:
        pending = self._pending_restore.get(req_id)
        return pending[0] if pending is not None else None

    def _free_pending_restore(self, req_id: str) -> None:
        pending = self._pending_restore.pop(req_id, None)
        if pending is not None and pending[1]:
            self.cpu_block_pool.free_blocks(reversed(pending[1]))

    def _match_group_restore(self, request: Request, num_computed_tokens: int) -> tuple[int | None, bool]:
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

    def _allocate_group_restore(self, request: Request, blocks: KVCacheBlocks, num_external_tokens: int) -> None:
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

        pairs: list[tuple[RadixNode, int, KVCacheBlock, KVCacheBlock]] = []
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
        tree.reserve_load_pairs([(node, g, dst.block_id, src.block_id) for node, g, dst, src in pairs])
        self._reqs_to_load[req_id] = LoadRequestState(
            request=request,
            transfer_meta=TransferMeta(gpu_dst_ids, cpu_src_ids),
        )

    def _release_group_load(self, req_id: str) -> None:
        pairs = self._active_restore_pairs.pop(req_id, None)
        if pairs is not None:
            gpu_pool = self._gpu_block_pool
            if self._tree is not None:
                self._tree.release_load_pairs([(node, g) for node, g, _dst, _src in pairs])
            if gpu_pool is not None:
                gpu_pool.pin_dma([dst.block_id for _, _, dst, _ in pairs], -1)
            self.cpu_block_pool.pin_dma([src.block_id for _, _, _, src in pairs], -1)

    def _publish_group_loads(self, connector_output: KVConnectorOutput) -> None:
        tree = self._tree
        gpu_pool = self._gpu_block_pool
        if tree is None or gpu_pool is None:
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
                tree.publish(gpu_dst, node.key, parent_key, node.program, group_id=gid)
            if state.request.block_hashes:
                plan_pages = max((node.depth for node, _, _, _ in pairs), default=0)
                if plan_pages > 0:
                    tree.touch_prefix(state.request.block_hashes, plan_pages)
