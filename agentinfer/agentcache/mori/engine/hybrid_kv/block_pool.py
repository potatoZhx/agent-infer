# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""Physical GPU and Host block pools delegated to the authoritative HybridHiRadix."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashWithGroupId,
    KVCacheBlock,
    get_block_hash,
    get_group_id,
)

if TYPE_CHECKING:
    from agentinfer.agentcache.mori.engine.hybrid_kv.hiradix import _HybridTierIndex


class HybridMoriBlockPool(BlockPool):
    """Native physical BlockPool whose prefix lookup and eviction belong to HybridHiRadix."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        size = len(self.blocks)
        self.alloc_gen = [0] * size
        self.dma_pins = [0] * size
        self.group_id = [-1] * size
        self.prefix_epoch = 0
        self._tier_index: _HybridTierIndex | None = None
        self._hiradix_owns_prefix_index = False

    @property
    def hiradix_index(self) -> _HybridTierIndex | None:
        return self._tier_index if self._hiradix_owns_prefix_index else None

    def get_cached_block(self, block_hash: BlockHash, kv_cache_group_ids: list[int]) -> list[KVCacheBlock] | None:
        """Query HybridHiRadix directly when it owns the prefix index."""
        index = self.hiradix_index
        if index is None:
            return super().get_cached_block(block_hash, kv_cache_group_ids)
        page = index.tree.pages.get(block_hash)
        if page is None:
            return None
        groups = index.groups_for_page(page)
        blocks = []
        for group_id in kv_cache_group_ids:
            replicas = groups[group_id] if group_id < len(groups) else ()
            if not replicas:
                return None
            block = next(iter(replicas.values()))
            if not index.valid_replica(block.block_id):
                return None
            blocks.append(block)
        return blocks

    def _insert_block_hash(
        self, block_hash_with_group_id: BlockHashWithGroupId, block: KVCacheBlock, num_tokens: int | None
    ) -> None:
        bid = block.block_id
        self.group_id[bid] = get_group_id(block_hash_with_group_id)
        if self.hiradix_index is None:
            super()._insert_block_hash(block_hash_with_group_id, block, num_tokens)
            return
        if block.block_hash is None:
            block.set_block_hash(block_hash_with_group_id, num_tokens=num_tokens)
        elif block.block_hash != block_hash_with_group_id:
            self.cached_block_hashes_by_block.setdefault(bid, set()).add(block_hash_with_group_id)
        self.prefix_epoch += 1

    def _remove_cached_block_hashes(self, block: KVCacheBlock) -> list[BlockHashWithGroupId]:
        bid = block.block_id
        self.group_id[bid] = -1
        if self.hiradix_index is None:
            return super()._remove_cached_block_hashes(block)
        hashes = [block.block_hash] if block.block_hash is not None else []
        hashes.extend(self.cached_block_hashes_by_block.pop(bid, ()))
        block.reset_hash()
        self.prefix_epoch += 1
        return hashes

    def move_block_hashes(self, src_block: KVCacheBlock, dst_block: KVCacheBlock) -> None:
        """Atomically rebind cached hashes on Mamba CoW redirect."""
        index = self._tier_index
        moved_gid = self.group_id[src_block.block_id]
        super().move_block_hashes(src_block, dst_block)
        if moved_gid >= 0:
            self.group_id[dst_block.block_id] = moved_gid
        if index is not None:
            index.on_block_moved(src_block.block_id, dst_block)
        self.prefix_epoch += 1

    def get_indexed_copy(self, key: BlockHashWithGroupId) -> KVCacheBlock | None:
        index = self.hiradix_index
        if index is None:
            return self.cached_block_hash_to_block.get_one_block(key)
        page = index.tree.pages.get(get_block_hash(key))
        if page is None:
            return None
        gid = get_group_id(key)
        groups = index.groups_for_page(page)
        if gid >= len(groups):
            return None
        for block in groups[gid].values():
            if block.block_hash == key and index.valid_replica(block.block_id):
                return block
        return None

    def get_usage(self) -> float:
        index = self.hiradix_index
        capacity = self.num_gpu_blocks - 1
        if index is None or not capacity:
            return super().get_usage()
        return (capacity - len(index.ready)) / capacity

    def get_new_blocks(self, num_blocks: int) -> list[KVCacheBlock]:
        if num_blocks <= 0:
            return []
        index = self._tier_index
        if index is None:
            blocks = super().get_new_blocks(num_blocks)
            for block in blocks:
                self.alloc_gen[block.block_id] += 1
            return blocks
        if num_blocks > self.get_num_free_blocks():
            raise ValueError(f"Cannot get {num_blocks} free blocks from the pool")

        selected = index.allocation_ids(num_blocks)
        if len(selected) != num_blocks or len(set(selected)) != num_blocks:
            raise RuntimeError("MORI HybridHiRadix allocation bypassed eviction planning")
        if any(not 0 < block_id < len(self.blocks) for block_id in selected):
            raise RuntimeError("MORI HybridHiRadix selected an invalid physical block ID")
        blocks = [self.blocks[block_id] for block_id in selected]
        if any(
            block.is_null
            or block.ref_cnt
            or self.dma_pins[block.block_id]
            or block.prev_free_block is None
            or block.next_free_block is None
            for block in blocks
        ):
            raise RuntimeError("MORI HybridHiRadix selected a pinned or active physical block")

        for block in blocks:
            self.free_block_queue.remove(block)
            index.on_block_allocated(block.block_id)
        if self._reuse_watchers:
            self._notify_reuse(blocks)
        for block in blocks:
            if self.enable_caching:
                self._maybe_evict_cached_block(block)
            block.ref_cnt += 1
            self.alloc_gen[block.block_id] += 1
            self.group_id[block.block_id] = -1
            if self.metrics_collector:
                self.metrics_collector.on_block_allocated(block)
        return blocks

    def unpin_blocks(
        self,
        blocks: Iterable[KVCacheBlock],
        on_reuse: Callable[[KVCacheBlock], None],
    ) -> None:
        index = self._tier_index
        if index is None:
            super().unpin_blocks(blocks, on_reuse)
            return
        released: list[KVCacheBlock] = []
        for block in blocks:
            assert block.ref_cnt > 0 and not block.is_null
            block.ref_cnt -= 1
            self._reuse_watchers[block.block_id] = on_reuse
            if block.ref_cnt == 0:
                released.append(block)
        self.free_block_queue.append_n(released)
        for block in released:
            index.on_block_ready(block.block_id)
        if not index.host and not self.enable_kv_cache_events:
            index.discard_released_replicas(released)

    def is_idle_cached_block(self, block_id: int) -> bool:
        block = self.blocks[block_id]
        return (
            block.ref_cnt == 0
            and not self.dma_pins[block_id]
            and block.block_hash is not None
            and block_id not in self._reuse_watchers
        )

    def pin_dma(self, block_ids: Iterable[int], delta: int) -> None:
        """Track explicit DMA transfer pins on live GPU or Host physical slots."""
        index = self._tier_index
        for bid in block_ids:
            next_pin = self.dma_pins[bid] + delta
            if next_pin < 0:
                raise RuntimeError(f"Negative DMA pin count on block {bid}")
            self.dma_pins[bid] = next_pin
            if index is not None:
                index.refresh_block(bid)

    def touch(self, blocks: Sequence[KVCacheBlock]) -> None:
        index = self._tier_index
        if index is None:
            super().touch(blocks)
            return
        for block in blocks:
            if block.ref_cnt == 0 and not block.is_null:
                self.free_block_queue.remove(block)
                index.on_block_pinned(block.block_id)
            block.ref_cnt += 1
            if self.metrics_collector:
                self.metrics_collector.on_block_accessed(block)

    def free_blocks(self, ordered_blocks: Iterable[KVCacheBlock]) -> None:
        index = self._tier_index
        if index is None:
            super().free_blocks(ordered_blocks)
            return
        blocks_to_evict_last = []
        blocks_to_evict_first = []
        other_pools: dict[BlockPool, list[KVCacheBlock]] = {}
        for block in ordered_blocks:
            if block.pool is not None and block.pool is not self:
                other_pools.setdefault(block.pool, []).append(block)
                continue
            block.ref_cnt -= 1
            if block.ref_cnt == 0 and not block.is_null:
                if block.block_hash is None or not self.enable_caching:
                    blocks_to_evict_first.append(block)
                else:
                    blocks_to_evict_last.append(block)

        self.free_block_queue.prepend_n(blocks_to_evict_first)
        self.free_block_queue.append_n(blocks_to_evict_last)
        for block in (*blocks_to_evict_first, *blocks_to_evict_last):
            index.on_block_ready(block.block_id)
        if not index.host and not self.enable_kv_cache_events:
            index.discard_released_replicas(blocks_to_evict_last)
        for pool, blocks in other_pools.items():
            pool.free_blocks(blocks)

    def evict_blocks(self, block_ids: set[int]) -> None:
        super().evict_blocks(block_ids)
        if block_ids:
            self.prefix_epoch += 1
        if (index := self._tier_index) is not None:
            for block_id in block_ids:
                self.group_id[block_id] = -1
                if self.blocks[block_id].block_hash is None:
                    index.on_block_removed(block_id)

    def reset_prefix_cache(self) -> bool:
        if not super().reset_prefix_cache():
            return False
        self.prefix_epoch += 1
        for bid in range(len(self.group_id)):
            self.group_id[bid] = -1
        if (index := self._tier_index) is not None:
            index.on_cache_reset()
            for block in self.free_block_queue.get_all_free_blocks():
                index.on_block_ready(block.block_id)
        return True

    def bind_hiradix_index(self, index: _HybridTierIndex, *, authoritative: bool = True) -> None:
        if self._tier_index is index:
            if authoritative:
                self._hiradix_owns_prefix_index = True
            return
        if self._tier_index is not None or index.pool is not self:
            raise RuntimeError("invalid HybridHiRadix tier binding for the physical block pool")
        self._tier_index = index
        self._hiradix_owns_prefix_index = authoritative
        index.on_cache_reset()
        for block in self.free_block_queue.get_all_free_blocks():
            index.on_block_ready(block.block_id)

    def unbind_hiradix_index(self, index: _HybridTierIndex) -> None:
        if self._tier_index is index:
            self._tier_index = None
            self._hiradix_owns_prefix_index = False
