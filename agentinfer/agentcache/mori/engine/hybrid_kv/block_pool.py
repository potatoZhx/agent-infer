# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""Hybrid eviction policy around the native GPU allocator and reference counts."""

from collections import OrderedDict, defaultdict
from enum import IntEnum
from heapq import heappop, heappush
from itertools import chain

from vllm.v1.core.kv_cache_utils import get_block_hash, get_group_id, make_block_hash_with_group_id

from agentinfer.scheduling.transitions import ProgramPlacement


class CacheClass(IntEnum):
    RECLAIMABLE = 0
    WARM = 1
    ACTING_FULL = 2


class _EvictionTier:
    """FIFO at equal depth, with Full descendants before their ancestors."""

    def __init__(self):
        self.raw = OrderedDict()
        self.full = {}
        self.depths = []
        self.size = 0

    def add(self, block, depth, *, front=False):
        if depth:
            bucket = self.full.get(depth)
            if bucket is None:
                bucket = self.full[depth] = OrderedDict()
                heappush(self.depths, -depth)
        else:
            bucket = self.raw
        bucket[block.block_id] = block
        if front:
            bucket.move_to_end(block.block_id, last=False)
        self.size += 1

    def remove(self, bid, depth):
        del (self.full[depth] if depth else self.raw)[bid]
        self.size -= 1

    def pop(self):
        if self.raw:
            return self.raw.popitem(last=False)[1]
        while not self.full[-self.depths[0]]:
            del self.full[-heappop(self.depths)]
        return self.full[-self.depths[0]].popitem(last=False)[1]


class _PriorityFreeQueue:
    """Native queue protocol. The allocator still owns all real reference counts."""

    def __init__(self, policy):
        self.policy = policy
        self.tiers = tuple(_EvictionTier() for _ in CacheClass)
        self.num_free_blocks = 0
        self.location = [-1] * len(policy.pool.blocks)
        self.append_n(policy.pool.blocks[1:])

    def _add(self, block, *, front=False):
        bid = block.block_id
        tier = self.policy.cache_class[bid] if block.block_hash is not None else CacheClass.RECLAIMABLE
        self.location[bid] = tier
        self.tiers[tier].add(block, self.policy.full_depth[bid], front=front)
        self.num_free_blocks += 1

    def append_n(self, blocks):
        for block in blocks:
            self._add(block)

    def prepend_n(self, blocks):
        for block in reversed(blocks):
            self._add(block, front=True)

    def remove(self, block):
        bid = block.block_id
        self.tiers[self.location[bid]].remove(bid, self.policy.full_depth[bid])
        self.location[bid] = -1
        self.num_free_blocks -= 1

    def popleft_n(self, count):
        result = []
        for tier in self.tiers:
            take = min(count, tier.size)
            for _ in range(take):
                block = tier.pop()
                self.location[block.block_id] = -1
                result.append(block)
            tier.size -= take
            count -= take
            if not count:
                break
        self.num_free_blocks -= len(result)
        self.policy.reuse(result)
        return result

    def iter_blocks_after(self, cursor):
        seen = cursor is None or self.location[cursor.block_id] < 0
        for tier in self.tiers:
            for block in chain(tier.raw.values(), *(tier.full[d].values() for d in sorted(tier.full, reverse=True))):
                if seen:
                    yield block
                elif block is cursor:
                    seen = True

    def get_all_free_blocks(self):
        return list(self.iter_blocks_after(None))


class _Replica:
    """A published GPU or host alias, allocated only at a cache boundary."""

    __slots__ = ("aliases", "block", "key")

    def __init__(self, key, block, aliases):
        self.key = key
        self.block = block
        self.aliases = aliases


class HybridMoriBlockPool:
    """Flat scheduler-side GPU metadata with soft, Full-only bundle ownership."""

    soft_bundles = True

    def __init__(self, pool, cpu_pool, full_groups):
        self.pool = pool
        self.cpu_pool = cpu_pool
        self.full_groups = full_groups
        size = len(pool.blocks)
        self.alloc_gen = [0] * size
        self.dma_pins = [0] * size
        self.store_pins = [0] * size
        self.cow_fence = [0] * size
        self.cache_class = bytearray(size)
        self.full_depth = [0] * size
        self.group_id = [-1] * size
        self.resident_rows = [0] * size
        self.shared_sparse_refs = 0
        self.d2h_runway = 0
        self._rows = {}
        self._bundles = {}
        self._warm_slots = {}
        self._owners = defaultdict(set)
        self._placements = {}
        self.slots = {}
        self.prefix_epoch = 0
        self.host_epoch = 0
        self.on_alias_change = None
        self.on_adopt = None
        self.reconciliation_drift = self.row_reconciliation_drift = 0
        self.queue = pool.free_block_queue = _PriorityFreeQueue(self)
        # Native explicitly evicts invalidated hashes without reusing the slot.
        evict = pool.evict_blocks
        reset = pool.reset_prefix_cache
        move_hashes = pool.move_block_hashes

        def evict_blocks(ids):
            evict(ids)
            if ids:
                self.prefix_epoch += 1
            for bid in ids:
                self._unpublish(bid)
                self._forget_bundle_slot(bid)
                self.depth_changed(self.pool.blocks[bid], 0)

        def reset_prefix_cache():
            if not reset():
                return False
            self.prefix_epoch += 1
            for key in tuple(self.slots):
                if key >= 0:
                    self._unpublish(key)
                    self._forget_bundle_slot(key)
                    self.depth_changed(self.pool.blocks[key], 0)
            return True

        def move_block_hashes(src, dst):
            move_hashes(src, dst)
            source, target = src.block_id, dst.block_id
            for owner in self._owners.pop(source, ()):
                for table in (self._bundles, self._warm_slots):
                    if source in (slots := table.get(owner, ())):
                        slots.remove(source)
                        slots.add(target)
                self._owners[target].add(owner)
            self._unpublish(source)
            self._reclassify(source)
            self.depth_changed(src, 0)
            self.publish((dst,))
            self._reclassify(target)

        pool.move_block_hashes = move_block_hashes
        pool.evict_blocks = evict_blocks
        pool.reset_prefix_cache = reset_prefix_cache

    def reuse(self, blocks):
        for block in blocks:
            bid = block.block_id
            assert not self.dma_pins[bid] and not self.cow_fence[bid], (
                bid,
                self.dma_pins[bid],
                self.store_pins[bid],
                self.cow_fence[bid],
                block.ref_cnt,
            )
            self.alloc_gen[bid] += 1
            if block.block_hash is not None:
                self.prefix_epoch += 1
                self._unpublish(bid)
            if self.cache_class[bid] or bid in self._owners:
                self._forget_bundle_slot(bid)
            self.full_depth[bid] = 0
            self.group_id[bid] = -1

    def _unpublish(self, key):
        if (slot := self.slots.pop(key, None)) is not None:
            if key >= 0:
                self.prefix_epoch += 1
            old, slot.aliases = slot.aliases, frozenset()
            self.on_alias_change(slot, old)

    def publish(self, blocks, *, host=False):
        pool = self.cpu_pool if host else self.pool
        changed = False
        for block in blocks:
            bhash = block.block_hash
            if bhash is None:
                continue
            bid = block.block_id
            key = ~bid if host else bid
            aliases = frozenset(
                (get_block_hash(h), get_group_id(h))
                for h in chain((bhash,), pool.cached_block_hashes_by_block.get(bid, ()))
            )
            previous = self.slots.get(key)
            old = previous.aliases if previous is not None else frozenset()
            if old != aliases:
                slot = self.slots[key] = _Replica(key, block, aliases)
                self.on_alias_change(slot, old)
                changed = True
        if changed:
            if host:
                self.host_epoch += 1
            else:
                self.prefix_epoch += 1

    def reset_host(self):
        self.host_epoch += 1
        for key in tuple(self.slots):
            if key < 0:
                self._unpublish(key)

    def retire_host_blocks(self, block_ids):
        if block_ids:
            self.host_epoch += 1
            for bid in block_ids:
                self._unpublish(~bid)

    def tier_for(self, key):
        return "hbm" if key >= 0 else "dram"

    def valid_replica(self, key, page, group):
        pool, bid = (self.pool, key) if key >= 0 else (self.cpu_pool, ~key)
        return pool.cached_block_hash_to_block.contain(make_block_hash_with_group_id(page, group), bid)

    def _reclaimable_slot(self, slot):
        key = slot.key
        return not (slot.block.ref_cnt or (key >= 0 and (self.dma_pins[key] or self.cow_fence[key])))

    def has_reuse_watcher(self, key):
        return key >= 0 and key in self.pool._reuse_watchers

    def free_blocks(self, pool):
        return pool.get_num_free_blocks()

    def reconcile(self):
        used = sum(block.ref_cnt > 0 for block in self.pool.blocks if not block.is_null)
        expected = len(self.pool.blocks) - 1 - self.pool.get_num_free_blocks()
        self.reconciliation_drift = max(self.reconciliation_drift, abs(used - expected))

    def bundle(self, owner):
        return self._bundles.get(owner, ())

    def _reclassify(self, bid):
        owners = self._owners.get(bid, ())
        if self.is_sparse(bid):
            warm = any(self._placements.get(ref) == CacheClass.WARM for ref in owners)
            tier = CacheClass.WARM if warm else CacheClass.RECLAIMABLE
        else:
            tier = max(
                (self._placements[ref] for ref in owners if ref in self._placements), default=CacheClass.RECLAIMABLE
            )
            if len(owners) > 1:
                tier = CacheClass.ACTING_FULL
        if tier == self.cache_class[bid]:
            return
        block = self.pool.blocks[bid]
        free = self.queue.location[bid] >= 0
        if free:
            self.queue.remove(block)
        self.cache_class[bid] = tier
        if free:
            self.queue._add(block)

    def _forget_bundle_slot(self, bid):
        for owner in self._owners.pop(bid, ()):
            for table in (self._bundles, self._warm_slots):
                if (slots := table.get(owner)) is not None:
                    slots.discard(bid)
                    if not slots:
                        del table[owner]
        if self.cache_class[bid]:
            self._reclassify(bid)

    def set_placement(self, owner, placement):
        if placement is None or placement is ProgramPlacement.INACTIVE:
            self.protect_bundle(owner, self.pool, ())
            self._placements.pop(owner, None)
            return
        self._placements[owner] = (
            CacheClass.ACTING_FULL if placement is ProgramPlacement.INTERACTIVE else CacheClass.WARM
        )
        for bid in chain(self.bundle(owner), self._warm_slots.get(owner, ())):
            self._reclassify(bid)

    def protect_bundle(self, owner, pool, blocks, *, warm_candidates=()):
        new = {
            block.block_id
            for block in blocks
            if block.block_hash is not None and get_group_id(block.block_hash) in self.full_groups
        }
        warm = {block.block_id for block in warm_candidates if block.block_hash is not None} - new
        old = set(self.bundle(owner)) | set(self._warm_slots.get(owner, ()))
        added = (new | warm) - old
        removed = old - new - warm
        for bid in added:
            self._owners[bid].add(owner)
            self._reclassify(bid)
        for bid in removed:
            self._owners[bid].remove(owner)
            if not self._owners[bid]:
                del self._owners[bid]
            self._reclassify(bid)
        for table, ids in ((self._bundles, new), (self._warm_slots, warm)):
            if ids:
                table[owner] = ids
            else:
                table.pop(owner, None)

    def observe_tables(self, managers):
        from agentinfer.agentcache.mori.engine.hybrid_kv.occupancy import _ObservedRow, _ObservedTables

        for group, manager in enumerate(managers):
            assert not manager.req_to_blocks
            manager.req_to_blocks = _ObservedTables(
                lambda req_id, group=group: _ObservedRow(
                    lambda removed, added: self._row_changed(req_id, group, len(managers), removed, added)
                )
            )

    def _row_changed(self, req_id, group, width, removed, added):
        row = self._rows.get(req_id)
        if row is None:
            row = self._rows[req_id] = tuple(set() for _ in range(width))
        ids = row[group]
        # A physical slot occurs at most once in a positional row. Ignore null padding.
        for block in removed:
            bid = block.block_id
            if bid in ids:
                ids.remove(bid)
                self._resident_delta(bid, -1)
        for block in added:
            bid = block.block_id
            if not block.is_null and bid not in ids:
                ids.add(bid)
                self.group_id[bid] = group
                self._resident_delta(bid, 1)

    def _resident_delta(self, bid, delta):
        before = self.resident_rows[bid]
        after = before + delta
        self.resident_rows[bid] = after
        if (before > 1 or after > 1 or self.store_pins[bid]) and self.is_sparse(bid):
            self.shared_sparse_refs += max(0, after - 1) - max(0, before - 1)
            if self.store_pins[bid]:
                self.d2h_runway += bool(after) - bool(before)

    def is_sparse(self, bid):
        group = self.group_id[bid]
        if group < 0:
            bhash = self.pool.blocks[bid].block_hash
            return bhash is not None and get_group_id(bhash) not in self.full_groups
        return group not in self.full_groups

    def child_groups(self, req_id):
        return self._rows.get(req_id, ())

    def resident_children(self):
        return self._rows.keys()

    def forget_child(self, req_id):
        for group in self._rows.pop(req_id, ()):
            for bid in group:
                self._resident_delta(bid, -1)

    def transfer(self, ids, delta, *, store=False):
        for bid in ids:
            self.dma_pins[bid] += delta
            if store:
                before = self.store_pins[bid]
                self.store_pins[bid] += delta
                if self.resident_rows[bid] and self.is_sparse(bid):
                    self.d2h_runway += bool(self.store_pins[bid]) - bool(before)

    def depth_changed(self, block, depth):
        bid = block.block_id
        if self.full_depth[bid] != depth:
            free = self.queue.location[bid] >= 0
            if free:
                self.queue.remove(block)
            self.full_depth[bid] = depth
            if free:
                self.queue._add(block)
