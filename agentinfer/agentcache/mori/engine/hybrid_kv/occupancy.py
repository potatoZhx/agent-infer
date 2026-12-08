# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""Observe native pool ownership without changing its allocation order."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field

from vllm.v1.core.kv_cache_utils import get_block_hash, get_group_id

from agentinfer.scheduling.domain import ProgramRef


@dataclass(frozen=True, slots=True)
class SlotKey:
    tier: str
    pool_id: int
    block_id: int
    alloc_gen: int


@dataclass(slots=True)
class PhysicalSlot:
    key: SlotKey
    ref_cnt: int = 0
    dma_pins: int = 0
    protected: bool = False
    cow_pending: bool = False
    aliases: set[tuple[bytes, int]] = field(default_factory=set)
    group_ids: set[int] = field(default_factory=set)
    owner_programs: set[ProgramRef] = field(default_factory=set)


class _ObservedRow(list):
    """Mirror mutations to native block tables, including trims and CoW redirects."""

    def __init__(self, changed):
        super().__init__()
        self.changed = changed

    def append(self, block):
        super().append(block)
        self.changed((), (block,))

    def extend(self, blocks):
        blocks = list(blocks)
        super().extend(blocks)
        self.changed((), blocks)

    def __setitem__(self, index, blocks):
        old = self[index]
        if isinstance(index, slice):
            blocks = list(blocks)
            super().__setitem__(index, blocks)
            self.changed(old, blocks)
        else:
            super().__setitem__(index, blocks)
            self.changed((old,), (blocks,))

    def __delitem__(self, index):
        old = self[index]
        super().__delitem__(index)
        self.changed(old if isinstance(index, slice) else (old,), ())

    def __iadd__(self, blocks):
        self.extend(blocks)
        return self

    def pop(self, index=-1):
        old = super().pop(index)
        self.changed((old,), ())
        return old

    def clear(self):
        del self[:]


class _ObservedTables(dict):
    def __init__(self, new_row):
        super().__init__()
        self.new_row = new_row

    def __missing__(self, req_id):
        row = self[req_id] = self.new_row(req_id)
        return row


class HybridOccupancy:
    """Count physical slots once even when several children or Programs use them."""

    def __init__(self):
        self.slots: dict[SlotKey, PhysicalSlot] = {}
        self._current = {}
        self._pools = {}
        self._native_pools = {}
        self._generation = Counter()
        self._used = Counter()
        self._reclaimable = Counter()
        self._owner_refs = defaultdict(Counter)
        self._children = {}
        self._row_refs = {}
        self._resident_rows = Counter()
        self._bundles = {}
        self._bundle_owners = defaultdict(set)
        self.row_reconciliation_drift = 0
        self._transfer_slots = set()
        self.active_union_blocks = Counter()
        self.held_blocks = defaultdict(Counter)
        self.exclusive_blocks = defaultdict(Counter)
        self.reconciliation_drift = 0
        self.on_alias_change = None
        self.on_adopt = None

    @property
    def reclaimable_blocks(self):
        return self._reclaimable.copy()

    def shared_blocks(self, owner, tier="hbm"):
        return self.held_blocks[tier][owner] - self.exclusive_blocks[tier][owner]

    def key_for(self, pool, block_id):
        return self._current.get((id(pool), block_id))

    def has_reuse_watcher(self, key):
        return key.block_id in self._native_pools[key.pool_id]._reuse_watchers

    def free_blocks(self, block_pool):
        accounted_free = block_pool.num_gpu_blocks - 1 - self._used[id(block_pool)]
        return min(accounted_free, block_pool.get_num_free_blocks())

    def reconcile(self, block_pool):
        actual = block_pool.num_gpu_blocks - 1 - block_pool.get_num_free_blocks()
        drift = abs(self._used[id(block_pool)] - actual)
        self.reconciliation_drift = max(self.reconciliation_drift, drift)
        return drift

    def reconcile_slots(self, pool):
        drift = 0
        for block in pool.blocks:
            if block.is_null:
                continue
            slot = self.slots.get(self.key_for(pool, block.block_id))
            drift += abs(block.ref_cnt - (slot.ref_cnt if slot is not None else 0))
            if slot is not None:
                aliases = set(pool.cached_block_hashes_by_block.get(block.block_id, ()))
                if block.block_hash is not None:
                    aliases.add(block.block_hash)
                drift += len(slot.aliases ^ {(get_block_hash(alias), get_group_id(alias)) for alias in aliases})
        self.reconciliation_drift = max(self.reconciliation_drift, drift)
        return drift

    def _reclaimable_slot(self, slot):
        return not (slot.ref_cnt or slot.dma_pins or slot.cow_pending or slot.protected or slot.owner_programs)

    def _record(self, pool, block, *, allocate=False):
        if block.is_null:
            return
        address = (id(pool), block.block_id)
        key = self._current.get(address)
        if allocate or key is None:
            if key is not None:
                previous = self.slots.pop(key)
                self._used[id(pool)] -= bool(previous.ref_cnt)
                for owner in tuple(previous.owner_programs):
                    self._change_owner(previous, owner, -self._owner_refs[key][owner])
                self._reclaimable[key.tier] -= self._reclaimable_slot(previous)
                if self.on_alias_change:
                    old_aliases, previous.aliases = previous.aliases, set()
                    self.on_alias_change(previous, old_aliases)
            self._generation[address] += 1
            key = SlotKey(self._pools[id(pool)], id(pool), block.block_id, self._generation[address])
            self._current[address] = key
            self.slots[key] = PhysicalSlot(key, ref_cnt=block.ref_cnt)
            self._used[id(pool)] += bool(block.ref_cnt)
            self._reclaimable[key.tier] += self._reclaimable_slot(self.slots[key])
        slot = self.slots[key]
        reclaimable = self._reclaimable_slot(slot)
        adopted = block.ref_cnt > 0 and slot.ref_cnt == 0
        self._used[id(pool)] += bool(block.ref_cnt) - bool(slot.ref_cnt)
        slot.ref_cnt = block.ref_cnt
        if adopted and self.on_adopt:
            self.on_adopt(slot)
        self._reclaimable[key.tier] += self._reclaimable_slot(slot) - reclaimable
        aliases = set(pool.cached_block_hashes_by_block.get(block.block_id, ()))
        if block.block_hash is not None:
            aliases.add(block.block_hash)
        aliases = {(get_block_hash(alias), get_group_id(alias)) for alias in aliases}
        old = slot.aliases
        if aliases != old:
            slot.aliases = aliases
            slot.group_ids.update(group for _, group in aliases)
            if self.on_alias_change:
                self.on_alias_change(slot, old)
            if old - aliases:
                for owner in tuple(self._bundle_owners.get(key, ())):
                    self.protect_bundle(owner, pool, ())

    def _change_owner(self, slot, owner, delta):
        key = slot.key
        refs = self._owner_refs[key]
        before = refs[owner]
        after = before + delta
        if bool(before) == bool(after):
            refs[owner] = after
            return
        reclaimable = self._reclaimable_slot(slot)
        owners = slot.owner_programs
        tier = key.tier
        if len(owners) == 1:
            self.exclusive_blocks[tier][next(iter(owners))] -= 1
        if after:
            self.active_union_blocks[tier] += not owners
            refs[owner] = after
            owners.add(owner)
            self.held_blocks[tier][owner] += 1
        else:
            owners.remove(owner)
            del refs[owner]
            self.held_blocks[tier][owner] -= 1
            self.active_union_blocks[tier] -= not owners
            if not owners:
                del self._owner_refs[key]
        if len(owners) == 1:
            self.exclusive_blocks[tier][next(iter(owners))] += 1
        now_reclaimable = self._reclaimable_slot(slot)
        self._reclaimable[tier] += now_reclaimable - reclaimable
        if reclaimable and not now_reclaimable and self.on_adopt:
            self.on_adopt(slot)

    def observe_tables(self, managers, owner_for):
        for group, manager in enumerate(managers):
            pool = manager.block_pool
            assert not manager.req_to_blocks
            manager.req_to_blocks = _ObservedTables(
                lambda req_id, group=group, pool=pool: _ObservedRow(
                    lambda removed, added: self._row_changed(
                        req_id, owner_for(req_id), group, len(managers), pool, removed, added
                    )
                )
            )

    def _row_changed(self, child, owner, group, width, pool, removed, added):
        groups = self._children.setdefault(child, (owner, tuple(set() for _ in range(width))))[1]
        all_refs, group_refs = self._row_refs.setdefault(child, (Counter(), tuple(Counter() for _ in range(width))))
        changes = Counter(self.key_for(pool, block.block_id) for block in added if not block.is_null)
        changes.subtract(self.key_for(pool, block.block_id) for block in removed if not block.is_null)
        for key, delta in changes.items():
            if not delta or key is None:
                continue
            group_refs[group][key] += delta
            if group_refs[group][key]:
                groups[group].add(key)
                self.slots[key].group_ids.add(group)
            else:
                del group_refs[group][key]
                groups[group].remove(key)
            before = all_refs[key]
            all_refs[key] += delta
            if before and not all_refs[key]:
                del all_refs[key]
                self._resident_rows[key] -= 1
                if not self._resident_rows[key]:
                    del self._resident_rows[key]
                if owner is not None:
                    self._change_owner(self.slots[key], owner, -1)
            elif not before and all_refs[key]:
                self._resident_rows[key] += 1
                if owner is not None:
                    self._change_owner(self.slots[key], owner, 1)

    def observe_load(self, child, owner, cpu, gpu, transfer, width):
        groups = tuple(set() for _ in range(width))
        for cpu_id, gpu_id in zip(transfer.cpu_block_ids, transfer.gpu_block_ids, strict=True):
            source = self.slots[self.key_for(cpu, cpu_id)]
            destination = self.slots[self.key_for(gpu, gpu_id)]
            for group in source.group_ids & destination.group_ids:
                groups[group].add(source.key)
        self._children[child] = owner, groups
        if owner is not None:
            for key in set().union(*groups):
                self._change_owner(self.slots[key], owner, 1)

    def update_child(self, child_id, owner, groups, pool):
        # Snapshot API for external observations and independent reconciliation tests.
        self.forget_child(child_id)
        for group, blocks in enumerate(groups):
            self._row_changed(child_id, owner, group, len(groups), pool, (), blocks)

    def child_groups(self, child_id):
        return self._children.get(child_id, (None, ()))[1]

    def has_resident_row(self, key):
        return bool(self._resident_rows[key])

    def reconcile_child(self, child, groups, pool):
        expected = tuple({self.key_for(pool, b.block_id) for b in group if not b.is_null} for group in groups)
        observed = self.child_groups(child) or tuple(set() for _ in expected)
        drift = sum(len(a ^ b) for a, b in zip(expected, observed, strict=True))
        self.row_reconciliation_drift = max(self.row_reconciliation_drift, drift)
        return drift

    def forget_child(self, child_id):
        owner, groups = self._children.pop(child_id, (None, ()))
        rows = self._row_refs.pop(child_id, None)
        for key in set().union(*groups):
            if rows is not None:
                self._resident_rows[key] -= 1
                if not self._resident_rows[key]:
                    del self._resident_rows[key]
            if owner is not None and key in self.slots:
                self._change_owner(self.slots[key], owner, -1)

    def protected_bundle_keys(self, *, excluding_owner=None):
        keys = self._bundle_owners.keys()
        if excluding_owner is None:
            return keys
        return keys - {key for key in self.bundle(excluding_owner) if len(self._bundle_owners[key]) == 1}

    def bundle(self, owner):
        return self._bundles.get(owner, set())

    def protect_bundle(self, owner, pool, blocks):
        keys = {self.key_for(pool, block.block_id) for block in blocks if not block.is_null} - {None}
        self._replace_bundle(owner, pool, keys)

    def _replace_bundle(self, owner, pool, new):
        old = self.bundle(owner)
        added = new - old
        pool.touch([pool.blocks[key.block_id] for key in added])
        for key in added:
            self._bundle_owners[key].add(owner)
            self._change_owner(self.slots[key], owner, 1)
        removed = old - new
        if removed:
            pool.free_blocks([pool.blocks[key.block_id] for key in removed])
            for key in removed:
                owners = self._bundle_owners[key]
                owners.remove(owner)
                if not owners:
                    del self._bundle_owners[key]
                self._change_owner(self.slots[key], owner, -1)
        if new:
            self._bundles[owner] = new
        else:
            self._bundles.pop(owner, None)

    def update_fences(self, dma, cow, deferred=()):
        current = set(dma) | set(cow) | set(deferred)
        for key in (self._transfer_slots | current) - {None}:
            if (slot := self.slots.get(key)) is not None:
                pool = self._native_pools[key.pool_id]
                self._record(pool, pool.blocks[key.block_id])
                reclaimable = self._reclaimable_slot(slot)
                slot.dma_pins = dma.get(key, 0)
                slot.cow_pending = key in cow
                slot.protected = key in deferred
                now_reclaimable = self._reclaimable_slot(slot)
                self._reclaimable[key.tier] += now_reclaimable - reclaimable
                if reclaimable and not now_reclaimable and self.on_adopt:
                    self.on_adopt(slot)
        self._transfer_slots = current

    def observe_pool(self, pool, tier):
        """Attach to native events, including calls made by the connector."""
        self._pools[id(pool)] = tier
        self._native_pools[id(pool)] = pool
        self._reclaimable[tier] += pool.get_num_free_blocks()
        # Empty slots are registered on their first allocation.
        for block in pool.blocks:
            if not block.is_null and (block.ref_cnt or block.block_hash is not None):
                self._record(pool, block)
                self._reclaimable[tier] -= not block.ref_cnt

        get_new = pool.get_new_blocks
        touch = pool.touch
        free = pool.free_blocks
        unpin = pool.unpin_blocks
        insert_hash = pool._insert_block_hash
        remove_hashes = pool._remove_cached_block_hashes
        reset = pool.reset_prefix_cache

        def get_new_blocks(count):
            blocks = get_new(count)
            for block in blocks:
                if self.key_for(pool, block.block_id) is None:
                    self._reclaimable[tier] -= 1
                self._record(pool, block, allocate=True)
            self.reconcile(pool)
            return blocks

        def touch_blocks(blocks):
            touch(blocks)
            for block in blocks:
                self._record(pool, block)
            self.reconcile(pool)

        def free_blocks(blocks):
            blocks = tuple(blocks)
            free(blocks)
            for block in blocks:
                if block.pool is None or block.pool is pool:
                    self._record(pool, block)
            self.reconcile(pool)

        def unpin_blocks(blocks, on_reuse):
            blocks = tuple(blocks)
            unpin(blocks, on_reuse)
            for block in blocks:
                self._record(pool, block)
            self.reconcile(pool)

        def insert(key, block, num_tokens):
            insert_hash(key, block, num_tokens)
            self._record(pool, block)

        def remove(block):
            hashes = remove_hashes(block)
            if self.key_for(pool, block.block_id) is not None:
                self._record(pool, block)
            return hashes

        def reset_cache():
            if not reset():
                return False
            for block in pool.blocks:
                if self.key_for(pool, block.block_id) is not None:
                    self._record(pool, block)
            self.reconcile(pool)
            return True

        pool.get_new_blocks = get_new_blocks
        pool.touch = touch_blocks
        pool.free_blocks = free_blocks
        pool.unpin_blocks = unpin_blocks
        pool._insert_block_hash = insert
        pool._remove_cached_block_hashes = remove
        pool.reset_prefix_cache = reset_cache
