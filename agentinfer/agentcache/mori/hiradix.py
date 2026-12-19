# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Two-tier HiRadix over native vLLM allocations, owned by the request KV manager."""

from __future__ import annotations

from bisect import bisect_left, insort
from collections import OrderedDict, defaultdict, deque
from dataclasses import dataclass, field, replace
from heapq import heapify, heappop, heappush
from itertools import chain, count, islice
from math import frexp, ldexp
from operator import attrgetter, itemgetter, length_hint
from time import perf_counter_ns, thread_time_ns
from typing import TYPE_CHECKING, NamedTuple

from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id

from agentinfer.agentcache.mori.programs import CacheClass, MoriProgramRegistry, request_program
from agentinfer.scheduling.clean_joint.v8 import acting_densities
from agentinfer.scheduling.domain import ProgramRef

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from vllm.config import VllmConfig
    from vllm.v1.core.kv_cache_utils import BlockHashWithGroupId, KVCacheBlock
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

    from agentinfer.agentcache.mori.block_pool import MoriBlockPool
    from agentinfer.agentcache.mori.clean_joint_v9 import NativeV9
    from agentinfer.agentcache.mori.offload import MoriHiCacheController


_DEVICE_ORDER = {CacheClass.INACTIVE: 0, CacheClass.IDLE: 1, CacheClass.BUSY: 2}
_HOST_ORDER = {CacheClass.INACTIVE: 0, CacheClass.BUSY: 2.5, CacheClass.IDLE: 2}
_DEV_QUOTE_KEY = itemgetter(0, 1, 2)
_HOST_QUOTE_KEY = itemgetter(0, 1)
LOAD_BACK_THRESHOLD = 10
V8_RECLAIM_BATCH_PAGES = 256
logger = init_logger("vllm.agentinfer.mori.hiradix")


def _set_mask_bit(masks, key, pos, present):
    mask = masks.get(key, 0)
    bit = 1 << pos
    updated = mask | bit if present else mask & ~bit
    if updated != mask:
        if updated:
            masks[key] = updated
        else:
            del masks[key]


@dataclass(slots=True, eq=False)
class RadixNode:
    parent: RadixNode | None
    children: dict[bytes, RadixNode] = field(default_factory=dict)
    key: bytes = b""
    device: dict[int, KVCacheBlock] = field(default_factory=dict)
    host: dict[int, KVCacheBlock] = field(default_factory=dict)
    # A radix edge ends at an insertion boundary, a partial match, or a fork.
    boundary: bool = False
    program: str | ProgramRef | None = None
    shared: bool = False
    stamped_for: ProgramRef | None = None
    accessed: int = 0
    load_epoch: int = -1
    write_epoch: int = -1
    device_children: int = 0
    depth: int = 0
    dev_ready: int = 0
    host_ready: int = 0
    host_only: int = 0
    is_host_leaf: bool = False
    leaf_backing: int | None = None


@dataclass(slots=True, eq=False)
class _OwnerBucket:
    owners: frozenset[ProgramRef | None]
    nodes: int = 0
    ready: int = 0
    dev_backed: int = 0
    dev_unbacked: int = 0
    host_only: int = 0
    dev_leaves: tuple[dict, dict] = field(default_factory=lambda: ({}, {}))
    host_leaves: dict = field(default_factory=dict)
    half: int = 0
    full: int = 0
    released: bool = False


@dataclass(frozen=True, slots=True)
class V8Protection:
    device: frozenset[int] = frozenset()
    host: frozenset[int] = frozenset()
    protect_hot: bool = True
    request: Request | None = None
    match: tuple[list[KVCacheBlock], list[KVCacheBlock]] | None = None
    hbm_return: bool = False


@dataclass(slots=True)
class _EvictionPlan:
    discard: list[int] = field(default_factory=list)
    stores: list[int] = field(default_factory=list)
    host_victims: list[int] = field(default_factory=list)
    cold: set[int] = field(default_factory=set)
    snapshot: tuple[int, int, V8Protection] | None = None
    steps: list[tuple[int, int]] = field(default_factory=list)


class _V8Index:
    """Maintain the physical ready union and its two time scales from pool callbacks."""

    def __init__(self, tree, factors, config):
        self.tree = tree
        self.factors = factors
        self.config = config
        self.by_node: dict[RadixNode, _OwnerBucket] = {}
        self.buckets: dict[frozenset[ProgramRef | None], _OwnerBucket] = {}
        self.reclaimable: dict[_OwnerBucket, None] = {}
        self.released_ready = 0
        self.price_changes: dict[_OwnerBucket, None] = {}
        self.membership: dict[ProgramRef, set[_OwnerBucket]] = defaultdict(set)
        self.hot = (set(), set())
        self.heat_revision = [0, 0]
        self.native_hot = 0
        self.totals = [0, 0]
        self.expiry = ([], [])
        self.spells = {}
        self.sequence = count()
        self.running_scale = 0
        self.native_acting: set[ProgramRef] = set()
        self.now = 0.0
        self.revision = 0
        self.prefix_revision = 0
        self.wait_next_hashes = set()
        self.readiness = 0
        self.peeks = {}
        self.offer_revision, self.offers = None, {}
        self.last_peek = None
        self.last_match = None
        self.matches = {}
        self.last_touch = None
        self.last_no_admit_state = None
        self.densities = {}
        self.paths = {tree.root: (True, True)}
        self.view = None
        self.protection: V8Protection | None = None
        self.drain = None
        self.drain_cohort = None
        self.decode_due = False
        self.capped = set()
        self.v9 = None

    def _bump_prefix(self):
        self.prefix_revision += 1
        self.matches.clear()
        self.wait_next_hashes.clear()

    def note_native_completion(self, ref, attempt, total_tokens, now):
        self.factors.global_factors.note_native_completion(
            ref, self.factors.for_program(ref), attempt, total_tokens, now
        )

    @property
    def scale(self):
        # An unreported completion gets the short hold even on an idle engine.
        return self.running_scale or int(self.native_hot > 0)

    @staticmethod
    def path(page, paths, host_removed):
        """Cache whether the prefix is device-only or readable across both tiers."""
        missing = []
        while page not in paths:
            missing.append(page)
            page = page.parent
        device, reachable = paths[page]
        for node in reversed(missing):
            device = device and bool(node.device)
            reachable = (
                device or reachable and bool(node.host) and (not host_removed or not node.host.keys() <= host_removed)
            )
            paths[node] = device, reachable
        return device, reachable

    @staticmethod
    def invalidate_path(page, paths):
        # Every cached descendant has a cached parent. Bindings keep parent
        # pointers stable, so a tier change can only affect this subtree.
        if paths.pop(page, None) is None:
            return
        stack = list(page.children.values())
        while stack:
            node = stack.pop()
            if paths.pop(node, None) is not None:
                stack.extend(node.children.values())

    def changed(self, ref, program):
        if self.v9 is not None:
            self.v9.invalidate_prices()
        self.densities.clear()
        self.last_no_admit_state = None
        for scale in range(2):
            self._heat(ref, scale, False)
        self.spells.pop(ref, None)
        self.native_acting.discard(ref)
        if program is not None and program.acting_since is not None:
            if program.native_acting:
                self.native_acting.add(ref)
            spell = self.spells[ref] = next(self.sequence)
            for scale in range(2):
                hold = program.hold_s if self.v9 is None else min(program.hold_s, self.v9.h_hbm / 2)
                deadline = program.acting_since + hold * (scale + 1) / 2
                heappush(self.expiry[scale], (deadline, spell, ref))
                self._heat(ref, scale, True)

    def retire(self, ref):
        if self.tree.hybrid is not None:
            self.tree.hybrid.forget_program(ref)
        self.changed(ref, None)
        buckets = self.membership.pop(ref, ())
        if self.v9 is not None:
            for bucket in buckets:
                if not bucket.released and all(
                    owner is not None and not self.tree.placement.has_program(owner) for owner in bucket.owners
                ):
                    bucket.released = True
                    self.released_ready += bucket.ready
        if self.drain_cohort is not None:
            age = self.factors.global_factors.queued.get(self.drain_cohort.child)
            if age is not None and age.program == ref:
                self.drain = None
                self.drain_cohort = None

    def _heat(self, ref, scale, hot):
        active = self.hot[scale]
        was_hot = ref in active
        if hot == was_hot:
            return
        if hot:
            active.add(ref)
        else:
            active.remove(ref)
        self.heat_revision[scale] += 1
        if scale == 0 and ref in self.native_acting:
            self.native_hot += 1 if hot else -1
        for bucket in self.membership.get(ref, ()):
            if scale:
                before = bucket.full
                bucket.full += 1 if hot else -1
                after = bucket.full
            else:
                before = bucket.half
                bucket.half += 1 if hot else -1
                after = bucket.half
            assert after >= 0
            self.totals[scale] += (bool(after) - bool(before)) * bucket.ready

    def begin(self, now, running_refs):
        view = (self.tree.epoch, self.factors.global_factors.revision)
        if self.now != now or self.view != view:
            self.densities.clear()
        self.now = now
        self.view = view
        self.last_peek = self.last_match = self.last_touch = None
        self.running_scale = min(2, len(running_refs))
        for scale, heap in enumerate(self.expiry):
            while heap and heap[0][0] <= now:
                _, spell, ref = heappop(heap)
                if self.spells.get(ref) == spell:
                    self._heat(ref, scale, False)
                    if scale:
                        del self.spells[ref]

    def next_heat_expiry(self):
        # begin() has removed all elapsed deadlines. Superseded heap entries
        # may wake admissions early, without delaying a live deadline.
        return min((heap[0][0] for heap in self.expiry if heap), default=float("inf"))

    def _adjust(self, bucket, delta, backed):
        bucket.ready += delta
        bucket.dev_backed += backed
        bucket.dev_unbacked += delta - backed
        assert bucket.dev_backed >= 0 and bucket.dev_unbacked >= 0
        if bucket.half:
            self.totals[0] += delta
        if bucket.full:
            self.totals[1] += delta
        if self.v9 is not None:
            self.track_reclaimable(bucket)
            if bucket.released:
                self.released_ready += delta

    def track_reclaimable(self, bucket):
        if bucket.ready or bucket.host_only:
            if bucket not in self.reclaimable:
                self.reclaimable[bucket] = None
                if self.v9.price_order_key is not None and bucket not in self.v9.prices:
                    self.price_changes[bucket] = None
        else:
            self.reclaimable.pop(bucket, None)

    def ready(self, page, delta, host):
        self.readiness += 1
        if host:
            was_backed = bool(page.host_ready)
            page.host_ready += delta
            if (bucket := self.by_node.get(page)) is not None:
                self._adjust(bucket, 0, (bool(page.host_ready) - was_backed) * page.dev_ready)
        else:
            page.dev_ready += delta
            if (bucket := self.by_node.get(page)) is not None:
                self._adjust(bucket, delta, delta if page.host_ready else 0)
        if not page.device:
            self._sync_host_only(page)

    def _sync_host_only(self, page):
        only = page.host_ready if not page.device else 0
        if only != page.host_only:
            if (bucket := self.by_node.get(page)) is not None:
                bucket.host_only += only - page.host_only
                if self.v9 is not None:
                    self.track_reclaimable(bucket)
            page.host_only = only

    def quote_orders(self, rebuild):
        """Price new owner sets without re-sorting the existing supply."""
        policy, changed = self.v9, self.price_changes
        if rebuild:
            buckets = self.reclaimable or self.buckets.values()
            device = []
            for bucket in buckets:
                if bucket.released or (not bucket.dev_backed and not bucket.dev_unbacked and not bucket.host_only):
                    continue
                tier, density, cb, _, _, _ = policy.quoted_costs(bucket)
                if 0 < tier < 3:
                    device.append((tier, density, cb, bucket))
            device.sort(key=_DEV_QUOTE_KEY)
            changed.clear()
            return device, None

        device = [row for row in policy.backed_order if row[-1] not in changed]
        host = None if policy.host_order is None else [row for row in policy.host_order if row[-1] not in changed]
        sort = len(changed) > 4
        for bucket in changed:
            if (
                not bucket.nodes
                or bucket.released
                or (not bucket.dev_backed and not bucket.dev_unbacked and not bucket.host_only)
            ):
                continue
            tier, density, cb, ch, _, _ = policy.quoted_costs(bucket)
            if 0 < tier < 3:
                row = (tier, density, cb, bucket)
                device.append(row) if sort else insort(device, row, key=_DEV_QUOTE_KEY)
            if host is not None and tier < 3:
                row = (tier, ch, bucket)
                host.append(row) if sort else insort(host, row, key=_HOST_QUOTE_KEY)
        if sort:
            device.sort(key=_DEV_QUOTE_KEY)
            if host is not None:
                host.sort(key=_HOST_QUOTE_KEY)
        changed.clear()
        return device, host

    def host_quote_order(self):
        host = []
        for bucket in self.reclaimable or self.buckets.values():
            if bucket.released or (not bucket.dev_backed and not bucket.dev_unbacked and not bucket.host_only):
                continue
            tier, _, _, ch, _, _ = self.v9.quoted_costs(bucket)
            if tier < 3:
                host.append((tier, ch, bucket))
        host.sort(key=_HOST_QUOTE_KEY)
        return host

    def _drop(self, bucket):
        bucket.nodes -= 1
        if not bucket.nodes:
            assert bucket.ready == 0
            del self.buckets[bucket.owners]
            if self.v9 is not None:
                self.v9.prices.pop(bucket, None)
                if self.v9.price_order_key is not None:
                    self.price_changes[bucket] = None
            for ref in bucket.owners:
                if (buckets := self.membership.get(ref)) is not None:
                    buckets.remove(bucket)
                    if not buckets:
                        del self.membership[ref]

    def claim(self, page, ref, *, granted=False):
        live = isinstance(ref, ProgramRef) and self.tree.placement.has_program(ref)
        vote = live or not granted
        owner = ref if live else None
        while page.parent is not None:
            prior = self.by_node.get(page)
            owners = prior.owners if prior is not None else frozenset()
            if vote and owner in owners:
                # All claim insertions propagate through the same immutable parent path.
                break
            retained = frozenset(ref for ref in owners if ref is None or self.tree.placement.has_program(ref))
            updated = retained | {owner} if vote else retained
            if prior is None or updated != owners:
                self.last_no_admit_state = None
                ready = page.dev_ready
                backed = ready if page.host_ready else 0
                if prior is not None:
                    self._adjust(prior, -ready, -backed)
                    prior.host_only -= page.host_only
                    if self.v9 is not None:
                        if page.is_host_leaf:
                            del prior.host_leaves[page]
                        self.track_reclaimable(prior)
                    if page.leaf_backing is not None:
                        del prior.dev_leaves[page.leaf_backing][page]
                    self._drop(prior)
                bucket = self.buckets.get(updated)
                if bucket is None:
                    bucket = self.buckets[updated] = _OwnerBucket(
                        updated, half=len(updated & self.hot[0]), full=len(updated & self.hot[1]), released=not updated
                    )
                    for ref in updated - {None}:
                        self.membership[ref].add(bucket)
                    if self.v9 is not None and self.v9.price_order_key is not None:
                        self.price_changes[bucket] = None
                self.by_node[page] = bucket
                bucket.nodes += 1
                self._adjust(bucket, ready, backed)
                bucket.host_only += page.host_only
                if self.v9 is not None:
                    if page.is_host_leaf:
                        bucket.host_leaves[page] = None
                    self.track_reclaimable(bucket)
                    if page.leaf_backing is not None:
                        bucket.dev_leaves[page.leaf_backing][page] = None
                    self.revision += 1
            page = page.parent

    def forget(self, page):
        if (bucket := self.by_node.pop(page, None)) is not None:
            self._drop(bucket)

    def is_hot(self, page):
        bucket = self.by_node.get(page)
        return bool(bucket and (bucket.full if self.scale == 2 else self.scale == 1 and bucket.half))

    def hot_count(self, free, unused, capacity):
        count = self.totals[self.scale - 1] if self.scale else 0
        assert 0 <= unused <= free <= capacity
        assert all(0 <= total <= free - unused for total in self.totals)
        return count

    def released(self, page):
        bucket = self.by_node.get(page)
        return bucket is not None and all(
            ref is not None and not self.tree.placement.has_program(ref) for ref in bucket.owners
        )

    def _retention(self, bucket, host, backed=False):
        if self.v9 is not None:
            tier, density, _, ch, _, _ = self.v9.quoted_costs(bucket)
            return tier, ch if host else density
        retention = 1
        density = 0.0
        live = 0
        unowned = bucket is None
        if bucket is not None:
            for ref in bucket.owners:
                if ref is None:
                    unowned = True
                    continue
                if not self.tree.placement.has_program(ref):
                    continue
                program = self.factors.for_program(ref)
                if program is None:
                    unowned = True
                    continue
                live += 1
                if program.acting_since is None:
                    retention = max(retention, 3)
                    continue
                retention = max(retention, 2)
                if ref not in self.densities:
                    self.densities[ref] = acting_densities(program, self.factors.global_factors.hazard, self.now)
                density = max(density, self.densities[ref][int(host)])
        if live > 1:
            retention = 4
        elif not live and not unowned:
            retention = 0
        return retention, density

    def priority(self, page, host, backed):
        retention, density = self._retention(self.by_node.get(page), host, backed)
        return (
            int(host and page.load_epoch == self.tree.epoch),
            retention,
            int(host and page.write_epoch == self.tree.epoch),
            density,
            -int(backed),
            page.accessed,
            page.key,
        )


@dataclass(slots=True, eq=False)
class CompressedHybridNode:
    parent: CompressedHybridNode | None
    start: int
    keys: list[bytes]
    length: int
    children: dict[bytes, CompressedHybridNode] = field(default_factory=dict)
    full_device: dict[int, list[KVCacheBlock | None]] = field(default_factory=dict)
    full_host: dict[int, list[KVCacheBlock | None]] = field(default_factory=dict)
    swa_device: dict[int, list[KVCacheBlock | None]] = field(default_factory=dict)
    swa_host: dict[int, list[KVCacheBlock | None]] = field(default_factory=dict)
    swa_device_mask: dict[int, int] = field(default_factory=dict)
    swa_mixed_mask: dict[int, int] = field(default_factory=dict)
    owners: set[HybridTip] = field(default_factory=set)
    sparse_checkpoints: dict[int, HybridCheckpoint] = field(default_factory=dict)
    device_mask: int = 0
    mixed_mask: int = 0
    full_device_mask: int = 0
    full_mixed_mask: int = 0
    checkpoint_count: int = 0
    checkpoint_mask: int = 0
    present: tuple[dict[int, int], dict[int, int]] = field(default_factory=lambda: ({}, {}))
    tier_children: tuple[set[CompressedHybridNode], set[CompressedHybridNode]] = field(
        default_factory=lambda: (set(), set())
    )
    accessed: int = 0
    aliased_count: list[int] = field(default_factory=lambda: [0, 0])

    @property
    def end(self):
        return self.start + self.length


@dataclass(slots=True, eq=False)
class HybridTip:
    edge: CompressedHybridNode
    units: int
    program: ProgramRef | str | None
    waiting: bool = False


@dataclass(slots=True, eq=False)
class HybridCheckpoint:
    edge: CompressedHybridNode
    units: int
    sparse_deps: dict[tuple[int, int], list[KVCacheBlock | None]]
    program: ProgramRef | str | None
    device_missing: int
    mixed_missing: int = 0
    storing: bool = False
    generation: int = 0
    covered_tokens: int = 0
    roles: set[str] = field(default_factory=set)
    owners: set[ProgramRef] = field(default_factory=set)
    orphaned: bool = False
    dirty_host: bool = True
    backup_generation: int = 0


@dataclass(frozen=True, slots=True)
class _HybridTurn:
    hashes: tuple[bytes, ...]
    prompt: HybridCheckpoint | None
    end: HybridCheckpoint | None


class _HybridEvictionBundle(NamedTuple):
    start: int
    ids: tuple[int, ...]
    local: frozenset[int]
    remote: tuple[tuple[int, int], ...]


class _HybridSimpleRun(NamedTuple):
    start: int
    ids: tuple[int, ...]
    stop: int


def _expand_bundles(raw) -> list[_HybridEvictionBundle]:
    out: list[_HybridEvictionBundle] = []
    for item in raw:
        if isinstance(item, _HybridSimpleRun):
            start = item.start
            for offset, bid in enumerate(item.ids):
                ids = (bid,)
                out.append(_HybridEvictionBundle(start + offset, ids, frozenset(ids), ()))
        else:
            out.append(item)
    return out


@dataclass(frozen=True, slots=True)
class HybridEvictionPlan:
    tier: int
    pool: MoriBlockPool
    allocation: tuple[int, ...]
    _bundles: tuple[_HybridEvictionBundle | _HybridSimpleRun, ...]
    price: float
    revision: tuple[int, int, int]
    generations: tuple[tuple[int, int], ...]
    protected: frozenset[int]
    repins: frozenset[int]

    @property
    def bundles(self) -> tuple[_HybridEvictionBundle, ...]:
        return tuple(_expand_bundles(self._bundles))


class HybridTierIndex:
    """Partition the physical free queue without using it for victim selection."""

    def __init__(self, tree, tier, pool):
        self.tree, self.tier, self.pool = tree, tier, pool
        self.generations = [0] * len(pool.blocks)
        self.bound_generations: dict[int, int] = {}
        self.unused: dict[int, None] = {}
        self.unindexed_hashed: dict[int, None] = {}
        self.watched: dict[int, None] = {}
        self.ready: set[int] = set()
        self.invalid: set[int] = set()
        self.redundant: dict[int, None] = {}
        self.frontier: dict[CompressedHybridNode, None] = {}
        self.frontier_ready_depth: dict[CompressedHybridNode, int] = {}
        self.lazy_leaves = {}
        self.lazy_masks = 0
        self.expired_masks = {}
        self.expired_order = None
        self.backed_frontier = {}
        self.backed_epoch = None
        self.ready_masks: dict[tuple[CompressedHybridNode, int], int] = {}
        # A ready alternate copy does not imply an idle canonical prefix hit.
        self.alternate_ready: dict[tuple[CompressedHybridNode, int], int] = {}
        self.revision = 0
        self.prepared: HybridEvictionPlan | None = None
        self.cursor = self.bundle = 0
        self.expected = None
        self.allowed_repins: set[int] = set()
        for block in pool.blocks:
            self.classify(block)

    @property
    def version(self):
        return self.tree.revision, self.tree.valuation_revision, self.revision

    def valid_binding(self, bid):
        return self.bound_generations.get(bid) == self.generations[bid] and bid not in self.invalid

    def physical_free(self, block):
        return (
            not block.is_null
            and block.ref_cnt == 0
            and block.prev_free_block is not None
            and block.next_free_block is not None
        )

    def classify(self, block, *, repin=False):
        bid = block.block_id
        new = None
        if self.physical_free(block):
            if bid in self.pool._reuse_watchers:
                new = self.watched
            elif bid in self.tree.slots[self.tier] and self.valid_binding(bid):
                new = self.ready
            elif block.block_hash is not None or bid in self.pool.cached_block_hashes_by_block:
                new = self.unindexed_hashed
            else:
                new = self.unused
        for members in (self.unused, self.ready, self.unindexed_hashed, self.watched):
            if bid in members:
                old = members
                break
        else:
            old = None
        if new is old:
            return False
        expected_repin = repin and bid in self.allowed_repins and self.expected == self.version
        if old is self.ready:
            old.remove(bid)
        elif old is not None:
            del old[bid]
        if new is self.ready:
            new.add(bid)
        elif new is not None:
            new[bid] = None
        self.revision += 1
        if expected_repin:
            self.allowed_repins.remove(bid)
            self.expected = self.version
        ready_changed = old is self.ready or new is self.ready
        if ready_changed:
            self.tree.pin_epoch += 1
            if self.tier == 0:
                if (hot := self.tree._hot_cache) is not None and bid in hot[1]:
                    self.tree._hot_ready += 1 if new is self.ready else -1
                if (hard_hot := self.tree._hard_hot_cache) is not None and bid in hard_hot[1]:
                    self.tree._hard_hot_ready += 1 if new is self.ready else -1
        return ready_changed

    def sync_binding_ready(self, binding):
        owner, group, pos = binding
        if isinstance(owner, HybridCheckpoint):
            edge, group, pos = owner.edge, -1, owner.units - 1
            ready = any(
                block.block_id in self.ready
                for g, i in owner.sparse_deps
                for block in self.tree.copies(self.tier, (owner, g, i))
            )
        else:
            edge = owner
            ready = any(block.block_id in self.ready for block in self.tree.copies(self.tier, binding))
            if not self.tier and self.tree.joint is not None:
                canonical = self.tree._arrays(edge, group, 0)[pos - edge.start // self.tree.stride]
                _set_mask_bit(self.alternate_ready, (edge, group), pos, ready and bool(canonical.ref_cnt))
        _set_mask_bit(self.ready_masks, (edge, group), pos, ready)
        return edge

    def _pin_prefix(self, blocks):
        """Apply a native prefix touch in runs, keeping the last access order."""
        tree, tier = self.tree, self.tier
        if tree.mamba or tree.replicas[tier] or tree._hot_cache or tree._hard_hot_cache or self.pool._reuse_watchers:
            return False
        slots = tree.slots[tier]
        ids = {block.block_id for block in blocks}
        if len(ids) != len(blocks) or not ids <= self.ready:
            return False
        runs = []
        previous = None
        g = first = last = -1
        for block in blocks:
            refs = slots[block.block_id]
            if len(refs) != 1:
                return False
            (binding,) = refs
            edge, group, pos = binding
            if pos != last + 1 or previous is not edge or g != group:
                if previous is not None:
                    runs.append((previous, g, first, last + 1))
                previous, g, first = edge, group, pos
            last = pos
        runs.append((previous, g, first, last + 1))
        expected = self.expected == self.version and ids <= self.allowed_repins
        self.ready.difference_update(ids)
        self.revision += len(ids)
        tree.pin_epoch += len(ids)
        if expected:
            self.allowed_repins.difference_update(ids)
            self.expected = self.version
        touched = {}
        for edge, group, start, stop in runs:
            key = edge, group
            mask = self.ready_masks[key] & ~((1 << stop) - (1 << start))
            if mask:
                self.ready_masks[key] = mask
            else:
                del self.ready_masks[key]
            touched.pop(edge, None)
            touched[edge] = None
        for edge in touched:
            edge.accessed = next(tree._clock)
            self.sync_frontier(edge)
        return True

    def pin_changed_batch(self, blocks, *, ready):
        tree, tier = self.tree, self.tier
        if not ready and tree.joint is not None and len(blocks) >= 64 and self._pin_prefix(blocks):
            return
        slots = tree.slots[tier]
        replicas = tree.replicas[tier]
        invalid = self.invalid
        pool = self.pool
        watchers = pool._reuse_watchers
        by_block = pool.cached_block_hashes_by_block
        unused = self.unused
        ready_set = self.ready
        unindexed = self.unindexed_hashed
        watched = self.watched
        bound_gens = self.bound_generations
        gens = self.generations
        repin = not ready
        allowed_repins = self.allowed_repins
        expected_synced = (
            repin
            and bool(allowed_repins)
            and self.expected
            == (
                tree.revision,
                tree.valuation_revision,
                self.revision,
            )
        )
        hot = tree._hot_cache[1] if not tier and tree._hot_cache is not None else ()
        hard_hot = tree._hard_hot_cache[1] if not tier and tree._hard_hot_cache is not None else ()
        rev_bumps = 0
        pin_bumps = 0
        last_expected = None
        dirty = {}
        delta_masks: dict[tuple[CompressedHybridNode, int], int] = {}
        accessed_edges: dict[CompressedHybridNode, None] = {}
        for block in blocks:
            bid = block.block_id
            if ready and bid in invalid and bid not in watchers:
                pool.discard_hybrid_hash(block)
                continue
            if (
                not block.is_null
                and not block.ref_cnt
                and block.prev_free_block is not None
                and block.next_free_block is not None
            ):
                if bid in watchers:
                    new = watched
                elif bid in slots and bound_gens.get(bid) == gens[bid] and bid not in invalid:
                    new = ready_set
                elif block.block_hash is not None or bid in by_block:
                    new = unindexed
                else:
                    new = unused
            else:
                new = None
            if bid in unused:
                old = unused
            elif bid in ready_set:
                old = ready_set
            elif bid in unindexed:
                old = unindexed
            elif bid in watched:
                old = watched
            else:
                old = None
            if new is old:
                changed = False
            else:
                if old is ready_set:
                    old.remove(bid)
                elif old is not None:
                    del old[bid]
                if new is ready_set:
                    new.add(bid)
                elif new is not None:
                    new[bid] = None
                rev_bumps += 1
                if expected_synced:
                    if bid in allowed_repins:
                        allowed_repins.remove(bid)
                        last_expected = (tree.revision, tree.valuation_revision, self.revision + rev_bumps)
                    else:
                        expected_synced = False
                changed = old is ready_set or new is ready_set
                if changed:
                    pin_bumps += 1
                    if not tier:
                        delta = 1 if new is ready_set else -1
                        if bid in hot:
                            tree._hot_ready += delta
                        if bid in hard_hot:
                            tree._hard_hot_ready += delta
            bindings = slots.get(bid, ())
            if changed and len(bindings) == 1:
                binding = next(iter(bindings))
                edge, group, pos = binding
                if not isinstance(edge, HybridCheckpoint) and binding not in replicas:
                    key = edge, group
                    delta_masks[key] = delta_masks.get(key, 0) | (1 << pos)
                    dirty[edge] = None
                    if not ready:
                        accessed_edges.pop(edge, None)
                        accessed_edges[edge] = None
                    continue
            for binding in bindings:
                owner, _, _ = binding
                edge = owner.edge if isinstance(owner, HybridCheckpoint) else owner
                if changed:
                    self.sync_binding_ready(binding)
                    dirty[edge] = None
                if not ready:
                    accessed_edges.pop(edge, None)
                    accessed_edges[edge] = None
        if rev_bumps:
            self.revision += rev_bumps
        if last_expected is not None:
            self.expected = last_expected
        if pin_bumps:
            tree.pin_epoch += pin_bumps
        if delta_masks:
            ready_masks = self.ready_masks
            if ready:
                for key, mask in delta_masks.items():
                    ready_masks[key] = ready_masks.get(key, 0) | mask
            else:
                for key, mask in delta_masks.items():
                    updated = ready_masks.get(key, 0) & ~mask
                    if updated:
                        ready_masks[key] = updated
                    else:
                        ready_masks.pop(key, None)
        for edge in accessed_edges:
            edge.accessed = next(tree._clock)
            if tree.joint is not None and edge not in dirty:
                tree.indexes[0].sync_lazy_leaf(edge)
        for edge in dirty:
            self.sync_frontier(edge)

    def sync_expired(self, edge):
        """Only changed edges can gain or lose ready positions outside the protection band."""
        tree = self.tree
        protected = {}
        for group, band in tree.bands.items():
            key = edge, group
            ready = self.ready_masks.get(key, 0)
            if ready and band not in protected:
                mask = 0
                for tip in edge.owners:
                    end = tip.units // tree.stride
                    mask |= (1 << end) - (1 << max(0, end - band))
                if not edge.owners:
                    end = edge.end // tree.stride
                    mask = (1 << end) - (1 << max(0, end - band))
                protected[band] = mask
            if ready and (expired := ready & ~protected[band]):
                self.expired_masks[key] = expired
                self.expired_order = None
            elif self.expired_masks.pop(key, None):
                self.expired_order = None

    def sync_lazy_leaf(self, edge):
        """Index independent, wholly unbacked leaves with no earlier priority.

        Each deferred leaf has LB zero. Keeping the bucket on the tier avoids
        copying or traversing a large equal-bound frontier on every quote.
        """
        if self.tier or self.tree.joint is None:
            return
        self.backed_frontier.pop(edge, None)
        if self.tree.windows:
            self.sync_expired(edge)
        self.lazy_masks -= self.lazy_leaves.pop(edge, 0)
        if edge not in self.frontier or edge.start or edge.present[1] or edge.children:
            return
        tree = self.tree
        masks = edge.present[0]
        n = edge.end // tree.stride
        if not n or not any(t.units == edge.end and tree.tree.placement.has_program(t.program) for t in edge.owners):
            return
        if tree.mamba:
            if not masks.get(-1, 0) >> (edge.end - 1):
                return
        elif any(g in tree.bands and mask & ((1 << max(0, n - tree.bands[g])) - 1) for g, mask in masks.items()):
            return
        if any(mask != self.ready_masks.get((edge, g), 0) for g, mask in masks.items()):
            return
        self.lazy_leaves[edge] = len(masks)
        self.lazy_masks += len(masks)

    def sync_frontier(self, edge):
        masks = edge.present[self.tier]
        if masks and not edge.tier_children[self.tier]:
            stride = self.tree.stride
            depth = max(mask.bit_length() * (stride if g != -1 else 1) for g, mask in masks.items())
            ready_depth = max(
                self.ready_masks.get((edge, g), 0).bit_length() * (stride if g != -1 else 1) for g in masks
            )
            if ready_depth == depth:
                self.frontier[edge] = None
                if self.tier == 0:
                    old = self.frontier_ready_depth.get(edge)
                    if old is None or ready_depth > old:
                        self.tree.frontier_expand_epoch += 1
                    self.frontier_ready_depth[edge] = ready_depth
                self.tree.indexes[0].sync_lazy_leaf(edge)
                return
        self.frontier.pop(edge, None)
        self.frontier_ready_depth.pop(edge, None)
        self.tree.indexes[0].sync_lazy_leaf(edge)

    def identity_changed(self, block):
        assert block.block_id not in self.tree.slots[self.tier]
        self.generations[block.block_id] += 1
        self.revision += 1
        self.classify(block)

    def identity_changed_batch(self, blocks):
        slots = self.tree.slots[self.tier]
        generations = self.generations
        unused, ready, unindexed, watched = self.unused, self.ready, self.unindexed_hashed, self.watched
        hot = self.tree._hot_cache[1] if not self.tier and self.tree._hot_cache is not None else ()
        hard_hot = self.tree._hard_hot_cache[1] if not self.tier and self.tree._hard_hot_cache is not None else ()
        rev_bumps = len(blocks)
        ready_removed = 0
        for block in blocks:
            bid = block.block_id
            assert bid not in slots
            generations[bid] += 1
            if bid in ready:
                ready.remove(bid)
                ready_removed += 1
                rev_bumps += 1
                if bid in hot:
                    self.tree._hot_ready -= 1
                if bid in hard_hot:
                    self.tree._hard_hot_ready -= 1
            elif bid in unused:
                del unused[bid]
                rev_bumps += 1
            elif bid in unindexed:
                del unindexed[bid]
                rev_bumps += 1
            elif bid in watched:
                del watched[bid]
                rev_bumps += 1
        self.revision += rev_bumps
        if ready_removed:
            self.tree.pin_epoch += 1

    def prepare(self, plan):
        if (
            plan.tier != self.tier
            or plan.pool is not self.pool
            or plan.revision != self.version
            or any(self.generations[bid] != gen for bid, gen in plan.generations)
        ):
            raise ValueError("stale Hybrid eviction plan")
        self.prepared = plan
        self.cursor = self.bundle = 0
        self.expected = plan.revision
        self.allowed_repins = set(plan.repins)

    def clear(self):
        self.prepared = self.expected = None
        self.allowed_repins.clear()

    def allocation_ids(self, count, *, allocating=False):
        if not count:
            return ()
        plan = self.prepared
        if plan is None:
            plan = self.tree.plan_eviction(self.tier, count, protected=self.pool.hybrid_protected)
            if plan is None:
                raise ValueError("Hybrid allocation exceeds reclaimable physical slots")
            self.prepare(plan)
        end = self.cursor + count
        if self.expected != self.version or end > len(plan.allocation):
            raise ValueError("stale or undersized Hybrid eviction plan")
        ids = plan.allocation[self.cursor : end]
        if len(ids) != count or len(set(ids)) != count:
            raise ValueError(
                f"Hybrid allocation duplicate/short ids: tier={self.tier} count={count} len={len(ids)} unique={len(set(ids))}"
            )
        if any(not self.physical_free(self.pool.blocks[bid]) for bid in ids):
            raise ValueError("Hybrid eviction candidate was pinned")
        if not self.cursor and any(self.generations[bid] != gen for bid, gen in plan.generations):
            raise ValueError("stale Hybrid eviction plan generation")
        stop = self.bundle
        other = self.tree.indexes[1 - self.tier]
        protected = self.pool.hybrid_protected
        if protected and any(bid in protected for bid in ids):
            raise ValueError("Hybrid allocation protection changed")
        raw_bundles = plan._bundles
        remove_blocks = []
        blocks_by_id = self.pool.blocks
        while stop < len(raw_bundles) and raw_bundles[stop].start < end:
            bundle = raw_bundles[stop]
            if isinstance(bundle, _HybridSimpleRun):
                lo = max(self.cursor, bundle.start) - bundle.start
                hi = min(end, bundle.stop) - bundle.start
                if lo < hi:
                    remove_blocks.extend(blocks_by_id[bid] for bid in bundle.ids[lo:hi])
                if end < bundle.stop:
                    break
                stop += 1
                continue
            if any(bid in protected or blocks_by_id[bid].ref_cnt for bid in bundle.local) or (
                bundle.remote
                and any(
                    other.generations[bid] != gen
                    or other.pool.blocks[bid].ref_cnt
                    or bid in other.pool.hybrid_protected
                    for bid, gen in bundle.remote
                )
            ):
                raise ValueError("Hybrid eviction dependency changed")
            remove_blocks.append(blocks_by_id[bundle.ids[0]])
            stop += 1
        if remove_blocks:
            joint = self.tree.joint
            cohort = set()
            if self.tier == 0 and joint is not None:
                tree = self.tree
                live_masks = {}
                for block in remove_blocks:
                    for binding in tree.slots[0].get(block.block_id, ()):
                        if not tree.mamba and binding not in tree.replicas[0]:
                            edge, g, pos = binding
                            key = edge, g
                            mask = live_masks.get(key)
                            if mask is None:
                                mask = 0
                                for tip in edge.owners:
                                    if tree.tree.placement.has_program(tip.program):
                                        tip_end = tip.units // tree.stride
                                        start = max(0, tip_end - tree.bands.get(g, tip_end))
                                        mask |= (1 << tip_end) - (1 << start)
                                mask &= edge.present[1].get(g, 0)
                                live_masks[key] = mask
                            if mask >> pos & 1:
                                cohort.add((block.block_hash, block.block_hash_num_tokens))
                                break
                            continue
                        if not self.tree.copies(1, binding) or len(self.tree.copies(0, binding)) > 1:
                            continue
                        node, group, pos = binding
                        edge = node.edge if isinstance(node, HybridCheckpoint) else node
                        endpoint = node.units if isinstance(node, HybridCheckpoint) else (pos + 1) * self.tree.stride
                        if any(
                            self.tree.tree.placement.has_program(t.program)
                            and (t.units == endpoint if isinstance(node, HybridCheckpoint) else t.units >= endpoint)
                            and (
                                group not in self.tree.bands
                                or pos >= t.units // self.tree.stride - self.tree.bands[group]
                            )
                            for t in edge.owners
                        ):
                            cohort.add((block.block_hash, block.block_hash_num_tokens))
                            break
            self.tree.remove_batch(
                self.tier,
                remove_blocks,
                allocating=frozenset(ids) if allocating else frozenset(),
            )
            if cohort:
                joint.evicted(cohort)
        self.bundle = stop
        self.cursor = end
        return ids

    def allocation_finished(self):
        if self.cursor == len(self.prepared.allocation):
            self.clear()
        else:
            self.expected = self.version


@dataclass(frozen=True, slots=True)
class HybridPrefix:
    L: int
    T: int
    full_boundary: int
    path: tuple[CompressedHybridNode, ...] = ()
    local: HybridCheckpoint | None = None
    mixed: HybridCheckpoint | None = None


@dataclass(slots=True)
class PrefixPins:
    """Local hit counts and masks. Resolve identities only for a tight claim or quote."""

    repins: int = 0
    idle: list = field(default_factory=list)
    pinned: list = field(default_factory=list)
    masks: dict = field(default_factory=dict)

    @staticmethod
    def ids(parts):
        result = set()
        for array, mask in parts:
            if not mask & (mask + 1):
                result.update(b.block_id for b in array[: mask.bit_length()])
                continue
            while mask:
                start = (mask & -mask).bit_length() - 1
                suffix = mask >> start
                width = (suffix ^ (suffix + 1)).bit_length() - 1
                result.update(b.block_id for b in array[start : start + width])
                mask ^= ((1 << width) - 1) << start
        return frozenset(result)


class HybridRadix:
    """Compressed topology over a single native physical pool in each tier."""

    def __init__(self, tree, managers, hash_size):
        from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec

        self.tree = tree
        self.hash_size = hash_size
        self.managers = managers
        self.full_groups = tuple(i for i, m in enumerate(managers) if isinstance(m.kv_cache_spec, FullAttentionSpec))
        self.sparse_groups = tuple(i for i in range(len(managers)) if i not in self.full_groups)
        (self.full_group,) = self.full_groups
        self.stride = managers[self.full_group].block_size // hash_size
        self.mamba = any(isinstance(managers[g].kv_cache_spec, MambaSpec) for g in self.sparse_groups)
        self.windows = (
            {}
            if self.mamba
            else {g: max(1, cdiv(managers[g].sliding_window - 1, managers[g].block_size)) for g in self.sparse_groups}
        )
        self.bands = {g: w + w // 2 for g, w in self.windows.items()}
        self.decode_confirm_stride = max(self.windows.values(), default=0) * tree.page_size
        self.window_groups = {
            w: tuple(g for g in self.windows if self.windows[g] == w) for w in set(self.windows.values())
        }
        self.root = CompressedHybridNode(None, 0, [], 0)
        self.slots = ({}, {})
        self.indexes = (HybridTierIndex(self, 0, tree.device.pool), HybridTierIndex(self, 1, tree.host.pool))
        self.ready = tuple(index.ready for index in self.indexes)
        self.cache = OrderedDict()
        self._waiter_hot = OrderedDict()
        self.replicas = ({}, {})
        self.topology_epoch = self.device_revision = self.pin_epoch = self.valuation_revision = 0
        self.frontier_expand_epoch = 0
        self._benign_topology_bumps = 0
        self.confirmed = {}
        self.tips = {}
        self.prompt_tips: dict[ProgramRef | str, HybridTip] = {}
        self.waiting_tips = []
        self.joint = None
        self._waiting_tips_by_req = {}
        self._waiting_refs = {}
        self._hot_ready = 0
        self._hard_hot_ready = 0
        self._hard_hot_expiry = float("inf")
        self._miss_watched_gpu: frozenset[int] = frozenset()
        self._miss_watches_host = False
        self.admission_miss = None
        self.quote_miss = None
        self._quote_cursors = {}
        self._quote_snapshot = None
        self.checkpoints = set()
        self.restore_disabled = set()
        self.restore_mismatches = {}
        self._hot_cache = None
        self._hard_hot_cache = None
        self._clock = count(1)
        self._cp_generation = count(1)
        self._price_epoch = None
        self._probabilities = {}
        self.pending_writeback = defaultdict(set)
        self._pending_paths = {}
        self._pending_edges = defaultdict(set)
        self._repair = defaultdict(set)
        self._turns = defaultdict(list)
        self._unfinished = {}
        self._checkpoint_tips = {}
        self._membership = {}
        self._cp_roles = defaultdict(dict)
        self._forks = defaultdict(dict)

    @property
    def revision(self):
        return self.topology_epoch

    @property
    def admission_epoch(self):
        return self.topology_epoch - self._benign_topology_bumps

    @staticmethod
    def _match(keys, node, limit):
        end = min(limit, node.end)
        start = node.start
        if keys[end - 1] == node.keys[end - start - 1]:
            return end
        return start + bisect_left(range(end - start), True, key=lambda i: keys[start + i] != node.keys[i])

    def _grow(self, edge, count):
        for g in (*self.full_groups, *self.windows):
            for tier in range(2):
                self._arrays(edge, g, tier).extend([None] * count)

    def _arrays(self, edge, group, tier):
        if group == self.full_group:
            return (edge.full_host if tier else edge.full_device).setdefault(group, [])
        return (edge.swa_host if tier else edge.swa_device).setdefault(group, [])

    def _node(self, parent, keys, start, end):
        node = CompressedHybridNode(parent, start, list(keys[start:end]), end - start, accessed=next(self._clock))
        self._grow(node, end // self.stride - start // self.stride)
        parent.children[node.keys[0]] = node
        self.topology_epoch += 1
        return node

    def _split(self, edge, at):
        parent = self._node(edge.parent, edge.keys, 0, at - edge.start)
        parent.start = edge.start
        parent.accessed = edge.accessed
        parent.checkpoint_count = edge.checkpoint_count
        parent.children[edge.keys[at - edge.start]] = edge
        self._move(edge, parent, at)
        edge.keys = edge.keys[at - edge.start :]
        edge.length = edge.end - at
        edge.start = at
        edge.parent = parent
        for tier in (0, 1):
            parent.parent.tier_children[tier].discard(edge)
            self._refresh_presence(edge, tier)
            self._refresh_presence(parent, tier)
        return parent

    def _move(self, source, target, end):
        base = source.start // self.stride
        n = end // self.stride - base
        offset = base - target.start // self.stride
        mask = (1 << n) - 1
        for tier, index in enumerate(self.indexes):
            for g, live in tuple(source.present[tier].items()):
                cutoff = end if g == -1 else end // self.stride
                moved = live & ((1 << cutoff) - 1)
                if moved:
                    target.present[tier][g] = target.present[tier].get(g, 0) | moved
                    if live == moved:
                        del source.present[tier][g]
                    else:
                        source.present[tier][g] ^= moved
                if alternate := index.alternate_ready.get((source, g), 0) & moved:
                    index.alternate_ready[target, g] = index.alternate_ready.get((target, g), 0) | alternate
                    index.alternate_ready[source, g] ^= alternate
                    if not index.alternate_ready[source, g]:
                        del index.alternate_ready[source, g]
                if moved_ready := index.ready_masks.get((source, g), 0) & moved:
                    index.ready_masks[target, g] = index.ready_masks.get((target, g), 0) | moved_ready
                    retained = index.ready_masks[source, g] & ~moved_ready
                    if retained:
                        index.ready_masks[source, g] = retained
                    else:
                        del index.ready_masks[source, g]
        for binding in tuple(self._pending_edges.get(source, ())):
            if binding[2] < end // self.stride:
                self._move_pending(binding, (target, *binding[1:]))
        for g in (*self.full_groups, *self.windows):
            for tier in range(2):
                from_slots = self._arrays(source, g, tier)
                to_slots = self._arrays(target, g, tier)
                to_slots[offset:] = from_slots[:n]
                for i, block in enumerate(from_slots[:n], base):
                    if block is None:
                        continue
                    old, new = (source, g, i), (target, g, i)
                    replicas = self.replicas[tier].pop(old, None)
                    if replicas is not None:
                        self.replicas[tier][new] = replicas
                    for replica in replicas.values() if replicas is not None else (block,):
                        refs = self.slots[tier][replica.block_id]
                        if len(refs) > 1:
                            source.aliased_count[tier] -= 1
                            target.aliased_count[tier] += 1
                        refs.remove(old)
                        refs.add(new)
                del from_slots[:n]
            if g in self.windows:
                for attr in ("swa_device_mask", "swa_mixed_mask"):
                    src, dst = getattr(source, attr), getattr(target, attr)
                    value = src.get(g, 0)
                    dst[g] = dst.get(g, 0) | ((value & mask) << offset)
                    src[g] = value >> n
        for attr in ("full_device_mask", "full_mixed_mask"):
            value = getattr(source, attr)
            setattr(target, attr, getattr(target, attr) | ((value & mask) << offset))
            setattr(source, attr, value >> n)
        for attr in ("device_mask", "mixed_mask", "checkpoint_mask"):
            value = getattr(source, attr)
            width = end - source.start
            shift = source.start - target.start
            setattr(target, attr, getattr(target, attr) | ((value & ((1 << width) - 1)) << shift))
            setattr(source, attr, value >> width)
        for units, cp in tuple(source.sparse_checkpoints.items()):
            if units <= end:
                for tier in (0, 1):
                    for g, pos in cp.sparse_deps:
                        for block in self.copies(tier, (cp, g, pos)):
                            if len(self.slots[tier][block.block_id]) > 1:
                                source.aliased_count[tier] -= 1
                                target.aliased_count[tier] += 1
                cp.edge = target
                target.sparse_checkpoints[units] = source.sparse_checkpoints.pop(units)
                source.checkpoint_count -= 1
        target.owners.update(source.owners)
        for tip in tuple(source.owners):
            if tip.edge is source and (tip.units <= end or end == source.end):
                tip.edge = target
                source.owners.remove(tip)

    def insert(self, keys, end):
        parent, path, start = self.root, [], 0
        while start < end:
            edge = parent.children.get(keys[start])
            if edge is None:
                if parent is self.root or parent.children:
                    edge = self._node(parent, keys, start, end)
                else:
                    parent.keys.extend(keys[start:end])
                    parent.length = end - parent.start
                    self._grow(parent, end // self.stride - start // self.stride)
                    if self.joint is not None:
                        self.indexes[0].sync_lazy_leaf(parent)
                    self.topology_epoch += 1
                    break
            match = self._match(keys, edge, end)
            if match < min(end, edge.end):
                edge = self._split(edge, match)
            path.append(edge)
            start, parent = min(match, end), edge
        return path

    def find_path(self, keys, units):
        """Return matched `(base_block, stop_block, edge)` spans without splitting."""
        node, at, hstride, path = self.root, 0, self.stride, []
        while at < units and (edge := node.children.get(keys[at])) is not None:
            stop = self._match(keys, edge, units)
            path.append((edge.start // hstride, stop // hstride, edge))
            if stop < edge.end:
                break
            at, node = stop, edge
        return path

    def copies(self, tier, binding):
        owner, group, pos = binding
        index = self.indexes[tier]
        if (replicas := self.replicas[tier].get(binding)) is not None:
            return tuple(block for bid, block in replicas.items() if index.valid_binding(bid))
        if isinstance(owner, HybridCheckpoint):
            block = owner.sparse_deps[group, pos][tier]
        else:
            block = self._arrays(owner, group, tier)[pos - owner.start // self.stride]
        return () if block is None or not index.valid_binding(block.block_id) else (block,)

    def _refresh_presence(self, edge, tier, pending=()):
        index = self.indexes[tier]
        while edge is not self.root:
            present = bool(edge.present[tier])
            index.sync_frontier(edge)
            children = edge.parent.tier_children[tier]
            live = present or bool(edge.tier_children[tier])
            if live == (edge in children):
                break
            if live:
                children.add(edge)
            else:
                children.remove(edge)
            edge = edge.parent
            if edge in pending:
                break

    def _refresh_dirty_edges(self, tier, dirty):
        # Apply child liveness before refreshing a touched parent.
        for edge in sorted(dirty, key=attrgetter("start"), reverse=True):
            self._refresh_presence(edge, tier, dirty)

    @staticmethod
    def _alias_delta(tier, binding, delta):
        owner = binding[0]
        edge = owner.edge if isinstance(owner, HybridCheckpoint) else owner
        edge.aliased_count[tier] += delta

    def _forget_binding(self, tier, block, binding):
        refs = self.slots[tier][block.block_id]
        refs.remove(binding)
        if refs:
            self._alias_delta(tier, binding, -1)
            if len(refs) == 1:
                self._alias_delta(tier, next(iter(refs)), -1)
        if not refs:
            del self.slots[tier][block.block_id]
            del self.indexes[tier].bound_generations[block.block_id]

    def _remember_binding(self, tier, block, binding):
        index = self.indexes[tier]
        index.bound_generations[block.block_id] = index.generations[block.block_id]
        refs = self.slots[tier].setdefault(block.block_id, set())
        if refs:
            if len(refs) == 1:
                self._alias_delta(tier, next(iter(refs)), 1)
            self._alias_delta(tier, binding, 1)
        refs.add(binding)

    def visible_identity(self, tier, block, key):
        bid = block.block_id
        if not self.indexes[tier].valid_binding(bid):
            return False
        bindings = self.slots[tier].get(bid, ())
        # SWA publication binds validated identities. Aliases still need a path check.
        if (
            not self.mamba
            and bindings
            and block.block_hash == key
            and bid not in block.pool.cached_block_hashes_by_block
        ):
            return True
        for owner, group, pos in bindings:
            node = owner.edge if isinstance(owner, HybridCheckpoint) else owner
            tokens = (pos + 1) * self.managers[group].block_size
            offset = tokens // self.hash_size - node.start - 1
            if 0 <= offset < node.length and make_block_hash_with_group_id(node.keys[offset], group) == key:
                if (
                    not isinstance(owner, HybridCheckpoint)
                    or not owner.mixed_missing
                    and (not owner.storing or self.full_is_live(owner))
                ):
                    return True
        return False

    def move_bindings(self, tier, src, dst):
        for owner, group, pos in tuple(self.slots[tier].get(src.block_id, ())):
            if isinstance(owner, HybridCheckpoint):
                self._sparse(owner, (group, pos), dst, tier)
                self._sparse(owner, (group, pos), src, tier, remove=True)
            else:
                self._bind(owner, group, pos, dst, tier)
                self._bind(owner, group, pos, src, tier, remove=True)
        index = self.indexes[tier]
        if src.block_id in index.invalid:
            index.invalid.discard(src.block_id)
            index.invalid.add(dst.block_id)

    def _update_copies(self, tier, binding, block, current, *, remove):
        replicas = self.replicas[tier]
        if remove:
            self._forget_binding(tier, block, binding)
            copies = replicas.get(binding)
            if copies is None:
                return None
            del copies[block.block_id]
            if len(copies) == 1:
                del replicas[binding]
            if current is not block:
                return current
            survivor = next(iter(copies.values()))
            canonical = survivor.pool.get_indexed_copy(survivor.block_hash)
            return survivor if canonical is None else copies.get(canonical.block_id, survivor)

        self._remember_binding(tier, block, binding)
        if current is None:
            return block
        copies = replicas.setdefault(binding, {current.block_id: current})
        copies[block.block_id] = block
        return block if block.pool.get_indexed_copy(block.block_hash) is block else current

    def _index_binding(self, tier, binding, block, current, dirty, *, remove):
        index = self.indexes[tier]
        replicas = self.replicas[tier]
        changed = index.classify(block)
        owner, group, pos = binding
        if isinstance(owner, HybridCheckpoint) or binding in replicas:
            dirty[index.sync_binding_ready(binding)] = None
        else:
            ready = current is not None and current.block_id in index.ready
            if index.alternate_ready:
                _set_mask_bit(index.alternate_ready, (owner, group), pos, False)
            if ready or remove:
                _set_mask_bit(index.ready_masks, (owner, group), pos, ready)
            dirty[owner] = None
        if changed:
            for ref in self.slots[tier].get(block.block_id, ()):
                if ref != binding:
                    dirty[index.sync_binding_ready(ref)] = None
        if (copies := replicas.get(binding)) is not None:
            for bid in copies:
                index.redundant[bid] = None
        if remove:
            for replica in (block, current):
                if (
                    replica is not None
                    and replica.block_id in index.redundant
                    and not any(ref in replicas for ref in self.slots[tier].get(replica.block_id, ()))
                ):
                    index.redundant.pop(replica.block_id, None)

    def _can_bind(self, tier, binding, block):
        bid = block.block_id
        return bid not in self.indexes[tier].invalid and binding not in self.slots[tier].get(bid, ())

    def _bind(self, edge, group, pos, block, tier, *, remove=False, dirty=None):
        offset = pos - edge.start // self.stride
        device, host = self._arrays(edge, group, 0), self._arrays(edge, group, 1)
        slots = host if tier else device
        binding = edge, group, pos
        if not remove and not self._can_bind(tier, binding, block):
            return
        slots[offset] = self._update_copies(tier, binding, block, slots[offset], remove=remove)
        bit = 1 << offset
        if group == self.full_group:
            edge.full_device_mask = (edge.full_device_mask & ~bit) | (bit if device[offset] else 0)
            edge.full_mixed_mask = (edge.full_mixed_mask & ~bit) | (bit if device[offset] or host[offset] else 0)
        else:
            for masks, present in (
                (edge.swa_device_mask, device[offset]),
                (edge.swa_mixed_mask, device[offset] or host[offset]),
            ):
                masks[group] = (masks.get(group, 0) & ~bit) | (bit if present else 0)
        touched = {} if dirty is None else dirty
        self._index_binding(tier, binding, block, slots[offset], touched, remove=remove)
        _set_mask_bit(edge.present[tier], group, pos, slots[offset] is not None)
        if dirty is None:
            self._refresh_dirty_edges(tier, touched)
        self._changed(tier)

    def _changed(self, tier, count=1):
        self.topology_epoch += count
        if tier == 0:
            self.device_revision += count
        index = self.tree.host if tier else self.tree.device
        index.prefix_epoch += count

    def _add_tip(self, tip):
        self.valuation_revision += 1
        edge = tip.edge
        while edge is not self.root:
            edge.owners.add(tip)
            self.indexes[0].sync_lazy_leaf(edge)
            edge = edge.parent

    def _remove_tip(self, tip):
        self.valuation_revision += 1
        edge = tip.edge
        while edge is not self.root:
            edge.owners.discard(tip)
            self.indexes[0].sync_lazy_leaf(edge)
            edge = edge.parent

    def note_checkpoint(self, request, cp, *, prompt=False):
        owner = request_program(request)
        if not isinstance(owner, ProgramRef) or self.joint is not None and not self.tree.placement.has_program(owner):
            return
        rid = request.request_id
        prior = self._unfinished.get(rid)
        prompt_cp = prior[1].prompt if prior is not None else None
        if prompt:
            prompt_cp = cp
        turn = _HybridTurn(tuple(request.block_hashes[: cp.units]), prompt_cp, cp)
        self._unfinished[rid] = owner, turn
        self._sync_memberships(owner)

    def finish_turn(self, request, *, completed):
        entry = self._unfinished.pop(request.request_id, None)
        if entry is None:
            return
        owner, turn = entry
        if completed:
            processed = request.num_computed_tokens - request.num_in_flight_tokens
            hashes = tuple(request.block_hashes[: processed // self.hash_size])
            end = self.probe(hashes, processed).mixed
            turn = replace(turn, hashes=hashes or turn.hashes, end=end)
            branches = self._turns[owner]
            ancestor, depth, shared_depth = None, -1, -1
            inherited = ()
            for branch in branches:
                head = branch[-1].hashes
                common = min(len(head), len(turn.hashes))
                if common and head[common - 1] != turn.hashes[common - 1]:
                    common = bisect_left(range(common), True, key=lambda i: head[i] != turn.hashes[i])
                if common == len(head) and common > depth:
                    ancestor, depth = branch, common
                elif 0 < common < len(turn.hashes):
                    cuts = [
                        cp
                        for member in branch
                        for cp in (member.prompt, member.end)
                        if cp in self.checkpoints and cp.units <= common
                    ]
                    if cuts:
                        fork = max(cuts, key=attrgetter("units"))
                        self._forks[owner][turn.hashes[fork.units - 1]] = fork
                    if common > shared_depth:
                        shared_depth = common
                        inherited = tuple(member for member in branch if len(member.hashes) <= common)
            if ancestor is not None:
                branches.remove(ancestor)
                inherited = ancestor
            branches.append((*inherited[-1:], turn))
        self._sync_memberships(owner)

    def _sync_memberships(self, owner, *, drop_unowned: bool = True):
        roles = defaultdict(set)
        for branch in self._turns.get(owner, ()):
            for turn in branch:
                if turn.prompt in self.checkpoints:
                    roles[turn.prompt].add("turn_prompt")
                if turn.end in self.checkpoints:
                    roles[turn.end].add("turn_end")
        for ref, turn in self._unfinished.values():
            if ref != owner:
                continue
            if turn.prompt in self.checkpoints:
                roles[turn.prompt].add("turn_prompt")
            if turn.end in self.checkpoints:
                roles[turn.end]
        for cp in self._forks.get(owner, {}).values():
            if cp in self.checkpoints:
                roles[cp].add("fork")
        previous = self._membership.get(owner, {})
        if roles:
            self._membership[owner] = roles
        else:
            self._membership.pop(owner, None)
        # Publish new claims before releasing any superseded state.
        for cp, tags in roles.items():
            cp.owners.add(owner)
            self._cp_roles[cp][owner] = tags
            cp.roles = set().union(*self._cp_roles[cp].values())
            key = cp, owner
            if key not in self._checkpoint_tips:
                tip = self._checkpoint_tips[key] = HybridTip(cp.edge, cp.units, owner)
                self._add_tip(tip)
            if cp.dirty_host:
                self._repair[owner].add(cp)
        for cp in previous.keys() - roles.keys():
            self._release_checkpoint_owner(cp, owner)
            if drop_unowned and cp in self.checkpoints and not cp.owners:
                self._drop_checkpoint(cp, reap=False)

    def _release_checkpoint_owner(self, cp, owner):
        cp.owners.discard(owner)
        self._cp_roles[cp].pop(owner, None)
        cp.roles = set().union(*self._cp_roles[cp].values())
        if tip := self._checkpoint_tips.pop((cp, owner), None):
            self._remove_tip(tip)
        if owner in self._repair:
            self._repair[owner].discard(cp)
            if not self._repair[owner]:
                del self._repair[owner]

    def _forget_checkpoint_memberships(self, cp):
        for owner in tuple(cp.owners):
            self._release_checkpoint_owner(cp, owner)
            self._membership[owner].pop(cp, None)
            for key, fork in tuple(self._forks.get(owner, {}).items()):
                if fork is cp:
                    del self._forks[owner][key]
            if owner in self._turns:
                self._turns[owner] = [
                    tuple(
                        replace(
                            turn,
                            prompt=None if turn.prompt is cp else turn.prompt,
                            end=None if turn.end is cp else turn.end,
                        )
                        for turn in branch
                    )
                    for branch in self._turns[owner]
                ]
        self._cp_roles.pop(cp, None)
        tip = self.tips.get(cp.program)
        if tip is not None and tip.edge is cp.edge and tip.units == cp.units:
            self._remove_tip(tip)
            del self.tips[cp.program]
            self._hot_cache = None

    def retry_backups(self, request, controller):
        owner = request_program(request)
        repairs = self._repair.get(owner, ())
        if any(cp.storing for cp in chain(repairs, self._membership.get(owner, ()))):
            return
        for cp in sorted(repairs, key=lambda cp: cp.units, reverse=True):
            if cp.storing or cp.device_missing or not self.full_is_live(cp, tier=0):
                continue
            # The finishing request may belong to a different fork. Backup uses
            # the hashes belonging to the checkpoint itself.
            path = tuple(reversed(tuple(self._ancestors(cp.edge))))
            prefix = HybridPrefix(cp.covered_tokens, cp.covered_tokens, cp.covered_tokens, path, cp, cp)
            if controller.queue_hybrid_checkpoint(request, cp, self.tables(prefix)) and cp.storing:
                break

    def forget_program(self, program):
        for rid, ref in tuple(self._waiting_refs.items()):
            if ref == program:
                self.drop_waiting(rid)
        self._turns.pop(program, None)
        self._forks.pop(program, None)
        for rid, (owner, _) in tuple(self._unfinished.items()):
            if owner == program:
                del self._unfinished[rid]
        self._sync_memberships(program, drop_unowned=False)
        for tips in (self.tips, self.prompt_tips):
            if (tip := tips.pop(program, None)) is not None:
                self._remove_tip(tip)
                self._hot_cache = None
                self._hard_hot_cache = None
        for key, (owner, _) in tuple(self._waiter_hot.items()):
            if owner == program:
                del self._waiter_hot[key]
        self._benign_topology_bumps -= 1

    def forget_request(self, rid):
        self.cache.pop(rid, None)
        self.restore_mismatches.pop(rid, None)
        for key in tuple(self._waiter_hot):
            if key[0] == rid:
                del self._waiter_hot[key]

    def claim(self, program, edge, units):
        if program is not None:
            self._claim_tip(self.tips, program, edge, units)

    def claim_prompt(self, program, keys, endpoint):
        units = endpoint // self.hash_size
        edge = self.insert(keys, units)[-1]
        self._claim_tip(self.prompt_tips, program, edge, units)

    def _claim_tip(self, tips, program, edge, units):
        if self.joint is not None and not self.tree.placement.has_program(program):
            return
        tip = tips.get(program)
        if tip is not None and tip.edge is edge:
            if tip.units != units:
                tip.units = units
                self.indexes[0].sync_lazy_leaf(edge)
                self.valuation_revision += 1
        else:
            if tip is not None:
                self._remove_tip(tip)
            tip = tips[program] = HybridTip(edge, units, program)
            self._add_tip(tip)
        self._hot_cache = None
        self._hard_hot_cache = None

    def block_key(self, keys, group, index):
        tokens = (index + 1) * self.managers[group].block_size
        return make_block_hash_with_group_id(keys[tokens // self.hash_size - 1], group), tokens

    def publish_swa(self, keys, endpoint, entries, *, tier=0, program=None, path=None):
        units = endpoint // self.hash_size
        path = self.insert(keys, units) if path is None else path
        edges = iter(path)
        edge = next(edges)
        dirty = {}
        index = self.indexes[tier]
        unused_idx = index.unused
        ready_idx = index.ready
        unindexed_idx = index.unindexed_hashed
        watched_idx = index.watched
        replicas = self.replicas[tier]
        present_add: dict[tuple[CompressedHybridNode, int], int] = {}
        ready_add: dict[tuple[CompressedHybridNode, int], int] = {}
        swa_dev_add: dict[tuple[CompressedHybridNode, int], int] = {}
        swa_mix_add: dict[tuple[CompressedHybridNode, int], int] = {}
        full_dev_add: dict[CompressedHybridNode, int] = {}
        full_mix_add: dict[CompressedHybridNode, int] = {}
        full_group = self.full_group
        stride = self.stride
        count = 0
        for g, i, block in entries:
            while i >= edge.end // stride:
                edge = next(edges)
            offset = i - edge.start // stride
            slots = self._arrays(edge, g, tier)
            binding = edge, g, i
            if slots[offset] is block and block.block_id not in index.invalid:
                continue
            if slots[offset] is not None or binding in replicas:
                self._bind(edge, g, i, block, tier, dirty=dirty)
                continue
            if not self._can_bind(tier, binding, block):
                continue
            bid = block.block_id
            self._remember_binding(tier, block, binding)
            slots[offset] = block
            changed = (
                not block.ref_cnt or bid in ready_idx or bid in unused_idx or bid in unindexed_idx or bid in watched_idx
            ) and index.classify(block)
            if changed and len(self.slots[tier][bid]) > 1:
                for ref in self.slots[tier][bid]:
                    if ref != binding:
                        dirty[index.sync_binding_ready(ref)] = None
            key = edge, g
            bit = 1 << i
            present_add[key] = present_add.get(key, 0) | bit
            if bid in index.ready:
                ready_add[key] = ready_add.get(key, 0) | bit
            lbit = 1 << offset
            if g == full_group:
                if not tier:
                    full_dev_add[edge] = full_dev_add.get(edge, 0) | lbit
                full_mix_add[edge] = full_mix_add.get(edge, 0) | lbit
            else:
                if not tier:
                    swa_dev_add[key] = swa_dev_add.get(key, 0) | lbit
                swa_mix_add[key] = swa_mix_add.get(key, 0) | lbit
            dirty[edge] = None
            count += 1
        for (node, g), mask in present_add.items():
            node.present[tier][g] = node.present[tier].get(g, 0) | mask
        for (node, g), mask in ready_add.items():
            index.ready_masks[(node, g)] = index.ready_masks.get((node, g), 0) | mask
        for node, mask in full_dev_add.items():
            node.full_device_mask |= mask
        for node, mask in full_mix_add.items():
            node.full_mixed_mask |= mask
        for (node, g), mask in swa_dev_add.items():
            node.swa_device_mask[g] = node.swa_device_mask.get(g, 0) | mask
        for (node, g), mask in swa_mix_add.items():
            node.swa_mixed_mask[g] = node.swa_mixed_mask.get(g, 0) | mask
        if count:
            stamp = next(self._clock)
            for node in dirty:
                node.accessed = stamp
            self._changed(tier, count)
        self._refresh_dirty_edges(tier, dirty)
        self.claim(program, path[-1], units)

    def _flags(self, cp):
        edge = cp.edge
        bit = 1 << (cp.units - edge.start - 1)
        edge.device_mask = (edge.device_mask & ~bit) | (bit if not cp.device_missing else 0)
        edge.mixed_mask = (edge.mixed_mask & ~bit) | (bit if not cp.mixed_missing else 0)

    def _sparse(self, cp, pos, block, tier, *, remove=False, dirty=None):
        pair = cp.sparse_deps[pos]
        binding = cp, *pos
        if not remove and not self._can_bind(tier, binding, block):
            return
        cp.mixed_missing -= not any(pair)
        cp.device_missing -= pair[0] is None
        pair[tier] = self._update_copies(tier, binding, block, pair[tier], remove=remove)
        cp.device_missing += pair[0] is None
        cp.mixed_missing += not any(pair)
        touched = {} if dirty is None else dirty
        self._index_binding(tier, binding, block, pair[tier], touched, remove=remove)
        _set_mask_bit(
            cp.edge.present[tier], -1, cp.units - 1, any(p[tier] is not None for p in cp.sparse_deps.values())
        )
        self._flags(cp)
        if dirty is None:
            self._refresh_dirty_edges(tier, touched)
        self._changed(tier)

    def publish(self, request, endpoint, tables, *, tier=0, cp=None):
        if cp is not None and (cp not in self.checkpoints or cp.orphaned):
            return None
        units = endpoint // self.hash_size
        path = (
            self.insert(request.block_hashes, units) if cp is None else list(reversed(tuple(self._ancestors(cp.edge))))
        )
        edge = path[-1]
        device_null = self.tree.device.pool.null_block
        sparse = {
            (g, i): block
            for g in self.sparse_groups
            for i, block in enumerate(tables[g])
            if block is not None and block is not device_null and not block.is_null
        }
        if cp is None:
            cp = edge.sparse_checkpoints.get(units)
        if cp is None:
            deps = dict.fromkeys(sparse)
            cp = HybridCheckpoint(
                edge,
                units,
                {pos: [None, None] for pos in deps},
                request_program(request),
                len(deps),
                len(deps),
                generation=next(self._cp_generation),
                covered_tokens=endpoint,
            )
            edge.sparse_checkpoints[units] = cp
            edge.checkpoint_mask |= 1 << (units - edge.start - 1)
            self.checkpoints.add(cp)
            for node in path:
                node.checkpoint_count += 1
        dirty = {}
        for node in path:
            for i in range(node.start // self.stride, min(node.end, units) // self.stride):
                block = tables[self.full_group][i]
                if block is not None and not block.is_null:
                    self._bind(node, self.full_group, i, block, tier, dirty=dirty)
        for pos, block in sparse.items():
            if pos in cp.sparse_deps:
                self._sparse(cp, pos, block, tier, dirty=dirty)
        if dirty:
            stamp = next(self._clock)
            for node in dirty:
                node.accessed = stamp
        self._refresh_dirty_edges(tier, dirty)
        if not tier:
            self.claim(request_program(request), edge, units)
        else:
            self._backup_complete(cp)
        return cp

    def _reachable(self, edge, stop, mask):
        start = edge.start // self.stride
        n = stop // self.stride - start
        missing = ~mask & ((1 << n) - 1)
        if not missing:
            return stop
        return (start + (missing & -missing).bit_length() - 1) * self.stride

    def probe(self, keys, max_tokens):
        limit = min(len(keys), max_tokens // self.hash_size)
        if not self.mamba:
            return self._probe_swa(keys, limit)
        node, at, path = self.root, 0, []
        local_units = mixed_units = full = 0
        local = mixed = None
        device_open = mixed_open = True
        while at < limit and mixed_open and (edge := node.children.get(keys[at])) is not None:
            stop = self._match(keys, edge, limit)
            path.append(edge)
            if device_open:
                full = self._reachable(edge, stop, edge.full_device_mask)
                hits = (edge.device_mask & ((1 << max(0, full - at)) - 1)).bit_length()
                if hits:
                    local_units, local = at + hits, edge.sparse_checkpoints[at + hits]
                device_open = full == stop
            reached = self._reachable(edge, stop, edge.full_mixed_mask)
            hits = (edge.mixed_mask & ((1 << max(0, reached - at)) - 1)).bit_length()
            if hits:
                mixed_units, mixed = at + hits, edge.sparse_checkpoints[at + hits]
            mixed_open = reached == stop
            if stop < edge.end:
                break
            at, node = stop, edge
        size = self.hash_size
        return HybridPrefix(
            local_units * size, mixed_units * size, full // self.stride * self.stride * size, tuple(path), local, mixed
        )

    @staticmethod
    def _window_ends(mask, carry, width, window):
        tail = window - 1
        joined = carry | (mask << tail)
        ends = runs = joined
        # `runs` represents power-of-two runs. Append the runs for the set bits of W - 1.
        length, step, remaining = 1, 1, tail
        while remaining:
            if remaining & 1:
                ends &= runs << length
                length += step
            remaining >>= 1
            if remaining:
                runs &= runs << step
                step <<= 1
        return ends >> tail, (joined >> width) & ((1 << tail) - 1)

    def _swa_ends(self, edge, width, carries, *, mixed, removed=None, delta=None):
        clip = (1 << width) - 1
        ends = clip
        masks = edge.swa_mixed_mask if mixed else edge.swa_device_mask
        for w, groups in self.window_groups.items():
            present = clip
            for group in groups:
                mask = masks.get(group, 0)
                if removed is not None:
                    mask &= ~removed.get((edge, group), 0)
                if delta:
                    mask &= ~delta.get((edge, group), 0)
                present &= mask
            valid, carries[w] = self._window_ends(present, carries[w], width, w)
            ends &= valid
        return ends

    def _probe_swa(self, keys, limit):
        node, at, path = self.root, 0, []
        local = mixed = full = 0
        device_open = mixed_open = True
        device_carry = {w: (1 << (w - 1)) - 1 for w in self.window_groups}
        mixed_carry = device_carry.copy()
        while at < limit and mixed_open and (edge := node.children.get(keys[at])) is not None:
            stop = self._match(keys, edge, limit)
            path.append(edge)
            base = at // self.stride
            if device_open:
                full = self._reachable(edge, stop, edge.full_device_mask)
                hits = self._swa_ends(edge, full // self.stride - base, device_carry, mixed=False)
                if hits:
                    local = base + hits.bit_length()
                device_open = full == stop
            reached = self._reachable(edge, stop, edge.full_mixed_mask)
            hits = self._swa_ends(edge, reached // self.stride - base, mixed_carry, mixed=True)
            if hits:
                mixed = base + hits.bit_length()
            mixed_open = reached == stop
            if stop < edge.end:
                break
            at, node = stop, edge
        stride = self.stride * self.hash_size
        return HybridPrefix(local * stride, mixed * stride, full // self.stride * stride, tuple(path))

    def lookup(self, request):
        key = request.request_id
        cached = self.cache.get(key)
        revision = self.revision
        ceiling = request.num_tokens - 1
        skip = request.skip_reading_prefix_cache
        if cached is not None and cached[:3] == (revision, ceiling, skip):
            return cached[3]
        prefix = HybridPrefix(0, 0, 0) if skip else self.probe(request.block_hashes, ceiling)
        if key in self._waiting_refs and request_program(request) == self._waiting_refs[key]:
            self.register_waiting(request, prefix)
        self.cache[key] = revision, ceiling, skip, prefix
        self.cache.move_to_end(key)
        if len(self.cache) > 2048:
            self.cache.popitem(last=False)
        return prefix

    def tables(self, prefix, *, mixed=False, omit_nulls=False):
        if not self.mamba:
            return self._swa_tables(prefix, mixed=mixed, omit_nulls=omit_nulls)
        cp = prefix.mixed if mixed else prefix.local
        pool = self.tree.device.pool
        groups = tuple([] for _ in self.managers)
        if cp is None:
            return groups
        units = cp.units
        for edge in prefix.path:
            n = min(units, edge.end) // self.stride - edge.start // self.stride
            for d, h in zip(edge.full_device[self.full_group][:n], edge.full_host[self.full_group][:n], strict=True):
                groups[self.full_group].append(d if d is not None else h)
            if edge.end >= units:
                break
        if not omit_nulls:
            for g in self.sparse_groups:
                size = self.managers[g].block_size
                groups[g].extend([pool.null_block] * cdiv(units * self.hash_size, size))
        for (g, i), (d, h) in cp.sparse_deps.items():
            block = d if d is not None else h
            if omit_nulls:
                groups[g].append(block)
            else:
                groups[g][i] = block
        return groups

    def _swa_tables(self, prefix, *, mixed, omit_nulls):
        n = (prefix.T if mixed else prefix.L) // (self.stride * self.hash_size)
        null = self.tree.device.pool.null_block
        groups = tuple([] for _ in self.managers)
        if not omit_nulls:
            for g in self.windows:
                groups[g].extend([null] * max(0, n - self.windows[g]))
        for edge, g, span in self._swa_slices(prefix, n):
            device = self._arrays(edge, g, 0)[span]
            if mixed:
                host = self._arrays(edge, g, 1)[span]
                groups[g].extend(d if d is not None else h for d, h in zip(device, host, strict=True))
            else:
                groups[g].extend(device)
        return groups

    def _swa_slices(self, prefix, n):
        for edge in prefix.path:
            base, stop = edge.start // self.stride, min(n, edge.end // self.stride)
            if base >= n:
                break
            for g in (*self.full_groups, *self.windows):
                start = max(base, n - self.windows.get(g, n)) - base
                yield edge, g, slice(start, stop - base)

    def restore_summary(self, prefix, *, use_mixed):
        """Count only executable slots, omitting SWA padding and Mamba holes."""
        attached = [0] * len(self.managers)
        external = attached.copy()
        pins = PrefixPins()
        n = (prefix.T if use_mixed else prefix.L) // self.tree.page_size
        ready = self.indexes[0].ready_masks
        for edge, g, span in self._swa_slices(prefix, n):
            length = span.stop - span.start
            if length <= 0:
                continue
            base = edge.start // self.stride
            mask = ((1 << length) - 1) << (base + span.start)
            device = mask & edge.present[0].get(g, 0)
            idle = device & ready.get((edge, g), 0)
            array = self._arrays(edge, g, 0)
            if self.indexes[0].alternate_ready:
                idle &= ~self.indexes[0].alternate_ready.get((edge, g), 0)
            attached[g] += length
            external[g] += length - device.bit_count()
            if idle:
                pins.repins += idle.bit_count()
                pins.idle.append((array, idle >> base))
                if not self.mamba:
                    pins.masks[edge, g] = idle
            if device != idle:
                pins.pinned.append((array, (device ^ idle) >> base))
        if self.mamba and (cp := prefix.mixed if use_mixed else prefix.local) is not None:
            for (g, _), (block, _) in cp.sparse_deps.items():
                attached[g] += 1
                if block is None:
                    external[g] += 1
                elif block.ref_cnt:
                    pins.pinned.append(((block,), 1))
                else:
                    pins.repins += 1
                    pins.idle.append(((block,), 1))
        return attached, external, pins

    def restore_footprint(self, prefix):
        """Return (H2D destinations, unpinned local hits) without expanding SWA tables."""
        host = repins = 0
        if self.mamba or self.replicas[0]:
            device = self.indexes[0].pool
            for group in self.tables(prefix, mixed=True, omit_nulls=True):
                for block in group:
                    if block.pool is device:
                        repins += not block.ref_cnt
                    else:
                        host += 1
        else:
            ready = self.indexes[0].ready_masks
            for edge, group, span in self._swa_slices(prefix, prefix.T // self.tree.page_size):
                if span.start >= span.stop:
                    continue
                base = edge.start // self.stride
                mask = ((1 << (span.stop - span.start)) - 1) << (base + span.start)
                host += (mask & ~edge.present[0].get(group, 0)).bit_count()
                repins += (mask & ready.get((edge, group), 0)).bit_count()
        return host, repins

    def free_uncached(self, tier):
        return len(self.indexes[tier].unused)

    def set_admission_watch(self, gpu_slots: frozenset[int], watches_host: bool) -> None:
        self._miss_watched_gpu = gpu_slots
        self._miss_watches_host = watches_host

    def clear_admission_watch(self) -> None:
        self._miss_watched_gpu = frozenset()
        self._miss_watches_host = False

    def owned_blocks(self, tip, tier, *, include_full: bool = True):
        edge = tip.edge
        groups = (*self.full_groups, *self.windows) if include_full else tuple(self.windows)
        while edge is not self.root:
            base = edge.start // self.stride
            stop = min(tip.units, edge.end) // self.stride - base
            for g in groups:
                start = max(0, tip.units // self.stride - self.bands[g] - base) if g in self.windows else 0
                yield from (block for block in self._arrays(edge, g, tier)[start:stop] if block is not None)
            if self.mamba and (cp := edge.sparse_checkpoints.get(tip.units)) is not None:
                yield from (pair[tier] for pair in cp.sparse_deps.values() if pair[tier] is not None)
            edge = edge.parent

    def unbacked_owned_blocks(self, tip, *, include_full: bool = True):
        edge = tip.edge
        groups = (*self.full_groups, *self.windows) if include_full else tuple(self.windows)
        while edge is not self.root:
            base = edge.start // self.stride
            stop = min(tip.units, edge.end) // self.stride - base
            present0 = edge.present[0]
            present1 = edge.present[1]
            for g in groups:
                start = max(0, tip.units // self.stride - self.bands[g] - base) if g in self.windows else 0
                if stop > start:
                    span_mask = ((1 << (stop - start)) - 1) << (base + start)
                    unbacked = (present0.get(g, 0) & ~present1.get(g, 0)) & span_mask
                    while unbacked:
                        bit = unbacked & -unbacked
                        unbacked ^= bit
                        pos = bit.bit_length() - 1
                        block = self._arrays(edge, g, 0)[pos - base]
                        if block is not None:
                            yield block
            if self.mamba and (cp := edge.sparse_checkpoints.get(tip.units)) is not None:
                yield from (pair[0] for pair in cp.sparse_deps.values() if pair[0] is not None and pair[1] is None)
            edge = edge.parent

    def acting_hot_slots(self, index):
        scale = index.scale if index is not None else 0
        refs = (
            frozenset(
                ref
                for ref in index.hot[scale - 1]
                if (ref in self.tips or ref in self.prompt_tips) and self.tree.placement.has_program(ref)
            )
            if scale
            else frozenset()
        )
        key = self.device_revision, index, scale, index.heat_revision[scale - 1] if scale else 0, refs
        if self._hot_cache is not None and self._hot_cache[0] == key:
            return self._hot_cache[1]
        slots: set[int] = set()
        for ref in refs:
            main_tip = self.tips.get(ref)
            if main_tip is not None:
                slots.update(block.block_id for block in self.owned_blocks(main_tip, 0))
            prompt_tip = self.prompt_tips.get(ref)
            if prompt_tip is not None and prompt_tip is not main_tip:
                include_full = main_tip is None or prompt_tip.units > main_tip.units
                slots.update(block.block_id for block in self.owned_blocks(prompt_tip, 0, include_full=include_full))
        result = frozenset(slots)
        self._hot_cache = key, result
        self._hot_ready = len(result & self.ready[0])
        return result

    def hard_acting_hot_slots(self, index, policy=None):
        if policy is None or index is None or not index.scale:
            return self.acting_hot_slots(index) if policy is None else frozenset()
        scale = index.scale
        refs = frozenset(
            ref
            for ref in index.hot[scale - 1]
            if (ref in self.tips or ref in self.prompt_tips) and self.tree.placement.has_program(ref)
        )
        key = (
            self.device_revision,
            index,
            scale,
            index.heat_revision[scale - 1],
            policy.price_epoch,
            policy.state.revision,
            refs,
        )
        now = index.now
        if self._hard_hot_cache is not None and self._hard_hot_cache[0] == key and now < self._hard_hot_expiry:
            return self._hard_hot_cache[1]
        global_h = policy.state.hazard
        tau_burst = policy.h_hbm
        slots: set[int] = set()
        any_timed_burst = False
        for ref in refs:
            prog = index.factors.for_program(ref)
            if prog is None or prog.acting_since is None:
                in_burst = True
            else:
                age = max(0.0, now - prog.acting_since)
                exposure = age if prog.open_tool_gap else 0.0
                if prog.turns_observed >= 1:
                    p_burst = prog.hazard.survival_prob(
                        age, tau_burst, global_hazard=global_h, live_exposure_s=exposure
                    )
                else:
                    p_burst = global_h.survival_prob(age, tau_burst, live_exposure_s=exposure)
                in_burst = p_burst >= 0.5 - 1e-9
                any_timed_burst |= in_burst
            if not in_burst:
                continue
            main_tip = self.tips.get(ref)
            if main_tip is not None:
                slots.update(block.block_id for block in self.owned_blocks(main_tip, 0))
            prompt_tip = self.prompt_tips.get(ref)
            if prompt_tip is not None and prompt_tip is not main_tip:
                include_full = main_tip is None or prompt_tip.units > main_tip.units
                slots.update(block.block_id for block in self.owned_blocks(prompt_tip, 0, include_full=include_full))
        result = frozenset(slots)
        if self._hard_hot_cache is not None and self._hard_hot_cache[1] == result:
            result = self._hard_hot_cache[1]
        self._hard_hot_cache = key, result
        self._hard_hot_expiry = now + 2.0 if any_timed_burst else float("inf")
        self._hard_hot_ready = len(result & self.ready[0])
        return result

    def waiter_hot(self, request, prefix, use_mixed=False):
        if prefix is None or request.num_computed_tokens:
            return frozenset()
        if not isinstance(prefix, HybridPrefix):
            # A validated HybridOffer can select different native block replicas.
            return self._device_slots(prefix.device_tables)
        key = request.request_id, self.device_revision, prefix.T if use_mixed else prefix.L, use_mixed
        if (cached := self._waiter_hot.get(key)) is not None:
            self._waiter_hot.move_to_end(key)
            return cached[1]
        if use_mixed and not self.mamba:
            n = prefix.T // self.tree.page_size
            hot = frozenset(
                block.block_id
                for edge, g, span in self._swa_slices(prefix, n)
                if g in edge.present[0]
                for block in self._arrays(edge, g, 0)[span]
                if block is not None
            )
        else:
            blocks = chain.from_iterable(self.tables(prefix, mixed=use_mixed, omit_nulls=True))
            if use_mixed:
                pool = self.tree.device.pool
                hot = frozenset(b.block_id for b in blocks if b.pool is pool)
            else:
                hot = frozenset(map(attrgetter("block_id"), blocks))
        self._waiter_hot[key] = request_program(request), hot
        if len(self._waiter_hot) > 256:
            self._waiter_hot.popitem(last=False)
        return hot

    def _device_slots(self, tables):
        pool = self.tree.device.pool
        return frozenset(
            b.block_id for group in tables for b in group if b is not None and not b.is_null and b.pool is pool
        )

    def drop_waiting(self, rid):
        self._waiting_refs.pop(rid, None)
        for tip in self._waiting_tips_by_req.pop(rid, ()):
            self._remove_tip(tip)
            self.waiting_tips.remove(tip)

    def register_waiting(self, request, prefix):
        rid, ref = request.request_id, request_program(request)
        if not self.tree.placement.has_program(ref):
            return
        # L and T can point at distinct SWA bands or Mamba checkpoints.
        old = self._waiting_tips_by_req.get(rid, ())
        targets = []
        for tokens in dict.fromkeys((prefix.L, prefix.T)):
            if tokens:
                units = tokens // self.hash_size
                targets.append((next(e for e in prefix.path if e.end >= units), units))
        if self._waiting_refs.get(rid) == ref and targets == [(t.edge, t.units) for t in old]:
            return
        self.drop_waiting(rid)
        self._waiting_refs[rid] = ref
        tips = self._waiting_tips_by_req[rid] = []
        for edge, units in targets:
            tip = HybridTip(edge, units, ref, waiting=True)
            tips.append(tip)
            self.waiting_tips.append(tip)
            self._add_tip(tip)

    def sync_waiting_tips(self, prefixes):
        if self.joint is not None:
            return
        targets = []
        for request, prefix, use_mixed in prefixes:
            program = request_program(request)
            for tokens in (prefix.L, prefix.T if use_mixed else 0):
                if not tokens:
                    continue
                units = tokens // self.hash_size
                edge = next(edge for edge in prefix.path if edge.end >= units)
                targets.append((edge, units, program))
        current = [(tip.edge, tip.units, tip.program) for tip in self.waiting_tips]
        if current == targets:
            return
        old = defaultdict(list)
        for key, tip in zip(current, self.waiting_tips, strict=True):
            old[key].append(tip)
        tips = []
        for edge, units, program in targets:
            if matches := old.get((edge, units, program)):
                tip = matches.pop()
            else:
                tip = HybridTip(edge, units, program, waiting=True)
                self._add_tip(tip)
            tips.append(tip)
        for tip in chain.from_iterable(old.values()):
            self._remove_tip(tip)
        self.waiting_tips = tips

    def hot_slots(self, index, waiting_requests=()):
        """Return combined heat for callers observing the whole waiting queue."""
        acting = self.acting_hot_slots(index)
        prefixes = [
            (r, prefix, self.can_restore(r, prefix))
            for r in waiting_requests
            if not r.num_computed_tokens and (prefix := self.lookup(r)).T
        ]
        self.sync_waiting_tips(prefixes)
        if not prefixes:
            return acting
        return acting.union(
            *(
                self.waiter_hot(r, prefix, mixed)
                for r, prefix, use_mixed in prefixes
                for mixed in (False, True)
                if not mixed or use_mixed
            )
        )

    def can_restore(self, request, prefix):
        rid = request.request_id
        return (
            prefix.T > prefix.L
            and rid not in self.restore_disabled
            and self.restore_mismatches.get(rid) != self.revision
        )

    def hot_ready_count(self, index, hot):
        if (
            self._hard_hot_cache is not None
            and self._hard_hot_cache[1] is hot
            and self._hard_hot_cache[0][0] == self.device_revision
        ):
            return self._hard_hot_ready
        if self._hot_cache is not None and self._hot_cache[1] is hot and self._hot_cache[0][0] == self.device_revision:
            return self._hot_ready
        return len(hot & self.ready[0])

    def plan_eviction(
        self,
        tier: int,
        count: int,
        *,
        protected: frozenset[int] = frozenset(),
        policy: NativeV9 | None = None,
        repins: frozenset[int] = frozenset(),
        max_price: float | None = None,
        quote_only: bool = False,
        max_priority: int | None = None,
        repin_masks=None,
    ) -> HybridEvictionPlan | None:
        """Plan an allocation, or return its price with an empty allocation for a quote."""
        if tier not in (0, 1):
            raise ValueError("Hybrid eviction tier must be 0 or 1")
        index = self.indexes[tier]
        protected, repins = frozenset(protected), frozenset(repins)
        if quote_only and tier == 0 and self.joint is not None:
            self.quote_miss = None
        if not 0 <= count <= index.pool.get_num_free_blocks():
            return None
        if count <= len(index.unused):
            excluded = protected | repins
            if quote_only:
                if not excluded or _count_unprotected(index.unused, excluded, count) == count:
                    return HybridEvictionPlan(tier, index.pool, (), (), 0.0, index.version, (), protected, repins)
            else:
                source = (bid for bid in index.unused if bid not in excluded) if excluded else iter(index.unused)
                ids = tuple(islice(source, count))
                if len(ids) == count:
                    return HybridEvictionPlan(
                        tier,
                        index.pool,
                        ids,
                        (),
                        0.0,
                        index.version,
                        tuple((bid, index.generations[bid]) for bid in ids),
                        protected,
                        repins,
                    )
        if policy is None:
            policy = self.joint
        if policy is None and self.tree.v8 is not None:
            policy = self.tree.v8.v9
        if quote_only and tier == 0 and policy is not None and policy is self.joint:
            model = policy.physical
            pricing_snapshot = (
                model.bw_h2d,
                model.bw_d2h,
                model.q_pcie_1,
                model.c_pf,
                policy.q_restore,
                model.delta_first(round(model.width)),
                policy.now if policy.survival.open else None,
                policy.h_hbm,
                policy.h_as,
            )
            snapshot = (
                tier,
                id(policy),
                self.revision,
                self.valuation_revision,
                self.indexes[0].revision,
                self.indexes[1].revision,
                policy.price_epoch,
                pricing_snapshot,
            )
            if self._quote_snapshot != snapshot:
                self._quote_cursors.clear()
                self._quote_snapshot = snapshot
            key = protected, repins, max_priority, policy.refine_limit, self.indexes[1].pool.hybrid_protected
            cursor = self._quote_cursors.get(key)
            if cursor is None:
                if len(self._quote_cursors) >= 32:
                    self._quote_cursors.pop(next(iter(self._quote_cursors)))
                search = _HybridEvictionSearch(
                    self, tier, protected, repins, policy, quote_only=True, max_priority=max_priority
                )
                if repin_masks is not None and not protected and not self.mamba:
                    search._excluded_masks = repin_masks
                cursor = self._quote_cursors[key] = _QuoteCursor(search)
            else:
                policy.counters["quote_cursor_hits"] += 1
            price = cursor.quote(count, max_price)
            if price is None:
                return None
            return HybridEvictionPlan(tier, index.pool, (), (), price, index.version, (), protected, repins)
        search = _HybridEvictionSearch(
            self,
            tier,
            protected,
            repins,
            policy,
            quote_only=quote_only,
            max_priority=max_priority,
            admission=max_price is not None and max_priority == 4,
        )
        if (
            search.unified
            and not quote_only
            and not self.mamba
            and count <= len(self.managers)
            and max_priority is None
            and max_price is None
            and not search.protected
            and not (index.unused or index.unindexed_hashed or index.redundant or index.expired_masks)
            and (plan := search.backed_commit(count)) is not None
        ):
            return plan
        found = search.run(count, max_price)
        if not found:
            return None
        if quote_only:
            return HybridEvictionPlan(tier, index.pool, (), (), search.price, index.version, (), protected, repins)
        return HybridEvictionPlan(
            tier,
            index.pool,
            tuple(search.selected),
            tuple(search._bundles),
            search.price,
            index.version,
            tuple((bid, index.generations[bid]) for bid in search.removed.union(search.selected)),
            protected,
            repins,
        )

    def prepare(self, plan: HybridEvictionPlan) -> None:
        self.indexes[plan.tier].prepare(plan)

    def eviction_quote(self, count, hot, policy, repins=frozenset(), *, tier=0):
        plan = self.plan_eviction(tier, count, protected=hot, policy=policy, repins=repins)
        return plan.price if plan is not None else float("inf")

    def _mamba_executable(self, edge, units, full, sparse, full_delta=None, sparse_delta=None):
        # Replay the mixed-prefix reachability masks on the tip's path. A split
        # boundary has no replayable state unless it carries a live checkpoint.
        last = 0
        for node in reversed(tuple(self._ancestors(edge))):
            stop = min(node.end, units)
            full_mask, sparse_mask = full.get(node, 0), sparse.get(node, 0)
            if full_delta:
                full_mask |= full_delta.get(node, 0)
            if sparse_delta:
                sparse_mask |= sparse_delta.get(node, 0)
            reached = self._reachable(node, stop, node.full_mixed_mask & ~full_mask)
            live = node.mixed_mask & ~sparse_mask & ((1 << max(0, reached - node.start)) - 1)
            if live:
                last = node.start + live.bit_length()
            if reached < stop:
                break
        return last

    def _mamba_cliff(self, edge, units, removed_full, removed_checkpoints, prefill, *, before=None, intact=None):
        full, sparse = before or ({}, {})
        if intact is None:
            intact = self._mamba_executable(edge, units, full, sparse)
            full, sparse = {}, {}
        if not intact:
            return 0.0
        cut = self._mamba_executable(edge, units, full, sparse, removed_full, removed_checkpoints)
        return max(0.0, prefill(intact * self.hash_size) - prefill(cut * self.hash_size))

    def _swa_executable(self, edge, units, full, swa, full_delta=None, swa_delta=None):
        carry = {w: (1 << (w - 1)) - 1 for w in self.window_groups}
        result = 0
        for node in reversed(tuple(self._ancestors(edge))):
            stop = min(node.end, units)
            mask = full.get(node, 0)
            if full_delta:
                mask |= full_delta.get(node, 0)
            reached = self._reachable(node, stop, node.full_mixed_mask & ~mask)
            base = node.start // self.stride
            ends = self._swa_ends(node, reached // self.stride - base, carry, mixed=True, removed=swa, delta=swa_delta)
            result |= ends << base
            if reached < stop:
                break
        return result

    def _swa_price_floor(self, units):
        return max(0, units // self.stride - self.decode_confirm_stride // self.tree.page_size // 2 - 1)

    def _swa_cliff(self, edge, units, removed, prefill, *, full=None, before=None, intact=None):
        base_full, base_swa = before or ({}, {})
        if not full and len(removed) == 1:
            (((node, group), mask),) = removed.items()
            # Both masks are relative to the start of the compressed edge.
            if any(
                not mask & (node.swa_mixed_mask.get(peer, 0) & ~base_swa.get((node, peer), 0))
                for peer in self.window_groups[self.windows[group]]
                if peer != group
            ):
                return 0.0
        if intact is None:
            intact = self._swa_executable(edge, units, base_full, base_swa)
            base_full, base_swa = {}, {}
        first = self._swa_price_floor(units)
        if not (intact >> first):
            return 0.0
        raw_intact = intact
        intact &= -1 << first
        if not full and len(removed) == 1:
            (((node, group), mask),) = removed.items()
            if mask.bit_count() == 1:
                cur = edge
                while cur is not None and cur is not node:
                    cur = cur.parent
                if cur is not node:
                    return 0.0
                # A single missing SWA slot invalidates exactly the sliding
                # windows [p, p + W - 1] in global unit space.
                p = node.start // self.stride + mask.bit_length() - 1
                w = self.windows[group]
                gap = ((1 << w) - 1) << p
                lost_mask = intact & gap
                if not lost_mask:
                    return 0.0
                cut = raw_intact & ~gap
                lost = lost_mask.bit_length()
                previous = (cut & ((1 << lost) - 1)).bit_length()
                return prefill(lost * self.tree.page_size) - prefill(previous * self.tree.page_size)
        cut = self._swa_executable(edge, units, base_full, base_swa, full, removed)
        lost = (intact & ~cut).bit_length()
        previous = (cut & ((1 << lost) - 1)).bit_length()
        return prefill(lost * self.tree.page_size) - prefill(previous * self.tree.page_size)

    def _hit_probability(self, tip, policy, horizon):
        if not self.tree.placement.has_program(tip.program):
            # Legacy quote-only synthetic waiters predate placement registration.
            return float(self.joint is None and tip.waiting)
        if tip.waiting:
            return 1.0
        if self.joint is not None and policy is self.joint:
            epoch = policy, policy.price_epoch
            if epoch != self._price_epoch:
                self._price_epoch = epoch
                self._probabilities.clear()
            pair = self._probabilities.get(tip)
            if pair is None:
                pair = self._probabilities[tip] = (
                    policy.probability(tip.program, policy.h_hbm),
                    policy.probability(tip.program, policy.h_as),
                )
            return pair[horizon == policy.h_as]
        epoch = policy, policy.price_epoch, policy.state.revision
        if epoch != self._price_epoch:
            self._price_epoch = epoch
            self._probabilities.clear()
        key = tip.program, horizon
        if key not in self._probabilities:
            prog = policy.index.factors.for_program(tip.program)
            value = 1.0
            if prog is not None and prog.acting_since is not None:
                age = max(0.0, policy.index.now - prog.acting_since)
                exposure = age if prog.open_tool_gap else 0.0
                global_h = policy.state.hazard
                if prog.turns_observed >= 1:
                    value = prog.hazard.survival_prob(age, horizon, global_hazard=global_h, live_exposure_s=exposure)
                else:
                    value = global_h.survival_prob(age, horizon, live_exposure_s=exposure)
            self._probabilities[key] = value
        return self._probabilities[key]

    def full_is_live(self, cp, *, tier=None):
        edge = cp.edge
        while edge.parent is not None:
            stop = min(cp.units, edge.end)
            mask = edge.full_device_mask if tier == 0 else edge.full_mixed_mask
            if self._reachable(edge, stop, mask) != stop:
                return False
            edge = edge.parent
        return True

    def _trim(self, edge):
        while edge is not self.root and not edge.children and not self._pending_edges.get(edge):
            last = max(edge.full_mixed_mask.bit_length(), *(m.bit_length() for m in edge.swa_mixed_mask.values()), 0)
            end = max((edge.start // self.stride + last) * self.stride, edge.start + edge.checkpoint_mask.bit_length())
            if end > edge.start:
                if end < edge.end:
                    edge.length = end - edge.start
                    del edge.keys[edge.length :]
                    if self.joint is not None:
                        self.indexes[0].sync_lazy_leaf(edge)
                    for g in (*self.full_groups, *self.windows):
                        for tier in (0, 1):
                            del self._arrays(edge, g, tier)[last:]
                    self.topology_epoch += 1
                return
            parent = edge.parent
            if parent.children.get(edge.keys[0]) is not edge:
                return
            del parent.children[edge.keys[0]]
            self.topology_epoch += 1
            self._invalidate_tips(edge, edge.start)
            if parent is not self.root and len(parent.children) == 1:
                (child,) = parent.children.values()
                parent.keys.extend(child.keys)
                parent.length += child.length
                self._move(child, parent, child.end)
                parent.children = child.children
                for grandchild in parent.children.values():
                    grandchild.parent = parent
                for tier, index in enumerate(self.indexes):
                    index.frontier.pop(child, None)
                    index.frontier_ready_depth.pop(child, None)
                    if not tier and self.joint is not None:
                        index.sync_lazy_leaf(child)
                    parent.tier_children[tier].discard(child)
                    parent.tier_children[tier].update(child.tier_children[tier])
                    self._refresh_presence(parent, tier)
                return
            edge = parent

    def _invalidate_tips(self, edge, cut):
        for tip in tuple(edge.owners):
            if tip.units <= cut:
                continue
            # An owner at an earlier point in a shared edge is unaffected.
            if tip.edge is not edge and edge not in self._ancestors(tip.edge):
                continue
            self._remove_tip(tip)
            for tips in (self.tips, self.prompt_tips):
                if tips.get(tip.program) is tip:
                    del tips[tip.program]
            if tip.waiting and tip in self.waiting_tips:
                self.waiting_tips.remove(tip)
                for tips in self._waiting_tips_by_req.values():
                    if tip in tips:
                        tips.remove(tip)
                        break
            self._hot_cache = None
            self._hard_hot_cache = None

    def _ancestors(self, edge):
        while edge is not self.root:
            yield edge
            edge = edge.parent

    def checkpoint_hashes(self, cp):
        return tuple(
            chain.from_iterable(
                edge.keys[: cp.units - edge.start] for edge in reversed(tuple(self._ancestors(cp.edge)))
            )
        )

    def host_checkpoint_tokens(self, checkpoint):
        """Deepest executable Host-only ancestor, including all sparse groups."""
        best = 0
        for edge in reversed(tuple(self._ancestors(checkpoint.edge))):
            stop = min(edge.end, checkpoint.units)
            mask = edge.present[1].get(self.full_group, 0) >> (edge.start // self.stride)
            reached = self._reachable(edge, stop, mask)
            for units, cp in edge.sparse_checkpoints.items():
                if units <= reached and not cp.orphaned and all(pair[1] for pair in cp.sparse_deps.values()):
                    best = max(best, cp.covered_tokens)
            if reached < stop:
                break
        return best

    def full_bindings(self, cp):
        for node in self._ancestors(cp.edge):
            for i in range(node.start // self.stride, min(node.end, cp.units) // self.stride):
                yield node, self.full_group, i

    def _exclusive_trunk(self, cp, dropped, observed=None):
        """Find Full slots after the preceding checkpoint, even across edge splits."""
        stop = cp.units
        for node in self._ancestors(cp.edge):
            if observed is not None:
                observed.add(node)
            children = sum(child.checkpoint_count for child in node.children.values())
            if children > sum(other.edge is not node and node in self._ancestors(other.edge) for other in dropped):
                break
            retired = sum(1 << (other.units - node.start - 1) for other in dropped if other.edge is node)
            live = node.checkpoint_mask & ~retired
            if node.start + live.bit_length() > stop:
                break
            start = node.start + live.bit_length()
            for i in range(stop // self.stride - 1, start // self.stride - 1, -1):
                yield node, self.full_group, i
            if live:
                break
            stop = node.start

    def _discard_detached(self, tier, block, *, allocating=frozenset()):
        index = self.indexes[tier]
        bid = block.block_id
        if block.is_null or bid in self.slots[tier]:
            return
        if bid in allocating and not block.ref_cnt and bid not in index.pool._reuse_watchers:
            if block.block_hash is not None or bid in index.pool.cached_block_hashes_by_block:
                index.pool._discard_detached_hash(index, block)
            return
        if block.ref_cnt or bid in index.pool._reuse_watchers:
            if bid not in index.invalid:
                index.invalid.add(bid)
                index.pool.hide_hybrid_hashes(block)
                index.revision += 1
        elif block.block_hash is not None or bid in index.pool.cached_block_hashes_by_block:
            index.pool.discard_hybrid_hash(block)
        elif bid in index.ready or bid in index.watched or bid in index.unindexed_hashed:
            index.classify(block)

    def _unbind(self, tier, binding, block, detached, dirty):
        owner, group, pos = binding
        if isinstance(owner, HybridCheckpoint):
            self._sparse(owner, (group, pos), block, tier, remove=True, dirty=dirty[tier])
            if tier and not self.copies(tier, binding):
                self._mark_dirty(owner)
        else:
            self._bind(owner, group, pos, block, tier, remove=True, dirty=dirty[tier])
            if tier and self.mamba and group == self.full_group and not self.copies(tier, binding):
                for cp in self._dependent_checkpoints(owner, pos * self.stride):
                    self._mark_dirty(cp)
        detached.add((tier, block.block_id, self.indexes[tier].generations[block.block_id]))

    def _dependent_checkpoints(self, edge, cut):
        stack = [edge]
        while stack:
            node = stack.pop()
            if not node.checkpoint_count:
                continue
            yield from (cp for cp in node.sparse_checkpoints.values() if cp.units > cut)
            stack.extend(node.children.values())

    def _drop_checkpoint(self, cp, *, reap=True, detached=None, trims=None, dirty=None):
        if cp not in self.checkpoints:
            return
        standalone = detached is None
        if standalone:
            detached, trims = set(), set()
            dirty = ({}, {})
        trunk = tuple(self._exclusive_trunk(cp, {cp})) if reap else ()
        edge = cp.edge
        del edge.sparse_checkpoints[cp.units]
        edge.checkpoint_mask &= ~(1 << (cp.units - edge.start - 1))
        self.checkpoints.remove(cp)
        cp.orphaned = True
        self._forget_checkpoint_memberships(cp)
        for node in self._ancestors(edge):
            node.checkpoint_count -= 1
        for group, pos in cp.sparse_deps:
            binding = cp, group, pos
            for tier in (0, 1):
                for block in self.copies(tier, binding):
                    self._sparse(cp, (group, pos), block, tier, remove=True, dirty=dirty[tier])
                    detached.add((tier, block.block_id, self.indexes[tier].generations[block.block_id]))
        self._flags(cp)
        edge.accessed = next(self._clock)
        for binding in trunk:
            for tier in (0, 1):
                for block in tuple(self.copies(tier, binding)):
                    self._unbind(tier, binding, block, detached, dirty)
            trims.add(binding[0])
        trims.add(edge)
        self.topology_epoch += 1
        if standalone:
            self._finish_removal(detached, trims, dirty)

    def _orphan_worklist(self, holes, detached, trims, dirty):
        swept_cut: dict[CompressedHybridNode, int] = {}
        swept_children: set[CompressedHybridNode] = set()
        group = self.full_group
        for edge, mask in holes.items():
            mask &= ~(edge.present[0].get(group, 0) | edge.present[1].get(group, 0))
            for _, _, pos in self._pending_edges.get(edge, ()):
                mask &= ~(1 << pos)
            if not mask:
                continue
            stack = [(edge, (mask & -mask).bit_length() - 1)]
            while stack:
                node, pos = stack.pop()
                old_cut = swept_cut.get(node)
                if old_cut is not None and old_cut <= pos:
                    continue
                swept_cut[node] = pos
                if node not in swept_children:
                    swept_children.add(node)
                    stack.extend((child, child.start // self.stride) for child in node.children.values())
                trims.add(node)
                cut = pos * self.stride
                self._invalidate_tips(node, cut)
                for cp in tuple(node.sparse_checkpoints.values()):
                    if cp.units > cut:
                        self._drop_checkpoint(cp, reap=False, detached=detached, trims=trims, dirty=dirty)
                for tier in (0, 1):
                    index = self.indexes[tier]
                    replicas = self.replicas[tier]
                    slots = self.slots[tier]
                    for g, live in tuple(node.present[tier].items()):
                        if g == -1:
                            continue
                        mask = live & (-1 << pos)
                        if old_cut is not None:
                            mask &= (1 << old_cut) - 1
                        if not mask:
                            continue
                        if not self.mamba and (g == group or g in self.windows):
                            arrays = self._arrays(node, g, tier)
                            base = node.start // self.stride
                            clear_mask = 0
                            while mask:
                                bit = mask & -mask
                                mask ^= bit
                                p = bit.bit_length() - 1
                                downstream = node, g, p
                                block = arrays[p - base]
                                if (
                                    block is not None
                                    and downstream not in replicas
                                    and len(slots.get(block.block_id, ())) == 1
                                ):
                                    arrays[p - base] = None
                                    self._forget_binding(tier, block, downstream)
                                    detached.add((tier, block.block_id, index.generations[block.block_id]))
                                    clear_mask |= bit
                                    continue
                                for blk in tuple(self.copies(tier, downstream)):
                                    self._unbind(tier, downstream, blk, detached, dirty)
                            if clear_mask:
                                present = node.present[tier]
                                remaining = present[g] & ~clear_mask
                                if remaining:
                                    present[g] = remaining
                                else:
                                    del present[g]
                                key = node, g
                                ready = index.ready_masks.get(key, 0) & ~clear_mask
                                if ready:
                                    index.ready_masks[key] = ready
                                else:
                                    index.ready_masks.pop(key, None)
                                peer = node.present[1 - tier].get(g, 0)
                                if g == group:
                                    if not tier:
                                        node.full_device_mask &= ~(clear_mask >> base)
                                    node.full_mixed_mask &= ~((clear_mask & ~peer) >> base)
                                else:
                                    if not tier:
                                        node.swa_device_mask[g] = node.swa_device_mask.get(g, 0) & ~(clear_mask >> base)
                                    node.swa_mixed_mask[g] = node.swa_mixed_mask.get(g, 0) & ~(
                                        (clear_mask & ~peer) >> base
                                    )
                                dirty[tier][node] = None
                                self._changed(tier, clear_mask.bit_count())
                            continue
                        while mask:
                            bit = mask & -mask
                            mask ^= bit
                            downstream = node, g, bit.bit_length() - 1
                            for block in tuple(self.copies(tier, downstream)):
                                self._unbind(tier, downstream, block, detached, dirty)

    def _finish_removal(self, detached, trims, dirty, *, allocating=frozenset()):
        for tier, edges in enumerate(dirty):
            self._refresh_dirty_edges(tier, edges)
        if allocating:
            batch_discard = ([], [])
            slots = self.slots
            for tier, bid, generation in detached:
                index = self.indexes[tier]
                if index.generations[bid] != generation:
                    continue
                block = index.pool.blocks[bid]
                if (
                    bid in allocating
                    and not block.ref_cnt
                    and not block.is_null
                    and bid not in slots[tier]
                    and bid not in index.pool._reuse_watchers
                ):
                    if block.block_hash is not None or bid in index.pool.cached_block_hashes_by_block:
                        batch_discard[tier].append(block)
                    continue
                self._discard_detached(tier, block, allocating=allocating)
            for tier, blocks in enumerate(batch_discard):
                if blocks:
                    index = self.indexes[tier]
                    index.pool.discard_detached_hashes_batch(index, blocks)
        else:
            for tier, bid, generation in detached:
                index = self.indexes[tier]
                if index.generations[bid] == generation:
                    self._discard_detached(tier, index.pool.blocks[bid], allocating=allocating)
        # A leaf trim can merge its sibling into its parent. Only trim nodes
        # still connected to the tree.
        for edge in sorted(trims, key=lambda edge: edge.start, reverse=True):
            if edge.parent is not None and edge.parent.children.get(edge.keys[0]) is edge:
                self._trim(edge)

    def remove(self, tier, block):
        self.remove_batch(tier, (block,))

    def remove_batch(self, tier, blocks, *, allocating=frozenset()):
        start_topology = self.topology_epoch
        detached, trims, sparse = set(), set(), set()
        holes, full_runs, swa_runs = {}, {}, {}
        dirty = ({}, {})
        index = self.indexes[tier]
        group = self.full_group
        watched_hit = False
        miss_watched = self._miss_watched_gpu
        for block in blocks:
            if block.is_null:
                continue
            bid = block.block_id
            if not tier and bid in miss_watched:
                watched_hit = True
            detached.add((tier, bid, index.generations[bid]))
            refs = self.slots[tier].get(bid, ())
            if not self.mamba and len(refs) == 1:
                (binding,) = refs
                edge, g, pos = binding
                if binding not in self.replicas[tier]:
                    if g == group:
                        self._arrays(edge, g, tier)[pos - edge.start // self.stride] = None
                        self._forget_binding(tier, block, binding)
                        full_runs[edge] = full_runs.get(edge, 0) | (1 << pos)
                        continue
                    if g in self.windows:
                        self._arrays(edge, g, tier)[pos - edge.start // self.stride] = None
                        self._forget_binding(tier, block, binding)
                        key = edge, g
                        swa_runs[key] = swa_runs.get(key, 0) | (1 << pos)
                        continue
            for binding in tuple(refs):
                owner, g, pos = binding
                self._unbind(tier, binding, block, detached, dirty)
                if isinstance(owner, HybridCheckpoint):
                    sparse.add(owner)
                elif g == group:
                    holes[owner] = holes.get(owner, 0) | (1 << pos)
                    trims.add(owner)
        # A single Full or SWA binding has no alias or replica to reindex. Publish
        # the changes once per edge, then let hash disposal reclassify blocks.
        for edge, mask in full_runs.items():
            local = edge.present[tier]
            remaining = local[group] & ~mask
            if remaining:
                local[group] = remaining
            else:
                del local[group]
            key = edge, group
            ready = index.ready_masks.get(key, 0) & ~mask
            if ready:
                index.ready_masks[key] = ready
            else:
                index.ready_masks.pop(key, None)
            base = edge.start // self.stride
            if not tier:
                edge.full_device_mask &= ~(mask >> base)
            peer = edge.present[1 - tier].get(group, 0)
            edge.full_mixed_mask &= ~((mask & ~peer) >> base)
            dirty[tier][edge] = None
            holes[edge] = holes.get(edge, 0) | mask
            trims.add(edge)
            self._changed(tier, mask.bit_count())
        for (edge, g), mask in swa_runs.items():
            local = edge.present[tier]
            remaining = local[g] & ~mask
            if remaining:
                local[g] = remaining
            else:
                del local[g]
            key = edge, g
            ready = index.ready_masks.get(key, 0) & ~mask
            if ready:
                index.ready_masks[key] = ready
            else:
                index.ready_masks.pop(key, None)
            base = edge.start // self.stride
            if not tier:
                edge.swa_device_mask[g] = edge.swa_device_mask.get(g, 0) & ~(mask >> base)
            peer = edge.present[1 - tier].get(g, 0)
            edge.swa_mixed_mask[g] = edge.swa_mixed_mask.get(g, 0) & ~((mask & ~peer) >> base)
            dirty[tier][edge] = None
            self._changed(tier, mask.bit_count())
        self._orphan_worklist(holes, detached, trims, dirty)
        for cp in sparse:
            if cp.mixed_missing and not cp.storing:
                self._drop_checkpoint(cp, detached=detached, trims=trims, dirty=dirty)
        self._finish_removal(detached, trims, dirty, allocating=allocating)
        if not watched_hit:
            self._benign_topology_bumps += self.topology_epoch - start_topology
        if not tier and detached:
            removed_bids = {bid for t, bid, _ in detached if not t}
            if (
                (hot := self._hot_cache) is not None
                and hot[0][0] != self.device_revision
                and removed_bids.isdisjoint(hot[1])
            ):
                self._hot_cache = ((self.device_revision, *hot[0][1:]), hot[1])
            if (
                (hard := self._hard_hot_cache) is not None
                and hard[0][0] != self.device_revision
                and removed_bids.isdisjoint(hard[1])
            ):
                self._hard_hot_cache = ((self.device_revision, *hard[0][1:]), hard[1])

    def begin_writeback(self, cp, full_positions):
        token = cp, cp.generation
        bindings = {binding for binding in self.full_bindings(cp) if binding[2] in full_positions}
        self._register_writeback(token, bindings)
        cp.storing = True
        return token

    def begin_swa_writeback(self, hashes, full_positions):
        token = None, next(self._clock)
        node = self.root
        bindings = set()
        while node.end < len(hashes):
            node = node.children[hashes[node.end]]
            bindings.update(
                (node, self.full_group, pos)
                for pos in range(node.start // self.stride, min(node.end, len(hashes)) // self.stride)
                if pos in full_positions
            )
        self._register_writeback(token, bindings)
        return token

    def _register_writeback(self, token, bindings):
        self._pending_paths[token] = bindings
        for binding in bindings:
            self.pending_writeback[binding].add(token)
            self._pending_edges[binding[0]].add(binding)
        self.topology_epoch += 1
        self._benign_topology_bumps += 1

    def can_publish_swa_writeback(self, hashes):
        node = self.root
        while node.end < len(hashes):
            node = node.children.get(hashes[node.end])
            if node is None or self._match(hashes, node, len(hashes)) != min(node.end, len(hashes)):
                return False
            stop = min(node.end, len(hashes))
            base = node.start // self.stride
            pending = sum(1 << (binding[2] - base) for binding in self._pending_edges.get(node, ()))
            if self._reachable(node, stop, node.full_mixed_mask | pending) != stop:
                return False
        return True

    def _move_pending(self, old, new):
        tokens = self.pending_writeback.pop(old)
        self.pending_writeback[new].update(tokens)
        refs = self._pending_edges[old[0]]
        refs.remove(old)
        if not refs:
            del self._pending_edges[old[0]]
        self._pending_edges[new[0]].add(new)
        for token in tokens:
            paths = self._pending_paths[token]
            paths.remove(old)
            paths.add(new)

    def end_writeback(self, token, *, drained=True):
        cp, generation = token
        holes, detached, trims = {}, set(), set()
        dirty = ({}, {})
        for binding in self._pending_paths.pop(token, ()):
            guards = self.pending_writeback[binding]
            guards.remove(token)
            if not guards:
                del self.pending_writeback[binding]
                self._pending_edges[binding[0]].remove(binding)
                if not self._pending_edges[binding[0]]:
                    del self._pending_edges[binding[0]]
                edge, _, pos = binding
                holes[edge] = holes.get(edge, 0) | (1 << pos)
        if drained and cp is not None and cp.generation == generation:
            cp.storing = False
        self._orphan_worklist(holes, detached, trims, dirty)
        if cp is not None and cp in self.checkpoints and cp.mixed_missing:
            self._drop_checkpoint(cp, detached=detached, trims=trims, dirty=dirty)
        self._finish_removal(detached, trims, dirty)
        self.topology_epoch += 1
        if not any(not t and bid in self._miss_watched_gpu for t, bid, _ in detached):
            self._benign_topology_bumps += 1

    def _mark_dirty(self, cp):
        if cp not in self.checkpoints:
            return
        cp.dirty_host = True
        cp.backup_generation += 1
        for owner in cp.owners:
            self._repair[owner].add(cp)

    def _backup_complete(self, cp):
        cp.dirty_host = not all(pair[1] is not None for pair in cp.sparse_deps.values()) or any(
            not self.copies(1, binding) for binding in self.full_bindings(cp)
        )
        if not cp.dirty_host:
            for owner in cp.owners:
                if owner in self._repair:
                    self._repair[owner].discard(cp)
                    if not self._repair[owner]:
                        del self._repair[owner]

    def reset_tier(self, tier):
        if self.joint is None:
            self.sync_waiting_tips(())
        self._waiter_hot.clear()
        pool = self.indexes[tier].pool
        self.remove_batch(tier, (pool.blocks[slot] for slot in tuple(self.slots[tier])))
        self._hot_cache = None
        self._hard_hot_cache = None
        self._changed(tier)


def _count_unprotected(ids, excluded, need):
    if not excluded:
        return min(len(ids), need)
    found = 0
    for bid in ids:
        if found == need:
            break
        if bid not in excluded:
            found += 1
    return found


def _repeat_price(total, unit, n):
    """Exactly n IEEE additions. Within a binade the rounded increment is fixed
    after the first addition (including ties to even). Stop before each boundary.
    """
    if not unit:
        return total
    while n:
        total += unit
        n -= 1
        if n < 4:
            for _ in range(n):
                total += unit
            return total
        boundary = ldexp(1.0, frexp(total)[1])
        step = (total + unit) - total
        if (total + unit) + unit - (total + unit) != step:
            continue
        if not step:
            return total
        take = min(n, max(0, int((boundary - total) / step) - 1))
        total += take * step
        n -= take
    return total


class _QuoteCursor:
    """A non-destructive search and its priced prefixes for one exact snapshot.

    Atomic closures have one price for all slots. Homogeneous single-slot
    runs store just their endpoint and increment, including rounding order.
    """

    def __init__(self, search):
        self.search = search
        search.points = self.points = [(0, 0.0, 0.0)]

    def _price(self, count):
        i = bisect_left(self.points, (count,))
        end, price, unit = self.points[i]
        if count == end or not unit:
            return price
        start, base, _ = self.points[i - 1]
        return _repeat_price(base, unit, count - start)

    def quote(self, count, max_price):
        search = self.search
        if count > search.selected_count and not search.exhausted:
            search.run(count, max_price)
        available = min(count, search.selected_count)
        price = self._price(available)
        if max_price is not None and price >= max_price:
            i = bisect_left(self.points, max_price, key=itemgetter(1))
            lo = self.points[i - 1][0] + 1 if i else 0
            hi = min(available, self.points[i][0])
            if not self.points[i][2]:
                hi = lo
            while lo < hi:
                mid = (lo + hi) // 2
                if self._price(mid) >= max_price:
                    hi = mid
                else:
                    lo = mid + 1
            search.tree.quote_miss = lo, self._price(lo)
            if lo < count:
                end, _, increment = self.points[bisect_left(self.points, (lo,))]
                # A closure pays its whole price even if the last allocation
                # takes only a subset of its collateral slots.
                if increment or count > end:
                    return None
        if count > available:
            if search.exhausted:
                search.tree.quote_miss = search.exhausted_count + 1, float("inf")
            return None
        return price


class _HybridEvictionSearch:
    """Shadow the tier's leaf frontier and evaluate the same closures the pool commits."""

    def __init__(
        self,
        tree,
        tier,
        protected,
        repins,
        policy,
        *,
        quote_only: bool = False,
        max_priority: int | None = None,
        admission: bool = False,
    ):
        self.tree, self.tier = tree, tier
        self.index = tree.indexes[tier]
        self.protected = protected | repins
        self.policy = policy
        self.unified = tier == 0 and policy is not None and policy is tree.joint
        self.joint_host = tier == 1 and tree.joint is not None
        self._demoted = None
        self._not_local = set()
        if self.unified and (quote_only or admission):
            self._demoted = set()
        self._p4_lb_heap = []
        if self.unified:
            epoch = (
                policy,
                policy.price_epoch,
                tree.valuation_revision,
                policy.q_restore,
                policy.physical.p3_transfer(1),
            )
            if self.index.backed_epoch != epoch:
                self.index.backed_epoch = epoch
                self.index.backed_frontier.clear()
        self.quote_only = quote_only
        self.max_priority = max_priority
        self._transfer = None
        self.selected = []
        self.selected_count = 0
        self.points = None
        self.exhausted = False
        self.exhausted_count = None
        self._unused_counted = False
        self._bundles = []
        self.removed = set()
        self.removed_copies = set()
        self.dropped = set()
        self._pending_leaves = None
        if (
            self.unified
            and policy.refine_limit is not None
            and len(self.index.frontier) > policy.refine_limit
            and len(self.index.frontier) == len(self.index.lazy_leaves)
            and not tree.replicas[0]
            and self.index.lazy_masks == len(self.index.ready_masks)
        ):
            self.frontier = {}
            self._pending_leaves = iter(self.index.lazy_leaves)
        else:
            self.frontier = dict(self.index.frontier)
        self.masks = {}
        self.remote_masks = {}
        self.pruned = set()
        self.full_holes = {}
        self.swa_holes = {}
        self.sparse_holes = {}
        self._tip_intact: dict[HybridTip, int] = {}
        self._tip_recheck: set[HybridTip] = set()
        self._dead_tips: set[HybridTip] = set()
        self._tip_prob: dict[tuple[HybridTip, float], float] = {}
        self._blocked_blocks: set[int] = set()
        self._redundant = iter(self.index.redundant)
        self._unowned = None
        self._unowned_updates = []
        self._frontier_order = {}
        self._unowned_ver = {}
        self._expired = (
            None if self._pending_leaves is None and (not self.unified or self.index.expired_masks) else deque()
        )
        self._excluded_masks = None
        self._expiry_order = {}
        self._expiry_masks = {}
        self._shared_swa = {}
        self._expiry_updates = []
        self._heap = []
        self._edge_ver: dict[CompressedHybridNode, int] = {}
        self._versions = count()
        self._unranked = {1: {}, 3: {}, 4: {}}
        self._tip_frontier: dict[HybridTip, dict[CompressedHybridNode, int]] = defaultdict(dict)
        self._trunk_frontier: dict[CompressedHybridNode, dict[CompressedHybridNode, int]] = defaultdict(dict)
        self._observed_trunks: set[CompressedHybridNode] | None = None
        self._heap_started = False
        self._interior = None
        self._phase_zero = True
        self._live_expiry = bool(tree.windows)
        self.price = 0.0

    def available(self, block, *, watched=False):
        bid = block.block_id
        return (
            (bid in self.index.ready or watched and bid in self.index.watched)
            and bid not in self.protected
            and bid not in self.removed
            and bid not in self._blocked_blocks
        )

    def copies(self, tier, binding):
        owner, group, pos = binding
        if tier == self.tier:
            masks = self.masks.get(owner)
            # Batched single-copy removals are recorded in the local masks.
            if masks is not None and not (masks.get(group, 0) >> pos & 1):
                return ()
        elif isinstance(owner, CompressedHybridNode):
            if not (self.remote_masks.get(owner, owner.present[tier]).get(group, 0) >> pos & 1):
                return ()
        copies = self.tree.copies(tier, binding)
        if not copies:
            return ()
        if not self.removed_copies and (tier != self.tier or not self.removed):
            return copies
        if tier == self.tier:
            if len(copies) == 1:
                bid = copies[0].block_id
                return () if bid in self.removed or (tier, binding, bid) in self.removed_copies else copies
            return tuple(
                block
                for block in copies
                if block.block_id not in self.removed and (tier, binding, block.block_id) not in self.removed_copies
            )
        if len(copies) == 1:
            return () if (tier, binding, copies[0].block_id) in self.removed_copies else copies
        return tuple(block for block in copies if (tier, binding, block.block_id) not in self.removed_copies)

    def available_ids(self, ids, count):
        return tuple(islice((bid for bid in ids if bid not in self.protected and bid not in self.removed), count))

    def bind_loss(self, tier, binding, removed):
        copies = self.copies(tier, binding)
        if len(copies) <= 1:
            return not copies or (tier, binding, copies[0].block_id) in removed
        return all((tier, binding, block.block_id) in removed for block in copies)

    def _binding_owner(self, binding):
        owner, _, pos = binding
        if isinstance(owner, HybridCheckpoint):
            return owner.edge, owner.units
        return owner, (pos + 1) * self.tree.stride

    def _binding_tips(self, binding, edge, end):
        owner, group, pos = binding
        if isinstance(owner, HybridCheckpoint):
            return (tip for tip in edge.owners if tip.units == end)
        tree = self.tree
        if group in tree.bands:
            return (
                tip for tip in edge.owners if end <= tip.units and pos >= tip.units // tree.stride - tree.bands[group]
            )
        return (tip for tip in edge.owners if end <= tip.units)

    def _tip_live(self, tip):
        return self.tree.tree.placement.has_program(tip.program) or (tip.waiting and self.tree.joint is None)

    def _edge_has_live_owner(self, edge):
        return any(self._tip_live(tip) for tip in edge.owners)

    def _binding_live(self, binding, edge, end):
        return any(self._tip_live(tip) for tip in self._binding_tips(binding, edge, end))

    def _binding_waiting(self, binding, edge, end):
        return any(tip.waiting and self._tip_live(tip) for tip in self._binding_tips(binding, edge, end))

    def _peer_pinned(self, binding) -> bool:
        return any(block.ref_cnt > 0 for block in self.copies(0, binding))

    def _placement_priority(self, refs, *, backed=None):
        if backed is None:
            backed = all(self.copies(1 - self.tier, ref) for ref in refs)
        if not any(self._binding_live(ref, *self._binding_owner(ref)) for ref in refs):
            return 1, int(backed == self.tier), backed
        if self.tier == 0:
            return (3 if backed else 4), 0, backed
        if backed:
            if self.joint_host and any(self._binding_waiting(ref, *self._binding_owner(ref)) for ref in refs):
                return 4, 0, True
            return 3, int(not all(self._peer_pinned(ref) for ref in refs)), True
        return 4, 0, False

    def closure(self, block):
        tree, tier = self.tree, self.tier
        bid = block.block_id
        if bid in self._blocked_blocks or bid in self.removed:
            return None

        def permitted(side, bid):
            pool = tree.indexes[side].pool
            if (
                (side == tier and bid in self.removed)
                or pool.blocks[bid].ref_cnt
                or bid in (self.protected if side == tier else pool.hybrid_protected)
            ):
                self._blocked_blocks.add(block.block_id)
                return False
            return True

        if not permitted(tier, bid):
            return None
        dependencies = [ref for ref in tree.slots[tier].get(bid, ()) if (tier, ref, bid) not in self.removed_copies]
        lost = {(tier, ref, bid) for ref in dependencies}
        dropped = set()
        visited = set()
        swept_cut: dict[CompressedHybridNode, int] = {}
        swept_children: set[CompressedHybridNode] = set()

        def add(binding):
            for side in (tier, 1 - tier):
                for copy in self.copies(side, binding):
                    key = side, binding, copy.block_id
                    if key not in lost:
                        if not permitted(side, copy.block_id):
                            return False
                        lost.add(key)
                        dependencies.append(binding)
            return True

        while dependencies:
            binding = dependencies.pop()
            if (
                binding in visited
                or not self.bind_loss(tier, binding, lost)
                or not self.bind_loss(1 - tier, binding, lost)
            ):
                continue
            visited.add(binding)
            owner, group, pos = binding
            if isinstance(owner, HybridCheckpoint):
                if owner.storing or owner in dropped or owner in self.dropped:
                    continue
                dropped.add(owner)
                for g, i in owner.sparse_deps:
                    if not add((owner, g, i)):
                        return None
                for full in tree._exclusive_trunk(owner, self.dropped | dropped, self._observed_trunks):
                    if not add(full):
                        return None
            elif group == tree.full_group and binding not in tree.pending_writeback:
                stack = [(owner, pos)]
                while stack:
                    edge, cut = stack.pop()
                    old_cut = swept_cut.get(edge)
                    if old_cut is not None and old_cut <= cut:
                        continue
                    swept_cut[edge] = cut
                    if edge not in swept_children:
                        swept_children.add(edge)
                        stack.extend((child, child.start // tree.stride) for child in edge.children.values())
                    if checkpoints := edge.checkpoint_mask:
                        start = edge.start
                        checkpoints &= -1 << max(0, cut * tree.stride - start)
                        if old_cut is not None:
                            checkpoints &= (1 << max(0, old_cut * tree.stride - start)) - 1
                        while checkpoints:
                            bit = checkpoints & -checkpoints
                            checkpoints ^= bit
                            cp = edge.sparse_checkpoints[start + bit.bit_length()]
                            if cp in self.dropped or cp in dropped:
                                continue
                            dropped.add(cp)
                            for g, i in cp.sparse_deps:
                                if not add((cp, g, i)):
                                    return None
                    local = self.masks.get(edge, edge.present[tier])
                    remote = self.remote_masks.get(edge, edge.present[1 - tier])
                    for g in local.keys() | remote.keys():
                        if g == -1:
                            continue
                        mask = (local.get(g, 0) | remote.get(g, 0)) & (-1 << cut)
                        if old_cut is not None:
                            mask &= (1 << old_cut) - 1
                        while mask:
                            bit = mask & -mask
                            mask ^= bit
                            if not add((edge, g, bit.bit_length() - 1)):
                                return None
        return lost, dropped

    def changes(self, lost):
        tree, tier = self.tree, self.tier
        touched = {ref for _, ref, _ in lost}
        full, swa, sparse = {}, {}, {}
        owners, backed = set(), set()
        for binding in touched:
            if not self.bind_loss(tier, binding, lost):
                continue
            owner, group, pos = binding
            edge, end = self._binding_owner(binding)
            tips = self._binding_tips(binding, edge, end)
            if not self.bind_loss(1 - tier, binding, lost):
                if self.copies(tier, binding):
                    backed.update(tips)
                continue
            owners.update(tips)
            if isinstance(owner, HybridCheckpoint):
                sparse[edge] = sparse.get(edge, 0) | (1 << (end - edge.start - 1))
            elif group in tree.windows:
                key = edge, group
                swa[key] = swa.get(key, 0) | (1 << (pos - edge.start // tree.stride))
            else:
                full[edge] = full.get(edge, 0) | (1 << (pos - edge.start // tree.stride))
        return full, swa, sparse, owners, backed

    def _hit_prob(self, tip, horizon):
        key = tip, horizon
        if key not in self._tip_prob:
            self._tip_prob[key] = self.tree._hit_probability(tip, self.policy, horizon)
        return self._tip_prob[key]

    def _device_tip(self, tip, *, shadow=False, mixed=False):
        """Check the Full prefix and either the exact checkpoint or the last W slots."""
        tree = self.tree
        if tip.units > tip.edge.end or (not tree.mamba and tip.units % tree.stride):
            return False
        if tree.mamba:
            cp = tip.edge.sparse_checkpoints.get(tip.units)
            if cp is None or cp.orphaned or cp.device_missing:
                return False
            if shadow:
                for g, i in cp.sparse_deps:
                    binding = cp, g, i
                    if not self.copies(0, binding) and not (mixed and self.copies(1, binding)):
                        return False
        end = tip.units // tree.stride
        for node in tree._ancestors(tip.edge):
            start = node.start // tree.stride
            stop = min(node.end // tree.stride, end)
            masks = self.masks.get(node, node.present[0]) if shadow else node.present[0]
            peer = self.remote_masks.get(node, node.present[1]) if mixed else {}
            span = (1 << stop) - (1 << start)
            if span & ~(masks.get(tree.full_group, 0) | peer.get(tree.full_group, 0)):
                return False
            for g, w in tree.windows.items():
                if span & (-1 << max(0, end - w)) & ~(masks.get(g, 0) | peer.get(g, 0)):
                    return False
        return True

    def _charge_demotion(self, lost):
        """Account for the first local-to-Host transition after ranking a victim."""
        policy = self.policy
        for side, binding, _ in lost:
            if side:
                continue
            edge, end = self._binding_owner(binding)
            if not edge.owners or not self.copies(1, binding):
                continue
            for tip in self._binding_tips(binding, edge, end):
                ref = tip.program
                if (
                    tip in self._not_local
                    or ref in self._demoted
                    or ref not in policy.survival.open
                    or tip.waiting
                    or not self._tip_live(tip)
                ):
                    continue
                if not self._device_tip(tip) or not self._device_tip(tip, shadow=True, mixed=True):
                    self._not_local.add(tip)
                elif not self._device_tip(tip, shadow=True):
                    self._demoted.add(ref)
                    model = policy.physical
                    # The ranking cache can predate this quote within a price epoch.
                    self.price += policy.probability(ref, policy.h_hbm) * model.delta_first(round(model.width))

    def _h2d_cost(self):
        if self._transfer is None:
            if self.unified:
                self._transfer = self.policy.physical.p3_transfer(1) / (1 - self.policy.q_restore)
            else:
                self._transfer = self.policy.physical.transfer(1, self.tree.tree.page_size, "h2d")
        return self._transfer

    def _host_waiting_price(self, slots):
        policy = self.tree.joint
        return slots * policy.physical.p3_transfer(1) / (1 - policy.q_restore)

    def _host_backed_order(self, priority, sub, tips, slots):
        # The HBM peer is intact. Only a waiting backup spends writeback
        # budget. Acting probabilities are dimensionless tie-breakers.
        if priority == 4:
            price = self._host_waiting_price(slots)
            return price, price / slots
        if not sub:
            return 0.0, 0.0
        horizon = self.tree.joint.h_as
        heat = max((self._hit_prob(tip, horizon) for tip in tips if self._tip_live(tip)), default=0.0)
        return 0.0, heat / slots

    def price_change(self, changes, cliff_cache=None):
        tree, policy = self.tree, self.policy
        if policy is None:
            return 0.0
        full, swa, sparse, owners, backed = changes
        transfer = self._h2d_cost()
        price = 0.0
        if self.joint_host:
            # Mixed closures pay only for lost sole copies here.
            backed = ()
        if isinstance(backed, tuple):
            price = sum(max((self._hit_prob(tip, policy.h_hbm) for tip in group), default=0.0) for group in backed)
        else:
            for tip in backed:
                price = max(price, self._hit_prob(tip, policy.h_hbm))
        if not self.tier:
            price *= transfer
        if owners:
            prefill = policy.physical.prefill
            horizon = policy.h_as
            largest = 0.0
            for tip in owners:
                if tip in self._dead_tips:
                    continue
                hit = self._hit_prob(tip, horizon)
                if not hit:
                    continue
                intact = self._tip_intact.get(tip)
                if tip in self._tip_recheck:
                    self._tip_recheck.remove(tip)
                    intact = None
                if tree.mamba:
                    before = self.full_holes, self.sparse_holes
                    if intact is None:
                        intact = self._tip_intact[tip] = tree._mamba_executable(tip.edge, tip.units, *before)
                    if not intact:
                        self._dead_tips.add(tip)
                        continue
                    loss = tree._mamba_cliff(tip.edge, tip.units, full, sparse, prefill, before=before, intact=intact)
                else:
                    before = self.full_holes, self.swa_holes
                    if intact is None:
                        intact = self._tip_intact[tip] = tree._swa_executable(tip.edge, tip.units, *before)
                    if not (intact >> tree._swa_price_floor(tip.units)):
                        self._dead_tips.add(tip)
                        continue
                    key = None
                    if cliff_cache is not None and not full and len(swa) == 1:
                        (((edge, group), mask),) = swa.items()
                        # Equal windows intersect their group masks before testing executability.
                        key = tip, edge, tree.windows[group], mask
                    if key is not None and key in cliff_cache:
                        loss = cliff_cache[key]
                    else:
                        loss = tree._swa_cliff(
                            tip.edge, tip.units, swa, prefill, full=full, before=before, intact=intact
                        )
                        if key is not None:
                            cliff_cache[key] = loss
                largest = max(largest, hit * max(0.0, loss - (transfer if self.tier else 0.0)))
            price += largest
        return price

    def _bindings(self, bid):
        tier = self.tier
        refs = self.tree.slots[tier].get(bid, ())
        if self.removed_copies and len(refs) > 1:
            return tuple(ref for ref in refs if (tier, ref, bid) not in self.removed_copies)
        return refs

    def rank(self, block, priority=None, dead_sub=0, *, cliff_cache=None):
        tree, tier = self.tree, self.tier
        bid = block.block_id
        if bid in self._blocked_blocks:
            return None
        refs = self._bindings(bid)
        if (
            len(refs) == 1
            and (binding := next(iter(refs)))[1] in tree.windows
            and len(tree.slots[tier][bid]) == 1
            and binding not in tree.replicas[tier]
        ):
            if block.ref_cnt or bid in self.protected:
                self._blocked_blocks.add(bid)
                return None
            edge, group, pos = binding
            depth = (pos + 1) * tree.stride
            tips = set(self._binding_tips(binding, edge, depth))
            remote_alive = bool(self.copies(1 - tier, binding))
            if remote_alive:
                changes = {}, {}, {}, set(), tips
            else:
                changes = {}, {(edge, group): 1 << (pos - edge.start // tree.stride)}, {}, tips, set()
            if priority is None:
                priority, dead_sub, _ = self._placement_priority(refs, backed=remote_alive)
            if self.joint_host and remote_alive and priority in (3, 4):
                price, price_key = self._host_backed_order(priority, dead_sub, tips, 1)
                key = priority, dead_sub, price_key, edge.accessed, -depth, bid
                return key, price, (bid,), {(tier, binding, bid)}, set(), changes
            price = self.price_change(changes, cliff_cache) if priority >= 3 else 0.0
            host_backed = tier == 1 and priority == 3
            if self.unified and priority == 4:
                priority = 3
            access_sign = -1 if host_backed else 1
            sub = dead_sub if priority == 1 or host_backed else 0
            price_key = (-price if sub else 0.0) if host_backed else price
            key = priority, sub, price_key, access_sign * edge.accessed, -depth, bid
            return key, price, (bid,), {(tier, binding, bid)}, set(), changes
        if priority is None:
            priority, dead_sub, _ = self._placement_priority(refs)
        result = self.closure(block)
        if result is None:
            return None
        lost, dropped = result
        collateral = (
            {
                bid
                for side, _, bid in lost
                if side == tier
                and bid in self.index.ready
                and bid not in self.removed
                and bid != block.block_id
                and all(
                    (tier, ref, bid) in lost or (tier, ref, bid) in self.removed_copies for ref in tree.slots[tier][bid]
                )
            }
            if len(lost) > 1
            else ()
        )
        ids = (bid, *sorted(collateral))
        changes = self.changes(lost)
        if self.unified and changes[4] and len(lost) > 1:
            # Each physical slot pays once, even with several aliases.
            by_slot = defaultdict(set)
            for side, binding, slot in lost:
                if side == tier and self.bind_loss(tier, binding, lost) and not self.bind_loss(1 - tier, binding, lost):
                    by_slot[slot].update(self._binding_tips(binding, *self._binding_owner(binding)))
            changes = (*changes[:4], tuple(by_slot.values()))
        host_backed = tier == 1 and priority == 3
        access_sign = -1 if host_backed and not self.joint_host else 1
        if len(refs) == 1:
            edge, depth = self._binding_owner(next(iter(refs)))
        else:
            edge, depth = min(
                map(self._binding_owner, refs),
                key=lambda item: (access_sign * item[0].accessed, -item[1]),
                default=(tree.root, 0),
            )
        sub = dead_sub if priority == 1 or host_backed else 0
        if self.joint_host and (host_backed or priority == 4 and all(self.copies(0, ref) for ref in refs)):
            tips = (tip for ref in refs for tip in self._binding_tips(ref, *self._binding_owner(ref)))
            price, price_key = self._host_backed_order(priority, sub, tips, len(ids))
        else:
            price = self.price_change(changes, cliff_cache) if priority >= 3 else 0.0
            price_key = (-price / len(ids) if sub else 0.0) if host_backed else price / len(ids)
        if self.unified and priority == 4:
            priority = 3
        key = priority, sub, price_key, access_sign * edge.accessed, -depth, bid
        return key, price, ids, lost, dropped, changes

    def _rank_backed(self, block, binding):
        # An intact peer copy prevents any dependent binding from entering the closure.
        edge, depth = self._binding_owner(binding)
        bid = block.block_id
        if self.joint_host:
            priority, sub, _ = self._placement_priority((binding,), backed=True)
            tips = self._binding_tips(binding, edge, depth)
            price, price_key = self._host_backed_order(priority, sub, tips, 1) if priority >= 3 else (0.0, 0.0)
            key = priority, sub, price_key, edge.accessed, -depth, bid
            return key, price, (bid,), {(1, binding, bid)}, set(), ({}, {}, {}, set(), set())
        priority, price = 1, 0.0
        for tip in self._binding_tips(binding, edge, depth):
            if self._tip_live(tip):
                priority = 3
                if self.policy is not None:
                    price = max(price, self._hit_prob(tip, self.policy.h_hbm))
        if price and self.tier == 0:
            price *= self._h2d_cost()
        if self.tier == 1 and priority == 3:
            sub = int(not self._peer_pinned(binding))
            key = priority, sub, -price if sub else 0.0, -edge.accessed, -depth, bid
        else:
            key = priority, (self.tier if priority == 1 else 0), price, edge.accessed, -depth, bid
        return key, price, (bid,), {(self.tier, binding, bid)}, set(), ({}, {}, {}, set(), set())

    def redundant(self):
        tree, tier = self.tree, self.tier
        for bid in self._redundant:
            block = self.index.pool.blocks[bid]
            if self.available(block) and all(
                binding in tree.replicas[tier]
                and any(
                    other is not block
                    and other.block_hash == block.block_hash
                    and other.block_hash_num_tokens == block.block_hash_num_tokens
                    for other in self.copies(tier, binding)
                )
                for binding in tree.slots[tier][bid]
            ):
                yield block

    def _init_expired(self):
        tree = self.tree
        bands = {}
        rows = []
        if self.unified:
            index = self.index
            if index.expired_order is None:
                for edge, group in index.expired_masks:
                    rows.append(
                        (self._edge_has_live_owner(edge), edge.accessed, edge.start, group, edge.keys[0], (edge, group))
                    )
                index.expired_order = tuple(
                    ((live, order), key)
                    for order, (live, _, _, _, _, key) in enumerate(sorted(rows, key=itemgetter(0, 1, 2, 3, 4)))
                )
            self._expiry_masks = index.expired_masks.copy()
            self._expired = deque(index.expired_order)
            if tree.replicas[0] or any(edge.aliased_count[0] for edge, _ in index.expired_masks):
                self._expiry_order = {key: rank for rank, key in index.expired_order}
            return
        for (edge, group), mask in self.index.ready_masks.items():
            if group not in tree.windows:
                continue
            if edge not in bands:
                # Ownerless paths still retain a band at their published endpoint.
                ends = [tip.units // tree.stride for tip in edge.owners] or [edge.end // tree.stride]
                protected = {}
                for band in set(tree.bands.values()):
                    owner_mask = 0
                    for end in ends:
                        owner_mask |= ((1 << min(band, end)) - 1) << max(0, end - band)
                    protected[band] = owner_mask
                bands[edge] = protected
            mask &= ~bands[edge][tree.bands[group]]
            if mask:
                key = edge, group
                self._expiry_masks[key] = mask
                rows.append((self._edge_has_live_owner(edge), edge.accessed, edge.start, group, edge.keys[0], key))
        self._expired = deque()
        for order, (live, _, _, _, _, key) in enumerate(sorted(rows, key=lambda row: row[:-1])):
            rank = live, order
            self._expiry_order[key] = rank
            self._expired.append((rank, key))

    def expired_swa(self, *, live=None):
        tree, tier = self.tree, self.tier
        if not tree.windows:
            return
        if self._expired is None:
            self._init_expired()
        while self._expired or self._expiry_updates:
            updated = self._expiry_updates and (not self._expired or self._expiry_updates[0][0] < self._expired[0][0])
            order, key = self._expiry_updates[0] if updated else self._expired[0]
            if live is not None and order[0] != live:
                return
            edge, group = key
            mask = self._expiry_masks[key] & self.masks.get(edge, edge.present[tier]).get(group, 0)
            while mask:
                bit = mask & -mask
                binding = edge, group, bit.bit_length() - 1
                block = next((b for b in self.copies(tier, binding) if self.available(b)), None)
                if block is not None:
                    if len(tree.slots[tier][block.block_id]) == 1:
                        self._expiry_masks[key] = mask
                        yield block
                    else:
                        self._shared_swa[key] = self._shared_swa.get(key, 0) | bit
                mask ^= bit
            self._expiry_masks[key] = 0
            if updated:
                heappop(self._expiry_updates)
            else:
                self._expired.popleft()

    def trailing(self, edge):
        tree, tier = self.tree, self.tier
        masks = self.masks.get(edge, edge.present[tier])
        if not masks:
            return
        if len(masks) == 1:
            group, mask = next(iter(masks.items()))
            if group != -1:
                yield edge, group, mask.bit_length() - 1
                return
        depth = max(mask.bit_length() if g == -1 else mask.bit_length() * tree.stride for g, mask in masks.items())
        for group in (-1, *tree.windows, tree.full_group):
            mask = masks.get(group, 0)
            if not mask or mask.bit_length() * (1 if group == -1 else tree.stride) != depth:
                continue
            if group == -1:
                cp = edge.sparse_checkpoints[depth]
                yield from ((cp, g, pos) for g, pos in cp.sparse_deps)
            else:
                yield edge, group, mask.bit_length() - 1

    def _unowned_tail(self, edge):
        tree, tier = self.tree, self.tier
        for binding in self.trailing(edge):
            if binding[1] != tree.full_group:
                continue
            for block in self.copies(tier, binding):
                if self.available(block) and all(
                    isinstance(node, CompressedHybridNode)
                    and group == tree.full_group
                    and ref not in tree.pending_writeback
                    and not (node.checkpoint_mask >> max(0, (pos + 1) * tree.stride - node.start - 1))
                    and not any(child.checkpoint_count for child in node.children.values())
                    for ref in tree.slots[tier][block.block_id]
                    for node, group, pos in (ref,)
                ):
                    yield block

    def unowned_full(self):
        if not self.tree.mamba:
            return
        if self._unowned is None:
            self._unowned = deque()
            for edge in self.frontier:
                self._enqueue_unowned(edge, self._unowned.append)
        # Exposed tails keep their frontier order, including ahead of untouched edges.
        while self._unowned or self._unowned_updates:
            if self._unowned_updates and (not self._unowned or self._unowned_updates[0][0] <= self._unowned[0][0]):
                _, version, edge, tails = heappop(self._unowned_updates)
            else:
                _, version, edge, tails = self._unowned.popleft()
            if self._unowned_ver.get(edge) == version:
                yield from tails

    def _enqueue_unowned(self, edge, push):
        version = self._unowned_ver[edge] = next(self._versions)
        order = self._frontier_order.setdefault(edge, version)
        if self.unified:
            masks = self.masks.get(edge, edge.present[0])
            depth = masks.get(self.tree.full_group, 0).bit_length() * self.tree.stride
            if (
                not depth
                or depth < masks.get(-1, 0).bit_length()
                or edge.checkpoint_mask
                and depth <= edge.start + edge.checkpoint_mask.bit_length()
            ):
                return
        tails = self._unowned_tail(edge)
        if (block := next(tails, None)) is not None:
            push((order, version, edge, chain((block,), tails)))

    def _invalidate_edge(self, edge):
        self._edge_ver.pop(edge, None)
        for candidates in self._unranked.values():
            candidates.pop(edge, None)

    def backed_commit(self, count):
        """Commit a single ready depth if it precedes every competing edge.

        Every binding here is independent and backed. Until this depth
        empties, nothing below it can enter the frontier. On any unbacked
        or competing cut the ordinary search must compare closures.
        """
        first = second = None
        cache = self.index.backed_frontier
        for edge, depth in self.index.frontier_ready_depth.items():
            levels = cache.get(edge)
            rows = levels.get(depth) if levels else None
            if rows is None:
                rows = self._backed_rows(edge)
            if not rows:
                return None
            head = rows[0][0]
            if first is None or head < first:
                second, first, best = first, head, rows
            elif second is None or head < second:
                second = head
        if first is None or len(best) < count or (second is not None and second < best[count - 1][0]):
            return None
        ids = tuple(row[2][0] for row in best[:count])
        price = 0.0
        for row in best[:count]:
            price += row[1]
        index = self.index
        return HybridEvictionPlan(
            0,
            index.pool,
            ids,
            (_HybridSimpleRun(0, ids, count),),
            price,
            index.version,
            tuple((bid, index.generations[bid]) for bid in ids),
            frozenset(),
            frozenset(),
        )

    def _backed_rows(self, edge):
        """Memoize *all* independent backed candidates at a depth, before exclusions.

        The ready and presence indexes evict this edge on a physical change.
        A shadow can only remove candidates from this list. A lost peer, a
        replica or an alias requires the full closure search instead.
        """
        tree = self.tree
        if edge.aliased_count[0] or edge in self.remote_masks:
            return None
        masks = self.masks.get(edge, edge.present[0])
        if tree.mamba:
            depth = max(masks.get(-1, 0).bit_length(), masks.get(tree.full_group, 0).bit_length() * tree.stride)
        else:
            depth = max(map(int.bit_length, masks.values()), default=0) * tree.stride
        if not depth:
            return ()
        levels = self.index.backed_frontier.get(edge)
        if levels is not None and depth in levels:
            return levels[depth]

        rows = []
        peer = edge.present[1]
        replicas = tree.replicas[0]
        ready = self.index.ready
        cp = edge.sparse_checkpoints.get(depth) if tree.mamba else None
        if cp is not None:
            for (g, pos), (block, host) in cp.sparse_deps.items():
                if block is None:
                    continue
                binding = cp, g, pos
                if binding in replicas or host is None:
                    return None
                if block.block_id in ready:
                    rows.append(self._rank_backed(block, binding))
        if depth % tree.stride == 0:
            pos = depth // tree.stride - 1
            bit = 1 << pos
            # Equal windows at the same depth share their set of live owners.
            # Preserve the physical block ID as the last tie breaker.
            bands = {}
            for g, mask in edge.present[0].items():
                if g == -1 or not mask & bit:
                    continue
                binding = edge, g, pos
                if not peer.get(g, 0) & bit or binding in replicas:
                    return None
                block = tree._arrays(edge, g, 0)[pos - edge.start // tree.stride]
                bid = block.block_id
                if bid in ready:
                    band = tree.bands.get(g)
                    if band is None or band not in bands:
                        row = self._rank_backed(block, binding)
                        if band is not None:
                            bands[band] = row
                    else:
                        template = bands[band]
                        key = (*template[0][:-1], bid)
                        row = key, template[1], (bid,), {(0, binding, bid)}, template[4], template[5]
                    rows.append(row)
        rows.sort(key=itemgetter(0))
        if levels is None:
            levels = self.index.backed_frontier[edge] = {}
        levels[depth] = rows
        return rows

    def _classify_edge(self, edge, entries=None):
        if self.unified and (rows := self._backed_rows(edge)) is not None:
            if entries is None:
                self._invalidate_edge(edge)
            version = self._edge_ver[edge] = next(self._versions)
            for row in rows:
                key = row[0]
                bid = key[-1]
                if bid in self.protected or bid in self.removed or bid in self._blocked_blocks:
                    continue
                # Mask-only batches may clear a binding without recording its ID.
                if edge in self.masks:
                    _, (owner, group, pos), _ = next(iter(row[3]))
                    if owner is edge and not (self.masks[edge].get(group, 0) >> pos & 1):
                        continue
                    if owner is not edge and not (self.masks[edge].get(-1, 0) >> (owner.units - 1) & 1):
                        continue
                entry = key, version, edge, row
                if entries is None:
                    heappush(self._heap, entry)
                else:
                    entries.append(entry)
                break
            return
        self._invalidate_edge(edge)
        version = self._edge_ver[edge] = next(self._versions)
        tier = self.tier
        peer = self.remote_masks.get(edge, edge.present[1 - tier])
        replicas = self.tree.replicas[tier]
        bands = self.tree.bands
        backed_swa = {}
        swa_unbacked = {}
        cp_best = {}
        slots = self.tree.slots[tier]
        best = None
        for binding in self.trailing(edge):
            owner, group, pos = binding
            backed = peer.get(group, 0) >> pos & 1 if owner is edge else self.copies(1 - tier, binding)
            for block in self.copies(tier, binding):
                if not self.available(block):
                    continue
                refs = self._bindings(block.block_id)
                if backed and len(refs) == 1 and binding not in replicas:
                    if (band := bands.get(group)) is not None:
                        # Tails at the same depth and band have the same owners and price.
                        previous = backed_swa.get(band)
                        waiting = self.joint_host and self._binding_waiting(binding, *self._binding_owner(binding))
                        sub = int(tier == 1 and not waiting and not self._peer_pinned(binding))
                        if previous is None:
                            backed_swa[band] = sub, block, binding
                        else:
                            previous_sub, previous_block, _ = previous
                            if sub != previous_sub and self._binding_live(binding, *self._binding_owner(binding)):
                                preferred = sub < previous_sub
                            else:
                                preferred = block.block_id < previous_block.block_id
                            if preferred:
                                backed_swa[band] = sub, block, binding
                    else:
                        row = self._rank_backed(block, binding)
                        if best is None or row[0] < best[0]:
                            best = row
                else:
                    priority, dead_sub, _ = self._placement_priority(
                        refs, backed=bool(backed) if len(refs) == 1 else None
                    )
                    if (
                        isinstance(owner, HybridCheckpoint)
                        and not owner.storing
                        and len(refs) == 1
                        and binding not in replicas
                    ):
                        ck = (owner, priority, dead_sub)
                        prev = cp_best.get(ck)
                        if prev is None or block.block_id < prev[0].block_id:
                            cp_best[ck] = (block, dead_sub)
                    elif (
                        not isinstance(owner, HybridCheckpoint)
                        and (band := bands.get(group)) is not None
                        and len(refs) == 1
                        and len(slots[block.block_id]) == 1
                        and binding not in replicas
                    ):
                        sk = (band, priority, dead_sub)
                        prev = swa_unbacked.get(sk)
                        if prev is None or block.block_id < prev[0].block_id:
                            swa_unbacked[sk] = (block, dead_sub)
                    else:
                        self._unranked[priority].setdefault(edge, []).append((block, dead_sub))
        for (_, priority, _), (block, dead_sub) in cp_best.items():
            self._unranked[priority].setdefault(edge, []).append((block, dead_sub))
        for (_, priority, _), (block, dead_sub) in swa_unbacked.items():
            self._unranked[priority].setdefault(edge, []).append((block, dead_sub))
        if self.unified and edge in self._unranked[4]:
            heappush(self._p4_lb_heap, (self._p4_bound(edge), version, edge))
        for _, block, binding in backed_swa.values():
            row = self._rank_backed(block, binding)
            if best is None or row[0] < best[0]:
                best = row
        if best is not None:
            entry = best[0], version, edge, best
            if entries is None:
                heappush(self._heap, entry)
            else:
                entries.append(entry)

    def _p4_bound(self, edge):
        # A single, terminal, executable checkpoint must lose at least one
        # hash unit. Aliases and already damaged paths have a zero lower bound.
        tree = self.tree
        if not tree.mamba or self.full_holes or self.sparse_holes or tree.replicas[0]:
            return 0.0
        cp = edge.sparse_checkpoints.get(edge.end)
        if cp is None or cp.mixed_missing or edge.start or edge.tier_children[0]:
            return 0.0
        for block, _ in self._unranked[4][edge]:
            refs = self._bindings(block.block_id)
            if len(refs) != 1 or next(iter(refs))[0] is not cp:
                return 0.0
        if tree._mamba_executable(edge, edge.end, {}, {}) != edge.end:
            return 0.0
        prob = max((self._hit_prob(t, self.policy.h_as) for t in edge.owners if t.units == edge.end), default=0.0)
        return prob * self.policy.physical.prefill(tree.hash_size) / max(1, len(self.index.ready))

    def _isolated_row(self, edge):
        """An independent one-page prefix has a single executable endpoint.

        A Full loss takes its whole band. Any smaller cut has the same
        reconstruction cost, so cannot have a cheaper unit price. A Mamba
        state cut takes the entire checkpoint, with the same tie-break as Full.
        """
        tree = self.tree
        if (
            edge.end != tree.stride
            or self.protected
            or tree.pending_writeback
            or edge.children
            or any(t.units != edge.end for t in edge.owners)
        ):
            return None
        binding = (edge, tree.full_group, 0)
        full = tree.copies(0, binding)
        if not full:
            return None
        bid = full[0].block_id
        lost = {(0, binding, bid)}
        dropped = set()
        sparse, swa = {}, {}
        if tree.mamba:
            cp = edge.sparse_checkpoints.get(edge.end)
            if cp is None or cp.storing or cp.mixed_missing or len(edge.sparse_checkpoints) != 1:
                return None
            for (g, pos), (block, _) in cp.sparse_deps.items():
                if block is None:
                    return None
                lost.add((0, (cp, g, pos), block.block_id))
                bid = min(bid, block.block_id)
            dropped.add(cp)
            sparse[edge] = 1 << (edge.end - 1)
        else:
            for g in tree.windows:
                blocks = tree.copies(0, (edge, g, 0))
                if not blocks:
                    return None
                lost.add((0, (edge, g, 0), blocks[0].block_id))
                swa[edge, g] = 1
        if any(i not in self.index.ready or len(tree.slots[0][i]) != 1 for _, _, i in lost):
            return None
        ids = (bid, *sorted(i for _, _, i in lost if i != bid))
        probability = max((self._hit_prob(t, self.policy.h_as) for t in edge.owners), default=0.0)
        if probability <= 0:
            return None
        price = probability * self.policy.physical.prefill(tree.tree.page_size)
        key = (3, 0, price / len(ids), edge.accessed, -edge.end, bid)
        return key, price, ids, lost, dropped, ({edge: 1}, swa, sparse, set(edge.owners), set())

    def _refine_p4(self):
        budget = self.policy.refine_limit
        refined = 0
        while self._p4_lb_heap or self._pending_leaves is not None:
            top = self._peek_frontier()
            if self._pending_leaves is not None and not self._p4_lb_heap:
                if refined >= budget and top is not None:
                    self.policy.counters["p4_lb_approximations"] += 1
                    break
                edge = next(self._pending_leaves, None)
                if edge is None:
                    self._pending_leaves = None
                    break
                self.frontier[edge] = None
                row = self._isolated_row(edge)
                if row is not None:
                    version = self._edge_ver[edge] = next(self._versions)
                    heappush(self._heap, (row[0], version, edge, row))
                    refined += 1
                else:
                    self._classify_edge(edge)
                continue
            bound, version, edge = self._p4_lb_heap[0]
            if self._edge_ver.get(edge) != version or edge not in self._unranked[4]:
                heappop(self._p4_lb_heap)
                continue
            if top is not None and (top[0] < 3 or bound > top[2]):
                break
            if budget is not None and refined >= budget:
                self.policy.counters["p4_lb_approximations"] += 1
                break
            heappop(self._p4_lb_heap)
            self._rank_unbacked(4, edge)
            refined += 1

    def _rank_unbacked(self, priority, only=None):
        candidates = self._unranked[priority]
        if only is not None:
            candidates = {only: candidates.pop(only)}
        for edge, blocks in candidates.items():
            best = None
            version = self._edge_ver[edge]
            trunks = self._observed_trunks = set() if self.tree.mamba else None
            cliff_cache = {} if len(blocks) > 1 else None
            for block, dead_sub in blocks:
                if not self.available(block):
                    continue
                row = self.rank(block, priority, dead_sub, cliff_cache=cliff_cache)
                if row is None:
                    continue
                for tip in row[-1][3] - self._dead_tips:
                    self._tip_frontier[tip][edge] = version
                if best is None or row[0] < best[0]:
                    best = row
            if best is not None:
                if trunks:
                    for node in trunks:
                        self._trunk_frontier[node][edge] = version
                heappush(self._heap, (best[0], version, edge, best))
        self._observed_trunks = None
        candidates.clear()

    def _peek_frontier(self):
        while self._heap:
            key, version, edge, row = self._heap[0]
            if self._edge_ver.get(edge) != version or key[-1] in self._blocked_blocks:
                heappop(self._heap)
                continue
            if key[-1] in self.removed or any(b in self.removed for b in row[2]):
                old_prio = key[0]
                heappop(self._heap)
                if edge in self.frontier:
                    self._classify_edge(edge)
                    for p in (1, 3, 4):
                        if p <= old_prio and self._unranked[p]:
                            self._rank_unbacked(p)
                continue
            return key
        return None

    def _frontier_victim(self, priorities):
        if not self._heap_started:
            for edge in self.frontier:
                self._classify_edge(edge, self._heap)
            heapify(self._heap)
            self._heap_started = True
        for priority in priorities:
            if self.unified and priority == 4:
                continue
            if self._unranked[priority]:
                self._rank_unbacked(priority)
            if self.unified and priority == 3 and 4 in priorities:
                self._refine_p4()
            if (key := self._peek_frontier()) is not None and key[0] == priority:
                return heappop(self._heap)[-1]
        return None

    def _interior_blocks(self):
        tree, tier = self.tree, self.tier
        for (edge, group), mask in self.index.ready_masks.items():
            if group != -1 and group not in tree.windows:
                continue
            mask &= self.masks.get(edge, edge.present[tier]).get(group, 0)
            while mask:
                bit = mask & -mask
                mask ^= bit
                if group == -1:
                    cp = edge.sparse_checkpoints[bit.bit_length()]
                    bindings = ((cp, g, i) for g, i in cp.sparse_deps)
                else:
                    bindings = ((edge, group, bit.bit_length() - 1),)
                for binding in bindings:
                    for block in self.copies(tier, binding):
                        if self.available(block):
                            yield block.block_id

    def _interior_victim(self):
        if self._interior is None:
            self._interior = _InteriorVictims(self)
        return self._interior.choose()

    def choose(self):
        max_priority = self.max_priority
        if self._phase_zero:
            for candidates in (self.unowned_full(), self.redundant(), self.expired_swa(live=False)):
                for block in candidates:
                    if (row := self.rank(block, 0)) is not None:
                        return row
            self._phase_zero = False
        if max_priority is not None and max_priority < 1:
            return None
        if self._live_expiry:
            if (best := self._frontier_victim((1,))) is not None:
                return best
            if max_priority is None or max_priority >= 2:
                for block in self.expired_swa(live=True):
                    if (row := self.rank(block, 2)) is not None:
                        return row
                self._live_expiry = False
        priorities = (1, 3, 4) if max_priority is None else tuple(p for p in (1, 3, 4) if p <= max_priority)
        if priorities and (best := self._frontier_victim(priorities)) is not None:
            return best
        if max_priority is not None and max_priority < 5:
            return None
        if not self.protected and (best := self._interior_victim()) is not None:
            return ((5, *best[0][1:]), *best[1:])
        for bid in self.index.watched:
            block = self.index.pool.blocks[bid]
            if self.available(block, watched=True) and (row := self.rank(block, 5)) is not None:
                return row
        return None

    def remove_from_frontier(self, lost):
        tree, tier = self.tree, self.tier
        entered = {}
        if len(lost) == 1:
            side, binding, _ = next(iter(lost))
            bindings = ((side, binding),)
        else:
            by_tier = set(), set()
            for side, binding, _ in lost:
                by_tier[side].add(binding)
            bindings = ((side, binding) for side in (tier, 1 - tier) for binding in by_tier[side])
        for side, binding in bindings:
            if binding in tree.replicas[side] and self.copies(side, binding):
                continue
            owner, group, pos = binding
            if isinstance(owner, HybridCheckpoint):
                if any(self.copies(side, (owner, g, i)) for g, i in owner.sparse_deps):
                    continue
                edge, group, pos = owner.edge, -1, owner.units - 1
            else:
                edge = owner
            shadow = self.masks if side == tier else self.remote_masks
            if (masks := shadow.get(edge)) is None:
                masks = shadow[edge] = edge.present[side].copy()
            mask = masks.get(group, 0) & ~(1 << pos)
            if mask:
                masks[group] = mask
            else:
                masks.pop(group, None)
            if side != tier:
                continue
            self._shrink_frontier(edge, entered)
        return entered

    def _shrink_frontier(self, edge, entered):
        tier = self.tier
        while edge is not self.tree.root:
            children = edge.tier_children[tier]
            if children and any(child not in self.pruned for child in children):
                break
            if self.masks.get(edge, edge.present[tier]):
                if edge not in self.frontier:
                    self.frontier[edge] = None
                    entered[edge] = None
                break
            self.frontier.pop(edge, None)
            self.pruned.add(edge)
            edge = edge.parent

    def _refresh_candidates(self, lost, dropped, entered, owners):
        tree, tier = self.tree, self.tier
        if not (self._heap_started or self._unowned is not None or self._shared_swa):
            return
        if len(lost) == 1 and not (dropped or entered or owners or self._unowned is not None or self._shared_swa):
            ((side, (edge, _, _), bid),) = lost
            if side == tier and isinstance(edge, CompressedHybridNode) and len(tree.slots[tier][bid]) == 1:
                if edge in self.frontier:
                    self._classify_edge(edge)
                else:
                    self._invalidate_edge(edge)
                return
        touched = {
            owner.edge if isinstance(owner, HybridCheckpoint) else owner
            for side, _, bid in lost
            for owner, _, _ in tree.slots[side][bid]
        }
        if self._shared_swa:
            for side, (edge, group, pos), _ in lost:
                key = edge, group
                if side == tier and (shared := self._shared_swa.get(key, 0)) and shared & (bit := 1 << pos):
                    self._shared_swa[key] = shared ^ bit
                    if not self._expiry_masks[key]:
                        heappush(self._expiry_updates, (self._expiry_order[key], key))
                    self._expiry_masks[key] |= bit
                    self._phase_zero = True
                    self._live_expiry |= self._expiry_order[key][0]
        touched.update(entered)
        if self._unowned is not None:
            self._phase_zero = True
            # Newly entered edges retain their insertion order.
            for edge in entered:
                self._frontier_order[edge] = next(self._versions)
            for edge in touched:
                if edge in self.frontier:
                    self._enqueue_unowned(edge, lambda entry: heappush(self._unowned_updates, entry))
                else:
                    self._unowned_ver.pop(edge, None)
        if self._heap_started:
            groups = (self._tip_frontier.get(tip) for tip in owners)
            if self._trunk_frontier:
                # Dropping a sibling checkpoint or removing a shared Full block can change exclusivity.
                trunks = {node for cp in dropped for node in tree._ancestors(cp.edge)}
                for _, ref, _ in lost:
                    if isinstance(ref[0], CompressedHybridNode) and ref[1] == tree.full_group:
                        trunks.add(ref[0])
                if trunks:
                    groups = chain(groups, (self._trunk_frontier.get(node) for node in trunks))
            for frontier in groups:
                if frontier:
                    touched.update(edge for edge, version in frontier.items() if self._edge_ver.get(edge) == version)
            for edge in touched:
                if edge in self.frontier:
                    self._classify_edge(edge)
                else:
                    self._invalidate_edge(edge)

    def _invalidate_tip_prices(self, swa, sparse, owners):
        tree = self.tree
        for tip in owners - self._dead_tips:
            self._tip_intact.pop(tip, None)
        # A lagged tip can replay an earlier checkpoint or SWA band even when
        # the policy attributes that binding's price to a different owner.
        affected = set()
        for edge, mask in sparse.items():
            for tip in edge.owners - owners - self._dead_tips:
                offset = self._tip_intact.get(tip, 0) - edge.start - 1
                if offset >= 0 and mask >> offset & 1:
                    affected.add(tip)
        for (edge, group), mask in swa.items():
            limit = edge.start // tree.stride + mask.bit_length() + tree.windows[group] - 1
            for tip in edge.owners - owners - self._dead_tips:
                first = tree._swa_price_floor(tip.units)
                if limit > first and self._tip_intact.get(tip, 0) >> first:
                    affected.add(tip)
        self._tip_recheck.update(affected)
        return owners | affected if affected else owners

    def _frontier_run_floor(self, edge, group, hi, key, price, backed):
        tree, tier = self.tree, self.tier
        stride = tree.stride
        other = self._peek_frontier()
        if other is not None and (key[:4] > other[:4] or (key[:4] == other[:4] and -other[4] >= hi * stride)):
            return hi
        base = edge.start // stride
        local = self.masks[edge]
        remote = self.remote_masks.get(edge, edge.present[1 - tier])
        lo = max(
            base + 1,
            max((mask.bit_length() for g, mask in local.items() if g != group and g != -1), default=0),
            cdiv(
                local.get(-1, 0).bit_length()
                if self.unified and backed
                else edge.start + edge.checkpoint_mask.bit_length(),
                stride,
            ),
        )
        ready = self.index.ready_masks.get((edge, group), 0)
        local_mask = local.get(group, 0)
        remote_mask = remote.get(group, 0)
        below = (1 << hi) - 1
        band = tree.bands.get(group)
        if backed:
            if tree.mamba and (group != tree.full_group or (edge, group, hi) in tree.pending_writeback):
                return hi
            if tree.mamba:
                lo = max(lo, max((pos + 1 for _, _, pos in tree._pending_edges.get(edge, ())), default=0))
            lo = max(lo, (local_mask & ~(remote_mask & ready) & below).bit_length())
            if tier == 1 and key[0] == 3:
                want_pinned = key[1] == 0
                peer_ready = tree.indexes[0].ready_masks.get((edge, group), 0)
                lo = max(
                    lo, (local_mask & remote_mask & below & (peer_ready if want_pinned else ~peer_ready)).bit_length()
                )
        else:
            if group != tree.full_group or price or edge.tier_children[tier] or tree.mamba:
                return hi
            lo = max(
                lo,
                max((mask.bit_length() for g, mask in remote.items() if g != group), default=0),
                (remote_mask & below).bit_length(),
                (local_mask & ~ready & below).bit_length(),
                max((pos + 1 for _, _, pos in tree._pending_edges.get(edge, ())), default=0),
            )
        for tip in edge.owners:
            end = tip.units // stride
            if tip.units < (hi + 1) * stride:
                lo = max(lo, end)
            elif (
                not backed
                and self.policy is not None
                and tip not in self._dead_tips
                and self._tip_live(tip)
                and self._hit_prob(tip, self.policy.h_as)
            ):
                return hi
            if band is not None and end - band <= hi:
                lo = max(lo, end - band)
        if band is not None and not edge.owners:
            lo = max(lo, edge.end // stride - band)
        if lo >= hi:
            return hi

        # The popped edge's other bindings can only compete at its old depth,
        # above the floor. All other priorities up through this one are ranked.
        if other is not None and key[:4] == other[:4]:
            lo = max(lo, (-other[4]) // stride)
        return lo

    @property
    def bundles(self) -> list[_HybridEvictionBundle]:
        return _expand_bundles(self._bundles)

    def _record_batch_slot(self, start, bid):
        ids = (bid,)
        self._bundles.append(_HybridEvictionBundle(start, ids, frozenset(ids), ()))
        self.selected.append(bid)
        self.removed.add(bid)

    def _excluded_mask(self, edge, group):
        if not self.protected and not self._blocked_blocks:
            return 0
        if self._excluded_masks is None:
            masks = self._excluded_masks = {}
            for bid in self.protected:
                for owner, g, pos in self.tree.slots[self.tier].get(bid, ()):
                    key = owner, g
                    masks[key] = masks.get(key, 0) | (1 << pos)
        mask = self._excluded_masks.get((edge, group), 0)
        for bid in self._blocked_blocks:
            for owner, g, pos in self.tree.slots[self.tier].get(bid, ()):
                if owner is edge and g == group:
                    mask |= 1 << pos
        return mask

    def _affordable(self, n, price, limit):
        if not price or limit is None or _repeat_price(self.price, price, n) < limit:
            return n
        lo, hi = 0, n
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if _repeat_price(self.price, price, mid) < limit:
                lo = mid
            else:
                hi = mid
        return lo

    @staticmethod
    def _first_bits(mask, n):
        """Lowest n set bits, including runs interrupted by holes or exclusions."""
        if n == 0:
            return 0
        if mask.bit_count() <= n:
            return mask
        start = (mask & -mask).bit_length() - 1
        lo = start + n
        if (mask >> start) & ((1 << n) - 1) == (1 << n) - 1:
            return mask & ((1 << lo) - 1)
        hi = mask.bit_length()
        while lo < hi:
            mid = (lo + hi) // 2
            if (mask & ((1 << mid) - 1)).bit_count() >= n:
                hi = mid
            else:
                lo = mid + 1
        return mask & ((1 << lo) - 1)

    def _quote_backed_masks(self, edge, groups, hi, lo, count, price, max_price):
        # Peeling is deepest first. Stop above a guarded depth and leave the
        # partial final level to the exact block-ID ordering.
        masks = {}
        for g, (mask, _, _) in groups.items():
            lo = max(lo, (mask & self._excluded_mask(edge, g)).bit_length())
            masks[g] = mask
        if lo > hi:
            return
        n = sum((mask >> lo).bit_count() for mask in masks.values())
        take = self._affordable(min(n, count - self.selected_count), price, max_price)
        if not take:
            return
        if take < n:
            low, high = lo, hi + 1
            while low < high:
                mid = (low + high) // 2
                if sum((mask >> mid).bit_count() for mask in masks.values()) > take:
                    low = mid + 1
                else:
                    high = mid
            lo = low
        local = self.masks[edge]
        keep = (1 << lo) - 1
        used = 0
        for g, mask in masks.items():
            used += (mask >> lo).bit_count()
            if mask & keep:
                local[g] = mask & keep
            else:
                local.pop(g, None)
        if used < take:
            bit = 1 << (lo - 1)
            idx = lo - 1 - edge.start // self.tree.stride
            ties = sorted((blocks[idx].block_id, g) for g, (mask, blocks, _) in groups.items() if mask & bit)
            for _, g in ties[: take - used]:
                local[g] ^= bit
                if not local[g]:
                    del local[g]
        self.selected_count += take
        self.price = _repeat_price(self.price, price, take)

    def _batch_backed_tail(self, edge, group, hi, key, price, count, max_price, local, remote, entered):
        tree, tier = self.tree, self.tier
        stride = tree.stride
        depth = (hi + 1) * stride
        other = self._peek_frontier()
        if other is not None and key[:4] > other[:4]:
            return
        base = edge.start // stride
        lo = max(base + 1, cdiv(edge.start + edge.checkpoint_mask.bit_length(), stride))
        bid_limit = None
        if other is not None and key[:4] == other[:4]:
            other_depth = -other[4]
            if other_depth > depth:
                return
            if other_depth == depth:
                lo, bid_limit = max(lo, hi), other[5]
            else:
                lo = max(lo, other_depth // stride)

        groups = {}
        below = (1 << hi) - 1
        host_backed = tier == 1 and key[0] == 3
        want_pinned = key[1] == 0
        for g, mask in local.items():
            if g == -1:
                continue
            backed_ready = remote.get(g, 0) & self.index.ready_masks.get((edge, g), 0)
            blocks = tree._arrays(edge, g, tier)
            group_price = price
            if g != group:
                block = blocks[hi - base] if (mask & backed_ready) >> hi & 1 else None
                row = self._rank_backed(block, (edge, g, hi)) if block is not None else None
                if row is None or row[0][:3] != key[:3]:
                    lo = max(lo, mask.bit_length())
                    continue
                group_price = row[1]
            groups[g] = mask, blocks, group_price
            lo = max(lo, (mask & ~backed_ready & below).bit_length())
            if host_backed:
                peer_ready = tree.indexes[0].ready_masks.get((edge, g), 0)
                lo = max(lo, (mask & backed_ready & below & (peer_ready if want_pinned else ~peer_ready)).bit_length())

        # Keep the owners and the expiry status of every participating group fixed.
        bands = {tree.bands[g] for g in groups if g in tree.bands}
        for tip in edge.owners:
            end = tip.units // stride
            if tip.units < depth:
                lo = max(lo, end)
            for band in bands:
                if end - band <= hi:
                    lo = max(lo, end - band)
        if bands and not edge.owners:
            lo = max(lo, edge.end // stride - min(bands))
        if tree.mamba:
            lo = max(lo, max((pos + 1 for _, _, pos in tree._pending_edges.get(edge, ())), default=0))

        if lo > hi:
            return
        ready, slots, replicas = self.index.ready, tree.slots[tier], tree.replicas[tier]
        protected, removed, blocked = self.protected, self.removed, self._blocked_blocks
        quote_only = self.quote_only
        check_guards = bool(protected or removed or blocked)
        selected, spent = self.selected_count, self.price
        run_ids = []
        taken = {}
        group_items = tuple(groups.items())
        first_price = group_items[0][1][2] if group_items else price
        same_price = all(gp == first_price for _, (_, _, gp) in group_items)
        host_replicas = tree.replicas[0] if host_backed else None
        gpu_blocks_by_group = {g: tree._arrays(edge, g, 0) for g, _ in group_items} if host_backed else None
        fast_quote = quote_only and bid_limit is None and same_price and not replicas and not host_backed
        if fast_quote and self.unified and not edge.aliased_count[tier]:
            self._quote_backed_masks(edge, groups, hi, lo, count, first_price, max_price)
            if not local:
                self._shrink_frontier(edge, entered)
            return
        for pos in range(hi, lo - 1, -1):
            bit = 1 << pos
            idx = pos - base
            if fast_quote:
                hit_groups = []
                need_sort = False
                for g, (mask, blocks, _) in group_items:
                    if mask & bit:
                        block = blocks[idx]
                        if block is None:
                            break
                        bid = block.block_id
                        if len(slots[bid]) != 1:
                            break
                        if bid not in ready or (
                            check_guards and (bid in protected or bid in removed or bid in blocked)
                        ):
                            need_sort = True
                        hit_groups.append((bid, g))
                else:
                    hits = len(hit_groups)
                    if (
                        not need_sort
                        and selected + hits <= count
                        and (max_price is None or spent + (hits + 1) * first_price < max_price)
                    ):
                        for _, g in hit_groups:
                            spent += first_price
                            taken[g] = pos
                        selected += hits
                        continue
                    hit_groups.sort()
                    for bid, g in hit_groups:
                        if bid not in ready or (
                            check_guards and (bid in protected or bid in removed or bid in blocked)
                        ):
                            break
                        total_price = spent + first_price
                        if max_price is not None and total_price >= max_price:
                            break
                        selected += 1
                        spent = total_price
                        taken[g] = pos
                        if selected == count:
                            break
                    else:
                        continue
                break
            candidates = []
            for g, (mask, blocks, group_price) in group_items:
                # The initial pop already cleared its binding from local.
                if mask & bit:
                    block = blocks[idx]
                    if block is None:
                        break
                    bid = block.block_id
                    if len(slots[bid]) != 1 or (replicas and (edge, g, pos) in replicas):
                        # Their closure can rank ahead of a simpler peer at this depth.
                        break
                    if host_backed and (
                        (host_replicas and (edge, g, pos) in host_replicas)
                        or (gblk := gpu_blocks_by_group[g][idx]) is None
                        or (gblk.ref_cnt > 0) != want_pinned
                    ):
                        break
                    candidates.append((bid, g, group_price))
            else:
                candidates.sort()
                for bid, g, group_price in candidates:
                    if (
                        (bid_limit is not None and bid >= bid_limit)
                        or bid not in ready
                        or (check_guards and (bid in protected or bid in removed or bid in blocked))
                    ):
                        break
                    total_price = spent + group_price
                    if max_price is not None and total_price >= max_price:
                        break
                    if not quote_only:
                        run_ids.append(bid)
                        removed.add(bid)
                    selected += 1
                    spent = total_price
                    taken[g] = pos
                    if selected == count:
                        break
                else:
                    continue
            break

        if run_ids:
            self._bundles.append(_HybridSimpleRun(self.selected_count, tuple(run_ids), selected))
            self.selected.extend(run_ids)
        self.selected_count, self.price = selected, spent
        for g, pos in taken.items():
            mask = local[g] & ((1 << pos) - 1)
            if mask:
                local[g] = mask
            else:
                del local[g]
        if not local:
            self._shrink_frontier(edge, entered)

    def _batch_unbacked_zero_tail(
        self,
        edge,
        group,
        hi,
        key,
        count,
        max_price,
        local,
        remote,
        full,
        swa,
        entered,
        *,
        multi_pop: bool = False,
    ):
        tree, tier = self.tree, self.tier
        stride = tree.stride
        start_pos = hi - 1 if multi_pop else hi
        base = edge.start // stride
        if start_pos < base:
            return
        other = self._peek_frontier()
        if other is not None and key[:4] > other[:4]:
            return
        depth = (hi + 1) * stride
        start_depth = (start_pos + 1) * stride
        lo = max(base + 1, cdiv(edge.start + edge.checkpoint_mask.bit_length(), stride))
        bid_limit = None
        if other is not None and key[:4] == other[:4]:
            other_depth = -other[4]
            if other_depth > start_depth:
                return
            if other_depth == start_depth:
                lo, bid_limit = max(lo, start_pos), other[5]
            else:
                lo = max(lo, other_depth // stride)

        for node, mask in full.items():
            self.full_holes[node] = self.full_holes.get(node, 0) | mask
        for (node, g), mask in swa.items():
            self.swa_holes[(node, g)] = self.swa_holes.get((node, g), 0) | mask

        all_dead = True
        for tip in edge.owners:
            if (
                tip.units >= depth
                and self.policy is not None
                and tip not in self._dead_tips
                and self._tip_live(tip)
                and self._hit_prob(tip, self.policy.h_as)
            ):
                intact = self._tip_intact.get(tip)
                if intact is None or tip in self._tip_recheck:
                    self._tip_recheck.discard(tip)
                    intact = self._tip_intact[tip] = tree._swa_executable(
                        tip.edge, tip.units, self.full_holes, self.swa_holes
                    )
                if not (intact >> tree._swa_price_floor(tip.units)):
                    self._dead_tips.add(tip)
                    continue
                all_dead = False
                break
        if multi_pop and not all_dead:
            return

        ready_masks = self.index.ready_masks

        below_start = (1 << start_pos) - 1
        groups = {}
        for g, mask in local.items():
            if g == -1:
                continue
            if not all_dead and g == tree.full_group:
                lo = max(lo, mask.bit_length())
                continue
            test_pos = start_pos if (multi_pop or g != group) else (hi - 1)
            if test_pos < base or not ((mask >> test_pos) & 1):
                lo = max(lo, mask.bit_length())
                continue
            rmask = remote.get(g, 0)
            rmask_ready = ready_masks.get((edge, g), 0)
            if (rmask >> test_pos) & 1 or not ((rmask_ready >> test_pos) & 1):
                lo = max(lo, mask.bit_length())
                continue
            blocks = tree._arrays(edge, g, tier)
            block = blocks[test_pos - base]
            row = self.rank(block, 4 if self.unified and key[0] == 3 else key[0]) if block is not None else None
            if row is None or row[0][:4] != key[:4] or row[1] != 0.0:
                lo = max(lo, mask.bit_length())
                continue
            if row[0][4] != -(test_pos + 1) * stride:
                # Sibling group has a different depth/bundle structure; avoid mixing.
                lo = max(lo, mask.bit_length())
                continue
            groups[g] = mask, blocks
            rem_below = below_start if test_pos == start_pos else (1 << test_pos) - 1
            lo = max(
                lo,
                (mask & rmask & rem_below).bit_length(),
                (mask & ~rmask_ready & rem_below).bit_length(),
            )
        if not groups:
            return
        if not all_dead:
            lo = max(lo, hi)
        else:
            lo = max(
                lo,
                max((mask.bit_length() for g, mask in remote.items() if g != -1), default=0),
            )
            bands = {tree.bands[g] for g in groups if g in tree.bands}
            for tip in edge.owners:
                end = tip.units // stride
                if tip.units < depth:
                    lo = max(lo, end)
                for band in bands:
                    if end - band <= hi:
                        lo = max(lo, end - band)
            if bands and not edge.owners:
                lo = max(lo, edge.end // stride - min(bands))
        if lo > start_pos:
            return

        ready, slots, replicas = self.index.ready, tree.slots[tier], tree.replicas[tier]
        selected = self.selected_count
        taken_masks: dict[int, int] = {}
        full_group = tree.full_group
        for pos in range(start_pos, lo - 1, -1):
            bit = 1 << pos
            candidates = []
            for g, (mask, blocks) in groups.items():
                if not (mask & bit):
                    continue
                block = blocks[pos - base]
                if block is None:
                    break
                bid = block.block_id
                if len(slots[bid]) != 1 or (replicas and (edge, g, pos) in replicas):
                    break
                candidates.append((bid, g))
            else:
                candidates.sort()
                split_at = len(candidates)
                for idx, (bid, g) in enumerate(candidates):
                    if g == full_group:
                        split_at = idx
                        break
                    if (
                        (bid_limit is not None and bid >= bid_limit and pos == start_pos)
                        or bid not in ready
                        or bid in self.protected
                        or bid in self.removed
                        or bid in self._blocked_blocks
                    ):
                        split_at = -1
                        break
                    if not self.quote_only:
                        self._record_batch_slot(selected, bid)
                    else:
                        self.removed.add(bid)
                    selected += 1
                    taken_masks[g] = taken_masks.get(g, 0) | bit
                    if selected >= count:
                        break
                if split_at == -1:
                    break
                if selected < count and split_at < len(candidates):
                    rem = candidates[split_at:]
                    if any(
                        (bid_limit is not None and bid >= bid_limit and pos == start_pos)
                        or bid not in ready
                        or bid in self.protected
                        or bid in self.removed
                        or bid in self._blocked_blocks
                        for bid, _ in rem
                    ):
                        break
                    bundle_ids = tuple(bid for bid, _ in rem)
                    if not self.quote_only:
                        self._bundles.append(_HybridEvictionBundle(selected, bundle_ids, frozenset(bundle_ids), ()))
                        need = count - selected
                        self.selected.extend(bundle_ids[:need])
                    self.removed.update(bundle_ids)
                    selected += len(bundle_ids) if self.points else min(len(bundle_ids), count - selected)
                    for _, g in rem:
                        taken_masks[g] = taken_masks.get(g, 0) | bit
                if selected >= count:
                    break
                continue
            break

        if not taken_masks:
            return
        self.selected_count = selected
        for g, tmask in taken_masks.items():
            mask = local[g] & ~tmask
            if mask:
                local[g] = mask
            else:
                del local[g]
            holes = (tmask & ~remote.get(g, 0)) >> base
            if holes:
                if g == full_group:
                    full[edge] = full.get(edge, 0) | holes
                else:
                    swa[(edge, g)] = swa.get((edge, g), 0) | holes
        if not local:
            self._shrink_frontier(edge, entered)

    def _batch_unbacked_live_tail(
        self,
        edge,
        group,
        hi,
        key,
        price,
        count,
        max_price,
        local,
        remote,
        full,
        swa,
        entered,
        *,
        multi_pop: bool = False,
    ):
        tree, tier = self.tree, self.tier
        stride = tree.stride
        depth = (hi + 1) * stride
        base = edge.start // stride
        full_group = tree.full_group
        ready, slots, replicas = self.index.ready, tree.slots[tier], tree.replicas[tier]
        ready_masks = self.index.ready_masks
        protected, removed, blocked, quote_only = self.protected, self.removed, self._blocked_blocks, self.quote_only
        selected, spent = self.selected_count, self.price
        taken_masks: dict[int, int] = {}
        other = self._peek_frontier()

        for node, mask in full.items():
            self.full_holes[node] = self.full_holes.get(node, 0) | mask
        for (node, g), mask in swa.items():
            self.swa_holes[(node, g)] = self.swa_holes.get((node, g), 0) | mask
        for tip in edge.owners:
            self._tip_intact.pop(tip, None)

        if multi_pop:
            step_a_complete = selected < count
        else:
            zero_key = (key[0], 0, 0.0, key[3], -depth)
            if other is not None and zero_key > other[:5]:
                return
            bid_limit = other[5] if other is not None and zero_key == other[:5] else None

            # Step A: sweep remaining 0.0-price siblings + full_group at pos = hi.
            step_a = []
            hi_idx = hi - base
            for g, mask in local.items():
                if g == -1 or not ((mask >> hi) & 1):
                    continue
                if ((remote.get(g, 0) >> hi) & 1) or not ((ready_masks.get((edge, g), 0) >> hi) & 1):
                    step_a = None
                    break
                block = tree._arrays(edge, g, tier)[hi_idx]
                if block is None or len(slots[block.block_id]) != 1 or (replicas and (edge, g, hi) in replicas):
                    step_a = None
                    break
                row = self.rank(block, 4)
                if row is None or row[0][:4] != (key[0], 0, 0.0, key[3]) or row[0][4] != -depth or row[1] != 0.0:
                    step_a = None
                    break
                step_a.append((block.block_id, g))

            step_a_complete = False
            if step_a:
                step_a.sort()
                split_at = len(step_a)
                for idx, (bid, g) in enumerate(step_a):
                    if g == full_group:
                        split_at = idx
                        break
                    if (
                        (bid_limit is not None and bid >= bid_limit)
                        or bid not in ready
                        or bid in protected
                        or bid in removed
                        or bid in blocked
                    ):
                        split_at = -1
                        break
                    if not quote_only:
                        self._record_batch_slot(selected, bid)
                    removed.add(bid)
                    selected += 1
                    taken_masks[g] = taken_masks.get(g, 0) | (1 << hi)
                    if selected >= count:
                        break
                if split_at != -1 and selected < count and split_at < len(step_a):
                    rem = step_a[split_at:]
                    if not any(
                        (bid_limit is not None and bid >= bid_limit)
                        or bid not in ready
                        or bid in protected
                        or bid in removed
                        or bid in blocked
                        for bid, _ in rem
                    ):
                        bundle_ids = tuple(bid for bid, _ in rem)
                        if not quote_only:
                            self._bundles.append(_HybridEvictionBundle(selected, bundle_ids, frozenset(bundle_ids), ()))
                            self.selected.extend(bundle_ids[: count - selected])
                        removed.update(bundle_ids)
                        selected += len(bundle_ids) if self.points else min(len(bundle_ids), count - selected)
                        for _, g in rem:
                            taken_masks[g] = taken_masks.get(g, 0) | (1 << hi)
                        step_a_complete = selected < count and bid_limit is None
                elif split_at == len(step_a) and selected < count and bid_limit is None:
                    step_a_complete = True
            elif step_a is not None and bid_limit is None:
                step_a_complete = True

        if self.points and selected > self.selected_count:
            self.points.append((selected, spent, 0.0))
        # Step B: peel lower unbacked live positions pos = hi - 1 .. lo as full_group closure bundles.
        live_tips = []
        expected_groups = (*tree.windows, full_group)
        if (
            step_a_complete
            and selected < count
            and self.policy is not None
            and len(expected_groups) > 1
            and set(local) == set(expected_groups)
            and all(not (((local[g] & ~taken_masks.get(g, 0)) >> hi) & 1) for g in local)
        ):
            lo = max(base + 1, cdiv(edge.start + edge.checkpoint_mask.bit_length(), stride))
            lo = max(lo, max((mask.bit_length() for g, mask in remote.items() if g != -1), default=0))
            below_hi = (1 << hi) - 1
            lo = max(lo, (self.full_holes.get(edge, 0) & below_hi).bit_length())
            for g in expected_groups:
                mask = local[g]
                rmask = remote.get(g, 0)
                rmask_ready = ready_masks.get((edge, g), 0)
                lo = max(
                    lo,
                    (below_hi & ~mask).bit_length(),
                    (below_hi & rmask).bit_length(),
                    (below_hi & ~rmask_ready).bit_length(),
                    (self.swa_holes.get((edge, g), 0) & below_hi).bit_length(),
                )
            bands = {tree.bands[g] for g in tree.windows}
            for tip in edge.owners:
                if tip.units > depth:
                    lo = hi
                    break
                if tip.units < depth:
                    lo = max(lo, tip.units // stride)
                for band in bands:
                    if tip.units // stride - band <= hi:
                        lo = max(lo, tip.units // stride - band)
            horizon = self.policy.h_as
            prefill = self.policy.physical.prefill
            page_size = tree.tree.page_size
            max_hit = 0.0
            if lo < hi:
                for tip in edge.owners:
                    if tip.units == depth and tip not in self._dead_tips:
                        hit = self._hit_prob(tip, horizon)
                        if hit > 0:
                            intact = self._tip_intact.get(tip)
                            if intact is None or tip in self._tip_recheck:
                                self._tip_recheck.discard(tip)
                                intact = self._tip_intact[tip] = tree._swa_executable(
                                    tip.edge, tip.units, self.full_holes, self.swa_holes
                                )
                            first = tree._swa_price_floor(tip.units)
                            if not (intact >> first):
                                self._dead_tips.add(tip)
                                continue
                            lo = max(lo, first, ((~intact) & below_hi).bit_length() + 1)
                            live_tips.append(tip)
                            if hit > max_hit:
                                max_hit = hit
            if lo < hi and live_tips and max_hit > 0.0:
                full_blocks = tree._arrays(edge, full_group, tier)
                swa_groups = tuple((g, tree._arrays(edge, g, tier)) for g in tree.windows)
                n_groups = len(expected_groups)
                for pos in range(hi - 1, lo - 1, -1):
                    p_pos = max_hit * (prefill((pos + 1) * page_size) - prefill(pos * page_size))
                    if p_pos <= 0.0:
                        break
                    pos_key = (key[0], 0, p_pos / n_groups, key[3], -(pos + 1) * stride)
                    if other is not None and pos_key >= other[:5]:
                        break
                    if max_price is not None and spent + p_pos >= max_price:
                        break
                    idx = pos - base
                    fblk = full_blocks[idx]
                    if (
                        fblk is None
                        or (full_bid := fblk.block_id) not in ready
                        or len(slots[full_bid]) != 1
                        or (replicas and (edge, full_group, pos) in replicas)
                        or full_bid in protected
                        or full_bid in removed
                        or full_bid in blocked
                    ):
                        break
                    swa_bids = []
                    for g, sblocks in swa_groups:
                        sblk = sblocks[idx]
                        if (
                            sblk is None
                            or (bid := sblk.block_id) not in ready
                            or len(slots[bid]) != 1
                            or (replicas and (edge, g, pos) in replicas)
                            or bid in protected
                            or bid in removed
                            or bid in blocked
                        ):
                            break
                        swa_bids.append(bid)
                    else:
                        swa_bids.sort()
                        bundle_ids = (full_bid, *swa_bids)
                        if not quote_only:
                            self._bundles.append(_HybridEvictionBundle(selected, bundle_ids, frozenset(bundle_ids), ()))
                            self.selected.extend(bundle_ids[: count - selected])
                        removed.update(bundle_ids)
                        selected += len(bundle_ids) if self.points else min(len(bundle_ids), count - selected)
                        spent += p_pos
                        if self.points:
                            self.points.append((selected, spent, 0.0))
                        bit = 1 << pos
                        for g in expected_groups:
                            taken_masks[g] = taken_masks.get(g, 0) | bit
                        if selected >= count:
                            break
                        continue
                    break

        if not taken_masks:
            return
        self.selected_count, self.price = selected, spent
        for g, tmask in taken_masks.items():
            mask = local[g] & ~tmask
            if mask:
                local[g] = mask
            else:
                del local[g]
            holes = (tmask & ~remote.get(g, 0)) >> base
            if holes:
                if g == full_group:
                    full[edge] = full.get(edge, 0) | holes
                    self.full_holes[edge] = self.full_holes.get(edge, 0) | holes
                else:
                    ek = (edge, g)
                    swa[ek] = swa.get(ek, 0) | holes
                    self.swa_holes[ek] = self.swa_holes.get(ek, 0) | holes
        for tip in live_tips:
            self._tip_intact.pop(tip, None)
        if not local:
            self._shrink_frontier(edge, entered)

    def _batch_run(self, key, price, lost, count, max_price, full, swa, entered):
        tree, tier = self.tree, self.tier
        ((_, binding, bid),) = lost
        edge, group, hi = binding
        if isinstance(edge, HybridCheckpoint) or len(tree.slots[tier][bid]) != 1 or binding in tree.replicas[tier]:
            return
        priority = key[0]
        expiry_key = edge, group
        expired = priority in (0, 2) and group in tree.windows and expiry_key in self._expiry_masks
        if not expired and priority not in (1, 3, 4):
            return
        base = edge.start // tree.stride
        local = self.masks[edge]
        remote = self.remote_masks.get(edge, edge.present[1 - tier])
        remote_mask = remote.get(group, 0)
        host_backed = False
        if expired:
            mask = self._expiry_masks[expiry_key] & local.get(group, 0) & (-1 << (hi + 1))
        else:
            backed = bool(remote_mask & (1 << hi))
            if self.unified and not backed and priority == 3:
                priority = 4
            if backed and not tree.mamba and (len(local) > 1 or group not in local):
                # With unequal windows a sibling at this depth may break a
                # still-local endpoint even when the popped binding did not.
                if (
                    self._demoted is not None
                    and group in tree.windows
                    and any(
                        t.program not in self._demoted
                        and t not in self._not_local
                        and t.program in self.policy.survival.open
                        and t.units >= (hi + 1) * tree.stride
                        and hi < t.units // tree.stride - tree.windows[group]
                        for t in edge.owners
                    )
                ):
                    return
                self._batch_backed_tail(edge, group, hi, key, price, count, max_price, local, remote, entered)
                return
            if (
                not backed
                and not price
                and not tree.mamba
                and not edge.tier_children[tier]
                and not tree._pending_edges.get(edge)
                and priority in (1, 4)
                and (len(local) > 1 or group not in local)
            ):
                self._batch_unbacked_zero_tail(
                    edge, group, hi, key, count, max_price, local, remote, full, swa, entered
                )
                return
            if (
                not backed
                and price > 0
                and priority == 4
                and not tree.mamba
                and not edge.tier_children[tier]
                and not tree._pending_edges.get(edge)
                and (len(local) > 1 or group not in local)
            ):
                self._batch_unbacked_live_tail(
                    edge, group, hi, key, price, count, max_price, local, remote, full, swa, entered
                )
                return
            lo = self._frontier_run_floor(edge, group, hi, key, price, backed)
            if self.quote_only:
                # A previously batched slot can still have a physical block in its array.
                lo = max(lo, (((1 << hi) - 1) & ~local.get(group, 0)).bit_length())
            if lo >= hi:
                return
            positions = range(hi - 1, lo - 1, -1)
            host_backed = tier == 1 and backed and priority == 3
            if host_backed:
                want_pinned = key[1] == 0
                gpu_replicas, gpu_blocks = tree.replicas[0], tree._arrays(edge, group, 0)

        taken = 0
        length = 0
        blocks = tree._arrays(edge, group, tier)
        replicas = tree.replicas[tier]
        slots = tree.slots[tier]
        ready = self.index.ready
        protected, removed, blocked = self.protected, self.removed, self._blocked_blocks
        quote_only = self.quote_only
        check_guards = bool(protected or removed or blocked)
        selected, spent = self.selected_count, self.price
        run_ids = []
        if (
            self.unified
            and not replicas
            and not edge.aliased_count[tier]
            and (quote_only or not (protected or blocked))
        ):
            guards = self._excluded_mask(edge, group)
            if expired:
                available = mask & ~guards
                taken = self._first_bits(available, count - selected)
                length = taken.bit_count()
            else:
                lo = max(lo, (guards & ((1 << hi) - 1)).bit_length())
                lo = max(lo, (((1 << hi) - 1) & ~local.get(group, 0)).bit_length())
                length = self._affordable(min(hi - lo, count - selected), price, max_price)
            if length and not quote_only:
                if expired:
                    first = (taken & -taken).bit_length() - 1
                    if first + length == taken.bit_length():
                        run_ids = [b.block_id for b in blocks[first - base : first - base + length]]
                    else:
                        run_ids = [blocks[pos - base].block_id for pos in self._low_positions(taken)]
                else:
                    run_ids = [b.block_id for b in reversed(blocks[hi - base - length : hi - base])]
                removed.update(run_ids)
            selected += length
            spent = _repeat_price(spent, price, length)
        elif not expired and not host_backed and not replicas:
            for block in reversed(blocks[lo - base : hi - base]):
                if block is None or (bid := block.block_id) not in ready:
                    break
                if check_guards and (bid in protected or bid in removed or bid in blocked):
                    break
                if len(slots[bid]) != 1:
                    break
                total_price = spent + price
                if max_price is not None and total_price >= max_price:
                    break
                if not quote_only:
                    run_ids.append(bid)
                    removed.add(bid)
                selected += 1
                spent = total_price
                length += 1
                if selected == count:
                    break
        else:
            for pos in self._low_positions(mask) if expired else positions:
                block = blocks[pos - base]
                if (
                    block is None
                    or (bid := block.block_id) not in ready
                    or (check_guards and (bid in protected or bid in removed or bid in blocked))
                ):
                    if expired and (edge, group, pos) not in replicas:
                        continue
                    break
                if len(slots[bid]) != 1 or (replicas and (edge, group, pos) in replicas):
                    break
                if host_backed and (
                    (gpu_replicas and (edge, group, pos) in gpu_replicas)
                    or (gblk := gpu_blocks[pos - base]) is None
                    or (gblk.ref_cnt > 0) != want_pinned
                ):
                    break
                total_price = spent + price
                if max_price is not None and total_price >= max_price:
                    break
                if not quote_only:
                    run_ids.append(bid)
                    removed.add(bid)
                selected += 1
                spent = total_price
                if expired:
                    taken |= 1 << pos
                length += 1
                if selected == count:
                    break
        if length:
            if run_ids:
                self._bundles.append(_HybridSimpleRun(self.selected_count, tuple(run_ids), selected))
                self.selected.extend(run_ids)
            self.selected_count, self.price = selected, spent
            if not expired:
                taken = ((1 << length) - 1) << (hi - length)
            mask = local[group] & ~taken
            if mask:
                local[group] = mask
            else:
                del local[group]
                self._shrink_frontier(edge, entered)
            holes = (taken & ~remote_mask) >> base
            if holes:
                if group == tree.full_group:
                    full[edge] = full.get(edge, 0) | holes
                else:
                    swa[expiry_key] = swa.get(expiry_key, 0) | holes

    @staticmethod
    def _low_positions(mask):
        while mask:
            bit = mask & -mask
            yield bit.bit_length() - 1
            mask ^= bit

    def run(self, count, max_price: float | None = None):
        if not self._unused_counted:
            self._unused_counted = True
            for slots in (self.index.unused, self.index.unindexed_hashed):
                need = count - self.selected_count
                if self.quote_only:
                    self.selected_count += _count_unprotected(
                        slots, self.protected, len(slots) if self.points else need
                    )
                else:
                    picked = self.available_ids(slots, need)
                    self.selected.extend(picked)
                    self.removed.update(picked)
                    self.selected_count = len(self.selected)
                if not self.points and self.selected_count == count:
                    return True
            if self.points and self.selected_count:
                self.points.append((self.selected_count, self.price, 0.0))
        while self.selected_count < count:
            if max_price is not None and self.price >= max_price:
                return False
            candidate = self.choose()
            if candidate is None:
                self.exhausted = True
                self.exhausted_count = self.selected_count
                return False
            key, price, ids, lost, dropped, changes = candidate
            tier = self.tier
            need = count - self.selected_count
            if self.quote_only:
                self.selected_count += len(ids) if self.points else min(len(ids), need)
            else:
                if len(lost) == 1:
                    local = frozenset(ids)
                    remote = ()
                else:
                    other = self.tree.indexes[1 - tier]
                    local = frozenset(bid for side, _, bid in lost if side == tier)
                    remote = tuple({(bid, other.generations[bid]) for side, _, bid in lost if side != tier})
                self._bundles.append(_HybridEvictionBundle(self.selected_count, ids, local, remote))
                self.selected.extend(ids[:need])
                self.selected_count = len(self.selected)
            self.price += price
            self.removed.update(ids)
            self.removed_copies.update(lost)
            self.dropped.update(dropped)
            full, swa, sparse, owners, _ = changes
            # Cached ranking rows are immutable across searches. Batch holes
            # belong exclusively to this search.
            if self.unified and not (full or swa):
                full, swa = {}, {}
            entered = self.remove_from_frontier(lost)
            if self._demoted is not None and key[0] >= 3:
                self._charge_demotion(lost)
            tree = self.tree
            if self.points:
                self.points.append((self.selected_count, self.price, 0.0))
            if (
                self._interior is None
                and not dropped
                and self.selected_count < count
                and (max_price is None or self.price < max_price)
            ):
                if len(lost) == 1:
                    self._batch_run(key, price, lost, count, max_price, full, swa, entered)
                elif (
                    not price
                    and not tree.mamba
                    and (key[0] in (1, 4) or self.unified and key[0] == 3)
                    and len(lost) > 1
                    and all(
                        side == tier
                        and isinstance(b[0], CompressedHybridNode)
                        and b[0] is lost_edge
                        and b[2] == lost_hi
                        and len(tree.slots[tier][sbid]) == 1
                        and b not in tree.replicas[tier]
                        for side, b, sbid in lost
                        for lost_edge, _, lost_hi in (next(iter(lost))[1],)
                    )
                ):
                    ref_edge, ref_group, ref_hi = next(iter(lost))[1]
                    ref_local = self.masks.get(ref_edge)
                    ref_remote = self.remote_masks.get(ref_edge, ref_edge.present[1 - tier])
                    if (
                        ref_local
                        and not ref_edge.tier_children[tier]
                        and not tree._pending_edges.get(ref_edge)
                        and all(not ((ref_remote.get(b[1], 0) >> ref_hi) & 1) for _, b, _ in lost)
                    ):
                        self._batch_unbacked_zero_tail(
                            ref_edge,
                            ref_group,
                            ref_hi,
                            key,
                            count,
                            max_price,
                            ref_local,
                            ref_remote,
                            full,
                            swa,
                            entered,
                            multi_pop=True,
                        )
                elif (
                    price > 0
                    and not tree.mamba
                    and (key[0] == 4 or self.unified and key[0] == 3)
                    and len(lost) > 1
                    and all(
                        side == tier
                        and isinstance(b[0], CompressedHybridNode)
                        and b[0] is lost_edge
                        and b[2] == lost_hi
                        and len(tree.slots[tier][sbid]) == 1
                        and b not in tree.replicas[tier]
                        for side, b, sbid in lost
                        for lost_edge, _, lost_hi in (next(iter(lost))[1],)
                    )
                ):
                    ref_edge, ref_group, ref_hi = next(iter(lost))[1]
                    ref_local = self.masks.get(ref_edge)
                    ref_remote = self.remote_masks.get(ref_edge, ref_edge.present[1 - tier])
                    if (
                        ref_local
                        and not ref_edge.tier_children[tier]
                        and not tree._pending_edges.get(ref_edge)
                        and all(not ((ref_remote.get(b[1], 0) >> ref_hi) & 1) for _, b, _ in lost)
                    ):
                        self._batch_unbacked_live_tail(
                            ref_edge,
                            ref_group,
                            ref_hi,
                            key,
                            price,
                            count,
                            max_price,
                            ref_local,
                            ref_remote,
                            full,
                            swa,
                            entered,
                            multi_pop=True,
                        )
            if self.points and self.selected_count > self.points[-1][0]:
                self.points.append((self.selected_count, self.price, price))
            for base, delta in ((self.full_holes, full), (self.swa_holes, swa), (self.sparse_holes, sparse)):
                for key, mask in delta.items():
                    base[key] = base.get(key, 0) | mask
            affected = self._invalidate_tip_prices(swa, sparse, owners) if owners or swa or sparse else owners
            if self.points or (self.selected_count < count and not (max_price is not None and self.price >= max_price)):
                self._refresh_candidates(lost, dropped, entered, affected)
                if self._interior is not None:
                    self._interior.invalidate(lost, dropped, affected, swa, sparse)
        return True


class _InteriorVictims:
    """Rank interior blocks in placement order and reprice affected entries."""

    def __init__(self, search):
        self.search = search
        self.heap = []
        self.versions = {}
        self.unranked = {1: {}, 3: {}, 4: {}}
        self.dirty = set(search._interior_blocks())
        self.by_binding = defaultdict(dict)
        self.by_tip = defaultdict(dict)
        self.by_trunk = defaultdict(dict)
        self.swa_ends = {}

    def _classify(self, bid, entries):
        search = self.search
        block = search.index.pool.blocks[bid]
        if not search.available(block):
            return
        refs = search._bindings(bid)
        tree, tier = search.tree, search.tier
        if not any(isinstance(owner, HybridCheckpoint) or group in tree.windows for owner, group, _ in refs):
            return
        version = self.versions[bid] = next(search._versions)
        for ref in refs:
            self.by_binding[ref][bid] = version
        priority, dead_sub, backed = search._placement_priority(refs)
        binding = next(iter(refs))
        if backed and len(refs) == 1 and binding not in tree.replicas[tier]:
            row = search._rank_backed(block, binding)
            entries.append((row[0], version, row))
        else:
            self.unranked[priority][bid] = dead_sub

    def _rank_unbacked(self, priority):
        search = self.search
        candidates = self.unranked[priority]
        cliff_cache = {} if len(candidates) > 1 else None
        for bid, dead_sub in candidates.items():
            version = self.versions[bid]
            trunks = search._observed_trunks = set() if search.tree.mamba else None
            row = search.rank(search.index.pool.blocks[bid], priority, dead_sub, cliff_cache=cliff_cache)
            if row is None:
                continue
            for _, binding, _ in row[-3]:
                self.by_binding[binding][bid] = version
            if priority >= 3 and search.policy is not None:
                self._observe_prices(bid, version, row[-1])
            if trunks:
                for node in trunks:
                    self.by_trunk[node][bid] = version
            heappush(self.heap, (row[0], version, row))
        search._observed_trunks = None
        candidates.clear()

    def _observe_prices(self, bid, version, changes):
        tree = self.search.tree
        full, swa, _, owners, _ = changes
        window = None
        if not full and len(swa) == 1:
            (((edge, group), mask),) = swa.items()
            if mask.bit_count() == 1:
                start = edge.start // tree.stride + mask.bit_length() - 1
                stop = start + tree.windows[group]
                window = start, stop
        for tip in owners - self.search._dead_tips:
            relevant = -1
            if not tree.mamba:
                if (ends := self.swa_ends.get(tip)) is None:
                    ends = self.swa_ends[tip] = self._current_swa_ends(tip)
                if window is not None:
                    start, stop = window
                    priced = ends & ((1 << stop) - 1) & (-1 << max(start, tree._swa_price_floor(tip.units)))
                    if not priced:
                        continue
                    # A single SWA hole excludes a contiguous range of ends.
                    # Its cliff depends on the latest loss and the preceding hit.
                    relevant = 1 << (priced.bit_length() - 1)
                    before = ends & ((1 << start) - 1)
                    if before:
                        relevant |= 1 << (before.bit_length() - 1)
            self.by_tip[tip][bid] = version, relevant

    def _current_swa_ends(self, tip):
        search = self.search
        return search.tree._swa_executable(tip.edge, tip.units, search.full_holes, search.swa_holes)

    def choose(self):
        if self.dirty:
            entries = []
            for bid in self.dirty:
                self._classify(bid, entries)
            self.dirty.clear()
            if self.heap:
                for entry in entries:
                    heappush(self.heap, entry)
            else:
                self.heap = entries
                heapify(self.heap)
        for priority in self.unranked:
            self._rank_unbacked(priority)
            if self.search.unified and priority == 3:
                self._rank_unbacked(4)
            while self.heap:
                key, version, _ = self.heap[0]
                bid = key[-1]
                if self.versions.get(bid) != version or bid in self.search._blocked_blocks:
                    heappop(self.heap)
                elif key[0] == priority:
                    del self.versions[bid]
                    return heappop(self.heap)[-1]
                else:
                    break
        return None

    def invalidate(self, lost, dropped, affected, swa, sparse):
        groups = (self.by_binding.get(binding) for _, binding, _ in lost)
        if dropped and self.by_trunk:
            trunks = {node for cp in dropped for node in self.search.tree._ancestors(cp.edge)}
            groups = chain(groups, (self.by_trunk.get(node) for node in trunks))
        for candidates in groups:
            if candidates:
                for bid, version in candidates.items():
                    self._invalidate(bid, version)
        if self.by_tip or self.swa_ends:
            # Earlier holes can also change the fallback after a later loss.
            owners = affected.union(*(edge.owners for edge in sparse), *(edge.owners for edge, _ in swa))
            for tip in owners:
                changed = -1
                if tip in self.swa_ends:
                    ends = self._current_swa_ends(tip)
                    changed = self.swa_ends[tip] & ~ends
                    self.swa_ends[tip] = ends
                if changed and (candidates := self.by_tip.get(tip)):
                    for bid, (version, relevant) in candidates.items():
                        if changed & relevant:
                            self._invalidate(bid, version)

    def _invalidate(self, bid, version):
        if self.versions.get(bid) == version:
            del self.versions[bid]
            for candidates in self.unranked.values():
                candidates.pop(bid, None)
            self.dirty.add(bid)


class HiRadix:
    """Maintain cached prefix topology independently of the two block pools.

    Paths use vLLM's cumulative page hashes, so cache salt and other native
    namespace inputs remain part of the radix key. Native blocks retain their
    original ownership, reference counting and DMA lifetime.
    """

    v8: _V8Index | None = None
    hybrid: HybridRadix | None = None

    def __init__(self, gpu: MoriBlockPool, cpu: MoriBlockPool, page_size: int):
        self.placement = MoriProgramRegistry()
        self.cache_controller: MoriHiCacheController | None = None
        self.page_size = page_size
        self.epoch = 0
        self.clock = count()
        self.root = RadixNode(None)
        self.pages: dict[bytes, RadixNode] = {}
        self.device = _TierIndex(self, gpu, host=False)
        self.host = _TierIndex(self, cpu, host=True)
        self._loading: dict[RadixNode, KVCacheBlock] = {}
        self._request_loads: dict[str, list[RadixNode]] = {}
        self._load_programs: dict[str, ProgramRef] = {}
        self._planned_load_edges: dict[str, tuple[tuple[RadixNode, ...], tuple[int, ...]]] = {}
        self._exclusive_load_edges: dict[str, tuple[int, ...]] = {}
        self._pending_exclusive_loads: dict[int, BlockHashWithGroupId] = {}
        self.share_batch_loads = False
        self.share_issued_loads = False
        self.batch_load_destinations: set[int] = set()
        self.issued_load_destinations: set[int] = set()
        self.prefill_host_sources: frozenset[int] = frozenset()
        self.native_schedule_active = False
        self.policy_trace = None
        self.forced_cold_programs: set[ProgramRef] = set()
        self.prefer_backed_hbm_eviction = False
        self._prepared_hbm_matches: dict[str, list[KVCacheBlock]] = {}
        # Canonical HBM hits already pinned in the native request block table.
        self.attached_hbm_prefixes: dict[str, int] = {}
        self._native_match: tuple[Request, list[KVCacheBlock], list[KVCacheBlock]] | None = None
        self._discarding_v9 = frozenset()

    def bind_v8(self, factors, config) -> None:
        if self.v8 is not None or self.pages or self.placement.current_ref is None:
            raise RuntimeError("CleanJoint V8 requires a fresh tree with an exact-generation resolver")
        self.v8 = _V8Index(self, factors, config)
        factors.global_factors.hazard._decay = 0.99
        if config.version == "v9":
            from agentinfer.agentcache.mori.clean_joint_v9 import NativeV9

            self.v8.v9 = NativeV9(self, self.v8)
        factors.global_factors.changed = self.v8.changed

    def unbind_v8(self) -> None:
        if self.v8 is not None:
            self.v8.factors.global_factors.changed = None
            self.v8 = None

    def forget_v8_child(self, request_id: str) -> None:
        index = self.v8
        if index is not None:
            index.peeks.pop(request_id, None)
            index.matches.pop(request_id, None)
            for key in [k for k in index.offers if k[0] == request_id]:
                index.offers.pop(key, None)
            index.factors.global_factors.dequeue(request_id)
            index.capped.discard(request_id)
            if index.drain is not None and index.drain.child == request_id:
                index.drain = None
            if index.drain_cohort is not None and index.drain_cohort.child == request_id:
                index.drain_cohort = None

    def peek_prefix(self, request: Request, *, cache: bool = False, audit: bool = False) -> tuple[int, int, bool]:
        """Count published prefix positions without touching residency or recency."""
        index = self.v8
        limit = max(0, (request.num_tokens - 1) // self.page_size)
        if request.num_computed_tokens and request.request_id not in self._request_loads:
            return min(limit, request.num_computed_tokens // self.page_size), 0, False
        if request.skip_reading_prefix_cache:
            return 0, 0, False
        hashes = request.block_hashes
        limit = min(limit, len(hashes))
        memoize = (cache or audit) and index is not None
        track_next = memoize and index.v9 is not None
        if not limit or hashes[0] not in self.root.children:
            if limit and track_next:
                index.wait_next_hashes.add(hashes[0])
            return 0, 0, False
        if memoize:
            # The terminal cumulative hash identifies the entire visible path.
            revision = index.prefix_revision if track_next else index.revision
            key = (revision, request.num_tokens, limit, hashes[limit - 1])
            entry = index.peeks.get(request.request_id)
            if entry is not None and entry[0] == key:
                return entry[1]
            if index.last_peek is not None and index.last_peek[0] == key:
                if cache:
                    index.peeks[request.request_id] = index.last_peek
                return index.last_peek[1]
        if index is not None and index.v9 is not None and not self._loading:

            def depth(tier, end):
                lo, hi = 0, end
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    page = self.pages.get(hashes[mid - 1])
                    if page is not None and index.path(page, index.paths, None)[tier]:
                        lo = mid
                    else:
                        hi = mid - 1
                return lo

            prefix = depth(1, limit)
            device = depth(0, prefix)
            result = device, prefix - device, False
        else:
            device = host = 0
            blocked = False
            page = self.root
            for key_hash in islice(hashes, limit):
                page = page.children.get(key_hash)
                if page is None:
                    break
                blocked |= page in self._loading and (host > 0 or not page.device)
                if not host and page.device:
                    device += 1
                elif page.host:
                    host += 1
                else:
                    break
            result = device, host, blocked
        if memoize:
            if track_next:
                d, h, _ = result
                if d < limit:
                    index.wait_next_hashes.add(hashes[d])
                if h and d + h < limit:
                    index.wait_next_hashes.add(hashes[d + h])
            index.last_peek = (key, result)
            if cache:
                index.peeks[request.request_id] = index.last_peek
        return result

    def v8_match(self, request: Request) -> tuple[list[KVCacheBlock], list[KVCacheBlock]]:
        """Share the selected physical lookup only within the current decision."""
        index = self.v8
        if request.num_computed_tokens or request.skip_reading_prefix_cache or not self.root.children:
            return [], []
        limit = min(len(request.block_hashes), max(0, (request.num_tokens - 1) // self.page_size))
        if not limit:
            return [], []
        v9 = index is not None and index.v9 is not None
        revision = index.prefix_revision if v9 else index.revision
        key = (revision, limit, request.block_hashes[limit - 1])
        if v9 and (entry := index.matches.get(request.request_id)) is not None and entry[0] == key:
            return entry[1]
        if index is not None and index.last_match is not None and index.last_match[0] == key:
            if v9:
                index.matches[request.request_id] = index.last_match
            return index.last_match[1]
        match = self.request_match(request, touch=False, include_batch_loading=self.share_batch_loads)
        if v9:
            d, h = len(match[0]), len(match[1])
            if d < limit:
                index.wait_next_hashes.add(request.block_hashes[d])
            if h and d + h < limit:
                index.wait_next_hashes.add(request.block_hashes[d + h])
        if index is not None:
            index.last_match = key, match
            if v9:
                index.matches[request.request_id] = index.last_match
        return match

    def touch_v8_match(self, request: Request, depth: int, endpoint: RadixNode) -> None:
        # Consecutive touches of the same path leave relative recency unchanged.
        key = (self.v8.revision, endpoint)
        if key != self.v8.last_touch:
            self.touch_prefix(request.block_hashes, depth)
            self.v8.last_touch = key

    @classmethod
    def with_controller(
        cls,
        gpu: MoriBlockPool,
        page_size: int,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        cpu_capacity_per_rank: int,
        hash_size: int | None = None,
    ) -> HiRadix:
        """Create the CPU controller and share its single physical pool."""
        from agentinfer.agentcache.mori.offload import MoriHiCacheController
        from agentinfer.agentcache.mori.vllm_compat import mori_block_pool_constructor

        with mori_block_pool_constructor():
            controller = MoriHiCacheController(
                vllm_config,
                kv_cache_config,
                cpu_capacity_per_rank,
                scheduler_block_size=page_size,
                hash_block_size=hash_size or page_size,
            )
        controller.bind_gpu_block_pool(gpu)
        tree = cls(gpu, controller.cpu_block_pool, page_size)
        tree.cache_controller = controller
        controller.bind_tree(tree)
        return tree

    def close_transfers(self) -> None:
        controller = self.cache_controller
        if controller is not None:
            controller.inline_eviction_writeback = None
            controller.inline_retired_writeback = None
            controller.publish_batch_load = None
            controller.unbind_tree(self)
        self.reset_loads()

    def has_inline_writeback(self) -> bool:
        return self.cache_controller is not None and self.cache_controller.inline_eviction_writeback is not None

    def evictions_pending(self) -> bool:
        return self.cache_controller is not None and self.cache_controller.has_pending_evictions()

    def v8_transfers_pending(self) -> bool:
        # Native load ownership can outlive the tree projection after cancel.
        controller = self.cache_controller
        return controller is not None and bool(
            controller._reqs_to_load or controller._pending_finished_stores or controller.has_pending_evictions()
        )

    def has_inflight_stores(self) -> bool:
        controller = self.cache_controller
        return bool(controller and (controller._in_flight_store_gpu_blocks or controller.hybrid_pending()))

    def eviction_blocks_pending(self, blocks: tuple[int, ...]) -> bool:
        return self.cache_controller is not None and self.cache_controller.eviction_blocks_pending(blocks)

    def release_unused_hits(self) -> None:
        if self.cache_controller is not None:
            self.cache_controller.release_unused_hits()

    def stage_evictions(
        self,
        count: int,
        protected: frozenset[int],
        *,
        reserved_hbm: int = 0,
        protected_host: frozenset[int] = frozenset(),
    ) -> tuple[int, ...] | None:
        """Demote whole device leaves, recycling host-only leaves as needed."""
        free_before = self.device.free_uncached()
        if count + reserved_hbm <= free_before:
            return ()
        if self.v8 is not None:
            context = self.v8.protection or V8Protection(protect_hot=not self.native_schedule_active)
            return self.stage_v8(
                count + reserved_hbm - free_before,
                replace(context, device=context.device | protected, host=context.host | protected_host),
            )
        controller = self.cache_controller
        assert controller is not None
        protected_host |= self.prefill_host_sources
        pending = []
        first_store = controller.writeback_queue_position()
        retired = controller.inline_retired_writeback is not None
        loading = {block.block_id for block in self._loading.values()} if retired else set()

        trace = self.policy_trace
        extended = trace is not None and trace.extended
        alternatives = defaultdict(deque) if extended else None
        credit = defaultdict(deque) if extended else None
        used_alternatives = {} if extended else None
        selected_pages = set() if extended else None
        legacy_surveyed = False

        def observe_leaf(leaf: RadixNode) -> None:
            if leaf.host and not leaf.shared:
                cache_class = self.placement.type_for_id(leaf.program)
                alternatives[cache_class].append(leaf)
                credit[cache_class].append(leaf)

        def available_alternative(candidates):
            while candidates and (
                candidates[0] in selected_pages or not self.backed_cold_leaf(candidates[0], protected, audit=True)
            ):
                candidates.popleft()
            return candidates[0] if candidates else None

        def demote(group: list[int]) -> int:
            nonlocal retired, legacy_surveyed
            if extended:
                selected = self.device.by_id[group[0]]
                cache_class = self.placement.type_for_id(selected.program)
                cold = not selected.shared and cache_class is not CacheClass.BUSY
                complete = cold and selected.device.keys() <= set(group)
                selected_has_host = bool(selected.host)
                already_backed = complete and self.backed_cold_leaf(selected, protected, audit=True)
                selected_ids = tuple(selected.device) if complete else ()
                selected_nodes = [self.device.by_id[block_id] for block_id in group]
                selected_pages.update(selected_nodes)
                alternative = complete and not selected_has_host and available_alternative(alternatives[cache_class])
            elif trace is not None and not legacy_surveyed:
                legacy_surveyed = True
                selected = self.device.by_id[group[0]]
                selected_class = self.placement.type_for_id(selected.program)
                if not self.backed_cold_leaf(selected, protected, audit=True) and any(
                    self.placement.type_for_id(leaf.program) is selected_class
                    and self.backed_cold_leaf(leaf, protected, audit=True)
                    for leaf in self.device.leaves
                ):
                    trace.counters["backed_alternative_selections"] += 1
            # Check native readiness before staging takes its own pin.
            if retired and any(
                block_id in loading
                or block_id not in self.device.ready
                or block_id not in self.device.by_id
                or not self.device.pool.is_idle_cached_block(block_id)
                for block_id in group
            ):
                retired = False
            staged, skipped = self._demote_device_edge(group, protected_host)
            if extended and complete and not skipped.intersection(selected_ids):
                trace.counters["evicted_hbm_cold_leaves"] += 1
                if already_backed:
                    trace.counters["evicted_already_backed"] += 1
                if alternative:
                    trace.counters["unbacked_with_same_class_backed_alt"] += 1
                    staged_ids = set(staged)
                    avoidable = sum(
                        block_id in staged_ids and self.placement.type_for_id(node.program) is cache_class
                        for block_id, node in zip(group, selected_nodes, strict=True)
                    )
                    if avoidable and (substitute := available_alternative(credit[cache_class])) is not None:
                        credit[cache_class].popleft()
                        used_alternatives[substitute] = min(len(substitute.device), avoidable)
            pending.extend(staged)
            return len(group) - len(skipped)

        self.device.visit_eviction_edges(count, protected, demote, observe_leaf if extended else None)
        if extended:
            trace.counters["avoidable_d2h_pages"] += sum(
                pages for leaf, pages in used_alternatives.items() if leaf not in selected_pages
            )
        if pending and controller.flush_inline_writeback(first_store, pending, retired=retired):
            pending.clear()
        return tuple(pending) if pending or self.device.free_uncached() >= count + reserved_hbm else None

    def _v8_backing(self, page, source, removed, reachable):
        if not page.host or page in self._loading:
            return None
        for block_id, copy in page.host.items():
            if (
                block_id not in removed
                and block_id in self.host.ready
                and copy.block_hash == source.block_hash
                and copy.block_hash_num_tokens == source.block_hash_num_tokens
                and self.host.pool.is_idle_cached_block(block_id)
            ):
                return block_id if reachable(page.parent) else None
        return None

    def _v8_released_suffix(self, page, protected, removed, released_clean, released_blocked):
        """Return reclaimable host descendants, or None when discarding would break a live path."""
        index = self.v8
        stack = list(page.children.values())
        victims = []
        checked = []
        while stack:
            child = stack.pop()
            if child not in released_clean:
                if child in released_blocked or child in self._loading or not index.released(child):
                    return None
                checked.append(child)
                stack.extend(child.children.values())
            # A certified descendant can still have its own host copy until
            # its parent drops the suffix that leads to it.
            for block_id in child.host:
                if block_id in removed:
                    continue
                if block_id in protected or not self.host.pool.is_idle_cached_block(block_id):
                    return None
                victims.append(block_id)
        return victims, checked

    def plan_v8(
        self, shortage: int, context: V8Protection, *, released_pins: frozenset[int] = frozenset(), extra_batch: int = 0
    ):
        """Certify reclaim against a single device/host snapshot without reserving slots."""
        plan = _EvictionPlan()
        if shortage <= 0:
            return plan
        index = self.v8
        controller = self.cache_controller
        assert index is not None
        host_removed: set[int] = set()
        host_held = set(context.host)
        released_clean: set[RadixNode] = set()
        released_blocked: set[RadixNode] = set()
        protect_live = context.protect_hot or context.hbm_return
        check_hot = context.protect_hot and index.scale > 0 and bool(index.hot[index.scale - 1])
        owner_priorities = {}
        policy = index.v9
        if policy is not None and self.native_schedule_active and context.request is not None:
            policy.record_plan(context.request.request_id)
        pending_backing = set()
        if policy is not None and controller is not None:
            pending_backing = {
                page
                for block in controller._in_flight_store_gpu_blocks
                if (page := self.device.by_id.get(block)) is not None
            }
        host_free = self.host.free_uncached()
        price_steps = policy is not None and context.request is not None and not extra_batch
        host_heap = None
        removed_children = defaultdict(int)
        projected = {self.device.by_id[block_id] for block_id in released_pins if block_id in self.device.by_id}
        device_held = context.device | {block.block_id for block in self._loading.values()}
        if controller is not None:
            device_held |= controller._in_flight_store_gpu_blocks

        projected_paths = {self.root: (True, True)}

        def reachable(page):
            path = index.paths.get(page)
            if path is None:
                path = index.path(page, index.paths, None)
            device, prefix = path
            if device or not prefix or not host_removed:
                return prefix
            return index.path(page, projected_paths, host_removed)[1]

        def remove_host(ids):
            host_removed.update(ids)
            plan.host_victims.extend(ids)
            if len(projected_paths) > 1:
                for block_id in ids:
                    page = self.host.by_id[block_id]
                    if projected_paths.get(page) == (False, True) and page.host.keys() <= host_removed:
                        # Projected host removals only narrow reachability. A
                        # cached path can lose reachability at most once.
                        stack = [page]
                        while stack:
                            node = stack.pop()
                            if projected_paths.get(node) == (False, True):
                                projected_paths[node] = (False, False)
                                stack.extend(node.children.values())

        def backing(page, ids):
            if page.host and ids and len(ids) == len(page.device):
                return self._v8_backing(page, page.device[ids[0]], host_removed, reachable)
            return None

        device_idle_cached = self.device.pool.is_idle_cached_block
        write_cost = policy.physical.transfer(1, self.page_size, "d2h") if policy is not None else 0.0

        def entry(page, *, competing):
            owner = index.by_node.get(page)
            if check_hot and index.is_hot(page) or not reachable(page):
                return None
            ids = [
                block_id
                for block_id, block in page.device.items()
                if block_id not in device_held
                and (device_idle_cached(block_id) or block_id in released_pins and block.block_hash is not None)
            ]
            if not ids:
                return None
            # A released page can drop its suffix without backing. Only
            # inspect backing up front when it can affect the order.
            backed = backing(page, ids) if policy is not None or competing else None
            key = owner if policy is None else (owner, backed is not None)
            rank = owner_priorities.get(key)
            if rank is None:
                rank = owner_priorities[key] = index._retention(owner, False, backed is not None)
            retention, density = rank
            if protect_live and retention >= 3:
                return None
            if policy is None and retention and not competing:
                backed = backing(page, ids)
            priority = (retention, density, backed is None, page.accessed, page.key)
            return priority, page, ids, backed, len(host_removed), owner

        host_sequence = count()

        def queue_host(page, *, priority=None, stream=None):
            key = index.priority(page, True, False) if priority is None else priority
            heappush(host_heap, (key, next(host_sequence), page, stream))

        def eligible_host(page, priority, cold_only):
            ids = page.host.keys() - host_removed
            if (
                not ids
                or ids & host_held
                or page in self._loading
                or cold_only
                and index.is_hot(page)
                or context.hbm_return
                and priority[1] >= 3
            ):
                return None
            if all(self.host.pool.is_idle_cached_block(block_id) for block_id in ids):
                return priority, page, ids
            return None

        def host_victim(*, cold_only, max_price=float("inf")):
            nonlocal host_heap
            if host_heap is None:
                host_heap = []
                if policy is None:
                    for page in self.host.leaves:
                        queue_host(page)
                else:
                    for bucket in index.reclaimable:
                        if bucket.host_leaves:
                            retention, price = index._retention(bucket, True)
                            hot = index.scale and (bucket.full if index.scale == 2 else bucket.half)
                            if context.hbm_return and retention >= 3 or cold_only and hot:
                                continue
                            queue_host(
                                None, priority=(0, retention, 0, price, 0, -1, b""), stream=iter(bucket.host_leaves)
                            )
            while host_heap:
                priority, _, page, stream = host_heap[0]
                if page is None:
                    heappop(host_heap)
                    if (leaf := next(stream, None)) is not None:
                        queue_host(leaf, stream=stream)
                    continue
                victim = eligible_host(page, priority, cold_only)
                if victim is not None and priority[3] > max_price:
                    return None
                heappop(host_heap)
                if stream is not None:
                    queue_host(None, priority=(0, priority[1], 0, priority[3], 0, -1, b""), stream=stream)
                if victim is not None:
                    return victim
            return None

        def take_host(victim, *, walk=False):
            _, page, ids = victim
            remove_host(sorted(ids))
            parent = page.parent
            following = None
            if (
                parent.host
                and not parent.device
                and all(not child.device and child.host.keys() <= host_removed for child in parent.children.values())
            ):
                priority = index.priority(parent, True, False)
                if walk and index.by_node.get(parent) is index.by_node.get(page):
                    if not host_heap or priority < host_heap[0][0]:
                        following = eligible_host(parent, priority, False)
                if following is None:
                    queue_host(parent, priority=priority)
            return len(ids), following

        def refill_host_free(target, max_price, following):
            """Assign slots to the already-eligible store walk in eviction order."""
            nonlocal host_free
            try:
                for _ in range(target):
                    if not host_free:
                        following = following or host_victim(cold_only=False, max_price=max_price)
                        if following is None or following[0][3] > max_price:
                            break
                        available, following = take_host(following, walk=True)
                        host_free += available
                    host_free -= 1
                    yield len(plan.host_victims)
            finally:
                if following is not None:
                    queue_host(following[1], priority=following[0])

        streams = {}
        if policy is None or projected:
            leaves = self.device.leaves | {page for page in projected if not page.device_children}
            competing = len(leaves) > 1
            heap = [candidate for page in leaves if (candidate := entry(page, competing=competing)) is not None]
        else:
            # Seed a bucket at its price. Materialize physical leaves only
            # when the bucket reaches the head of the native plan.
            heap = []
            for bucket in index.reclaimable:
                if check_hot and (bucket.full if index.scale == 2 else bucket.half):
                    continue
                for backed, leaves in enumerate(bucket.dev_leaves):
                    if leaves:
                        retention, price = index._retention(bucket, False, bool(backed))
                        if protect_live and retention >= 3:
                            continue
                        owner_priorities[bucket, bool(backed)] = retention, price
                        priority = retention, price, not backed, -1, b""
                        heap.append((priority, None, len(heap), iter(leaves), None, None))
        heapify(heap)

        def promote(page, cold_price=None):
            parent = page.parent
            if not parent.device:
                return
            if parent.device_children > 1:
                removed_children[parent] += 1
                if removed_children[parent] < parent.device_children:
                    return
            if (candidate := entry(parent, competing=bool(heap))) is not None:
                if cold_price is not None:
                    key = candidate[0]
                    candidate = ((key[0], cold_price, *key[2:]), *candidate[1:])
                heappush(heap, candidate)

        def cold_safe(page):
            return (
                not page.host
                and page not in pending_backing
                and page not in self._loading
                and all(
                    child not in pending_backing and child not in self._loading and child.host.keys() <= host_removed
                    for child in page.children.values()
                )
            )

        batch_start = shortage
        padding_owner = None
        padding_parent = None
        while heap and shortage > -extra_batch:
            priority, page, ids, backed, host_revision, owner = heappop(heap)
            if page is None:
                stream = backed
                for leaf in stream:
                    if (candidate := entry(leaf, competing=True)) is not None:
                        streams[leaf] = (priority, ids, stream)
                        heappush(heap, candidate)
                        break
                continue
            if backed in host_removed or (
                host_revision != len(host_removed) and not index.paths.get(page, (False, False))[0]
            ):
                candidate = entry(page, competing=True)
                if candidate is None:
                    if page in streams:
                        key, sequence, stream = streams.pop(page)
                        heappush(heap, (key, None, sequence, stream, None, None))
                    continue
                current, _, ids, backed, _, _ = candidate
                if current != priority:
                    heappush(heap, candidate)
                    continue
            if page in streams:
                key, sequence, stream = streams.pop(page)
                if length_hint(stream):
                    heappush(heap, (key, None, sequence, stream, None, None))
            if policy is not None and len(ids) == len(page.device) == 1 and shortage > 0 and not extra_batch:
                retention, _, cb, _, cold, _ = policy.quoted_costs(owner)
                store_cost = write_cost + cb
                direct_cold = (
                    retention < 2 and backed is None and (controller is None or cold < store_cost) and cold_safe(page)
                )
                released = index.released(page)
                direct_store = backed is None and controller is not None and not released and store_cost <= cold
                if direct_store:
                    victim = None if host_free else host_victim(cold_only=False, max_price=cold - store_cost)
                    if not host_free and victim is None:
                        direct_store = False
                        direct_cold = retention < 2 and cold_safe(page)
                if direct_store:
                    walk = [(page, ids[0])]
                    cursor = page
                    for _ in range(1, min(shortage, 64)):
                        parent = cursor.parent
                        if (
                            parent.device_children != 1
                            or len(parent.device) != 1
                            or index.by_node.get(parent) is not owner
                            or parent.shared
                            or parent.host
                            or heap
                            and (*priority[:3], parent.accessed, parent.key) >= heap[0][0]
                        ):
                            break
                        slot = next(iter(parent.device))
                        if slot in device_held or not device_idle_cached(slot):
                            break
                        walk.append((parent, slot))
                        cursor = parent
                    credits = list(refill_host_free(len(walk), cold - store_cost, victim))
                    for (node, slot), host_end in zip(walk, credits, strict=False):
                        plan.stores.append(slot)
                        pending_backing.add(node)
                        if price_steps:
                            plan.steps.append((slot, host_end))
                        shortage -= 1
                        page = node
                    if credits:
                        if shortage:
                            promote(page)
                        continue
                if (backed is not None or direct_cold) and not (released and not cold_safe(page)):
                    cold_priority = priority[0], cold, True
                    cold_parent_price = None
                    slot = ids[0]
                    while True:
                        plan.discard.append(slot)
                        if direct_cold:
                            plan.cold.add(slot)
                        else:
                            host_held.add(backed)
                        if price_steps:
                            plan.steps.append((slot, len(plan.host_victims)))
                        shortage -= 1
                        parent = page.parent
                        if (
                            not shortage
                            or parent.device_children != 1
                            or len(parent.device) != 1
                            or index.by_node.get(parent) is not owner
                        ):
                            break
                        slot = next(iter(parent.device))
                        if slot in device_held or not device_idle_cached(slot):
                            break
                        parent_copy = backing(parent, [slot]) if backed is not None else None
                        if direct_cold and not cold_safe(parent) or backed is not None and parent_copy is None:
                            break
                        if direct_cold and heap and (*cold_priority, parent.accessed, parent.key) >= heap[0][0]:
                            cold_parent_price = cold
                            break
                        page, backed = parent, parent_copy
                    if shortage:
                        promote(page, cold_parent_price)
                    continue
            retention = priority[0]
            # A forced batch follows its first victim toward the root, including
            # a single waiting owner if no lower-priority victim can serve it.
            can_pad = (
                extra_batch
                and not page.shared
                and (
                    context.protect_hot
                    or retention < 4
                    and (shortage == batch_start or page is padding_parent and owner is padding_owner)
                )
            )
            limit = shortage + extra_batch if can_pad else shortage
            if limit <= 0:
                continue
            if len(ids) > limit:
                del ids[limit:]
            last = len(ids) == len(page.device)
            if last:
                released_suffix = None
                if (policy is None and retention == 0) or (
                    policy is not None
                    and page not in pending_backing
                    and page not in self._loading
                    and index.released(page)
                ):
                    released_suffix = self._v8_released_suffix(
                        page, host_held, host_removed, released_clean, released_blocked
                    )
                    if released_suffix is None:
                        # Loading, ownership and held or pinned host copies cannot
                        # become reclaimable within this plan.
                        released_blocked.add(page)
                if released_suffix is not None:
                    victims, checked = released_suffix
                    if victims:
                        remove_host(victims)
                        host_free += len(victims)
                    released_clean.update(checked)
                    if page not in self._loading:
                        released_clean.add(page)
                    if policy is not None:
                        plan.cold.update(ids)
                else:
                    if retention == 0 and backed is None:
                        backed = backing(page, ids)
                    if backed is not None:
                        host_held.add(backed)
                    else:
                        mandatory = len(ids) <= shortage
                        victim = (
                            host_victim(cold_only=context.protect_hot and not mandatory)
                            if controller and not host_free
                            else None
                        )
                        discard_cold = False
                        if policy is not None and retention < 2:
                            _, _, cb, _, c_cold, _ = policy.quoted_costs(owner)
                            c_store = float("inf")
                            if controller and (host_free or victim is not None):
                                c_store = write_cost + cb
                                if victim is not None:
                                    c_store += victim[0][3]
                            if c_cold < c_store and cold_safe(page):
                                if victim is not None:
                                    queue_host(victim[1], priority=victim[0])
                                plan.cold.update(ids)
                                discard_cold = True
                        if not discard_cold and victim is not None:
                            taken, _ = take_host(victim)
                            host_free += taken
                        if not discard_cold and (controller is None or not host_free):
                            if mandatory:
                                continue
                            # Keep the last replica when padding would need another
                            # host slot. Any preceding replicas still cover the shortfall.
                            plan.discard.extend(ids[:-1])
                            shortage -= len(ids) - 1
                            break
                        elif not discard_cold:
                            host_free -= 1
                            plan.stores.append(ids.pop())
                            pending_backing.add(page)
                            shortage -= 1
                            if price_steps:
                                plan.steps.append((plan.stores[-1], len(plan.host_victims)))
            plan.discard.extend(ids)
            if price_steps:
                plan.steps.extend((slot, len(plan.host_victims)) for slot in ids)
            shortage -= len(ids)
            if can_pad:
                padding_owner = owner
                padding_parent = page.parent if last else None
            if last and shortage > -extra_batch:
                promote(page)
        if shortage > 0:
            return None
        if policy is not None and not released_pins:
            plan.snapshot = index.revision, index.readiness, context
        return plan

    def v9_reachable(self, plan, context):
        """Certify all affected prefix links before mutating either tier."""
        discard, stores, hosts = set(plan.discard), set(plan.stores), set(plan.host_victims)
        if (
            not discard.isdisjoint(stores)
            or not (discard | stores).isdisjoint(context.device)
            or not hosts.isdisjoint(context.host)
        ):
            return False
        if not all(
            block in self.device.by_id and self.device.pool.is_idle_cached_block(block) for block in discard | stores
        ) or not all(block in self.host.by_id and self.host.pool.is_idle_cached_block(block) for block in hosts):
            return False
        if stores and (not self.cache_controller or len(stores) > self.host.free_uncached() + len(hosts)):
            return False
        pending = {self.device.by_id[block] for block in stores}
        if self.cache_controller is not None:
            pending.update(
                page
                for block in self.cache_controller._in_flight_store_gpu_blocks
                if (page := self.device.by_id.get(block)) is not None
            )
        removed = discard | stores
        affected = {self.device.by_id[block] for block in removed} | {self.host.by_id[block] for block in hosts}

        def survives(page):
            return page in pending or bool(page.device.keys() - removed or page.host.keys() - hosts)

        for page in affected:
            if not survives(page) and any(survives(child) for child in page.children.values()):
                return False
        # A writeback is usable after retirement only through a DRAM or
        # device-reachable prefix in the resulting topology.
        paths = {self.root: True}

        def reachable(page):
            chain = []
            while page not in paths:
                chain.append(page)
                page = page.parent
            value = paths[page]
            for node in reversed(chain):
                value = paths[node] = value and survives(node)
            return value

        return all(reachable(page) for page in pending)

    def stage_v8(self, shortage: int, context: V8Protection, *, plan=None) -> tuple[int, ...] | None:
        v9 = self.v8.v9
        if plan is None:
            batch = V8_RECLAIM_BATCH_PAGES
            if v9 is not None:
                batch = 0 if context.hbm_return else (V8_RECLAIM_BATCH_PAGES if context.protect_hot else 64)
            extra_batch = 0 if context.hbm_return else max(0, batch - shortage)
            plan = self.plan_v8(shortage, context, extra_batch=extra_batch)
        certified = plan is not None and plan.snapshot == (self.v8.revision, self.v8.readiness, context)
        if plan is None or v9 is not None and not certified and not self.v9_reachable(plan, context):
            if self.policy_trace is not None:
                self.policy_trace.emit("v8_writeback", status="blocked", shortfall=shortage)
            return None
        controller = self.cache_controller
        for block_id in plan.host_victims:
            self._pending_exclusive_loads.pop(block_id, None)
        if plan.host_victims:
            self.host.pool.evict_blocks(set(plan.host_victims))
        if plan.stores:
            assert controller is not None and self.host.free_uncached() >= len(plan.stores)
            loading = {block.block_id for block in self._loading.values()}
            retired = all(
                block_id not in loading
                and block_id in self.device.ready
                and block_id in self.device.by_id
                and self.device.pool.is_idle_cached_block(block_id)
                for block_id in plan.stores
            )
            destinations = controller.reserve_host_pages(len(plan.stores))
            destinations.reverse()
            first = controller.writeback_queue_position()
            for block_id in plan.stores:
                self.device.by_id[block_id].write_epoch = self.epoch
            controller.queue_writeback(plan.stores, destinations)
        if plan.discard:
            discard = set(plan.discard)
            if v9 is None:
                self.device.pool.evict_blocks(discard)
            else:
                # The certified suffix is retired leaf first. Intermediate
                # parents also in the plan need no victim-index promotion.
                self._discarding_v9 = discard
                try:
                    self.device.pool.evict_blocks(discard, order=plan.discard)
                finally:
                    self._discarding_v9 = frozenset()
        pending = tuple(plan.stores)
        if plan.stores:
            started = perf_counter_ns() if v9 is not None else 0
            cpu_started = thread_time_ns() if v9 is not None else 0
            if controller.flush_inline_writeback(first, plan.stores, retired=retired):
                pending = ()
                if v9 is not None:
                    v9.inline_dma_elapsed += perf_counter_ns() - started
                    v9.inline_dma_cpu += thread_time_ns() - cpu_started
        if shortage and self.policy_trace is not None:
            self.policy_trace.emit(
                "v8_writeback",
                status="pending" if pending else "reclaimed",
                shortfall=shortage,
                stores=len(plan.stores),
                discarded=len(plan.discard),
                host_evictions=len(plan.host_victims),
            )
        return pending

    def _demote_device_edge(self, group: list[int], protected_host: frozenset[int]) -> tuple[list[int], set[int]]:
        controller = self.cache_controller
        assert controller is not None
        pool = self.device.pool
        host_pool = self.host.pool
        victims = set(group)
        by_page: dict[RadixNode, int] = {}
        for block_id in group:
            page = self.device.by_id[block_id]
            key = pool.blocks[block_id].block_hash
            if (
                not page.host
                and not self._cold_page(page)
                and page.device.keys() <= victims
                and key is not None
                and not controller.writeback_inflight(block_id)
                and (host_pool.hiradix_index is not None or host_pool.get_indexed_copy(key) is None)
            ):
                # Keep one Host copy per logical page after its last device replica.
                by_page.setdefault(page, block_id)
        destinations = self._reserve_host_pages(len(by_page), protected_host)
        staged = []
        if destinations:
            for page, block_id in by_page.items():
                page.write_epoch = self.epoch
                staged.append(block_id)
            # The victim plan walks leaf to root. Assign the allocated Host
            # slots root to leaf within this edge, as SGLang's node value does.
            destinations.reverse()
            controller.queue_writeback(staged, destinations)

        # Host exhaustion permits dropping an unbacked leaf, but the logical
        # path to a backed descendant must remain addressable.
        skip: set[int] = set()
        staged_ids = set(staged)
        for block_id in group:
            if block_id in staged_ids:
                continue
            page = self.device.by_id[block_id]
            if not skip and page.children and not page.host and len(page.device) == 1 and self._cold_page(page):
                self._discard_cold_host_descendants(page, protected_host)
            if not skip and (page.host or len(page.device) > 1 or not page.children):
                if self.policy_trace is not None and page.host:
                    self.policy_trace.counters["backed_hbm_evictions"] += 1
                pool.evict_blocks({block_id})
            else:
                skip.add(block_id)
        if skip and by_page and not destinations:
            logger.info_once("MORI keeps an HBM edge because its writeback could not reserve enough Host pages")
        return staged, skip

    def backed_cold_leaf(self, page: RadixNode, protected: frozenset[int], *, audit: bool = False) -> bool:
        """A whole leaf can give up its device copy without another store."""
        if (
            not (self.prefer_backed_hbm_eviction or audit)
            or page.shared
            or not page.host
            or not page.device
            or page in self._loading
            or self.placement.type_for_id(page.program) is CacheClass.BUSY
        ):
            return False
        controller = self.cache_controller
        if any(
            block_id in protected
            or not self.device.pool.is_idle_cached_block(block_id)
            or (controller is not None and controller.writeback_inflight(block_id))
            for block_id in page.device
        ):
            return False
        # Look upwards from a host leaf. After the first device-only
        # ancestor, every shallower ancestor must have a device copy.
        # Explicit native invalidation may leave an orphaned radix suffix.
        ancestor = page.parent
        device_only = False
        while ancestor is not None and ancestor.parent is not None:
            if device_only or not ancestor.host:
                if not ancestor.device:
                    return False
                device_only = True
            ancestor = ancestor.parent
        hashes = {copy.block_hash for copy in page.device.values()}
        return all(
            any(
                copy.block_hash == key
                and copy.ref_cnt == 0
                and copy.block_id in self.host.ready
                and copy.block_id not in self.prefill_host_sources
                and self.host.by_id.get(copy.block_id) is page
                for copy in page.host.values()
            )
            for key in hashes
        )

    def _cold_page(self, page: RadixNode) -> bool:
        return (
            page.program in self.forced_cold_programs
            and not page.shared
            and page.program is not None
            and self.placement.type_for_id(page.program) is CacheClass.INACTIVE
        )

    def _discard_cold_host_descendants(self, ancestor: RadixNode, protected: frozenset[int]) -> None:
        """Drop a cold suffix only if every descendant can be safely retired."""
        stack = list(ancestor.children.values())
        victims = []
        while stack:
            page = stack.pop()
            if (
                not self._cold_page(page)
                or page.device
                or page in self._loading
                or any(block not in self.host.ready or block in protected for block in page.host)
            ):
                return
            victims.extend(page.host)
            stack.extend(page.children.values())
        self.host.pool.evict_blocks(set(victims))

    def _reserve_host_pages(self, count: int, protected: frozenset[int]) -> list[KVCacheBlock]:
        if count == 0:
            return []
        if count > self.host.free_uncached():
            groups = self.host.plan(count, protected, include_uncached=False)
            victims = {block_id for group in groups for block_id in group}
            for block_id in victims:
                self._pending_exclusive_loads.pop(block_id, None)
            self.host.pool.evict_blocks(victims)
        if count > self.host.free_uncached():
            return []
        controller = self.cache_controller
        assert controller is not None
        return controller.reserve_host_pages(count)

    def can_load(self, device: list[KVCacheBlock], host: list[KVCacheBlock]) -> bool:
        pages = len(host)
        if pages * self.page_size < LOAD_BACK_THRESHOLD:
            return False
        protected = {block.block_id for block in device if block.ref_cnt == 0}
        if pages > self.device.pool.get_num_free_blocks() - len(protected):
            return False
        return pages <= self.device.free_uncached() or sum(map(len, self.device.plan(pages, protected))) >= pages

    def lookup_restore(self, request: Request, num_computed_tokens: int) -> list[KVCacheBlock] | None:
        """Return Host sources for native allocation, or defer an active copy."""
        if self.v8 is not None and (context := self.v8.protection) is not None and context.request is request:
            assert context.match is not None
            device, host = context.match
            if len(device) * self.page_size != num_computed_tokens:
                return []
            return None if self.has_loading_blocks(host) else host
        device, host = self.match_for_native_admission(request, connector=True)
        if len(device) * self.page_size != num_computed_tokens:
            return []
        if self.has_loading_blocks(host):
            return None
        return host if self.can_load(device, host) else []

    def prefetch(self, request: Request, device: list[KVCacheBlock], host: list[KVCacheBlock]) -> None:
        controller = self.cache_controller
        assert controller is not None
        controller.prefetch(request, device, host)

    def register_writeback_replicas(self, gpu_ids: list[int], cpu_ids: list[int]) -> None:
        for gpu_id, cpu_id in zip(gpu_ids, cpu_ids, strict=True):
            self.backup(gpu_id, self.host.pool.blocks[cpu_id])

    def retire_writeback_sources(self, gpu_ids: set[int]) -> None:
        pool = self.device.pool
        retired = {
            block_id
            for block_id in gpu_ids
            if pool.blocks[block_id].ref_cnt == 0 and pool.blocks[block_id].block_hash is not None
        }
        if retired:
            pool.evict_blocks(retired)

    def publish(
        self,
        block: KVCacheBlock,
        key: bytes,
        parent_key: bytes | None,
        program_id: str | ProgramRef | None,
        *,
        claim: bool = True,
        granted: bool = False,
    ) -> None:
        parent = self.root if parent_key is None else self.pages.get(parent_key)
        if parent is None:
            raise RuntimeError("vLLM published a MORI page before its parent")
        page = self.pages.get(key)
        if page is None:
            if parent.children and parent is not self.root and not parent.boundary:
                # HiRadix touches the old compressed edge before splitting it
                # to insert a divergent suffix produced by a running request.
                self._touch_edge_suffix(parent, next(self.clock))
                parent.boundary = True
                parent.accessed = next(self.clock)
            page = RadixNode(parent, key=key, program=program_id, accessed=next(self.clock), depth=parent.depth + 1)
            self.pages[key] = page
            parent.children[key] = page
            if parent.host:
                self.host.refresh(parent)
        elif page.parent is not parent:
            raise RuntimeError("MORI page hash has incompatible radix parents")
        if self.v8 is not None and claim:
            self.v8.claim(page, program_id, granted=granted)
        self.device.bind(page, block)

    def backup(self, gpu_id: int, cpu_block: KVCacheBlock) -> None:
        page = self.device.by_id.get(gpu_id)
        if page is not None:
            self.host.bind(page, cpu_block)

    @staticmethod
    def _load_edge_ends(pages: tuple[RadixNode, ...]) -> tuple[int, ...]:
        return tuple(i for i, page in enumerate(pages, 1) if page.boundary or i == len(pages))

    def reserve_load(self, request_id: str, gpu_ids: list[int], cpu_ids: list[int]) -> None:
        """Project the actual native H2D destinations into scheduling decisions."""
        assert request_id not in self._request_loads
        if self.v8 is not None:
            if (queued := self.v8.factors.global_factors.queued.get(request_id)) is not None and queued.program:
                self._load_programs[request_id] = queued.program
            self.v8.revision += 1
            self.v8._bump_prefix()
        self._prepared_hbm_matches.clear()
        pages = []
        for gpu_id, cpu_id in zip(gpu_ids, cpu_ids, strict=True):
            page = self.host.by_id[cpu_id]
            assert page not in self._loading
            destination = self.device.pool.blocks[gpu_id]
            assert destination.ref_cnt > 0 and self.host.pool.blocks[cpu_id].ref_cnt > 0
            self._loading[page] = destination
            if self.share_batch_loads:
                self.batch_load_destinations.add(gpu_id)
            self.host.refresh(page)
            pages.append(page)
        self._request_loads[request_id] = pages
        planned = self._planned_load_edges.pop(request_id, None)
        if self.v8 is None and not self.placement.has_programs:
            return
        actual = tuple(pages)
        if planned is not None:
            # The prefix of the planned host path may be borrowed from an
            # earlier restore in the same pass.
            previous, ends = planned
            skipped = len(previous) - len(actual)
            if skipped >= 0 and previous[skipped:] == actual:
                self._exclusive_load_edges[request_id] = tuple(end - skipped for end in ends if end > skipped)
                return
        self._exclusive_load_edges[request_id] = self._load_edge_ends(actual)

    def collect_restored_host(
        self,
        request_id: str,
        gpu_ids: list[int],
        cpu_ids: list[int],
        invalid: set[int],
        copies: dict[int, BlockHashWithGroupId],
    ) -> None:
        # A gap invalidates the rest of the radix prefix.
        valid = len(gpu_ids)
        if invalid:
            valid = next((i for i, block in enumerate(gpu_ids) if block in invalid), valid)
        program = self._load_programs.pop(request_id, None)
        if valid and self.v8 is not None and (policy := self.v8.v9) is not None:
            if program is None and (queued := policy.state.queued.get(request_id)) is not None:
                program = queued.program
            if program is not None:
                policy.state.restored[program] = self.v8.now
                policy.physical.context_pages += valid
                policy.invalidate_prices()
        edges = self._exclusive_load_edges.get(request_id)
        if not edges:
            return
        pool = self.host.pool
        for block_id in self._host_blocks_to_release(cpu_ids, edges, valid):
            if (block_hash := pool.blocks[block_id].block_hash) is not None:
                copies[block_id] = block_hash

    def discard_load_intent(self, request_id: str) -> None:
        self._exclusive_load_edges.pop(request_id, None)
        self._load_programs.pop(request_id, None)

    def release_restored_host(self, loaded: dict[int, BlockHashWithGroupId], *, published: bool) -> None:
        if published:
            # Match SGLang: try once at ACK, leaving any still-pinned copy.
            pool = self.host.pool
            pool.evict_blocks(
                {
                    block_id
                    for block_id, key in loaded.items()
                    if pool.blocks[block_id].block_hash == key
                    and not pool.blocks[block_id].ref_cnt
                    and (page := self.host.by_id.get(block_id)) is not None
                    and page.device
                }
            )
        else:
            self._pending_exclusive_loads.update(loaded)
        self.drain_exclusive_loads()

    def drain_exclusive_loads(self) -> None:
        if not self._pending_exclusive_loads:
            return
        pool = self.host.pool
        disposable = set()
        retired = []
        for block_id, expected in self._pending_exclusive_loads.items():
            block = pool.blocks[block_id]
            if block.block_hash != expected:
                retired.append(block_id)
                continue
            if block.ref_cnt:
                continue
            if (page := self.host.by_id.get(block_id)) is not None and not page.device:
                continue
            disposable.add(block_id)
            retired.append(block_id)
        for block_id in retired:
            del self._pending_exclusive_loads[block_id]
        pool.evict_blocks(disposable)

    def _host_blocks_to_release(self, cpu_ids: list[int], edge_ends: tuple[int, ...], valid: int) -> Iterable[int]:
        start = 0
        for end in edge_ends:
            if start >= valid:
                break
            # Splitting an original SGLang node gives the prefix a new
            # identity. ACK still refers to the old node, now its suffix.
            for position in range(end - 2, start - 1, -1):
                if self.host.by_id[cpu_ids[position]].boundary:
                    start = position + 1
                    break
            yield from cpu_ids[start : min(end, valid)]
            start = end

    def release_load(self, request_id: str) -> None:
        reservation = self._request_loads.pop(request_id, None)
        if reservation is not None:
            if self.v8 is not None:
                self.v8.revision += 1
                self.v8._bump_prefix()
            self._prepared_hbm_matches.clear()
            for page in reservation:
                destination = self._loading.pop(page)
                self.issued_load_destinations.discard(destination.block_id)
                self.host.refresh(page)

    def reset_loads(self) -> None:
        if self.v8 is not None:
            self.v8._bump_prefix()
        for request_id in tuple(self._request_loads):
            self.release_load(request_id)
        self.batch_load_destinations.clear()
        self._planned_load_edges.clear()
        self._exclusive_load_edges.clear()
        self._load_programs.clear()
        self._pending_exclusive_loads.clear()

    def has_loading_blocks(self, blocks: Iterable[KVCacheBlock]) -> bool:
        return bool(self._loading) and any(self.host.by_id.get(block.block_id) in self._loading for block in blocks)

    def submit_batch_loads(self, gpu_ids: list[int]) -> None:
        if self.share_issued_loads and gpu_ids:
            if self.v8 is not None:
                self.v8.revision += 1
                self.v8._bump_prefix()
            self.issued_load_destinations.update(self.batch_load_destinations.intersection(gpu_ids))

    def shares_load_destination(self, block_id: int) -> bool:
        return block_id in self.batch_load_destinations or block_id in self.issued_load_destinations

    def waits_for_load(self, device: list[KVCacheBlock], host: list[KVCacheBlock]) -> bool:
        return bool(self._loading) and (
            any(
                block.block_id not in self.device.by_id
                and block.block_id not in self.issued_load_destinations
                and not (self.v8 is not None and block.block_id in self.batch_load_destinations)
                for block in device
            )
            or self.has_loading_blocks(host)
        )

    def request_match(
        self,
        request,
        *,
        mark_load: bool = False,
        include_loading: bool = False,
        include_batch_loading: bool = False,
        include_last_token: bool = False,
        touch: bool = True,
        plan_load: bool = False,
    ) -> tuple[list[KVCacheBlock], list[KVCacheBlock]]:
        if request.skip_reading_prefix_cache:
            return [], []
        max_pages = max(0, (request.num_tokens - int(not include_last_token)) // self.page_size)
        device, host = self.match(
            request.block_hashes[:max_pages],
            mark_load=mark_load,
            include_loading=include_loading,
            include_batch_loading=include_batch_loading,
            touch=touch,
        )
        if plan_load and self.share_batch_loads and host:
            pages = tuple(self.host.by_id[block.block_id] for block in host)
            self._planned_load_edges[request.request_id] = (pages, self._load_edge_ends(pages))
        return device, host

    def remember_hbm_match(self, request: Request, device: list[KVCacheBlock]) -> None:
        """Reuse the scheduler's selected HBM path until residency changes."""
        if not self._loading:
            self._prepared_hbm_matches[request.request_id] = device

    def match_for_native_admission(
        self, request: Request, *, connector: bool = False
    ) -> tuple[list[KVCacheBlock], list[KVCacheBlock]]:
        if self.v8 is not None and (context := self.v8.protection) is not None and context.request is request:
            assert context.match is not None
            return context.match
        # The scheduler asks its cache manager and connector consecutively
        # before either allocates. Only share that read within this pass.
        previous = self._native_match
        self._native_match = None
        if connector and previous is not None and previous[0] is request:
            return previous[1], previous[2]
        prepared = self._prepared_hbm_matches.get(request.request_id)
        if prepared is not None:
            device = prepared
            host: list[KVCacheBlock] = []
            logger.debug_once("MORI native admission reuses the selected HBM prefix")
        else:
            device, host = self.request_match(request, include_batch_loading=self.share_batch_loads, touch=False)
        if self.native_schedule_active and not connector:
            self._native_match = (request, device, host)
        return device, host

    def record_attached_hbm_prefix(self, request_id: str, blocks: Sequence[KVCacheBlock]) -> None:
        # Only accept the exact list produced by the scheduler's resident match.
        if self._prepared_hbm_matches.pop(request_id, None) is blocks:
            self.attached_hbm_prefixes[request_id] = len(blocks)

    def finish_native_schedule(self) -> None:
        self.native_schedule_active = False
        self._prepared_hbm_matches.clear()
        self._planned_load_edges.clear()
        self._native_match = None
        if self.v8 is not None:
            self.v8.last_peek = self.v8.last_match = self.v8.last_touch = None
            if self.batch_load_destinations:
                self.v8.revision += 1
                self.v8._bump_prefix()
        self.batch_load_destinations.clear()

    def match(
        self,
        keys: Iterable[bytes],
        *,
        mark_load: bool = False,
        include_loading: bool = False,
        include_batch_loading: bool = False,
        touch: bool = True,
    ) -> tuple[list[KVCacheBlock], list[KVCacheBlock]]:
        device: list[KVCacheBlock] = []
        host: list[KVCacheBlock] = []
        page = self.root
        accessed = 0
        for key in keys:
            child = page.children.get(key)
            if child is None:
                break
            if not host and child.device:
                device.append(next(iter(child.device.values())))
            elif (
                not host
                and (include_loading or include_batch_loading)
                and (loading := self._loading.get(child)) is not None
                and (include_loading or self.shares_load_destination(loading.block_id))
            ):
                device.append(loading)
            elif child.host:
                host.append(next(iter(child.host.values())))
                if mark_load:
                    child.load_epoch = self.epoch
            else:
                break
            if touch:
                if page is self.root or page.boundary:
                    accessed = next(self.clock)
                child.accessed = accessed
            page = child
        if touch:
            self._finish_touch(page, accessed)
        return device, host

    def touch_prefix(self, keys: Iterable[bytes], depth: int, *, for_lpm: bool = False) -> int:
        """Touch match recency and count device hits without collecting physical blocks.

        LPM also counts in-flight device destinations and marks host hits for
        load-back. Publication sees only resident replicas and updates recency.
        """
        root = page = self.root
        accessed = 0
        on_host = False
        device_pages = 0
        for key in islice(keys, depth):
            child = page.children.get(key)
            if child is None:
                break
            if not on_host and (child.device or for_lpm and child in self._loading):
                device_pages += 1
            elif child.host:
                on_host = True
                if for_lpm:
                    child.load_epoch = self.epoch
            else:
                break
            if page is root or page.boundary:
                accessed = next(self.clock)
            child.accessed = accessed
            page = child
        self._finish_touch(page, accessed)
        return device_pages

    def _finish_touch(self, page: RadixNode, accessed: int) -> None:
        if page is not self.root and not page.boundary:
            # Matching into the middle of a compressed edge touches that
            # entire edge before splitting it, including its unmatched suffix.
            self._touch_edge_suffix(page, accessed)
            page.boundary = True
            page.accessed = next(self.clock)

    @staticmethod
    def _touch_edge_suffix(page: RadixNode, accessed: int) -> None:
        while not page.boundary and len(page.children) == 1:
            page = next(iter(page.children.values()))
            page.accessed = accessed

    def stamp(self, endpoint: KVCacheBlock, program_id: str | ProgramRef | None) -> None:
        page = self.device.by_id.get(endpoint.block_id)
        if page is not None:
            self._stamp(page, program_id)

    def stamp_prefill(self, key: bytes | None, program_id: str | ProgramRef) -> None:
        ref = self.placement.register(program_id)
        if key is None or ref is None:
            return
        endpoint = self.pages[key]
        self._stamp(endpoint, program_id, ref)
        endpoint.stamped_for = ref

    def _stamp(self, page: RadixNode, program_id: str | ProgramRef | None, ref: ProgramRef | None = None) -> None:
        if program_id is None:
            return
        while page.parent is not None:
            # As long as the same program is registered, an already stamped
            # ancestor can only keep its owner or become permanently shared.
            if ref is not None and page.stamped_for is ref:
                break
            if not page.shared and page.program is not program_id and page.program != program_id:
                if self.placement.has_program(page.program):
                    page.shared = True
                else:
                    page.program = program_id
            page = page.parent

    def forget(self, page: RadixNode) -> None:
        # A vLLM cache invalidation can make an orphaned suffix temporarily
        # unreachable. Keep its routes until its final backed page is gone.
        while page.parent is not None and not (page.children or page.device or page.host):
            if self.v8 is not None:
                self.v8.forget(page)
            parent = page.parent
            del parent.children[page.key]
            del self.pages[page.key]
            if parent.host:
                self.host.refresh(parent)
            if not self._discarding_v9 or not parent.device.keys() <= self._discarding_v9:
                self.device.refresh(parent)
            page = parent


class _TierIndex:
    """Pool callbacks and leaf-only victim selection for one memory tier."""

    def __init__(self, tree: HiRadix, pool: MoriBlockPool, *, host: bool):
        self.tree = tree
        self.pool = pool
        self.prefix_epoch = 0
        self.host = host
        self.by_id: dict[int, RadixNode] = {}
        self.unused: OrderedDict[int, None] = OrderedDict()
        self.ready: set[int] = set()
        self.leaves: set[RadixNode] = set()

    def replicas(self, page: RadixNode) -> dict[int, KVCacheBlock]:
        return page.host if self.host else page.device

    def bind(self, page: RadixNode, block: KVCacheBlock) -> None:
        block_id = block.block_id
        if self.by_id.get(block_id) is page:
            return
        existed = bool(page.device or page.host or page.children)
        self.tree._prepared_hbm_matches.clear()
        if block_id in self.by_id:
            self.on_block_removed(block_id)
        if not self.host and not page.device:
            assert page.parent is not None
            page.parent.device_children += 1
            if page.parent in self.leaves:
                self.refresh(page.parent)
        self.by_id[block_id] = page
        self.unused.pop(block_id, None)
        self.replicas(page)[block_id] = block
        if (index := self.tree.v8) is not None:
            index.revision += 1
            if self.host or existed or page.key in index.wait_next_hashes:
                index._bump_prefix()
            if len(self.replicas(page)) == 1:
                index.invalidate_path(page, index.paths)
                if not self.host and page.host_ready:
                    index._sync_host_only(page)
            if block_id in self.ready:
                index.ready(page, 1, self.host)
        # Adding a pinned replica cannot create an eligible leaf. Existing
        # idle replicas keep their leaf status until a topology or ref change.
        if block_id in self.ready:
            self.refresh(page)
        if self.host:
            self.tree.device.refresh(page)
        elif page.host:
            self.tree.host.refresh(page)

    def refresh(self, page: RadixNode) -> None:
        replicas = self.replicas(page)
        if (
            replicas
            and (self.host or not self.tree._discarding_v9 or not replicas.keys() <= self.tree._discarding_v9)
            and (
                not page.children and not page.device and page not in self.tree._loading
                if self.host
                else not page.device_children
            )
            and any(block_id in self.ready for block_id in replicas)
        ):
            self.leaves.add(page)
        else:
            self.leaves.discard(page)
        if (index := self.tree.v8) is None:
            return
        bucket = index.by_node.get(page)
        if self.host:
            is_leaf = bool(page.host_ready) and page in self.leaves
            if is_leaf != page.is_host_leaf:
                if bucket is not None:
                    if is_leaf:
                        bucket.host_leaves[page] = None
                    else:
                        del bucket.host_leaves[page]
                page.is_host_leaf = is_leaf
        elif index.v9 is not None:
            backing = int(bool(page.host_ready)) if page in self.leaves else None
            if backing != page.leaf_backing:
                if bucket is not None:
                    if page.leaf_backing is not None:
                        del bucket.dev_leaves[page.leaf_backing][page]
                    if backing is not None:
                        bucket.dev_leaves[backing][page] = None
                page.leaf_backing = backing

    def discard_released_replicas(self, blocks: list[KVCacheBlock]) -> None:
        """A released second allocation no longer needs its own cache record."""
        redundant = set()
        for block in blocks:
            page = self.by_id.get(block.block_id)
            if page is None or len(page.device) < 2:
                continue
            canonical = next(iter(page.device.values()))
            if canonical is not block and canonical.block_hash == block.block_hash:
                redundant.add(block.block_id)
        if redundant:
            self.pool.evict_blocks(redundant)

    def on_block_ready(self, block_id: int) -> None:
        page = self.by_id.get(block_id)
        if page is not None and block_id not in self.ready and self.tree.v8 is not None:
            self.tree.v8.ready(page, 1, self.host)
        self.ready.add(block_id)
        if page is None:
            self.unused[block_id] = None
        else:
            self._refresh_after_pin_change(page)

    def on_block_pinned(self, block_id: int) -> None:
        if block_id in self.ready and self.tree.v8 is not None:
            if (page := self.by_id.get(block_id)) is not None:
                self.tree.v8.ready(page, -1, self.host)
        self.ready.discard(block_id)
        self.unused.pop(block_id, None)
        if (page := self.by_id.get(block_id)) is not None:
            self._refresh_after_pin_change(page)

    def _refresh_after_pin_change(self, page: RadixNode) -> None:
        if self.host:
            if not (page.children or page.device):
                self.refresh(page)
            self.tree.device.refresh(page)
        elif not page.device_children:
            self.refresh(page)

    def on_block_allocated(self, block_id: int) -> None:
        if block_id in self.unused:
            del self.unused[block_id]
            self.ready.remove(block_id)
            return
        if self.tree.v8 is not None and block_id in self.ready:
            if (page := self.by_id.get(block_id)) is not None:
                self.tree.v8.ready(page, -1, self.host)
        self.ready.discard(block_id)
        self.unused.pop(block_id, None)
        self.on_block_removed(block_id)

    def on_block_removed(self, block_id: int) -> None:
        page = self.by_id.pop(block_id, None)
        if page is None:
            return
        self.tree._prepared_hbm_matches.clear()
        if (index := self.tree.v8) is not None:
            index.revision += 1
            index._bump_prefix()
            if block_id in self.ready:
                index.ready(page, -1, self.host)
        replicas = self.replicas(page)
        del replicas[block_id]
        if index is not None and not replicas:
            index.invalidate_path(page, index.paths)
            if not self.host and page.host_ready:
                index._sync_host_only(page)
        if not self.host:
            # Explicit invalidation can remove even a pinned canonical replica.
            if self.tree.attached_hbm_prefixes and self.pool.blocks[block_id].ref_cnt:
                self.tree.attached_hbm_prefixes.clear()
            if not replicas:
                assert page.parent is not None
                page.parent.device_children -= 1
                if not self.tree._discarding_v9 or not page.parent.device.keys() <= self.tree._discarding_v9:
                    self.refresh(page.parent)
            if page.host:
                self.tree.host.refresh(page)
        else:
            self.tree.device.refresh(page)
        if block_id in self.ready:
            self.unused[block_id] = None
        self.refresh(page)
        self.tree.forget(page)

    def on_cache_reset(self) -> None:
        if (index := self.tree.v8) is not None:
            index.peeks.clear()
            index.matches.clear()
            index.revision += 1
        for block_id in tuple(self.by_id):
            self.on_block_removed(block_id)

    def _priority(self, page: RadixNode, protected: frozenset[int] = frozenset()) -> tuple[int, float, int, int, int]:
        program = page.program
        placement = self.tree.placement
        if page.shared:
            priority: float = 3
        elif self.host:
            priority = _HOST_ORDER[placement.type_for_id(program)]
        else:
            priority = _DEVICE_ORDER[placement.type_for_id(program)]
        typed_host_pass = self.host and placement.has_programs
        return (
            int(typed_host_pass and page.load_epoch == self.tree.epoch),
            priority,
            int(typed_host_pass and page.write_epoch == self.tree.epoch),
            -int(not self.host and self.tree.backed_cold_leaf(page, protected)),
            page.accessed,
        )

    def plan(self, count: int, protected: Iterable[int] = (), *, include_uncached: bool = True) -> list[list[int]]:
        """Plan whole compressed leaves, promoting their parents as they empty."""
        if count <= 0:
            return []
        protected = frozenset(protected)
        fresh: list[int] = []
        if include_uncached:
            for block_id in self.unused:
                if len(fresh) == count:
                    break
                if block_id not in protected:
                    fresh.append(block_id)
        groups = [fresh] if fresh else []
        remaining = count - len(fresh)
        if remaining <= 0:
            return groups

        def collect(edge: list[int]) -> int:
            groups.append(edge)
            return len(edge)

        self.visit_eviction_edges(remaining, protected, collect)
        return groups

    def visit_eviction_edges(
        self,
        count: int,
        protected: frozenset[int],
        visit: Callable[[list[int]], int],
        observe_leaf: Callable[[RadixNode], None] | None = None,
    ) -> None:
        """Promote a parent only after all its children are removed or queued for writeback."""
        if observe_leaf is None:
            heap = [(self._priority(page, protected), page.key, page) for page in self.leaves]
        else:
            heap = []
            for leaf in self.leaves:
                observe_leaf(leaf)
                heap.append((self._priority(leaf, protected), leaf.key, leaf))
        heapify(heap)
        children_left: dict[RadixNode, int] = {}
        while heap and count > 0:
            _, _, leaf = heappop(heap)
            page = leaf
            edge = []
            promote = None
            while page.parent is not None:
                if self.host and page in self.tree._loading:
                    break
                replicas = self.replicas(page)
                ids = [block_id for block_id in replicas if block_id in self.ready and block_id not in protected]
                if not ids:
                    break
                edge.extend(ids)
                if len(ids) != len(replicas):
                    # A duplicate physical allocation may be reclaimed while
                    # a different replica keeps the content node resident.
                    break
                parent = page.parent
                child_count = len(parent.children) if self.host else parent.device_children
                if not self.replicas(parent) or (self.host and parent.device):
                    break
                if (
                    parent.boundary
                    or child_count > 1
                    or parent in children_left
                    or not self.host
                    and self.tree.backed_cold_leaf(page, protected)
                ):
                    children_left.setdefault(parent, child_count)
                    promote = parent
                    break
                page = parent
            if not edge:
                continue
            removed = visit(edge)
            count -= removed
            if promote is not None and removed == len(edge):
                children_left[promote] -= 1
                if children_left[promote] == 0:
                    heappush(heap, (self._priority(promote, protected), promote.key, promote))
                    if observe_leaf is not None:
                        observe_leaf(promote)

    def free_uncached(self) -> int:
        if self.tree.hybrid is not None:
            return self.tree.hybrid.free_uncached(int(self.host))
        return len(self.unused)

    def allocation_ids(self, count: int) -> list[int]:
        if self.pool.hiradix_index is self or self.tree.v8 is not None:
            # Writeback and host eviction retire shared entries before the
            # physical allocator takes only uncached pages in the dense path.
            return list(islice(self.unused, count))
        return list(islice(chain.from_iterable(self.plan(count)), count))
