# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Two-tier HiRadix over native vLLM allocations, owned by the request KV manager."""

from __future__ import annotations

from bisect import insort
from collections import OrderedDict, defaultdict, deque
from dataclasses import dataclass, field, replace
from heapq import heapify, heappop, heappush
from itertools import chain, count, islice
from operator import itemgetter, length_hint
from time import perf_counter_ns, thread_time_ns
from typing import TYPE_CHECKING

from vllm.logger import init_logger

from agentinfer.agentcache.mori.programs import CacheClass, MoriProgramRegistry
from agentinfer.scheduling.clean_joint.v8 import acting_densities
from agentinfer.scheduling.domain import ProgramRef

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from vllm.config import VllmConfig
    from vllm.v1.core.kv_cache_utils import BlockHashWithGroupId, KVCacheBlock
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

    from agentinfer.agentcache.mori.block_pool import MoriBlockPool
    from agentinfer.agentcache.mori.offload import MoriHiCacheController


_DEVICE_ORDER = {CacheClass.INACTIVE: 0, CacheClass.IDLE: 1, CacheClass.BUSY: 2}
_HOST_ORDER = {CacheClass.INACTIVE: 0, CacheClass.BUSY: 2.5, CacheClass.IDLE: 2}
_DEV_QUOTE_KEY = itemgetter(0, 1, 2)
_HOST_QUOTE_KEY = itemgetter(0, 1)
LOAD_BACK_THRESHOLD = 10
V8_RECLAIM_BATCH_PAGES = 256
logger = init_logger("vllm.agentinfer.mori.hiradix")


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
        return self.running_scale or int(not self.native_acting.isdisjoint(self.hot[0]))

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
                deadline = program.acting_since + program.hold_s * (scale + 1) / 2
                heappush(self.expiry[scale], (deadline, spell, ref))
                self._heat(ref, scale, True)

    def retire(self, ref):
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
                tier, density, cb, _, _ = policy.tier_costs(bucket)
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
            tier, density, cb, ch, _ = policy.tier_costs(bucket)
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
            tier, _, _, ch, _ = self.v9.tier_costs(bucket)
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
            return self.v9.retention(bucket, host, backed)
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


class HiRadix:
    """Maintain cached prefix topology independently of the two block pools.

    Paths use vLLM's cumulative page hashes, so cache salt and other native
    namespace inputs remain part of the radix key. Native blocks retain their
    original ownership, reference counting and DMA lifetime.
    """

    v8: _V8Index | None = None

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
                hash_block_size=page_size,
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
        return bool(controller and controller._in_flight_store_gpu_blocks)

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
                rank = owner_priorities[key] = (
                    index._retention(owner, False, backed is not None)
                    if policy is None
                    else policy.retention(owner, False, backed is not None)
                )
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
                            retention, price = policy.retention(bucket, True, False)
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
                        retention, price = policy.retention(bucket, False, bool(backed))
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
                retention, _, cb, _, cold = policy.tier_costs(owner)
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
                            _, _, cb, _, c_cold = policy.tier_costs(owner)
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
        return len(self.unused)

    def allocation_ids(self, count: int) -> list[int]:
        if self.pool.hiradix_index is self or self.tree.v8 is not None:
            # Writeback and host eviction retire shared entries before the
            # physical allocator takes only uncached pages in the dense path.
            return list(islice(self.unused, count))
        return list(islice(chain.from_iterable(self.plan(count)), count))
