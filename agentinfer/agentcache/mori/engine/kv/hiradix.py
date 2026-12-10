# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Two-tier HiRadix over native vLLM allocations, owned by the request KV manager."""

from __future__ import annotations

from collections import OrderedDict, defaultdict
from dataclasses import dataclass, field
from heapq import heapify, heappop, heappush
from itertools import chain, count, islice
from typing import TYPE_CHECKING, Literal

from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec, SlidingWindowSpec

from agentinfer.agentcache.mori.engine.kv.programs import CacheClass, MoriProgramRegistry
from agentinfer.scheduling.domain import ProgramRef
from agentinfer.scheduling.mori.sections import EMPTY_SECTIONS, RetainedSections, SectionBitmap, SectionSet
from agentinfer.scheduling.transitions import ProgramPlacement

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from vllm.config import VllmConfig
    from vllm.v1.core.kv_cache_utils import BlockHashWithGroupId, KVCacheBlock
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

    from agentinfer.agentcache.mori.engine.kv.block_pool import MoriBlockPool
    from agentinfer.agentcache.mori.engine.kv.offload import MoriHiCacheController


_DEVICE_ORDER = {CacheClass.INACTIVE: 0, CacheClass.IDLE: 1, CacheClass.BUSY: 2}
_HOST_ORDER = {CacheClass.INACTIVE: 0, CacheClass.BUSY: 2.5, CacheClass.IDLE: 2}
LOAD_BACK_THRESHOLD = 10
logger = init_logger("vllm.agentinfer.mori.hiradix")


@dataclass(slots=True, eq=False)
class RadixNode:
    """One logical block-page node indexing multi-group GPU and Host replicas."""

    parent: RadixNode | None
    num_groups: int = 1
    children: dict[bytes, RadixNode] = field(default_factory=dict)
    key: bytes = b""
    depth: int = 0
    boundary: bool = False
    program: str | ProgramRef | None = None
    shared: bool = False
    stamped_for: ProgramRef | None = None
    accessed: int = 0
    load_epoch: int = -1
    write_epoch: int = -1
    device_mask: int = 0
    host_mask: int = 0
    device_full_children: int = 0
    host_full_children: int = 0
    device_groups: tuple[dict[int, KVCacheBlock], ...] = field(init=False)
    host_groups: tuple[dict[int, KVCacheBlock], ...] = field(init=False)
    sparse_owners: dict[int, dict[ProgramRef, int]] = field(default_factory=dict)
    section_base: int = -1

    def __post_init__(self) -> None:
        self.device_groups = tuple({} for _ in range(self.num_groups))
        self.host_groups = tuple({} for _ in range(self.num_groups))

    @property
    def device(self) -> dict[int, KVCacheBlock]:
        return self.device_groups[0]

    @property
    def host(self) -> dict[int, KVCacheBlock]:
        return self.host_groups[0]


CheckpointRole = Literal["turn_prompt", "turn_end", "fork"]


@dataclass(slots=True, eq=False)
class HybridCheckpoint:
    """Active executable checkpoint pinning sparse tails (SWA window or Mamba state)."""

    program: ProgramRef
    branch_key: bytes
    tip: RadixNode
    sparse_deps: tuple[tuple[RadixNode, int], ...]
    role: CheckpointRole
    turn_id: str | bytes
    owners: set[ProgramRef] = field(default_factory=set)
    created_at: int = 0


@dataclass(frozen=True, slots=True)
class HybridRestorePlan:
    """Exact per-(group, slot) Host -> GPU placement required to make mixed_cut executable on GPU."""

    target_tokens: int
    target_pages: int
    gpu_rows: tuple[tuple[KVCacheBlock | None, ...], ...]
    gpu_deps: tuple[KVCacheBlock, ...]
    missing_copies: tuple[tuple[int, int, RadixNode, KVCacheBlock], ...]


@dataclass(frozen=True, slots=True)
class HybridLookupResult:
    """Authoritative result of one unified GPU+Host prefix match."""

    hbm_tokens: int
    mixed_tokens: int
    full_hbm_tokens: int
    hbm_blocks: tuple[list[KVCacheBlock], ...]
    restore_plan: HybridRestorePlan | None = None
    pinned_full: tuple[int, ...] = ()
    full_mixed_tokens: int = 0

    @property
    def missing_host_blocks(self) -> int:
        return len(self.restore_plan.missing_copies) if self.restore_plan is not None else 0

    @property
    def divergent(self) -> bool:
        return self.mixed_tokens > self.hbm_tokens and self.full_hbm_tokens >= self.mixed_tokens


class HiRadix:
    """Maintain cached prefix topology independently of the two block pools.

    Paths use vLLM's cumulative page hashes, so cache salt and other native
    namespace inputs remain part of the radix key. Native blocks retain their
    original ownership, reference counting and DMA lifetime.
    """

    def __init__(self, gpu: MoriBlockPool, cpu: MoriBlockPool, page_size: int, *, specs: Sequence = ()):
        self.dense_kv = not specs
        self.specs = tuple(specs)
        self.num_groups = len(self.specs) or 1

        self.full = tuple(g for g, spec in enumerate(self.specs) if isinstance(spec, FullAttentionSpec)) or (0,)
        self._full_groups = frozenset(self.full)
        self._full_mask = 0
        for g in self.full:
            self._full_mask |= 1 << g

        self.swa = {
            g: max(1, cdiv(spec.sliding_window - 1, spec.block_size))
            for g, spec in enumerate(self.specs)
            if isinstance(spec, SlidingWindowSpec)
        }
        swa_by_window = defaultdict(list)
        for g, window in self.swa.items():
            swa_by_window[window].append(g)
        self._swa_by_window = tuple((window, tuple(groups)) for window, groups in swa_by_window.items())
        self._swa_masks = tuple((window, sum(1 << group for group in groups)) for window, groups in self._swa_by_window)
        self._swa_window, self._swa_mask = self._swa_masks[0] if len(self._swa_masks) == 1 else (0, 0)
        self.mamba = tuple(g for g, spec in enumerate(self.specs) if isinstance(spec, MambaSpec))
        self.sparse_groups = frozenset(self.swa.keys()) | frozenset(self.mamba)
        self._mamba_mask = 0
        for g in self.mamba:
            self._mamba_mask |= 1 << g

        self.placement = MoriProgramRegistry()
        self.cache_controller: MoriHiCacheController | None = None
        self.page_size = page_size
        self.epoch = 0
        self.clock = count()
        self.root = RadixNode(None, self.num_groups)
        self.pages: dict[bytes, RadixNode] = {}
        self.device = _TierIndex(self, gpu, host=False)
        self.host = _TierIndex(self, cpu, host=True)
        self._loading_pairs: dict[tuple[RadixNode, int], KVCacheBlock] = {}
        self._loading: dict[RadixNode, KVCacheBlock] = {}
        self._request_loads: dict[str, list[RadixNode]] = {}
        self._planned_load_edges: dict[str, tuple[tuple[RadixNode, ...], tuple[int, ...]]] = {}
        self._exclusive_load_edges: dict[str, tuple[int, ...]] = {}
        self._pending_exclusive_loads: dict[int, BlockHashWithGroupId] = {}
        self.share_batch_loads = False
        self.share_issued_loads = False
        self.batch_load_destinations: set[int] = set()
        self.issued_load_destinations: set[int] = set()
        self.prefill_host_sources: frozenset[int] = frozenset()
        self.native_schedule_active = False
        self.forced_cold_programs: set[ProgramRef] = set()
        self._prepared_hbm_matches: dict[str, list[KVCacheBlock]] = {}
        # Canonical HBM hits already pinned in the native request block table.
        self.attached_hbm_prefixes: dict[str, int] = {}
        self._native_match: tuple[Request, list[KVCacheBlock], list[KVCacheBlock]] | None = None
        self.active_checkpoints: dict[ProgramRef, dict[bytes, HybridCheckpoint]] = defaultdict(dict)
        self._removed_group_pairs: set[tuple[RadixNode, int]] | None = None
        self._fork_checkpoints: dict[RadixNode, HybridCheckpoint] = {}
        self._forks_by_program: dict[ProgramRef, set[HybridCheckpoint]] = defaultdict(set)
        self._checkpoint_turns: dict[ProgramRef, dict[str | bytes, dict[bytes, CheckpointRole]]] = defaultdict(dict)
        self._branch_turns: dict[ProgramRef, dict[tuple[int, bytes], tuple[str | bytes, ...]]] = defaultdict(dict)
        self._section_ids = count(0, self.num_groups)
        self._full_owners: dict[RadixNode, dict[ProgramRef, int]] = {}
        self._retained: dict[ProgramRef, RetainedSections] = {}
        self._idle_sparse = SectionBitmap()
        self._tips_by_node: dict[RadixNode, list[HybridCheckpoint]] = defaultdict(list)
        self._deps_by_node_group: dict[tuple[RadixNode, int], list[HybridCheckpoint]] = defaultdict(list)

    @classmethod
    def with_controller(
        cls,
        gpu: MoriBlockPool,
        page_size: int,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        cpu_capacity_per_rank: int,
        *,
        dense: bool = True,
    ) -> HiRadix:
        """Create the CPU controller and share its single physical pool."""
        from agentinfer.agentcache.mori.engine.kv.offload import MoriHiCacheController
        from agentinfer.agentcache.mori.engine.vllm_compat import mori_block_pool_constructor

        with mori_block_pool_constructor():
            controller = MoriHiCacheController(
                vllm_config,
                kv_cache_config,
                cpu_capacity_per_rank,
                scheduler_block_size=page_size,
                hash_block_size=page_size,
            )
        controller.bind_gpu_block_pool(gpu)
        specs = () if dense else tuple(group.kv_cache_spec for group in kv_cache_config.kv_cache_groups)
        tree = cls(gpu, controller.cpu_block_pool, page_size, specs=specs)
        tree.cache_controller = controller
        controller.bind_tree(tree)
        return tree

    def close_transfers(self) -> None:
        controller = self.cache_controller
        if controller is not None:
            if not self.dense_kv:
                controller.drain_inline_writebacks()
            controller.inline_eviction_writeback = None
            controller.inline_retired_writeback = None
            controller.inline_writeback_fence = None
            controller.publish_batch_load = None
            controller.unbind_tree(self)
        self.reset_loads()
        self._loading_pairs.clear()

    def has_inline_writeback(self) -> bool:
        return self.cache_controller is not None and self.cache_controller.inline_eviction_writeback is not None

    def evictions_pending(self) -> bool:
        return self.cache_controller is not None and self.cache_controller.has_pending_evictions()

    def eviction_blocks_pending(self, blocks: tuple[int, ...]) -> bool:
        return self.cache_controller is not None and self.cache_controller.eviction_blocks_pending(blocks)

    def release_unused_hits(self) -> None:
        if self.cache_controller is not None:
            self.cache_controller.release_unused_hits()

    def stage_evictions(
        self,
        count: int,
        protected: frozenset[int] = frozenset(),
        *,
        reserved_hbm: int = 0,
        protected_host: frozenset[int] = frozenset(),
    ) -> tuple[int, ...] | None:
        if not self.dense_kv:
            return self._stage_group_evictions(
                count, protected, reserved_hbm, protected_host | self.prefill_host_sources
            )
        """Demote whole device leaves, recycling host-only leaves as needed."""
        free_before = self.device.free_uncached()
        if count + reserved_hbm <= free_before:
            return ()
        controller = self.cache_controller
        assert controller is not None
        protected_host |= self.prefill_host_sources
        pending = []
        first_store = controller.writeback_queue_position()
        retired = controller.inline_retired_writeback is not None
        loading = {block.block_id for block in self._loading.values()} if retired else set()

        def demote(group: list[int]) -> int:
            nonlocal retired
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
            pending.extend(staged)
            return len(group) - len(skipped)

        self.device.visit_eviction_edges(count, protected, demote)
        if pending and controller.flush_inline_writeback(first_store, pending, retired=retired):
            pending.clear()
        return tuple(pending) if pending or self.device.free_uncached() >= count + reserved_hbm else None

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
                pool.evict_blocks({block_id})
            else:
                skip.add(block_id)
        if skip and by_page and not destinations:
            logger.info_once("MORI keeps an HBM edge because its writeback could not reserve enough Host pages")
        return staged, skip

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

    def _reserve_host_pages(
        self, count: int, protected: frozenset[int], *, protected_other: frozenset[int] = frozenset()
    ) -> list[KVCacheBlock]:
        if not self.dense_kv:
            if count == 0:
                return []
            host = self.host
            pool = host.pool
            if count >= pool.num_gpu_blocks:
                return []
            assert self.cache_controller is not None
            pinned = [pool.blocks[bid] for bid in protected if bid in host.ready]
            if pinned:
                pool.touch(pinned)
            try:
                need = count - host.free_reclaimable()
                if need > 0:
                    segments = host.plan(need, protected, include_uncached=False)
                    if sum(map(len, segments)) < need:
                        return []
                    for segment in segments:
                        self._destroy_group_segment(host, segment, protected_other)
                return self.cache_controller.reserve_host_pages(count)
            finally:
                if pinned:
                    pool.free_blocks(pinned)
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
        if not self.dense_kv:
            self._retire_group_sources(gpu_ids)
            return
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
        group_id: int = 0,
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
            page = RadixNode(
                parent, self.num_groups, key=key, depth=parent.depth + 1, program=program_id, accessed=next(self.clock)
            )
            self.pages[key] = page
            parent.children[key] = page
            self.host.refresh(parent)
            if not self.dense_kv and len(parent.children) == 2:
                for checkpoint in tuple(self._tips_by_node.get(parent, ())):
                    self._promote_fork(checkpoint)
        elif page.parent is not parent:
            raise RuntimeError("MORI page hash has incompatible radix parents")
        self.device.bind(page, block, group_id=group_id)

    def backup(self, gpu_id: int, cpu_block: KVCacheBlock) -> None:
        page = self.device.by_id.get(gpu_id)
        if page is not None:
            group_id = 0 if self.dense_kv else self.device.pool.group_id[gpu_id]
            self.host.bind(page, cpu_block, group_id=group_id)

    @staticmethod
    def _load_edge_ends(pages: tuple[RadixNode, ...]) -> tuple[int, ...]:
        return tuple(i for i, page in enumerate(pages, 1) if page.boundary or i == len(pages))

    def reserve_load(self, request_id: str, gpu_ids: list[int], cpu_ids: list[int]) -> None:
        """Project the actual native H2D destinations into scheduling decisions."""
        assert request_id not in self._request_loads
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
        if not self.placement.has_programs:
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
        edges = self._exclusive_load_edges.get(request_id)
        if not edges:
            return
        # A gap invalidates the rest of the radix prefix.
        valid = len(gpu_ids)
        if invalid:
            valid = next((i for i, block in enumerate(gpu_ids) if block in invalid), valid)
        pool = self.host.pool
        for block_id in self._host_blocks_to_release(cpu_ids, edges, valid):
            if (block_hash := pool.blocks[block_id].block_hash) is not None:
                copies[block_id] = block_hash

    def discard_load_intent(self, request_id: str) -> None:
        self._exclusive_load_edges.pop(request_id, None)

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
            self._prepared_hbm_matches.clear()
            for page in reservation:
                destination = self._loading.pop(page)
                self.issued_load_destinations.discard(destination.block_id)
                self.host.refresh(page)

    def reset_loads(self) -> None:
        for request_id in tuple(self._request_loads):
            self.release_load(request_id)
        self.batch_load_destinations.clear()
        self._planned_load_edges.clear()
        self._exclusive_load_edges.clear()
        self._pending_exclusive_loads.clear()

    def has_loading_blocks(self, blocks: Iterable[KVCacheBlock]) -> bool:
        return bool(self._loading) and any(self.host.by_id.get(block.block_id) in self._loading for block in blocks)

    def submit_batch_loads(self, gpu_ids: list[int]) -> None:
        if self.share_issued_loads and gpu_ids:
            self.issued_load_destinations.update(self.batch_load_destinations.intersection(gpu_ids))

    def shares_load_destination(self, block_id: int) -> bool:
        return block_id in self.batch_load_destinations or block_id in self.issued_load_destinations

    def waits_for_load(self, device: list[KVCacheBlock], host: list[KVCacheBlock]) -> bool:
        return bool(self._loading) and (
            any(
                block.block_id not in self.device.by_id and block.block_id not in self.issued_load_destinations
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
        if not self.dense_kv:
            return self._touch_group_prefix(keys, depth)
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
        while page.parent is not None and not (
            page.children or page.device_mask or page.host_mask or page.sparse_owners
        ):
            parent = page.parent
            # Invalidating multiple checkpoints can reach the same dead tip
            # or ancestor again after an earlier checkpoint detached it.
            if parent.children.get(page.key) is not page:
                return
            del parent.children[page.key]
            del self.pages[page.key]
            self.host.refresh(parent)
            self.device.refresh(parent)
            page = parent

    def _mask_has_all(self, mask: int, wanted_mask: int) -> bool:
        return (mask & wanted_mask) == wanted_mask

    def extend_path(self, hashes: Sequence[bytes]) -> list[RadixNode]:
        parent = self.root
        nodes = []
        for i, key in enumerate(hashes):
            page = parent.children.get(key)
            if page is None:
                if (existing := self.pages.get(key)) is not None:
                    if existing.parent is not parent:
                        raise RuntimeError("Hybrid KV page hash has incompatible radix parents")
                    page = existing
                else:
                    if parent.children and parent is not self.root and not parent.boundary:
                        self._touch_edge_suffix(parent, next(self.clock))
                        parent.boundary = True
                        parent.accessed = next(self.clock)
                    page = RadixNode(parent, self.num_groups, key=key, depth=i + 1, accessed=next(self.clock))
                    self.pages[key] = page
                    parent.children[key] = page
                    self.host.refresh(parent)
                    if len(parent.children) == 2:
                        for checkpoint in tuple(self._tips_by_node.get(parent, ())):
                            self._promote_fork(checkpoint)
            nodes.append(page)
            parent = page
        return nodes

    def _collect_sparse_deps(self, tip: RadixNode) -> tuple[tuple[RadixNode, int], ...]:
        deps: list[tuple[RadixNode, int]] = []
        for window, groups in self._swa_by_window:
            node = tip
            remaining = min(tip.depth, window)
            while node is not self.root and remaining > 0:
                for g in groups:
                    deps.append((node, g))
                node = node.parent
                remaining -= 1
        for g in self.mamba:
            if tip is not self.root:
                deps.append((tip, g))
        return tuple(deps)

    def _refresh_sparse_node(self, node: RadixNode, group_id: int) -> None:
        self.device.refresh_sparse(node, group_id)
        self.host.refresh_sparse(node, group_id)

    def _section_id(self, node: RadixNode, group: int) -> int:
        if node.section_base < 0:
            node.section_base = next(self._section_ids)
        return node.section_base + group

    def _track_full_path(self, tip: RadixNode, ref: ProgramRef, add: bool) -> None:
        """Propagate only across nodes entering or leaving this Program's union."""
        facts = self._retained[ref]
        node = tip
        while node is not self.root:
            owners = self._full_owners.setdefault(node, {})
            refs = owners.get(ref, 0) + (1 if add else -1)
            if refs:
                owners[ref] = refs
                if not add or refs > 1:
                    break
            else:
                del owners[ref]
                if not owners:
                    del self._full_owners[node]
            for group in self.full:
                facts.host.set(self._section_id(node, group), add)
                for bid in node.device_groups[group]:
                    facts.full.set(bid, add)
            node = node.parent

    def _track_gpu_replica(self, node: RadixNode, group: int, bid: int, present: bool) -> None:
        if group in self._full_groups:
            for ref in self._full_owners.get(node, ()):
                self._retained[ref].full.set(bid, present)
        else:
            for ref in node.sparse_owners.get(group, ()):
                self._retained[ref].sparse.set(bid, present)
            self._idle_sparse.set(bid, present and bid in self.device.ready)

    def _add_checkpoint_owner(self, checkpoint: HybridCheckpoint, ref: ProgramRef) -> None:
        if ref in checkpoint.owners:
            return
        checkpoint.owners.add(ref)
        if ref not in self._retained:
            self._retained[ref] = RetainedSections.empty()
        self._retained[ref].checkpoints += 1
        self._track_full_path(checkpoint.tip, ref, True)
        if checkpoint.role == "fork":
            self._forks_by_program[ref].add(checkpoint)
        for node, group in checkpoint.sparse_deps:
            owners = node.sparse_owners.setdefault(group, {})
            refs = owners.get(ref, 0)
            owners[ref] = refs + 1
            if not refs:
                self._retained[ref].host.set(self._section_id(node, group), True)
                for bid in node.device_groups[group]:
                    self._retained[ref].sparse.set(bid, True)
            self._refresh_sparse_node(node, group)

    def _drop_checkpoint_owner(self, checkpoint: HybridCheckpoint, ref: ProgramRef) -> None:
        checkpoint.owners.remove(ref)
        self._track_full_path(checkpoint.tip, ref, False)
        if checkpoint in self._forks_by_program.get(ref, ()):
            forks = self._forks_by_program[ref]
            forks.remove(checkpoint)
            if not forks:
                del self._forks_by_program[ref]
        for node, group in checkpoint.sparse_deps:
            owners = node.sparse_owners[group]
            if owners[ref] > 1:
                owners[ref] -= 1
            else:
                del owners[ref]
                self._retained[ref].host.set(self._section_id(node, group), False)
                for bid in node.device_groups[group]:
                    self._retained[ref].sparse.set(bid, False)
                if not owners:
                    del node.sparse_owners[group]
            self._refresh_sparse_node(node, group)
        self._retained[ref].checkpoints -= 1
        if self._retained[ref].checkpoints == 0:
            del self._retained[ref]

    def _acquire_checkpoint(self, checkpoint: HybridCheckpoint) -> None:
        checkpoint.created_at = next(self.clock)
        self._tips_by_node[checkpoint.tip].append(checkpoint)
        for pair in checkpoint.sparse_deps:
            self._deps_by_node_group[pair].append(checkpoint)
        self._add_checkpoint_owner(checkpoint, checkpoint.program)

    def _release_checkpoint(self, checkpoint: HybridCheckpoint) -> None:
        tip = checkpoint.tip
        tips = self._tips_by_node[tip]
        tips.remove(checkpoint)
        if not tips:
            del self._tips_by_node[tip]
        if self._fork_checkpoints.get(tip) is checkpoint:
            del self._fork_checkpoints[tip]
        for pair in checkpoint.sparse_deps:
            dependents = self._deps_by_node_group[pair]
            dependents.remove(checkpoint)
            if not dependents:
                del self._deps_by_node_group[pair]
        for ref in tuple(checkpoint.owners):
            self._drop_checkpoint_owner(checkpoint, ref)

    def _promote_fork(self, checkpoint: HybridCheckpoint) -> None:
        tip = checkpoint.tip
        if (fork := self._fork_checkpoints.get(tip)) is None:
            self._fork_checkpoints[tip] = checkpoint
            checkpoint.role = "fork"
            for ref in checkpoint.owners:
                self._forks_by_program[ref].add(checkpoint)
            fork = checkpoint
        for previous in tuple(self._tips_by_node[tip]):
            if previous is fork:
                continue
            for ref in previous.owners:
                self._add_checkpoint_owner(fork, ref)
                cuts = self.active_checkpoints.get(ref, {})
                if cuts.get(tip.key) is previous:
                    cuts[tip.key] = fork
            self._release_checkpoint(previous)

    def _discard_turn_checkpoint(self, ref: ProgramRef, key: bytes) -> None:
        cuts = self.active_checkpoints[ref]
        cp = cuts.pop(key)
        if not cuts:
            del self.active_checkpoints[ref]
        if self._fork_checkpoints.get(cp.tip) is not cp:
            self._release_checkpoint(cp)

    def _invalidate_checkpoints(self, pairs: Iterable[tuple[RadixNode, int]]) -> None:
        """Detach checkpoints once after validating the final tier masks."""
        if not self._tips_by_node:
            return
        checkpoints: set[HybridCheckpoint] = set()
        visited: set[RadixNode] = set()
        for page, group in pairs:
            if (page.device_mask | page.host_mask) & (1 << group):
                continue
            if group in self.sparse_groups:
                checkpoints.update(self._deps_by_node_group.get((page, group), ()))
                continue
            stack = [page]
            while stack:
                node = stack.pop()
                if node not in visited:
                    visited.add(node)
                    checkpoints.update(self._tips_by_node.get(node, ()))
                    stack.extend(node.children.values())
        for cp in checkpoints:
            for ref in cp.owners:
                cuts = self.active_checkpoints.get(ref, {})
                if cuts.get(cp.tip.key) is cp:
                    del cuts[cp.tip.key]
                    if not cuts:
                        del self.active_checkpoints[ref]
            self._release_checkpoint(cp)
        for cp in checkpoints:
            self.forget(cp.tip)

    def stamp_checkpoint(
        self,
        program_id: str | ProgramRef | None,
        hashes: Sequence[bytes],
        cut_tokens: int,
        *,
        role: CheckpointRole = "turn_end",
        turn_id: str | bytes | None = None,
    ) -> bool:
        """Acquire a confirmed executable cut, reusing the Program's existing node pin."""
        cut_pages = min(len(hashes), max(0, cut_tokens) // self.page_size)
        if program_id is None or cut_pages <= 0:
            return False
        if (ref := self.placement.register(program_id)) is None:
            return False
        tip = self.pages.get(hashes[cut_pages - 1])
        if tip is None or tip.depth != cut_pages:
            return False
        cuts = self.active_checkpoints.get(ref, {})
        checkpoint = cuts.get(tip.key)
        if checkpoint is None:
            deps = self._collect_sparse_deps(tip)
            if any(not ((node.device_mask | node.host_mask) & (1 << group)) for node, group in deps):
                return False
            node = tip
            while node is not self.root and node not in self._full_owners:
                if ((node.device_mask | node.host_mask) & self._full_mask) != self._full_mask:
                    return False
                node = node.parent
            existing_fork = self._fork_checkpoints.get(tip)
            if existing_fork is not None:
                checkpoint = existing_fork
                self._add_checkpoint_owner(checkpoint, ref)
            else:
                checkpoint = HybridCheckpoint(ref, tip.key, tip, deps, role, turn_id or tip.key)
                self._acquire_checkpoint(checkpoint)

        if role == "fork":
            self._promote_fork(checkpoint)
            fork = self._fork_checkpoints[tip]
            if isinstance(tip.program, ProgramRef) and self.placement.has_program(tip.program):
                self._add_checkpoint_owner(fork, tip.program)
        else:
            self.active_checkpoints[ref][tip.key] = checkpoint
            self._checkpoint_turns[ref].setdefault(turn_id or tip.key, {})[tip.key] = role
            if checkpoint.role != "fork":
                checkpoint.turn_id = turn_id or tip.key
                checkpoint.role = role
            if len(tip.children) > 1 or len(self._tips_by_node[tip]) > 1:
                self._promote_fork(checkpoint)
            if turn_id is None:
                self.finish_checkpoint_turn(ref, hashes, cut_tokens, tip.key)
        self._stamp(tip, program_id, ref)
        tip.stamped_for = ref
        self.device.refresh(tip)
        self.host.refresh(tip)
        return True

    def finish_checkpoint_turn(
        self, ref: ProgramRef, hashes: Sequence[bytes], confirmed: int, turn_id: str | bytes
    ) -> None:
        """Rotate the matching branch only after the new turn's cuts are acquired."""
        depth = min(len(hashes), max(0, confirmed) // self.page_size)
        if depth == 0:
            self.cancel_checkpoint_turn(ref, turn_id)
            return
        branches = self._branch_turns[ref]
        turns = self._checkpoint_turns[ref]

        def turn_tip(turn, role):
            return max(
                (
                    (cp.tip.depth, key)
                    for key, kind in turns.get(turn, {}).items()
                    if kind == role and (cp := self.active_checkpoints[ref].get(key)) is not None
                ),
                default=None,
            )

        current = turn_tip(turn_id, "turn_prompt") or (depth, hashes[depth - 1])
        old_ids = {item for history in branches.values() for item in history}
        matching = []
        for anchor, history in branches.items():
            for position, turn in enumerate(history):
                prompt = anchor if position == len(history) - 1 else turn_tip(turn, "turn_prompt")
                end = turn_tip(turn, "turn_end")
                for cut in (prompt, end):
                    if cut is not None and cut[0] <= depth and hashes[cut[0] - 1] == cut[1]:
                        matching.append((cut, anchor, position))
        prior = ()
        if matching:
            _, anchor, position = max(matching)
            history = branches[anchor]
            prior = history[: position + 1]
            if position == len(history) - 1:
                del branches[anchor]
        branches[current] = (*[item for item in prior if item != turn_id][-1:], turn_id)
        turns.setdefault(turn_id, {})
        live_ids = {item for history in branches.values() for item in history}
        self._prune_checkpoint_turns(ref, old_ids - live_ids)

    def _prune_checkpoint_turns(
        self, ref: ProgramRef, retired: set[str | bytes], *, promote_forks: bool = True
    ) -> None:
        if not retired:
            return
        turns = self._checkpoint_turns.get(ref, {})
        obsolete = {key for turn in retired for key in turns.pop(turn, {})}
        for turn, sections in turns.items():
            for key, role in sections.items():
                if key in obsolete and (cp := self.active_checkpoints.get(ref, {}).get(key)) is not None:
                    if cp.role != "fork":
                        cp.turn_id = turn
                        cp.role = role
        retained = {key for sections in turns.values() for key in sections}
        for key in obsolete - retained:
            cp = self.active_checkpoints.get(ref, {}).get(key)
            if cp is None:
                continue
            if promote_forks and (len(cp.tip.children) > 1 or cp.tip.shared or len(self._tips_by_node[cp.tip]) > 1):
                self._promote_fork(cp)
            self._discard_turn_checkpoint(ref, key)

    def cancel_checkpoint_turn(self, ref: ProgramRef, turn_id: str | bytes) -> None:
        if not any(turn_id in history for history in self._branch_turns.get(ref, {}).values()):
            self._prune_checkpoint_turns(ref, {turn_id}, promote_forks=False)

    def program_checkpoints(self, ref: ProgramRef) -> set[HybridCheckpoint]:
        return set(self.active_checkpoints.get(ref, {}).values()) | self._forks_by_program.get(ref, set())

    def retained_full_sections(self, ref: ProgramRef) -> SectionSet:
        """Return cached physical Full membership for retained cuts."""
        facts = self._retained.get(ref)
        return facts.full.snapshot() if facts is not None else EMPTY_SECTIONS

    def retained_sections(self, ref: ProgramRef, *, acting: bool) -> tuple[SectionSet, SectionSet]:
        facts = self._retained.get(ref)
        if facts is None:
            return EMPTY_SECTIONS, EMPTY_SECTIONS
        sparse = facts.sparse.snapshot()
        if not acting:
            # Referenced sparse slots already belong to a native working set.
            sparse = sparse.intersection(self._idle_sparse.snapshot())
        return facts.host.snapshot(), sparse

    def update_program_checkpoints(
        self, program: ProgramRef, placement: ProgramPlacement, *, force_cold: bool = False
    ) -> None:
        if force_cold:
            self.release_program_checkpoints(program)
        else:
            self.refresh_program_checkpoints(program)

    def refresh_program_checkpoints(self, program: ProgramRef) -> None:
        for cp in self.program_checkpoints(program):
            for node, g in cp.sparse_deps:
                self._refresh_sparse_node(node, g)
            self.device.refresh(cp.tip)
            self.host.refresh(cp.tip)

    def release_program_checkpoints(self, program: ProgramRef) -> None:
        self.drop_checkpoint_history(program)
        checkpoints = self.program_checkpoints(program)
        self.active_checkpoints.pop(program, None)
        for cp in checkpoints:
            if len(cp.owners) > 1:
                self._drop_checkpoint_owner(cp, program)
            else:
                self._release_checkpoint(cp)

    def drop_checkpoint_history(self, program: ProgramRef) -> None:
        """Drop rotation history for a retired generation with reusable replicas."""
        self._checkpoint_turns.pop(program, None)
        self._branch_turns.pop(program, None)

    def lookup_executable(
        self,
        request: Request,
        max_tokens: int | None = None,
        *,
        touch: bool = False,
        mark_load: bool = False,
        include_blocks: bool = True,
        build_restore: bool = True,
    ) -> HybridLookupResult:
        """Read-only (by default) unified lookup across GPU and Host tiers."""
        if request.skip_reading_prefix_cache or not request.block_hashes:
            empty = tuple([] for _ in range(self.num_groups)) if include_blocks else ()
            return HybridLookupResult(0, 0, 0, empty, None)
        limit_tokens = request.num_tokens - 1
        if max_tokens is not None:
            limit_tokens = min(limit_tokens, max_tokens)
        limit = min(len(request.block_hashes), max(0, limit_tokens) // self.page_size)
        if limit <= 0:
            empty = tuple([] for _ in range(self.num_groups)) if include_blocks else ()
            return HybridLookupResult(0, 0, 0, empty, None)

        nodes: list[RadixNode] = []
        parent = self.root
        full_mask, mamba_mask = self._full_mask, self._mamba_mask
        swa_window, swa_mask = self._swa_window, self._swa_mask
        windows = self._swa_masks if not swa_window else ()
        last_hbm_gap = last_mixed_gap = 0
        hbm_gaps = [0] * len(windows)
        mixed_gaps = [0] * len(windows)
        full_hbm = full_mixed = hbm = mixed = 0
        local_open = True
        for depth, key in enumerate(islice(request.block_hashes, limit), 1):
            node = parent.children.get(key)
            if node is None:
                break
            local = node.device_mask
            combined = local | node.host_mask
            if combined & full_mask != full_mask:
                break
            nodes.append(node)
            parent = node
            full_mixed = depth
            local_open = local_open and local & full_mask == full_mask
            if local_open:
                full_hbm = depth
            if swa_window:
                if combined & swa_mask != swa_mask:
                    last_mixed_gap = depth
                if local & swa_mask != swa_mask:
                    last_hbm_gap = depth
                mixed_ready = last_mixed_gap == 0 or depth - last_mixed_gap >= swa_window
                hbm_ready = last_hbm_gap == 0 or depth - last_hbm_gap >= swa_window
            else:
                mixed_ready = combined & mamba_mask == mamba_mask
                hbm_ready = local & mamba_mask == mamba_mask
                for index, (window, mask) in enumerate(windows):
                    if combined & mask != mask:
                        mixed_gaps[index] = depth
                    if local & mask != mask:
                        hbm_gaps[index] = depth
                    mixed_ready &= mixed_gaps[index] == 0 or depth - mixed_gaps[index] >= window
                    hbm_ready &= hbm_gaps[index] == 0 or depth - hbm_gaps[index] >= window
            if mixed_ready:
                mixed = depth
            if local_open and hbm_ready:
                hbm = depth

        null_blk = self.device.pool.null_block
        full_groups = self._full_groups
        pinned_full: list[int] = [0] * self.num_groups
        hbm_blocks: list[list[KVCacheBlock]] = []
        if include_blocks:
            for g in range(self.num_groups):
                if hbm == 0:
                    hbm_blocks.append([])
                elif g in full_groups:
                    row = [next(iter(nodes[i].device_groups[g].values())) for i in range(hbm)]
                    pinned_full[g] = sum(blk.ref_cnt > 0 for blk in row)
                    hbm_blocks.append(row)
                elif g in self.swa:
                    win = self.swa[g]
                    skipped = max(0, hbm - win)
                    row = [null_blk] * skipped
                    row.extend(next(iter(nodes[i].device_groups[g].values())) for i in range(skipped, hbm))
                    hbm_blocks.append(row)
                else:
                    row = [null_blk] * (hbm - 1)
                    row.append(next(iter(nodes[hbm - 1].device_groups[g].values())))
                    hbm_blocks.append(row)
        elif hbm > 0:
            for g in self.full:
                pinned_full[g] = sum(next(iter(nodes[i].device_groups[g].values())).ref_cnt > 0 for i in range(hbm))

        if touch and hbm > 0:
            self.touch_prefix(request.block_hashes, hbm)

        restore_plan: HybridRestorePlan | None = None
        if build_restore and mixed > hbm:
            gpu_deps_seen: set[int] = set()
            gpu_deps: list[KVCacheBlock] = []
            gpu_rows: list[tuple[KVCacheBlock | None, ...]] = []
            missing: list[tuple[int, int, RadixNode, KVCacheBlock]] = []
            for g in range(self.num_groups):
                if g in full_groups:
                    skip = 0
                    indices = range(0, mixed)
                elif g in self.swa:
                    skip = max(0, mixed - self.swa[g])
                    indices = range(skip, mixed)
                else:
                    skip = max(0, mixed - 1)
                    indices = (mixed - 1,)
                row: list[KVCacheBlock | None] = [null_blk] * skip
                for idx in indices:
                    node = nodes[idx]
                    if node.device_groups[g]:
                        blk = next(iter(node.device_groups[g].values()))
                        row.append(blk)
                        if blk.block_id not in gpu_deps_seen:
                            gpu_deps_seen.add(blk.block_id)
                            gpu_deps.append(blk)
                    elif node.host_groups[g]:
                        cpu_blk = next(iter(node.host_groups[g].values()))
                        row.append(None)
                        missing.append((g, idx, node, cpu_blk))
                        if mark_load:
                            node.load_epoch = self.epoch
                    else:
                        row.append(null_blk)
                gpu_rows.append(tuple(row))
            restore_plan = HybridRestorePlan(
                target_tokens=mixed * self.page_size,
                target_pages=mixed,
                gpu_rows=tuple(gpu_rows),
                gpu_deps=tuple(gpu_deps),
                missing_copies=tuple(missing),
            )

        return HybridLookupResult(
            hbm_tokens=hbm * self.page_size,
            mixed_tokens=mixed * self.page_size,
            full_hbm_tokens=full_hbm * self.page_size,
            full_mixed_tokens=full_mixed * self.page_size,
            hbm_blocks=tuple(hbm_blocks),
            restore_plan=restore_plan,
            pinned_full=tuple(pinned_full) if hbm > 0 else (),
        )

    def _touch_group_prefix(self, keys: Iterable[bytes], depth: int) -> int:
        page = self.root
        accessed = 0
        device_pages = 0
        for key in islice(keys, depth):
            child = page.children.get(key)
            if child is None:
                break
            if (child.device_mask & self._full_mask) == self._full_mask:
                device_pages += 1
            if page is self.root or page.boundary:
                accessed = next(self.clock)
            child.accessed = accessed
            page = child
        self._finish_touch(page, accessed)
        return device_pages

    def has_loading_pair(self, node: RadixNode, group_id: int) -> bool:
        return (node, group_id) in self._loading_pairs

    def reserve_load_pairs(
        self,
        pairs: Sequence[tuple[RadixNode, int, int, int]],
    ) -> None:
        """Register loading (node, group, gpu_id, cpu_id) destinations in flight."""
        for node, group_id, gpu_id, _cpu_id in pairs:
            dest = self.device.pool.blocks[gpu_id]
            self._loading_pairs[(node, group_id)] = dest
            self.host.refresh(node)

    def release_load_pairs(self, pairs: Sequence[tuple[RadixNode, int]]) -> None:
        for node, group_id in pairs:
            self._loading_pairs.pop((node, group_id), None)
            self.host.refresh(node)

    def _evict_device_victims(self, victims: set[int]) -> set[int]:
        """Retire Full replicas from leaves toward the root."""
        pool = self.device.pool
        full = []
        sparse = set()
        for bid in victims:
            bound = self.device.binding(bid)
            assert bound is not None
            page, gid = bound
            if gid in self._full_groups:
                full.append((page, gid, bid))
            else:
                sparse.add(bid)
        if sparse:
            pool.evict_blocks(sparse)
        skipped = set()
        for page, gid, bid in sorted(full, key=lambda item: (-item[0].depth, item[2])):
            if len(page.device_groups[gid]) == 1 and page.device_full_children:
                skipped.add(bid)
            else:
                pool.evict_blocks({bid})
        return skipped

    def _is_cold_replica(self, page: RadixNode, group_id: int) -> bool:
        if group_id in self.sparse_groups:
            owners = page.sparse_owners.get(group_id)
            if not owners:
                return True
            return all(
                p in self.forced_cold_programs and self.placement.type_for_id(p) is CacheClass.INACTIVE for p in owners
            )
        return (
            not page.shared
            and page.program is not None
            and page.program in self.forced_cold_programs
            and self.placement.type_for_id(page.program) is CacheClass.INACTIVE
        )

    def _retire_group_sources(self, gpu_ids: set[int]) -> None:
        pool = self.device.pool
        retired = {
            bid
            for bid in gpu_ids
            if pool.blocks[bid].ref_cnt == 0
            and not pool.dma_pins[bid]
            and (bound := self.device.binding(bid)) is not None
            and bool(bound[0].host_groups[bound[1]])
        }
        if retired:
            self._evict_device_victims(retired)

    def _destroy_group_segment(
        self,
        tier: _TierIndex,
        victims: Iterable[int],
        protected_other: frozenset[int] = frozenset(),
        protected_local: frozenset[int] = frozenset(),
    ) -> None:
        """Detach a dead cut and remove its exclusive tail from both tiers."""
        selected = {bid for bid in victims if tier.binding(bid) is not None}
        other = self.device if tier.host else self.host
        peer_ids: set[int] = set()
        lost: set[HybridCheckpoint] = set()
        for bid in selected:
            node, group = tier.binding(bid)
            if group in self._full_groups and (
                not other.groups_for_page(node)[group] and tier.groups_for_page(node)[group].keys() <= selected
            ):
                lost.update(self._tips_by_node.get(node, ()))
        for tip in {cp.tip for cp in lost}:
            node = tip
            tail: set[RadixNode] = set()
            while node is not self.root:
                if node is not tip and (node.shared or len(node.children) > 1 or node in self._tips_by_node):
                    break
                own = {bid for group in self.full for bid in tier.groups_for_page(node)[group]}
                peer = {bid for group in self.full for bid in other.groups_for_page(node)[group]}
                # The planner has already cleared descendants in this tier.
                # A live peer, sibling or retained cut is a boundary for cleanup.
                if (
                    len(node.children) > 1
                    or not own <= selected
                    or any(bid in protected_other or bid not in other.ready or other.pool.dma_pins[bid] for bid in peer)
                ):
                    break
                tail.add(node)
                if not tier.host:
                    peer_ids.update(peer)
                node = node.parent
            for cp in self._tips_by_node[tip]:
                for node, group in cp.sparse_deps:
                    if node not in tail or any(owner not in lost for owner in self._deps_by_node_group[node, group]):
                        continue
                    selected.update(
                        bid
                        for bid in tier.groups_for_page(node)[group]
                        if bid in tier.ready and bid not in protected_local and not tier.pool.dma_pins[bid]
                    )
                    # All owners of this sparse section have lost their cut.
                    peer_ids.update(
                        bid
                        for bid in other.groups_for_page(node)[group]
                        if bid in other.ready and bid not in protected_other and not other.pool.dma_pins[bid]
                    )
        # Both pools are owned by this EngineCore. Reconcile once when all
        # validated removals are visible, so no surviving cut sees half a move.
        self._removed_group_pairs = set()
        try:
            tier.pool.evict_blocks(selected)
            if peer_ids:
                other.pool.evict_blocks(peer_ids)
        finally:
            removed = self._removed_group_pairs
            self._removed_group_pairs = None
            self._invalidate_checkpoints(removed)
            for node, _ in removed:
                self.forget(node)

    def _stage_group_evictions(
        self, count: int, protected: frozenset[int], reserved_hbm: int, protected_host: frozenset[int]
    ) -> tuple[int, ...] | None:
        target = count + reserved_hbm
        controller = self.cache_controller
        if target <= self.device.free_reclaimable():
            return ()
        if controller is None:
            return None
        excluded = protected
        victims: list[int] = []

        def collect(segment: list[int]) -> int:
            victims.extend(segment)
            return len(segment)

        while (need := target - self.device.free_reclaimable()) > 0:
            victims.clear()
            chunk = min(need, 2048)
            self.device.visit_group_evictions(chunk, excluded, collect, bound_writeback=True)
            if not victims:
                return None
            first_store = controller.writeback_queue_position()
            retired = controller.inline_retired_writeback is not None and all(
                self.device.pool.is_idle_cached_block(bid) for bid in victims
            )
            pending, skipped = self._demote_group_victims(victims, protected_host, protected_device=protected)
            if pending:
                if not controller.flush_inline_writeback(first_store, pending, retired=retired):
                    return tuple(pending)
                if controller.eviction_blocks_pending(tuple(pending)):
                    return tuple(pending)
                skipped.update(bid for bid in pending if self.device.binding(bid) is not None)
            excluded = excluded.union(skipped)
        return ()

    def _demote_group_victims(
        self, victims: list[int], protected_host: frozenset[int], *, protected_device: frozenset[int] = frozenset()
    ) -> tuple[list[int], set[int]]:
        controller = self.cache_controller
        assert controller is not None
        pool = self.device.pool
        victim_set = set(victims)
        copying: dict[tuple[RadixNode, int], int] = {}
        discard = set()
        cold = set()
        skipped = set()
        host_dependencies = set(protected_host)

        for bid in victims:
            bound = self.device.binding(bid)
            if bound is None:
                continue
            page, group = bound
            if pool.blocks[bid].ref_cnt or pool.dma_pins[bid] or controller.writeback_inflight(bid):
                skipped.add(bid)
            elif page.host_groups[group]:
                host_dependencies.update(page.host_groups[group])
                discard.add(bid)
            elif bound in copying or not page.device_groups[group].keys() <= victim_set:
                discard.add(bid)
            elif self._is_cold_replica(page, group) and (group in self.sparse_groups or not page.host_full_children):
                cold.add(bid)
            else:
                copying[bound] = bid

        sources = list(copying.values())
        if sources:
            visited: set[RadixNode] = set()
            for page, _ in copying:
                for cp in self._tips_by_node.get(page, ()):
                    for node, group in cp.sparse_deps:
                        host_dependencies.update(node.host_groups[group])
                while page is not self.root and page not in visited:
                    visited.add(page)
                    for group in self.full:
                        if not page.device_groups[group]:
                            host_dependencies.update(page.host_groups[group])
                    page = page.parent
            destinations = self._reserve_host_pages(
                len(sources), frozenset(host_dependencies), protected_other=protected_device | victim_set
            )
            if not destinations:
                return [], skipped | victim_set
            for page, _ in copying:
                page.write_epoch = self.epoch
            controller.queue_writeback(sources, destinations)
        if cold:
            # A destructive drop cannot remove a GPU Full ancestor of in-flight
            # writeback or a surviving native continuation.
            cold -= {
                bid
                for bid in cold
                if self.device.pool.group_id[bid] in self._full_groups
                and (
                    (node := self.device.by_id[bid]).device_full_children
                    and any(
                        child.device_mask & self._full_mask
                        and any(not child.device_groups[g].keys() <= cold for g in self.full)
                        for child in node.children.values()
                    )
                )
            }
            self._destroy_group_segment(self.device, cold, protected_host, protected_device)
            skipped.update(victim_set - cold - discard - set(sources))
        skipped.update(self._evict_device_victims(discard))
        return sources, skipped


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
        self.full_leaves = self.leaves
        self.full_duplicates: set[RadixNode] = set()
        self.reclaimable_sparse: OrderedDict[int, None] = OrderedDict()
        self.protected_sparse: dict[int, tuple[RadixNode, int]] = {}

    def binding(self, block_id: int) -> tuple[RadixNode, int] | None:
        page = self.by_id.get(block_id)
        return None if page is None else (page, 0 if self.tree.dense_kv else self.pool.group_id[block_id])

    def replicas(self, page: RadixNode) -> dict[int, KVCacheBlock]:
        return page.host if self.host else page.device

    def bind(self, page: RadixNode, block: KVCacheBlock, *, group_id: int = 0) -> None:
        if not self.tree.dense_kv:
            self._bind_group(page, group_id, block)
            return
        block_id = block.block_id
        if self.by_id.get(block_id) is page:
            return
        self.tree._prepared_hbm_matches.clear()
        if block_id in self.by_id:
            self.on_block_removed(block_id)
        if not self.host and not page.device:
            assert page.parent is not None
            page.parent.device_full_children += 1
            self.leaves.discard(page.parent)
        self.by_id[block_id] = page
        self.unused.pop(block_id, None)
        self.replicas(page)[block_id] = block
        self._set_group_bit(page, 0, True)
        if self.host and len(page.host) == 1 and page.parent is not None:
            page.parent.host_full_children += 1
        self.refresh(page)
        if not self.host:
            self.tree.host.refresh(page)

    def refresh(self, page: RadixNode) -> None:
        if not self.tree.dense_kv:
            self._refresh_group_leaves(page)
            return
        replicas = self.replicas(page)
        if (
            replicas
            and (
                not page.children and not page.device and page not in self.tree._loading
                if self.host
                else not page.device_full_children
            )
            and any(block_id in self.ready for block_id in replicas)
        ):
            self.leaves.add(page)
        else:
            self.leaves.discard(page)

    def discard_released_replicas(self, blocks: list[KVCacheBlock]) -> None:
        if not self.tree.dense_kv:
            self._discard_group_duplicates(blocks)
            return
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
        if not self.tree.dense_kv:
            self.ready.add(block_id)
            self.refresh_block(block_id)
            return
        self.ready.add(block_id)
        page = self.by_id.get(block_id)
        if page is None:
            self.unused[block_id] = None
        else:
            self.refresh(page)

    def on_block_pinned(self, block_id: int) -> None:
        if not self.tree.dense_kv:
            self._pin_group_block(block_id)
            return
        self.ready.discard(block_id)
        self.unused.pop(block_id, None)
        if (page := self.by_id.get(block_id)) is not None:
            self.refresh(page)

    def on_block_allocated(self, block_id: int) -> None:
        if not self.tree.dense_kv:
            self._allocate_group_block(block_id)
            return
        self.ready.discard(block_id)
        self.unused.pop(block_id, None)
        self.on_block_removed(block_id)

    def on_block_removed(self, block_id: int) -> None:
        if not self.tree.dense_kv:
            self._remove_group_block(block_id)
            return
        page = self.by_id.pop(block_id, None)
        if page is None:
            return
        self.tree._prepared_hbm_matches.clear()
        replicas = self.replicas(page)
        del replicas[block_id]
        if not replicas:
            self._set_group_bit(page, 0, False)
            if self.host and page.parent is not None:
                page.parent.host_full_children -= 1
        if not self.host:
            # Explicit invalidation can remove even a pinned canonical replica.
            if self.tree.attached_hbm_prefixes and self.pool.blocks[block_id].ref_cnt:
                self.tree.attached_hbm_prefixes.clear()
            if not replicas:
                assert page.parent is not None
                page.parent.device_full_children -= 1
                self.refresh(page.parent)
            self.tree.host.refresh(page)
        if block_id in self.ready:
            self.unused[block_id] = None
        self.refresh(page)
        self.tree.forget(page)

    def on_cache_reset(self) -> None:
        if not self.tree.dense_kv:
            self._reset_groups()
            return
        for block_id in tuple(self.by_id):
            self.on_block_removed(block_id)

    def _priority(self, page: RadixNode) -> tuple[int, float, int, int]:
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
            page.accessed,
        )

    def plan(self, count: int, protected: Iterable[int] = (), *, include_uncached: bool = True) -> list[list[int]]:
        """Plan whole compressed leaves, promoting their parents as they empty."""
        if count <= 0:
            return []
        protected = frozenset(protected)
        fresh: list[int] = []
        if include_uncached:
            for block_id in chain(self.unused, self.reclaimable_sparse):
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

        if self.tree.dense_kv:
            self.visit_eviction_edges(remaining, protected, collect)
        else:
            self.visit_group_evictions(remaining, protected, collect)
        return groups

    def visit_eviction_edges(self, count: int, protected: frozenset[int], visit: Callable[[list[int]], int]) -> None:
        """Promote a parent only after all its children are removed or queued for writeback."""
        heap = [(self._priority(page), page.key, page) for page in self.leaves]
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
                child_count = len(parent.children) if self.host else parent.device_full_children
                if not self.replicas(parent) or (self.host and parent.device):
                    break
                if parent.boundary or child_count > 1 or parent in children_left:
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
                    heappush(heap, (self._priority(promote), promote.key, promote))

    def free_uncached(self) -> int:
        return self.free_reclaimable()

    def allocation_ids(self, count: int) -> list[int]:
        if not self.tree.dense_kv:
            fresh = chain(self.unused, self.reclaimable_sparse)
            if count <= self.free_reclaimable():
                return list(islice(fresh, count))
            return list(islice(chain.from_iterable(self.plan(count)), count))
        if self.pool.hiradix_index is self:
            # Writeback and host eviction retire shared entries before the
            # physical allocator takes only uncached pages in the dense path.
            return list(islice(self.unused, count))
        return list(islice(chain.from_iterable(self.plan(count)), count))

    def groups_for_page(self, page: RadixNode) -> tuple[dict[int, KVCacheBlock], ...]:
        return page.host_groups if self.host else page.device_groups

    def _has_any_full(self, page: RadixNode) -> bool:
        mask = page.host_mask if self.host else page.device_mask
        return (mask & self.tree._full_mask) != 0

    def _set_group_bit(self, page: RadixNode, group_id: int, present: bool) -> None:
        bit = 1 << group_id
        if self.host:
            if present:
                page.host_mask |= bit
            else:
                page.host_mask &= ~bit
        else:
            if present:
                page.device_mask |= bit
            else:
                page.device_mask &= ~bit

    def _full_children_count(self, page: RadixNode) -> int:
        return page.host_full_children if self.host else page.device_full_children

    def _inc_full_children(self, page: RadixNode, delta: int) -> None:
        if self.host:
            page.host_full_children += delta
        else:
            page.device_full_children += delta

    def _bind_group(self, page: RadixNode, group_id: int, block: KVCacheBlock) -> None:
        bid = block.block_id
        existing = self.binding(bid)
        if existing is not None and existing == (page, group_id):
            return
        if existing is not None:
            self._remove_group_block(bid)
        groups = self.groups_for_page(page)
        is_full = group_id in self.tree._full_groups
        had_full = is_full and self._has_any_full(page)
        groups[group_id][bid] = block
        self._set_group_bit(page, group_id, True)
        if is_full and len(groups[group_id]) > 1:
            self.full_duplicates.add(page)
        if is_full and not had_full and page.parent is not None:
            self._inc_full_children(page.parent, 1)
            self._refresh_group_leaves(page.parent)
        self.by_id[bid] = page
        self.pool.group_id[bid] = group_id
        if not self.host:
            self.tree._track_gpu_replica(page, group_id, bid, True)
        self.unused.pop(bid, None)
        self.refresh_block(bid)
        if is_full and not self.host:
            self.tree.host.refresh(page)
            if not had_full:
                for cp in self.tree._tips_by_node.get(page, ()):
                    for node, group in cp.sparse_deps:
                        self.refresh_sparse(node, group)

    def _refresh_group_leaves(self, page: RadixNode) -> None:
        if page is self.tree.root:
            return
        full_ready = False
        if self._has_any_full(page) and self._full_children_count(page) == 0:
            if not self.host or not any((page, g) in self.tree._loading_pairs for g in self.tree.full):
                groups = self.groups_for_page(page)
                full_ready = any(
                    bid in self.ready and not self.pool.dma_pins[bid] for g in self.tree.full for bid in groups[g]
                )
        if full_ready:
            self.full_leaves.add(page)
        else:
            self.full_leaves.discard(page)

    def refresh_sparse(self, page: RadixNode, group_id: int) -> None:
        if group_id not in self.tree.sparse_groups:
            return
        replicas = self.groups_for_page(page)[group_id]
        for bid in replicas:
            self._classify_sparse_ready(bid, page, group_id)

    def _classify_sparse_ready(self, bid: int, page: RadixNode, group_id: int) -> None:
        if (
            bid not in self.ready
            or self.pool.dma_pins[bid]
            or (self.host and (page, group_id) in self.tree._loading_pairs)
        ):
            self.reclaimable_sparse.pop(bid, None)
            self.protected_sparse.pop(bid, None)
            return
        backed_tail = (
            not self.host
            and page.host_groups[group_id]
            and (dependents := self.tree._deps_by_node_group.get((page, group_id)))
            and all(not cp.tip.device_mask & self.tree._full_mask for cp in dependents)
        )
        if page.sparse_owners.get(group_id) and not backed_tail:
            self.reclaimable_sparse.pop(bid, None)
            self.protected_sparse[bid] = (page, group_id)
        else:
            self.protected_sparse.pop(bid, None)
            self.reclaimable_sparse[bid] = None
            if backed_tail:
                self.reclaimable_sparse.move_to_end(bid, last=False)

    def refresh_block(self, bid: int) -> None:
        bound = self.binding(bid)
        if bound is None:
            if bid in self.ready and not self.pool.dma_pins[bid]:
                self.unused[bid] = None
            else:
                self.unused.pop(bid, None)
            return
        page, g = bound
        if g in self.tree.sparse_groups:
            if not self.host:
                self.tree._idle_sparse.set(bid, bid in self.ready or bool(self.pool.dma_pins[bid]))
            self._classify_sparse_ready(bid, page, g)
        else:
            self._refresh_group_leaves(page)

    def _pin_group_block(self, bid: int) -> None:
        self.ready.discard(bid)
        self.unused.pop(bid, None)
        self.reclaimable_sparse.pop(bid, None)
        self.protected_sparse.pop(bid, None)
        if (bound := self.binding(bid)) is not None:
            if bound[1] in self.tree._full_groups:
                self._refresh_group_leaves(bound[0])
            elif not self.host:
                self.tree._idle_sparse.set(bid, bool(self.pool.dma_pins[bid]))

    def _allocate_group_block(self, bid: int) -> None:
        self.ready.discard(bid)
        self.unused.pop(bid, None)
        self.reclaimable_sparse.pop(bid, None)
        self.protected_sparse.pop(bid, None)
        self._remove_group_block(bid)

    def on_block_moved(self, src_id: int, dst_block: KVCacheBlock) -> None:
        bound = self.binding(src_id)
        if bound is None:
            return
        page, g = bound
        if self.tree.dense_kv:
            self.bind(page, dst_block)
            self.on_block_removed(src_id)
            return
        self._bind_group(page, g, dst_block)
        self._remove_group_block(src_id)
        self.unused.pop(src_id, None)
        self.ready.discard(src_id)
        if dst_block.ref_cnt == 0:
            self.on_block_ready(dst_block.block_id)
        else:
            self._pin_group_block(dst_block.block_id)

    def _remove_group_block(self, bid: int) -> None:
        page = self.by_id.pop(bid, None)
        if page is None:
            return
        group_id = self.pool.group_id[bid]
        self.pool.group_id[bid] = -1
        is_full = group_id in self.tree._full_groups
        self.reclaimable_sparse.pop(bid, None)
        self.protected_sparse.pop(bid, None)
        groups = self.groups_for_page(page)
        groups[group_id].pop(bid, None)
        if not self.host:
            self.tree._track_gpu_replica(page, group_id, bid, False)
        if is_full and page in self.full_duplicates and not any(len(groups[g]) > 1 for g in self.tree.full):
            self.full_duplicates.discard(page)
        if not groups[group_id]:
            self._set_group_bit(page, group_id, False)
            if is_full and not self._has_any_full(page) and page.parent is not None:
                self._inc_full_children(page.parent, -1)
                self._refresh_group_leaves(page.parent)
        if is_full:
            if not self.host:
                self.tree.host.refresh(page)
                if not self._has_any_full(page):
                    for cp in self.tree._tips_by_node.get(page, ()):
                        for node, group in cp.sparse_deps:
                            self.refresh_sparse(node, group)
            self._refresh_group_leaves(page)
        elif self.host:
            self.tree.device.refresh_sparse(page, group_id)
        if bid in self.ready and not self.pool.dma_pins[bid] and self.pool.blocks[bid].block_hash is None:
            self.unused[bid] = None
        if not (page.device_groups[group_id] or page.host_groups[group_id]):
            if self.tree._removed_group_pairs is not None:
                self.tree._removed_group_pairs.add((page, group_id))
            else:
                self.tree._invalidate_checkpoints(((page, group_id),))
                if not (page.device_mask or page.host_mask):
                    self.tree.forget(page)

    def _discard_group_duplicates(self, blocks: list[KVCacheBlock]) -> None:
        redundant = set()
        for block in blocks:
            bid = block.block_id
            bound = self.binding(bid)
            if bound is None or block.ref_cnt or self.pool.dma_pins[bid] or block.block_hash is None:
                continue
            page, gid = bound
            replicas = self.groups_for_page(page)[gid]
            if len(replicas) < 2:
                continue
            # Released replicas are considered in order, so a pinned or referenced copy always survives.
            if any(
                other != bid and other not in redundant and replica.block_hash == block.block_hash
                for other, replica in replicas.items()
            ):
                redundant.add(bid)
        if redundant:
            self.pool.evict_blocks(redundant)

    def _reset_groups(self) -> None:
        for bid in tuple(self.by_id):
            self._remove_group_block(bid)
        self.reclaimable_sparse.clear()
        self.protected_sparse.clear()
        self.full_leaves.clear()
        self.full_duplicates.clear()
        self.unused.clear()
        self.ready.clear()
        for block in self.pool.free_block_queue.get_all_free_blocks():
            self.on_block_ready(block.block_id)

    def free_reclaimable(self) -> int:
        return len(self.unused) + len(self.reclaimable_sparse)

    def _full_priority(self, page: RadixNode) -> tuple[float, int, int, int, int]:
        program = page.program
        placement = self.tree.placement
        if page.shared:
            priority: float = 3.0
        elif self.host:
            priority = float(_HOST_ORDER[placement.type_for_id(program)])
        else:
            priority = float(_DEVICE_ORDER[placement.type_for_id(program)])
        has_gpu_copy = 0 if (self.host and page.device_mask) else 1
        typed_host = self.host and placement.has_programs
        return (
            priority,
            int(typed_host and page.load_epoch == self.tree.epoch),
            has_gpu_copy if self.host else 0,
            int(typed_host and page.write_epoch == self.tree.epoch),
            page.accessed,
        )

    def _sparse_priority(self, _bid: int, page: RadixNode, group_id: int) -> tuple[float, int, int, int, int]:
        placement = self.tree.placement
        order = _HOST_ORDER if self.host else _DEVICE_ORDER
        priority = 0.0
        for owner in page.sparse_owners.get(group_id, ()):
            cls = placement.type_for_id(owner)
            if cls is CacheClass.INACTIVE:
                continue
            if priority:
                priority = 3.0
                break
            priority = float(order[cls])
        has_gpu_copy = 0 if (self.host and (page.device_mask & (1 << group_id))) else 1
        typed_host = self.host and placement.has_programs
        return (
            priority,
            int(typed_host and page.load_epoch == self.tree.epoch),
            has_gpu_copy if self.host else 0,
            int(typed_host and page.write_epoch == self.tree.epoch),
            page.accessed
            if self.host
            else max((cp.created_at for cp in self.tree._deps_by_node_group.get((page, group_id), ())), default=0),
        )

    def visit_group_evictions(
        self,
        count: int,
        protected: frozenset[int],
        visit: Callable[[list[int]], int],
        *,
        bound_writeback: bool = False,
    ) -> None:
        if count <= 0:
            return
        heap: list[tuple[tuple, int, bytes | int, object]] = []
        for page in self.full_leaves | self.full_duplicates:
            if page is not self.tree.root:
                prio = self._full_priority(page)
                heappush(heap, (prio, 0, page.key, page))
        children_left: dict[RadixNode, int] = {}
        planned: set[int] = set()
        while heap and count > 0:
            _prio, _, _, leaf = heappop(heap)
            # An internal node may supply duplicates while its children remain resident.
            remove_page = leaf in self.full_leaves or children_left.get(leaf) == 0
            page = leaf
            edge: list[int] = []
            promote: RadixNode | None = None
            checkpoint_tail = leaf in self.tree._tips_by_node
            cold_tail = (
                checkpoint_tail
                and bound_writeback
                and any(
                    not leaf.host_groups[group] and self.tree._is_cold_replica(leaf, group) for group in self.tree.full
                )
            )
            while page.parent is not None:
                if self.host and any((page, g) in self.tree._loading_pairs for g in self.tree.full):
                    break
                ids, removes_page = self._full_victims(page, protected, planned, remove_page)
                if not ids:
                    break
                edge.extend(ids)
                if not removes_page:
                    break
                if bound_writeback and not cold_tail and len(edge) >= count:
                    break
                parent = page.parent
                child_count = self._full_children_count(parent)
                if not self._has_any_full(parent):
                    break
                if (
                    (parent.boundary and not (checkpoint_tail and (self.host or cold_tail)))
                    or child_count > 1
                    or parent in children_left
                    or parent in self.tree._tips_by_node
                ):
                    children_left.setdefault(parent, child_count)
                    promote = parent
                    break
                page = parent
            if not edge:
                continue
            if self.host and not checkpoint_tail:
                edge = edge[:count]
            sparse = self.segment_sparse(edge, protected, planned)
            segment = edge + sparse
            removed = visit(segment)
            planned.update(islice(segment, removed))
            count -= removed
            if promote is not None and removed == len(segment) and self._full_children_count(promote):
                children_left[promote] -= 1
                if children_left[promote] == 0:
                    heappush(heap, (self._full_priority(promote), 0, promote.key, promote))

        if count > 0:
            peer = self.tree.device if self.host else self.tree.host
            backed = []
            unbacked = []
            for bid, (page, group) in self.protected_sparse.items():
                if bid in protected or bid in planned or self.pool.blocks[bid].ref_cnt or self.pool.dma_pins[bid]:
                    continue
                if peer.groups_for_page(page)[group]:
                    backed.append(bid)
                elif not self.host and bound_writeback:
                    unbacked.append(bid)
            for candidates in (backed, unbacked):
                candidates.sort(key=lambda bid: self._sparse_priority(bid, *self.protected_sparse[bid]))
                if candidates and count > 0:
                    count -= visit(candidates[:count])

    def segment_sparse(self, full_ids: list[int], protected: frozenset[int], planned: set[int]) -> list[int]:
        ids = set(full_ids) | planned
        nodes = {self.by_id[bid] for bid in full_ids}
        tips = {
            cp
            for node in nodes
            if all(self.groups_for_page(node)[g].keys() <= ids for g in self.tree.full)
            and (not self.host or node.device_mask & self.tree._full_mask != self.tree._full_mask)
            for cp in self.tree._tips_by_node.get(node, ())
        }
        return sorted(
            {
                bid
                for node in nodes
                for g in self.tree.sparse_groups
                if (owners := self.tree._deps_by_node_group.get((node, g)))
                and all(
                    cp in tips
                    or (not self.host and all(cp.tip.device_groups[full].keys() <= ids for full in self.tree.full))
                    for cp in owners
                )
                for bid in self.groups_for_page(node)[g]
                if bid in self.ready and bid not in protected and bid not in planned and not self.pool.dma_pins[bid]
            }
        )

    def _full_victims(
        self, page: RadixNode, protected: frozenset[int], planned: set[int], remove_page: bool
    ) -> tuple[list[int], bool]:
        groups = self.groups_for_page(page)
        remaining = [[bid for bid in groups[g] if bid not in planned] for g in self.tree.full]
        ready = [
            [bid for bid in group if bid in self.ready and not self.pool.dma_pins[bid] and bid not in protected]
            for group in remaining
        ]
        whole = remove_page and all(len(ids) == len(group) for ids, group in zip(ready, remaining, strict=True))
        if (
            whole
            and self.host
            and page.device_full_children
            and page.device_mask & self.tree._full_mask != self.tree._full_mask
        ):
            whole = False
        if not whole:
            for ids, group in zip(ready, remaining, strict=True):
                if ids and len(ids) == len(group):
                    ids.pop()
        return [bid for ids in ready for bid in ids], whole
