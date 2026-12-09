# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""Sole authoritative two-tier (GPU + Host) HiRadix tree for hybrid attention models."""

from __future__ import annotations

from collections import OrderedDict, defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from heapq import heappop, heappush
from itertools import count, islice
from typing import TYPE_CHECKING

from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_utils import KVCacheBlock
from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec, SlidingWindowSpec

from agentinfer.agentcache.mori.engine.kv.programs import CacheClass, MoriProgramRegistry
from agentinfer.scheduling.transitions import ProgramPlacement

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

    from agentinfer.agentcache.mori.engine.hybrid_kv.block_pool import HybridMoriBlockPool
    from agentinfer.agentcache.mori.engine.hybrid_kv.offload import HybridMoriHiCacheController
    from agentinfer.scheduling.domain import ProgramRef

_DEVICE_ORDER = {CacheClass.INACTIVE: 0, CacheClass.IDLE: 1, CacheClass.BUSY: 2}
_HOST_ORDER = {CacheClass.INACTIVE: 0, CacheClass.IDLE: 2, CacheClass.BUSY: 2.5}
LOAD_BACK_THRESHOLD = 1
logger = init_logger("vllm.agentinfer.mori.hybrid_hiradix")


@dataclass(slots=True, eq=False)
class HybridRadixNode:
    """One logical block-page node indexing multi-group GPU and Host replicas."""

    parent: HybridRadixNode | None
    num_groups: int
    children: dict[bytes, HybridRadixNode] = field(default_factory=dict)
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

    def __post_init__(self) -> None:
        self.device_groups = tuple({} for _ in range(self.num_groups))
        self.host_groups = tuple({} for _ in range(self.num_groups))


@dataclass(frozen=True, slots=True, eq=False)
class HybridCheckpoint:
    """Active executable checkpoint pinning sparse tails (SWA window or Mamba state)."""

    program: ProgramRef
    branch_key: bytes
    tip: HybridRadixNode
    sparse_deps: tuple[tuple[HybridRadixNode, int], ...]


@dataclass(frozen=True, slots=True)
class HybridRestorePlan:
    """Exact per-(group, slot) Host -> GPU placement required to make mixed_cut executable on GPU."""

    target_tokens: int
    target_pages: int
    gpu_rows: tuple[tuple[KVCacheBlock | None, ...], ...]
    gpu_deps: tuple[KVCacheBlock, ...]
    missing_copies: tuple[tuple[int, int, HybridRadixNode, KVCacheBlock], ...]


@dataclass(frozen=True, slots=True)
class HybridLookupResult:
    """Authoritative result of one unified GPU+Host prefix match."""

    hbm_tokens: int
    mixed_tokens: int
    full_hbm_tokens: int
    hbm_blocks: tuple[list[KVCacheBlock], ...]
    restore_plan: HybridRestorePlan | None = None
    pinned_full: tuple[int, ...] = ()

    @property
    def missing_host_blocks(self) -> int:
        return len(self.restore_plan.missing_copies) if self.restore_plan is not None else 0

    @property
    def divergent(self) -> bool:
        return self.mixed_tokens > self.hbm_tokens and self.full_hbm_tokens >= self.mixed_tokens


class HybridHiRadix:
    """Authoritative two-tier radix tree managing Full, SWA, and Mamba KV caches."""

    def __init__(self, gpu: HybridMoriBlockPool, cpu: HybridMoriBlockPool, specs: Sequence, page_size: int):
        self.placement = MoriProgramRegistry()
        self.cache_controller: HybridMoriHiCacheController | None = None
        self.specs = tuple(specs)
        self.num_groups = len(self.specs)
        self.page_size = page_size
        self.epoch = 0
        self.clock = count(1)

        self.full = tuple(g for g, spec in enumerate(self.specs) if isinstance(spec, FullAttentionSpec))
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
        self.mamba = tuple(g for g, spec in enumerate(self.specs) if isinstance(spec, MambaSpec))
        self.sparse_groups = frozenset(self.swa.keys()) | frozenset(self.mamba)
        self._mamba_mask = 0
        for g in self.mamba:
            self._mamba_mask |= 1 << g

        self.root = HybridRadixNode(None, self.num_groups)
        self.pages: dict[bytes, HybridRadixNode] = {}
        self.device = _HybridTierIndex(self, gpu, host=False)
        self.host = _HybridTierIndex(self, cpu, host=True)
        self._loading: dict[tuple[HybridRadixNode, int], KVCacheBlock] = {}
        self.forced_cold_programs: set[ProgramRef] = set()
        self.active_checkpoints: dict[ProgramRef, dict[bytes, HybridCheckpoint]] = defaultdict(dict)
        self._tips_by_node: dict[HybridRadixNode, list[HybridCheckpoint]] = defaultdict(list)
        self._deps_by_node_group: dict[tuple[HybridRadixNode, int], list[HybridCheckpoint]] = defaultdict(list)

    @classmethod
    def with_controller(
        cls,
        gpu: HybridMoriBlockPool,
        page_size: int,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        cpu_capacity_per_rank: int,
    ) -> HybridHiRadix:
        """Create the Host controller + HybridMoriBlockPool and bind them cleanly."""
        from vllm.v1.core import kv_cache_coordinator

        from agentinfer.agentcache.mori.engine.hybrid_kv.block_pool import HybridMoriBlockPool as _Pool
        from agentinfer.agentcache.mori.engine.hybrid_kv.offload import HybridMoriHiCacheController
        from agentinfer.agentcache.mori.engine.kv.hiradix import HiRadix as _DenseSentinel  # noqa: F401

        original_pool_cls = kv_cache_coordinator.BlockPool
        kv_cache_coordinator.BlockPool = _Pool
        try:
            controller = HybridMoriHiCacheController(
                vllm_config,
                kv_cache_config,
                cpu_capacity_per_rank,
                scheduler_block_size=page_size,
                hash_block_size=page_size,
            )
        finally:
            kv_cache_coordinator.BlockPool = original_pool_cls

        controller.bind_gpu_block_pool(gpu)
        specs = [group.kv_cache_spec for group in kv_cache_config.kv_cache_groups]
        cpu_pool = controller.cpu_block_pool
        assert isinstance(cpu_pool, _Pool)
        tree = cls(gpu, cpu_pool, specs, page_size)
        tree.cache_controller = controller
        controller.bind_tree(tree)
        return tree

    def close_transfers(self) -> None:
        controller = self.cache_controller
        if controller is not None:
            controller.unbind_tree(self)
        self._loading.clear()

    def evictions_pending(self) -> bool:
        return self.cache_controller is not None and self.cache_controller.has_pending_evictions()

    def _mask_has_all(self, mask: int, wanted_mask: int) -> bool:
        return (mask & wanted_mask) == wanted_mask

    def extend_path(self, hashes: Sequence[bytes]) -> list[HybridRadixNode]:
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
                    page = HybridRadixNode(parent, self.num_groups, key=key, depth=i + 1, accessed=next(self.clock))
                    self.pages[key] = page
                    parent.children[key] = page
                    self.host.refresh(parent)
            nodes.append(page)
            parent = page
        return nodes

    def publish(
        self,
        block: KVCacheBlock,
        key: bytes,
        parent_key: bytes | None,
        group_id: int,
        program_id: str | ProgramRef | None,
    ) -> None:
        parent = self.root if parent_key is None else self.pages.get(parent_key)
        if parent is None:
            raise RuntimeError("vLLM published a Hybrid page before its parent")
        page = self.pages.get(key)
        if page is None:
            if parent.children and parent is not self.root and not parent.boundary:
                self._touch_edge_suffix(parent, next(self.clock))
                parent.boundary = True
                parent.accessed = next(self.clock)
            page = HybridRadixNode(
                parent,
                self.num_groups,
                key=key,
                depth=parent.depth + 1,
                program=program_id,
                accessed=next(self.clock),
            )
            self.pages[key] = page
            parent.children[key] = page
            self.host.refresh(parent)
        elif page.parent is not parent:
            raise RuntimeError("Hybrid page hash has incompatible radix parents")
        self.device.bind(page, group_id, block)

    def backup(self, gpu_id: int, cpu_block: KVCacheBlock) -> None:
        bound = self.device.by_id.get(gpu_id)
        if bound is not None:
            page, group_id = bound
            self.host.bind(page, group_id, cpu_block)

    def _stamp(self, page: HybridRadixNode, program_id: str | ProgramRef | None, ref: ProgramRef | None = None) -> None:
        if program_id is None:
            return
        while page.parent is not None:
            if ref is not None and page.stamped_for is ref:
                break
            if not page.shared and page.program is not program_id and page.program != program_id:
                if self.placement.has_program(page.program):
                    page.shared = True
                else:
                    page.program = program_id
            page = page.parent

    def _collect_sparse_deps(self, tip: HybridRadixNode) -> tuple[tuple[HybridRadixNode, int], ...]:
        deps: list[tuple[HybridRadixNode, int]] = []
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

    def _refresh_sparse_node(self, node: HybridRadixNode, group_id: int) -> None:
        self.device.refresh_sparse(node, group_id)
        self.host.refresh_sparse(node, group_id)

    def _acquire_checkpoint(self, checkpoint: HybridCheckpoint) -> None:
        prog = checkpoint.program
        self._tips_by_node[checkpoint.tip].append(checkpoint)
        for node, g in checkpoint.sparse_deps:
            self._deps_by_node_group[node, g].append(checkpoint)
            owners = node.sparse_owners.setdefault(g, {})
            owners[prog] = owners.get(prog, 0) + 1
            self._refresh_sparse_node(node, g)

    def _release_checkpoint(self, checkpoint: HybridCheckpoint) -> None:
        prog = checkpoint.program
        tips = self._tips_by_node[checkpoint.tip]
        tips.remove(checkpoint)
        if not tips:
            del self._tips_by_node[checkpoint.tip]
        for node, g in checkpoint.sparse_deps:
            dependents = self._deps_by_node_group[node, g]
            dependents.remove(checkpoint)
            if not dependents:
                del self._deps_by_node_group[node, g]
            owners = node.sparse_owners[g]
            rem = owners[prog] - 1
            if rem > 0:
                owners[prog] = rem
            else:
                owners.pop(prog, None)
                if not owners:
                    del node.sparse_owners[g]
            self._refresh_sparse_node(node, g)

    def _invalidate_checkpoints(self, page: HybridRadixNode, group_id: int) -> None:
        """Detach checkpoints that lost a required replica on both tiers."""
        if not self._tips_by_node:
            return
        if group_id in self.sparse_groups:
            checkpoints = list(self._deps_by_node_group.get((page, group_id), ()))
        else:
            checkpoints = []
            stack = [page]
            while stack:
                node = stack.pop()
                checkpoints.extend(self._tips_by_node.get(node, ()))
                stack.extend(node.children.values())
        for cp in checkpoints:
            branches = self.active_checkpoints[cp.program]
            del branches[cp.branch_key]
            if not branches:
                del self.active_checkpoints[cp.program]
            self._release_checkpoint(cp)
        for cp in checkpoints:
            self.forget(cp.tip)

    def stamp_checkpoint(
        self,
        program_id: str | ProgramRef | None,
        hashes: Sequence[bytes],
        cut_tokens: int,
        *,
        preserve_min_depth: int | None = None,
    ) -> None:
        """Atomically acquire latest executable checkpoint and demote superseded ancestor sparse tails."""
        if program_id is None:
            return
        ref = self.placement.register(program_id)
        if ref is None:
            return
        cut_pages = min(len(hashes), max(0, cut_tokens) // self.page_size)
        if cut_pages <= 0:
            return
        nodes = self.extend_path(hashes[:cut_pages])
        tip = nodes[-1]
        self._stamp(tip, program_id, ref)
        tip.stamped_for = ref

        # Acquire new sparse checkpoint BEFORE releasing superseded ancestors.
        branches = self.active_checkpoints[ref]
        new_cp = HybridCheckpoint(ref, tip.key, tip, self._collect_sparse_deps(tip))
        previous = branches.get(tip.key)
        branches[tip.key] = new_cp
        self._acquire_checkpoint(new_cp)
        if previous is not None:
            self._release_checkpoint(previous)

        for key, cp in list(branches.items()):
            if cp is new_cp or cp.tip.depth == preserve_min_depth:
                continue
            # Ancestor checkpoint along the same branch is superseded by T2.
            if cp.tip.depth <= cut_pages and hashes[cp.tip.depth - 1] == key:
                del branches[key]
                self._release_checkpoint(cp)
        self.device.refresh(tip)
        self.host.refresh(tip)

    def update_program_checkpoints(
        self, program: ProgramRef, placement: ProgramPlacement, *, force_cold: bool = False
    ) -> None:
        if force_cold:
            self.release_program_checkpoints(program)
        else:
            self.refresh_program_checkpoints(program)

    def refresh_program_checkpoints(self, program: ProgramRef) -> None:
        for cp in self.active_checkpoints.get(program, {}).values():
            for node, g in cp.sparse_deps:
                self._refresh_sparse_node(node, g)
            self.device.refresh(cp.tip)
            self.host.refresh(cp.tip)

    def release_program_checkpoints(self, program: ProgramRef) -> None:
        branches = self.active_checkpoints.pop(program, None)
        if not branches:
            return
        for cp in branches.values():
            self._release_checkpoint(cp)
            self.device.refresh(cp.tip)
            self.host.refresh(cp.tip)

    def forget(self, page: HybridRadixNode) -> None:
        while page.parent is not None and not (
            page.children or page.device_mask or page.host_mask or page.sparse_owners
        ):
            parent = page.parent
            if parent.children.get(page.key) is not page:
                return
            del parent.children[page.key]
            self.pages.pop(page.key, None)
            self.host.refresh(parent)
            self.device.refresh(parent)
            page = parent

    def _full_length(self, nodes: Sequence[HybridRadixNode], *, mixed: bool) -> int:
        full_mask = self._full_mask
        if not mixed:
            for i, node in enumerate(nodes):
                if (node.device_mask & full_mask) != full_mask:
                    return i
            return len(nodes)
        for i, node in enumerate(nodes):
            if ((node.device_mask | node.host_mask) & full_mask) != full_mask:
                return i
        return len(nodes)

    def _cut(self, nodes: Sequence[HybridRadixNode], full_pages: int, *, mixed: bool) -> int:
        if full_pages <= 0:
            return 0
        if self.mamba:
            want = self._mamba_mask
            for i in range(full_pages - 1, -1, -1):
                node = nodes[i]
                mask = (node.device_mask | node.host_mask) if mixed else node.device_mask
                if (mask & want) == want:
                    return i + 1
            return 0

        limit = full_pages
        while limit > 0:
            cut = limit
            for window, groups in self._swa_by_window:
                want = 0
                for g in groups:
                    want |= 1 << g
                run = 0
                for i in range(cut - 1, -1, -1):
                    node = nodes[i]
                    mask = (node.device_mask | node.host_mask) if mixed else node.device_mask
                    if (mask & want) == want:
                        run += 1
                        if run >= window:
                            cut = i + run
                            break
                    else:
                        run = 0
                else:
                    cut = run
            if cut == limit:
                break
            limit = cut
        return limit

    def lookup_executable(
        self,
        request: Request,
        max_tokens: int | None = None,
        *,
        touch: bool = False,
        mark_load: bool = False,
        include_blocks: bool = True,
    ) -> HybridLookupResult:
        """Read-only (by default) unified lookup across GPU and Host tiers."""
        if request.skip_reading_prefix_cache or not request.block_hashes:
            empty = tuple([] for _ in range(self.num_groups)) if include_blocks else ()
            return HybridLookupResult(0, 0, 0, empty, None)
        limit_tokens = request.num_tokens - 1 if max_tokens is None else max(0, max_tokens)
        limit = min(len(request.block_hashes), max(0, limit_tokens) // self.page_size)
        if limit <= 0:
            empty = tuple([] for _ in range(self.num_groups)) if include_blocks else ()
            return HybridLookupResult(0, 0, 0, empty, None)

        nodes: list[HybridRadixNode] = []
        parent = self.root
        full_mask = self._full_mask
        full_hbm = 0
        full_hbm_open = True
        full_mixed = 0
        full_mixed_open = True
        for key in islice(request.block_hashes, limit):
            child = parent.children.get(key)
            if child is None:
                break
            nodes.append(child)
            if full_hbm_open:
                if (child.device_mask & full_mask) == full_mask:
                    full_hbm += 1
                else:
                    full_hbm_open = False
            if full_mixed_open:
                if ((child.device_mask | child.host_mask) & full_mask) == full_mask:
                    full_mixed += 1
                else:
                    full_mixed_open = False
            parent = child
        if not nodes:
            empty = tuple([] for _ in range(self.num_groups)) if include_blocks else ()
            return HybridLookupResult(0, 0, 0, empty, None)

        hbm = self._cut(nodes, full_hbm, mixed=False)
        mixed = hbm if hbm == full_mixed else self._cut(nodes, full_mixed, mixed=True)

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
        if mixed > hbm and (mixed - hbm) >= 0:
            gpu_deps_seen: set[int] = set()
            gpu_deps: list[KVCacheBlock] = []
            gpu_rows: list[tuple[KVCacheBlock | None, ...]] = []
            missing: list[tuple[int, int, HybridRadixNode, KVCacheBlock]] = []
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
            hbm_blocks=tuple(hbm_blocks),
            restore_plan=restore_plan,
            pinned_full=tuple(pinned_full) if hbm > 0 else (),
        )

    def touch_prefix(self, keys: Iterable[bytes], depth: int) -> int:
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

    def _finish_touch(self, page: HybridRadixNode, accessed: int) -> None:
        if page is not self.root and not page.boundary:
            self._touch_edge_suffix(page, accessed)
            page.boundary = True
            page.accessed = next(self.clock)

    @staticmethod
    def _touch_edge_suffix(page: HybridRadixNode, accessed: int) -> None:
        while not page.boundary and len(page.children) == 1:
            page = next(iter(page.children.values()))
            page.accessed = accessed

    def has_loading_pair(self, node: HybridRadixNode, group_id: int) -> bool:
        return (node, group_id) in self._loading

    def reserve_load(
        self,
        pairs: Sequence[tuple[HybridRadixNode, int, int, int]],
    ) -> None:
        """Register loading (node, group, gpu_id, cpu_id) destinations in flight."""
        for node, group_id, gpu_id, _cpu_id in pairs:
            dest = self.device.pool.blocks[gpu_id]
            self._loading[(node, group_id)] = dest
            self.host.refresh(node)

    def release_load_pairs(self, pairs: Sequence[tuple[HybridRadixNode, int]]) -> None:
        for node, group_id in pairs:
            self._loading.pop((node, group_id), None)
            self.host.refresh(node)

    def stage_evictions(
        self,
        count: int,
        protected: frozenset[int] = frozenset(),
        *,
        reserved_hbm: int = 0,
        protected_host: frozenset[int] = frozenset(),
    ) -> tuple[int, ...] | None:
        """Reclaim Zone-0 slots and stage D2H for backed checkpoint paths."""
        need = count + reserved_hbm - self.device.free_reclaimable()
        if need <= 0:
            return ()
        controller = self.cache_controller
        if controller is None:
            return None

        # Reserve Host space once per victim priority instead of scanning Host for each sparse page.
        victims: list[int] = []

        def collect(edge: list[int]) -> int:
            victims.extend(edge)
            return len(edge)

        pool_size = self.device.pool.num_gpu_blocks
        batch_floor = min(64, max(16, pool_size // 512)) if pool_size >= 512 and self.host.free_reclaimable() else 0
        excluded = protected
        while need > 0:
            self.device.visit_eviction_victims(max(need, batch_floor), excluded, collect)
            if not victims:
                break
            pending, skipped = self._demote_device_victims(victims, protected_host)
            if pending:
                return tuple(pending)
            excluded = excluded.union(skipped)
            victims.clear()
            need = count + reserved_hbm - self.device.free_reclaimable()
        return None if need > 0 else ()

    def _demote_device_victims(
        self,
        victims: list[int],
        protected_host: frozenset[int],
    ) -> tuple[list[int], set[int]]:
        controller = self.cache_controller
        assert controller is not None
        pool = self.device.pool
        victim_set = set(victims)
        to_copy: dict[float, list[tuple[HybridRadixNode, int]]] = defaultdict(list)
        copying: set[tuple[HybridRadixNode, int]] = set()
        cold_evict: set[int] = set()
        skip: set[int] = set()

        for bid in victims:
            bound = self.device.by_id.get(bid)
            if bound is None:
                continue
            page, gid = bound
            if pool.blocks[bid].ref_cnt > 0 or pool.dma_pins[bid] > 0 or controller.writeback_inflight(bid):
                skip.add(bid)
                continue
            has_host = bool(page.host_groups[gid])
            cold = self._is_cold_replica(page, gid)
            pair = (page, gid)
            if has_host or cold or pair in copying:
                cold_evict.add(bid)
            elif not page.device_groups[gid].keys() <= victim_set:
                cold_evict.add(bid)
            else:
                copying.add(pair)
                priority = (
                    self.host._full_priority(page)[0]
                    if gid in self._full_groups
                    else self.host._sparse_priority(bid, page, gid)[0]
                )
                to_copy[priority].append((page, bid))

        staged: list[int] = []
        unbacked_overflow: set[int] = set()
        for priority, copies in to_copy.items():
            destinations = self._reserve_host_pages(
                len(copies), protected_host, max_priority=priority, allow_partial=True
            )
            if len(destinations) < len(copies):
                copies.sort(key=lambda copy: copy[0].depth)
            gpu_ids = []
            for page, bid in copies[: len(destinations)]:
                page.write_epoch = self.epoch
                gpu_ids.append(bid)
            if gpu_ids:
                controller.queue_writeback(gpu_ids, destinations)
                staged.extend(gpu_ids)
            unbacked_overflow.update(bid for _, bid in copies[len(destinations) :])
        skip.update(self._evict_device_victims(cold_evict | unbacked_overflow, unbacked_overflow))
        return staged, skip

    def _evict_device_victims(self, victims: set[int], unbacked_overflow: set[int] | None = None) -> set[int]:
        """Remove sparse victims and retire Full replicas from leaves toward the root."""
        pool = self.device.pool
        overflow = unbacked_overflow or set()
        full = []
        sparse = set()
        for bid in victims:
            page, gid = self.device.by_id[bid]
            if gid in self._full_groups:
                full.append((page, gid, bid))
            else:
                sparse.add(bid)
        if sparse:
            pool.evict_blocks(sparse)
        skipped: set[int] = set()
        full.sort(key=lambda item: (-item[0].depth, item[2] in overflow, item[2]))
        for page, gid, bid in full:
            has_full_child = page.device_full_children or (bid in overflow and page.host_full_children)
            if len(page.device_groups[gid]) == 1 and has_full_child:
                skipped.add(bid)
            else:
                pool.evict_blocks({bid})
        return skipped

    def _is_cold_replica(self, page: HybridRadixNode, group_id: int) -> bool:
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

    def _reserve_host_pages(
        self,
        count: int,
        protected: frozenset[int],
        *,
        max_priority: float | None = None,
        allow_partial: bool = False,
    ) -> list[KVCacheBlock]:
        if count <= 0:
            return []
        host = self.host
        pool = host.pool
        controller = self.cache_controller
        assert controller is not None
        pinned = [pool.blocks[bid] for bid in protected if bid in host.ready]
        if pinned:
            pool.touch(pinned)
        try:
            available = pool.get_num_free_blocks()
            if count > available and not allow_partial:
                return []
            count = min(count, available)
            need = count - host.free_reclaimable()
            if need > 0:
                groups = host.plan(need, protected, include_uncached=False, max_priority=max_priority)
                victims = {bid for group in groups for bid in group}
                if len(victims) < need and not allow_partial:
                    return []
                if victims:
                    pool.evict_blocks(victims)
                count = min(count, host.free_reclaimable())
            return controller.reserve_host_pages(count)
        finally:
            if pinned:
                pool.free_blocks(pinned)

    def register_writeback_replicas(self, gpu_ids: list[int], cpu_ids: list[int]) -> None:
        for gpu_id, cpu_id in zip(gpu_ids, cpu_ids, strict=True):
            self.backup(gpu_id, self.host.pool.blocks[cpu_id])

    def retire_writeback_sources(self, gpu_ids: set[int]) -> None:
        pool = self.device.pool
        retired = {
            bid
            for bid in gpu_ids
            if pool.blocks[bid].ref_cnt == 0
            and not pool.dma_pins[bid]
            and (bound := self.device.by_id.get(bid)) is not None
            and bool(bound[0].host_groups[bound[1]])
        }
        if retired:
            self._evict_device_victims(retired)


class _HybridTierIndex:
    """Two-zone physical eviction & replica index for one pool (GPU or Host)."""

    def __init__(self, tree: HybridHiRadix, pool: HybridMoriBlockPool, *, host: bool):
        self.tree = tree
        self.pool = pool
        self.host = host
        self.by_id: dict[int, tuple[HybridRadixNode, int]] = {}
        self.unused: OrderedDict[int, None] = OrderedDict()
        self.reclaimable_sparse: OrderedDict[int, None] = OrderedDict()
        self.ready: set[int] = set()
        self.full_leaves: set[HybridRadixNode] = set()
        self.full_duplicates: set[HybridRadixNode] = set()
        self.protected_sparse: dict[int, tuple[HybridRadixNode, int]] = {}

    def groups_for_page(self, page: HybridRadixNode) -> tuple[dict[int, KVCacheBlock], ...]:
        return page.host_groups if self.host else page.device_groups

    def valid_replica(self, block_id: int) -> bool:
        return block_id in self.by_id

    def _has_any_full(self, page: HybridRadixNode) -> bool:
        mask = page.host_mask if self.host else page.device_mask
        return (mask & self.tree._full_mask) != 0

    def _set_group_bit(self, page: HybridRadixNode, group_id: int, present: bool) -> None:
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

    def _full_children_count(self, page: HybridRadixNode) -> int:
        return page.host_full_children if self.host else page.device_full_children

    def _inc_full_children(self, page: HybridRadixNode, delta: int) -> None:
        if self.host:
            page.host_full_children += delta
        else:
            page.device_full_children += delta

    def bind(self, page: HybridRadixNode, group_id: int, block: KVCacheBlock) -> None:
        bid = block.block_id
        existing = self.by_id.get(bid)
        if existing is not None and existing == (page, group_id):
            return
        if existing is not None:
            self.on_block_removed(bid)
        groups = self.groups_for_page(page)
        is_full = group_id in self.tree._full_groups
        had_full = is_full and self._has_any_full(page)
        groups[group_id][bid] = block
        self._set_group_bit(page, group_id, True)
        if is_full and len(groups[group_id]) > 1:
            self.full_duplicates.add(page)
        if is_full and not had_full and page.parent is not None:
            self._inc_full_children(page.parent, 1)
            self.refresh(page.parent)
        self.by_id[bid] = (page, group_id)
        self.unused.pop(bid, None)
        self.refresh_block(bid)
        if is_full and not self.host:
            self.tree.host.refresh(page)

    def refresh(self, page: HybridRadixNode) -> None:
        if page is self.tree.root:
            return
        full_ready = False
        if self._has_any_full(page) and self._full_children_count(page) == 0:
            if not self.host or not any((page, g) in self.tree._loading for g in self.tree.full):
                groups = self.groups_for_page(page)
                full_ready = any(
                    bid in self.ready and not self.pool.dma_pins[bid] for g in self.tree.full for bid in groups[g]
                )
        if full_ready:
            self.full_leaves.add(page)
        else:
            self.full_leaves.discard(page)

    def refresh_sparse(self, page: HybridRadixNode, group_id: int) -> None:
        if group_id not in self.tree.sparse_groups:
            return
        replicas = self.groups_for_page(page)[group_id]
        for bid in replicas:
            self._classify_sparse_ready(bid, page, group_id)

    def _classify_sparse_ready(self, bid: int, page: HybridRadixNode, group_id: int) -> None:
        if bid not in self.ready or self.pool.dma_pins[bid] or (self.host and (page, group_id) in self.tree._loading):
            self.reclaimable_sparse.pop(bid, None)
            self.protected_sparse.pop(bid, None)
            return
        if page.sparse_owners.get(group_id):
            self.reclaimable_sparse.pop(bid, None)
            self.protected_sparse[bid] = (page, group_id)
        else:
            self.protected_sparse.pop(bid, None)
            self.reclaimable_sparse[bid] = None

    def refresh_block(self, bid: int) -> None:
        bound = self.by_id.get(bid)
        if bound is None:
            if bid in self.ready and not self.pool.dma_pins[bid]:
                self.unused[bid] = None
            else:
                self.unused.pop(bid, None)
            return
        page, g = bound
        if g in self.tree.sparse_groups:
            self._classify_sparse_ready(bid, page, g)
        else:
            self.refresh(page)

    def on_block_ready(self, bid: int) -> None:
        self.ready.add(bid)
        self.refresh_block(bid)

    def on_block_pinned(self, bid: int) -> None:
        self.ready.discard(bid)
        self.unused.pop(bid, None)
        self.reclaimable_sparse.pop(bid, None)
        self.protected_sparse.pop(bid, None)
        if (bound := self.by_id.get(bid)) is not None and bound[1] in self.tree._full_groups:
            self.refresh(bound[0])

    def on_block_allocated(self, bid: int) -> None:
        self.ready.discard(bid)
        self.unused.pop(bid, None)
        self.reclaimable_sparse.pop(bid, None)
        self.protected_sparse.pop(bid, None)
        self.on_block_removed(bid)

    def on_block_moved(self, src_id: int, dst_block: KVCacheBlock) -> None:
        bound = self.by_id.get(src_id)
        if bound is None:
            return
        page, g = bound
        self.bind(page, g, dst_block)
        self.on_block_removed(src_id)
        self.unused.pop(src_id, None)
        self.ready.discard(src_id)
        if dst_block.ref_cnt == 0:
            self.on_block_ready(dst_block.block_id)
        else:
            self.on_block_pinned(dst_block.block_id)

    def on_block_removed(self, bid: int) -> None:
        bound = self.by_id.pop(bid, None)
        if bound is None:
            return
        page, group_id = bound
        is_full = group_id in self.tree._full_groups
        self.reclaimable_sparse.pop(bid, None)
        self.protected_sparse.pop(bid, None)
        groups = self.groups_for_page(page)
        groups[group_id].pop(bid, None)
        if is_full and page in self.full_duplicates and not any(len(groups[g]) > 1 for g in self.tree.full):
            self.full_duplicates.discard(page)
        if not groups[group_id]:
            self._set_group_bit(page, group_id, False)
            if is_full and not self._has_any_full(page) and page.parent is not None:
                self._inc_full_children(page.parent, -1)
                self.refresh(page.parent)
        if is_full:
            if not self.host:
                self.tree.host.refresh(page)
            self.refresh(page)
        if bid in self.ready and not self.pool.dma_pins[bid] and self.pool.blocks[bid].block_hash is None:
            self.unused[bid] = None
        if not (page.device_groups[group_id] or page.host_groups[group_id]):
            self.tree._invalidate_checkpoints(page, group_id)
            if not (page.device_mask or page.host_mask):
                self.tree.forget(page)

    def discard_released_replicas(self, blocks: list[KVCacheBlock]) -> None:
        redundant = set()
        for block in blocks:
            bid = block.block_id
            bound = self.by_id.get(bid)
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

    def on_cache_reset(self) -> None:
        for bid in tuple(self.by_id):
            self.on_block_removed(bid)
        self.reclaimable_sparse.clear()
        self.protected_sparse.clear()
        self.full_leaves.clear()
        self.full_duplicates.clear()
        self.unused.clear()
        self.ready.clear()

    def free_reclaimable(self) -> int:
        return len(self.unused) + len(self.reclaimable_sparse)

    def free_uncached(self) -> int:
        return self.free_reclaimable()

    def _full_priority(self, page: HybridRadixNode) -> tuple[float, int, int, int, int]:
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

    def _sparse_priority(self, bid: int, page: HybridRadixNode, group_id: int) -> tuple[float, int, int, int, int]:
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
            page.accessed,
        )

    def visit_eviction_victims(
        self,
        count: int,
        protected: frozenset[int],
        visit: Callable[[list[int]], int],
        *,
        max_priority: float | None = None,
    ) -> None:
        if count <= 0:
            return
        heap: list[tuple[tuple, int, bytes | int, object]] = []
        for page in self.full_leaves | self.full_duplicates:
            if page is not self.tree.root:
                prio = self._full_priority(page)
                if max_priority is None or prio[0] <= max_priority:
                    heappush(heap, (prio, 0, page.key, page))
        for bid, (page, gid) in tuple(self.protected_sparse.items()):
            if bid in protected or bid not in self.ready or self.pool.dma_pins[bid]:
                continue
            sp = self._sparse_priority(bid, page, gid)
            if max_priority is None or sp[0] <= max_priority:
                heappush(heap, (sp, 1, bid, (bid, page, gid)))

        children_left: dict[HybridRadixNode, int] = {}
        planned_full: set[int] = set()
        while heap and count > 0:
            _prio, kind, _tie, item = heappop(heap)
            if max_priority is not None and _prio[0] > max_priority:
                break
            if kind == 1:
                bid, page, gid = item
                if bid in self.by_id and bid in self.ready and not self.pool.dma_pins[bid] and bid not in protected:
                    removed = visit([bid])
                    count -= removed
                continue

            leaf: HybridRadixNode = item
            # An internal node may supply duplicates while its children remain resident.
            remove_page = leaf in self.full_leaves or children_left.get(leaf) == 0
            page = leaf
            edge: list[int] = []
            promote: HybridRadixNode | None = None
            while page.parent is not None:
                if max_priority is not None and self._full_priority(page)[0] > max_priority:
                    break
                if self.host and any((page, g) in self.tree._loading for g in self.tree.full):
                    break
                ids, removes_page = self._full_victims(page, protected, planned_full, remove_page)
                if not ids:
                    break
                edge.extend(ids)
                if not removes_page:
                    break
                parent = page.parent
                child_count = self._full_children_count(parent)
                if not self._has_any_full(parent):
                    break
                if parent.boundary or child_count > 1 or parent in children_left:
                    children_left.setdefault(parent, child_count)
                    promote = parent
                    break
                page = parent
            if not edge:
                continue
            removed = visit(edge)
            planned_full.update(islice(edge, removed))
            count -= removed
            if promote is not None and removed == len(edge):
                children_left[promote] -= 1
                if children_left[promote] == 0:
                    heappush(heap, (self._full_priority(promote), 0, promote.key, promote))

    def _full_victims(
        self, page: HybridRadixNode, protected: frozenset[int], planned: set[int], remove_page: bool
    ) -> tuple[list[int], bool]:
        groups = self.groups_for_page(page)
        remaining = [[bid for bid in groups[g] if bid not in planned] for g in self.tree.full]
        ready = [
            [bid for bid in group if bid in self.ready and not self.pool.dma_pins[bid] and bid not in protected]
            for group in remaining
        ]
        whole = remove_page and all(len(ids) == len(group) for ids, group in zip(ready, remaining, strict=True))
        if not whole:
            for ids, group in zip(ready, remaining, strict=True):
                if ids and len(ids) == len(group):
                    ids.pop()
        return [bid for ids in ready for bid in ids], whole

    def plan(
        self,
        count: int,
        protected: Iterable[int] = (),
        *,
        include_uncached: bool = True,
        max_priority: float | None = None,
    ) -> list[list[int]]:
        """Return ordered lists of reclaimable physical block IDs up to count."""
        if count <= 0:
            return []
        protected_set = frozenset(protected)
        fresh: list[int] = []
        if include_uncached:
            for bid in self.unused:
                if len(fresh) == count:
                    break
                if bid not in protected_set and not self.pool.dma_pins[bid]:
                    fresh.append(bid)
            if len(fresh) < count:
                for bid in self.reclaimable_sparse:
                    if len(fresh) == count:
                        break
                    if bid not in protected_set and not self.pool.dma_pins[bid]:
                        fresh.append(bid)
        groups = [fresh] if fresh else []
        remaining = count - len(fresh)
        if remaining <= 0:
            return groups

        def collect(victims: list[int]) -> int:
            nonlocal remaining
            victims = victims[:remaining]
            groups.append(victims)
            remaining -= len(victims)
            return len(victims)

        self.visit_eviction_victims(remaining, protected_set, collect, max_priority=max_priority)
        return groups

    def allocation_ids(self, count: int) -> list[int]:
        """Select exact physical victim IDs for BlockPool.get_new_blocks(count)."""
        selected: list[int] = []
        for source in (self.unused, self.reclaimable_sparse):
            for bid in source:
                if not self.pool.dma_pins[bid]:
                    selected.append(bid)
                    if len(selected) == count:
                        return selected
        remaining = count - len(selected)
        if remaining > 0:
            already = frozenset(selected)
            for group in self.plan(remaining, protected=already, include_uncached=False):
                for bid in group:
                    if bid not in already and not self.pool.dma_pins[bid]:
                        selected.append(bid)
                        if len(selected) == count:
                            return selected
        return selected[:count]
