# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""Execute host KV transfers selected by MORI HiRadix."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from time import monotonic
from typing import TYPE_CHECKING, Any, Protocol
from uuid import uuid4

from vllm.distributed.kv_events import MEDIUM_CPU
from vllm.logger import init_logger
from vllm.v1.core.kv_cache_utils import BlockHashWithGroupId
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.simple_kv_offload.metadata import (
    SimpleCPUOffloadMetadata,
)

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.kv_cache_utils import KVCacheBlock
    from vllm.v1.request import Request

    from agentinfer.agentcache.mori.hiradix import HybridCheckpoint, HybridRadix
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import RequestStatus
from vllm.v1.simple_kv_offload.manager import (
    BlockStoreMeta,
    LoadRequestState,
    SimpleCPUOffloadScheduler,
    TransferMeta,
)

from agentinfer.agentcache.mori.programs import request_program

logger = init_logger("vllm.agentinfer.mori.offload")


@dataclass
class HybridLoadState(LoadRequestState):
    submit_time: float | None = None
    submit_step: int | None = None


class _TransferTree(Protocol):
    """Scheduler-side logical actions needed at native transfer boundaries."""

    def lookup_restore(self, request: Request, num_computed_tokens: int) -> list[KVCacheBlock] | None: ...

    def reserve_load(self, request_id: str, gpu_ids: list[int], cpu_ids: list[int]) -> None: ...

    def release_load(self, request_id: str) -> None: ...

    def discard_load_intent(self, request_id: str) -> None: ...

    def submit_batch_loads(self, gpu_ids: list[int]) -> None: ...

    def collect_restored_host(
        self,
        request_id: str,
        gpu_ids: list[int],
        cpu_ids: list[int],
        invalid: set[int],
        copies: dict[int, BlockHashWithGroupId],
    ) -> None: ...

    def release_restored_host(self, loaded: dict[int, BlockHashWithGroupId], *, published: bool) -> None: ...

    def drain_exclusive_loads(self) -> None: ...

    def register_writeback_replicas(self, gpu_ids: list[int], cpu_ids: list[int]) -> None: ...

    def retire_writeback_sources(self, gpu_ids: set[int]) -> None: ...

    def reset_loads(self) -> None: ...


@dataclass(slots=True)
class HybridWriteback:
    request: Request
    checkpoint: HybridCheckpoint
    tables: tuple[list[KVCacheBlock | None], ...]
    source: list[KVCacheBlock]
    destination: list[KVCacheBlock]
    retained: list[KVCacheBlock]
    keys: list[tuple[BlockHashWithGroupId, int]]
    guard: tuple[HybridCheckpoint, int]
    backup_generation: int
    cursor: int = 0
    pending: int = 0
    failed: bool = False


@dataclass(slots=True, eq=False)
class SWAWriteback:
    endpoint: int
    hashes: tuple[bytes, ...]
    positions: tuple[tuple[int, int, BlockHashWithGroupId, int], ...]
    source: list[KVCacheBlock]
    destination: list[KVCacheBlock]
    retained: list[KVCacheBlock]
    guard: tuple[None, int]
    cursor: int = 0
    pending: int = 0
    failed: bool = False


class MoriHiCacheController(SimpleCPUOffloadScheduler):
    """Manage CPU slots and native transfers for one HiRadix cache."""

    inline_eviction_writeback: Callable[[list[int], list[int]], object] | None = None
    inline_retired_writeback: Callable[[list[int], list[int]], object] | None = None
    local_load_completed: Callable[[int], bool] | None = None
    _tree: _TransferTree | None = None
    mori_batch_loads = False
    hybrid = None
    policy_trace = None
    calibrate_copy = None
    inflight_h2d_pages = 0
    publish_batch_load: Callable[[Request, list[int], list[int], set[int]], None] | None = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._mori_cpu_backend = self.kv_event_medium == MEDIUM_CPU
        self._eviction_store_gpu_ids: set[int] = set()
        self._prefetch_pins: dict[str, list[KVCacheBlock]] = {}

    def bind_hybrid(self, index: HybridRadix, slot_bytes: int, allowance: int, offer: Callable) -> None:
        if slot_bytes <= 0:
            raise ValueError("MORI hybrid offload requires a nonempty worker slot layout")
        self.hybrid = index
        self._hybrid_offer = offer
        self.slot_bytes = slot_bytes
        self.writeback_bytes = allowance
        self._hybrid_writes = deque()
        self._hybrid_tickets: dict[
            int, tuple[list[tuple[HybridWriteback | SWAWriteback, list[KVCacheBlock]]], list[int]]
        ] = {}
        self._hybrid_jobs = set()
        self._failed_hybrid_tickets = set()
        self._hybrid_worker_acks = {}
        self._hybrid_pending_keys = set()
        self.hybrid_d2h_blocks = 0
        self.hybrid_completed_d2h_blocks = 0
        self._host_wb_fail_state = None
        self._host_p3_fail_state = None

    def _host_writeback_plan(self, request, needed: int, covered_tokens: int, first_tokens: int = 0):
        hybrid, pool = self.hybrid, self.cpu_block_pool
        if (joint := hybrid.joint) is not None:
            # P0-P3 never displace a live program's sole remaining copy.
            protected = pool.hybrid_protected
            structural = hybrid.revision, hybrid.valuation_revision, hybrid.indexes[1].revision, protected
            miss = self._host_p3_fail_state
            if miss is None or miss[:4] != structural or needed < miss[4]:
                plan = hybrid.plan_eviction(1, needed, protected=protected, policy=joint, max_priority=3)
                if plan is not None:
                    return plan
                smallest = min(needed, miss[4]) if miss is not None and miss[:4] == structural else needed
                self._host_p3_fail_state = (*structural, smallest)

            # Replacing a sole Host copy buys only the part of the return
            # distribution beyond HBM residency.
            model = joint.physical
            ref = request_program(request)
            recomp = max(0.0, model.prefill(covered_tokens) - model.prefill(first_tokens))
            net = max(0.0, recomp - model.raw_h2d(needed))
            d2h = model.transfer(needed, hybrid.tree.page_size, "d2h")
            p_as = joint.survival.probability(ref, 0.0, joint.h_as)
            p_hbm = joint.survival.probability(ref, 0.0, joint.h_hbm)
            budget = max(0.0, p_as - p_hbm) * net - d2h
            if budget <= 0:
                return None
            economic = hybrid.revision, hybrid.valuation_revision, joint.price_epoch, pool.get_num_free_blocks()
            miss = self._host_wb_fail_state
            if miss is not None and miss[:4] == economic and needed >= miss[4] and budget <= miss[5]:
                return None
            plan = hybrid.plan_eviction(1, needed, protected=protected, policy=joint, max_priority=4, max_price=budget)
            if plan is not None and plan.price < budget:
                self._host_wb_fail_state = None
                return plan
            # Keep each observed (size, budget) pair together. Combining
            # extrema of incomparable misses could suppress a viable plan.
            self._host_wb_fail_state = (*economic, needed, budget)
            return None
        p3_state = (hybrid.revision, hybrid.valuation_revision, pool.get_num_free_blocks(), pool.hybrid_protected)
        plan = None
        if not (
            self._host_p3_fail_state is not None
            and self._host_p3_fail_state[:4] == p3_state
            and needed >= self._host_p3_fail_state[4]
        ):
            plan = hybrid.plan_eviction(1, needed, protected=pool.hybrid_protected, max_priority=3)
        if plan is not None:
            self._host_p3_fail_state = None
            self._host_wb_fail_state = None
            return plan
        if self._host_p3_fail_state is None or self._host_p3_fail_state[:4] != p3_state:
            self._host_p3_fail_state = (*p3_state, needed)
        else:
            self._host_p3_fail_state = (*p3_state, min(needed, self._host_p3_fail_state[4]))
        policy = hybrid.tree.v8.v9 if hybrid.tree.v8 is not None else None
        if policy is None:
            return None
        state_key = (hybrid.revision, hybrid.valuation_revision, policy.price_epoch, pool.get_num_free_blocks())
        if (
            self._host_wb_fail_state is not None
            and self._host_wb_fail_state[:4] == state_key
            and needed >= self._host_wb_fail_state[4]
        ):
            return None
        prog = policy.index.factors.for_program(request_program(request))
        global_h = policy.state.hazard
        if prog is not None and prog.turns_observed >= 1:
            p_as = prog.hazard.survival_prob(0.0, policy.h_as, global_hazard=global_h)
            p_hbm = prog.hazard.survival_prob(0.0, policy.h_hbm, global_hazard=global_h)
        else:
            p_as = global_h.survival_prob(0.0, policy.h_as)
            p_hbm = global_h.survival_prob(0.0, policy.h_hbm)
        recomp = max(0.0, policy.physical.prefill(covered_tokens) - policy.physical.prefill(first_tokens))
        h2d = policy.physical.transfer(needed, hybrid.tree.page_size, "h2d")
        wb_max_price = max(0.0, p_as - p_hbm) * max(0.0, recomp - h2d)
        if wb_max_price > 0.0:
            candidate = hybrid.plan_eviction(
                1, needed, protected=pool.hybrid_protected, policy=policy, max_price=wb_max_price, max_priority=4
            )
            if candidate is not None and candidate.price < wb_max_price:
                plan = candidate
        if plan is None:
            self._host_wb_fail_state = (*state_key, needed)
        else:
            self._host_wb_fail_state = None
        return plan

    def register_finished_partial_tail(self, *args, **kwargs) -> bool:
        # #61281: the finished running state is not a replayable partial tail.
        return False

    def bind_hybrid_load(self, request, destinations, sources):
        # The restore transaction transfers its DMA leases with this registration.
        transfer = TransferMeta([b.block_id for b in destinations], [b.block_id for b in sources])
        self._reqs_to_load[request.request_id] = HybridLoadState(request=request, transfer_meta=transfer)

    def hybrid_load_ids(self, request_id):
        state = self._reqs_to_load.get(request_id)
        return () if state is None else state.transfer_meta.gpu_block_ids

    def queue_hybrid_checkpoint(self, request, checkpoint, tables) -> bool:
        hybrid = self.hybrid
        if checkpoint not in hybrid.checkpoints or checkpoint.orphaned:
            return False
        if checkpoint.storing:
            return True
        if request_program(request) in hybrid.tree.forced_cold_programs:
            return False
        pool, gpu = self.cpu_block_pool, self._gpu_block_pool
        keys, locate, source, retained = [], [], [], []
        hashes = hybrid.checkpoint_hashes(checkpoint)
        host_tables = tuple([None] * len(group) for group in tables)
        for g in (*hybrid.sparse_groups, *hybrid.full_groups):
            for i, block in enumerate(tables[g]):
                if block is None or block.is_null:
                    continue
                key, tokens = hybrid.block_key(hashes, g, i)
                copy = (
                    block
                    if block.pool is pool
                    else pool.get_exact_cached_block(hashes[tokens // hybrid.hash_size - 1], g, tokens)
                )
                if copy is not None:
                    host_tables[g][i] = copy
                    retained.append(copy)
                elif block.pool is gpu and block.block_id not in gpu.hybrid_tier_index.invalid:
                    keys.append((key, tokens))
                    locate.append((g, i))
                    source.append(block)
                else:
                    return False
        if not source:
            hybrid.publish(request, checkpoint.covered_tokens, host_tables, tier=1, cp=checkpoint)
            return True
        if self.slot_bytes > self.writeback_bytes:
            return False
        p3_state = (hybrid.revision, hybrid.valuation_revision, hybrid.indexes[1].revision, pool.hybrid_protected)
        retained_free = sum(block.ref_cnt == 0 for block in retained)
        bound = len(source) + retained_free
        fail_key = (id(checkpoint), len(source), retained_free)
        if (
            hybrid.joint is None
            and self._host_p3_fail_state is not None
            and self._host_p3_fail_state[:4] == p3_state
            and (len(source) >= self._host_p3_fail_state[4] or fail_key in self._host_p3_fail_state[5])
        ):
            return False
        retained_refs = {block.block_id: (block, block.ref_cnt) for block in retained}
        source_refs = {block.block_id: (block, block.ref_cnt) for block in source}
        guard = None
        destination = None
        p3_failed = False
        try:
            pool.touch(retained)
            gpu.touch(source)
            if hybrid.joint is None:
                plan = hybrid.plan_eviction(1, len(source), protected=pool.hybrid_protected, max_priority=3)
            else:
                first_tokens = hybrid.host_checkpoint_tokens(checkpoint)
                plan = self._host_writeback_plan(request, len(source), checkpoint.covered_tokens, first_tokens)
            if plan is None:
                p3_failed = hybrid.joint is None
                return False
            self._host_p3_fail_state = None
            self._host_wb_fail_state = None
            hybrid.prepare(plan)
            destination = pool.get_new_blocks(len(source))
            guard = hybrid.begin_writeback(checkpoint, {pos for group, pos in locate if group == hybrid.full_group})
        finally:
            pool.hybrid_tier_index.clear()
            if guard is None:
                if destination is not None:
                    pool.free_blocks(destination)
                pool.free_blocks(
                    block for block, refs in reversed(retained_refs.values()) for _ in range(block.ref_cnt - refs)
                )
                gpu.free_blocks(
                    block for block, refs in reversed(source_refs.values()) for _ in range(block.ref_cnt - refs)
                )
            if p3_failed:
                post_state = (
                    hybrid.revision,
                    hybrid.valuation_revision,
                    hybrid.indexes[1].revision,
                    pool.hybrid_protected,
                )
                if self._host_p3_fail_state is None or self._host_p3_fail_state[:4] != p3_state:
                    self._host_p3_fail_state = (*post_state, bound, {fail_key})
                else:
                    failed_keys = self._host_p3_fail_state[5]
                    failed_keys.add(fail_key)
                    self._host_p3_fail_state = (
                        *post_state,
                        min(bound, self._host_p3_fail_state[4]),
                        failed_keys,
                    )
        for (g, i), block in zip(locate, destination, strict=True):
            host_tables[g][i] = block
        job = HybridWriteback(
            request, checkpoint, host_tables, source, destination, retained, keys, guard, checkpoint.backup_generation
        )
        self._hybrid_writes.append(job)
        self._hybrid_jobs.add(checkpoint)
        return True

    def queue_swa_writeback(self, request, endpoint, entries):
        hybrid = self.hybrid
        if request_program(request) in hybrid.tree.forced_cold_programs or self.slot_bytes > self.writeback_bytes:
            return
        pool, gpu = self.cpu_block_pool, self._gpu_block_pool
        spans = hybrid.find_path(request.block_hashes, endpoint // hybrid.hash_size)
        n_spans = len(spans)
        host_invalid = hybrid.indexes[1].invalid
        span_idx = 0
        source, positions, retained = [], [], []
        for g, i, block in entries:
            if span_idx >= n_spans or i < spans[span_idx][0]:
                span_idx = 0
            while span_idx < n_spans and i >= spans[span_idx][1]:
                span_idx += 1
            if span_idx < n_spans and spans[span_idx][0] <= i:
                base_i, _, edge = spans[span_idx]
                if (edge.present[1].get(g, 0) >> i) & 1:
                    copy = hybrid._arrays(edge, g, 1)[i - base_i]
                    if copy is not None and copy.block_id not in host_invalid:
                        retained.append(copy)
                        continue
            key, tokens = hybrid.block_key(request.block_hashes, g, i)
            copy = pool.get_exact_cached_block(request.block_hashes[tokens // hybrid.hash_size - 1], g, tokens)
            if copy is not None:
                retained.append(copy)
            elif key not in self._hybrid_pending_keys:
                source.append(block)
                positions.append((g, i, key, tokens))
        if not source:
            return
        retained_refs = {block.block_id: (block, block.ref_cnt) for block in retained}
        source_refs = {block.block_id: (block, block.ref_cnt) for block in source}
        destination = None
        try:
            pool.touch(retained)
            gpu.touch(source)
            if len(source) > pool.get_num_free_blocks():
                return
            first_tokens = min(i for _, i, _, _ in positions) * hybrid.tree.page_size
            plan = self._host_writeback_plan(request, len(source), endpoint, first_tokens)
            if plan is None:
                return
            hybrid.prepare(plan)
            destination = pool.get_new_blocks(len(source))
        finally:
            pool.hybrid_tier_index.clear()
            if destination is None:
                pool.free_blocks(
                    block for block, refs in reversed(retained_refs.values()) for _ in range(block.ref_cnt - refs)
                )
                gpu.free_blocks(
                    block for block, refs in reversed(source_refs.values()) for _ in range(block.ref_cnt - refs)
                )
        positions = tuple(positions)
        hashes = tuple(request.block_hashes[: endpoint // hybrid.hash_size])
        guard = hybrid.begin_swa_writeback(hashes, {pos for g, pos, _, _ in positions if g == hybrid.full_group})
        job = SWAWriteback(endpoint, hashes, positions, source, destination, retained, guard)
        self._hybrid_pending_keys.update(key for _, _, key, _ in positions)
        self._hybrid_writes.append(job)
        self._hybrid_jobs.add(job)

    def _submit_hybrid_writeback(self, metadata):
        allowance = self.writeback_bytes // self.slot_bytes
        batch = []
        while self._hybrid_writes and allowance:
            job = self._hybrid_writes[0]
            start = job.cursor
            stop = min(start + allowance, len(job.source))
            count = stop - start
            job.cursor = stop
            job.pending += 1
            allowance -= count
            chunk_src = job.source[start:stop]
            metadata.store_gpu_blocks.extend(block.block_id for block in chunk_src)
            metadata.store_cpu_blocks.extend(block.block_id for block in job.destination[start:stop])
            batch.append((job, chunk_src))
            if stop == len(job.source):
                self._hybrid_writes.popleft()
        if batch:
            metadata.store_event = self._store_event_counter
            self._store_event_counter += 1
            self._hybrid_tickets[metadata.store_event] = batch, list(metadata.store_gpu_blocks)

    def _ack_hybrid_writeback(self, ticket, *, failed=False):
        batch, gpu_ids = self._hybrid_tickets.pop(ticket, ((), ()))
        if gpu_ids and self.policy_trace is not None:
            self.policy_trace.ack_store(gpu_ids)
        if not failed:
            self.hybrid_completed_d2h_blocks += sum(len(chunk) for _, chunk in batch)
        for job, chunk_src in batch:
            self._gpu_block_pool.free_blocks(reversed(chunk_src))
            job.pending -= 1
            if failed and not job.failed:
                if job.cursor < len(job.source):
                    self._hybrid_writes.remove(job)
                self._cancel_hybrid_writeback(job)
            if not job.pending and job.cursor == len(job.source):
                self._finish_hybrid_writeback(job)
        return batch, gpu_ids

    def _cancel_hybrid_writeback(self, job):
        if job.failed:
            return
        job.failed = True
        self._gpu_block_pool.free_blocks(reversed(job.source[job.cursor :]))
        job.cursor = len(job.source)
        self.hybrid.end_writeback(job.guard, drained=False)

    def _finish_hybrid_writeback(self, job):
        pool = self.cpu_block_pool
        try:
            if isinstance(job, SWAWriteback):
                job.failed = (
                    job.failed
                    or not self.hybrid.can_publish_swa_writeback(job.hashes)
                    or any(block.block_id in pool.hybrid_tier_index.invalid for block in job.retained)
                )
                if not job.failed:
                    entries = []
                    for (g, i, key, tokens), block in zip(job.positions, job.destination, strict=True):
                        pool._insert_block_hash(key, block, tokens)
                        entries.append((g, i, block))
                    entries.sort(key=lambda item: item[1])
                    self.hybrid.publish_swa(job.hashes, job.endpoint, entries, tier=1)
            elif (
                not job.failed
                and not job.checkpoint.orphaned
                and job.checkpoint.generation == job.guard[1]
                and job.checkpoint.backup_generation == job.backup_generation
                and not any(block.block_id in pool.hybrid_tier_index.invalid for block in job.retained)
            ):
                for block, (key, tokens) in zip(job.destination, job.keys, strict=True):
                    pool._insert_block_hash(key, block, tokens)
                self.hybrid.publish(job.request, job.checkpoint.covered_tokens, job.tables, tier=1, cp=job.checkpoint)
            else:
                job.failed = True
            if not job.failed:
                self.hybrid_d2h_blocks += len(job.destination)
        finally:
            if isinstance(job, SWAWriteback):
                self._hybrid_pending_keys.difference_update(key for _, _, key, _ in job.positions)
                self._hybrid_jobs.remove(job)
            else:
                self._hybrid_jobs.remove(job.checkpoint)
            pool.free_blocks(reversed(job.retained))
            self.hybrid.end_writeback(job.guard)
            pool.free_blocks(reversed(job.destination))

    def hybrid_pending(self):
        return self.hybrid is not None and bool(self._hybrid_jobs)

    def bind_dma_calibration(self, callback) -> None:
        self.calibrate_copy = callback
        self._issued_h2d = {}

    def bind_tree(self, tree: _TransferTree) -> None:
        if self._tree is not None and self._tree is not tree:
            raise RuntimeError("MORI transfer controller is already bound")
        self._tree = tree

    def unbind_tree(self, tree: _TransferTree) -> None:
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

    def queue_writeback(self, gpu_ids: list[int], cpu_blocks: list[KVCacheBlock], *, retire: bool = True) -> None:
        assert len(gpu_ids) == len(cpu_blocks)
        pool = self._gpu_block_pool
        assert pool is not None
        pool.touch([pool.blocks[block_id] for block_id in gpu_ids])
        self._in_flight_store_gpu_blocks.update(gpu_ids)
        if retire:
            self._eviction_store_gpu_ids.update(gpu_ids)
        self._pending_finished_stores.append(
            TransferMeta(
                gpu_ids,
                [block.block_id for block in cpu_blocks],
                [{} for _ in gpu_ids] if self.enable_kv_cache_events else None,
            )
        )

    def flush_inline_writeback(
        self,
        first_store: int = 0,
        gpu_ids: list[int] | None = None,
        *,
        retired: bool = False,
        metadata: SimpleCPUOffloadMetadata | None = None,
    ) -> bool:
        if metadata is not None:
            self._submit_hybrid_writeback(metadata)
            return metadata.store_event >= 0
        assert gpu_ids is not None
        writeback = self.inline_eviction_writeback
        if writeback is None:
            return False
        if retired and self.inline_retired_writeback is not None:
            writeback = self.inline_retired_writeback
        stores = self._pending_finished_stores[first_store:]
        cpu_ids = [block_id for store in stores for block_id in store.cpu_block_ids]
        trace = self.policy_trace
        if trace is not None:
            trace.issue_store(gpu_ids)
        writeback(gpu_ids, cpu_ids)
        if trace is not None:
            trace.ack_store(gpu_ids)
        del self._pending_finished_stores[first_store:]
        for store in stores:
            self._in_flight_store_gpu_blocks.difference_update(store.gpu_block_ids)
            self._process_store_completion(store.gpu_block_ids, store.cpu_block_ids, store.block_meta)
        logger.info_once("MORI eviction writeback completes before the local scheduler selects its forward")
        return True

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
        if self._tree is not None:
            self._tree.discard_load_intent(req_id)
        if (ancestors := self._prefetch_pins.pop(req_id, None)) is not None:
            if self._tree is not None:
                self._tree.release_load(req_id)
            self._gpu_block_pool.free_blocks(reversed(ancestors))
        return super()._cleanup_load_request(req_id)

    def get_num_new_matched_tokens(self, request: Request, num_computed_tokens: int) -> tuple[int | None, bool]:
        if self.hybrid is not None:
            offer = self._hybrid_offer(request)
            if offer.local != num_computed_tokens:
                return 0, False
            external = offer.total - offer.local
            return external, bool(external)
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
        if self.hybrid is not None:
            return
        super().update_state_after_alloc(request, blocks, num_external_tokens)
        if self._tree is not None and num_external_tokens:
            state = self._reqs_to_load.get(request.request_id)
            if state is not None:
                self._project_load(request.request_id, state.transfer_meta)

    def release_unused_hits(self) -> None:
        # A deferred allocation did not claim these lookup-only pins.
        for hit in self._pending_cpu_hits.values():
            self._free_pending_cpu_hit(hit)
        self._pending_cpu_hits.clear()

    def build_connector_meta(self, scheduler_output: SchedulerOutput) -> SimpleCPUOffloadMetadata:
        tree = self._tree
        if tree is not None:
            tree.drain_exclusive_loads()
        metadata = super().build_connector_meta(scheduler_output)
        if self.hybrid is not None:
            if (joint := self.hybrid.joint) is not None and metadata.load_gpu_blocks:
                submitted = monotonic()
                for rid in metadata.load_event_to_reqs[metadata.load_event]:
                    state = self._reqs_to_load[rid]
                    state.submit_time = submitted
                    state.submit_step = joint.current_step
            self.flush_inline_writeback(metadata=metadata)
        if self.calibrate_copy is not None and metadata.load_gpu_blocks:
            self._issued_h2d[metadata.load_event] = len(metadata.load_gpu_blocks)
            self.inflight_h2d_pages += len(metadata.load_gpu_blocks)
        if (trace := self.policy_trace) is not None:
            if metadata.load_gpu_blocks:
                trace.issue_load(
                    metadata.load_event,
                    len(metadata.load_gpu_blocks),
                    {
                        ref: len(self._reqs_to_load[ref].transfer_meta.gpu_block_ids)
                        for ref in metadata.load_event_to_reqs[metadata.load_event]
                    },
                )
            if metadata.store_gpu_blocks:
                trace.issue_store(metadata.store_gpu_blocks)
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
        tree = self._tree
        if self.hybrid is not None:
            finished = connector_output.finished_recving or set()
            failed = connector_output.failed_recving or set()
            trace = self.policy_trace
            for rid in finished & self._abandoned_reqs_to_load.keys():
                if trace is not None:
                    trace.ack_load(self._abandoned_reqs_to_load[rid].load_event, rid)
                self._cleanup_load_request(rid)
            connector_output.finished_recving = finished & self._reqs_to_load.keys()
            self.hybrid.restore_disabled.update(connector_output.finished_recving & failed)
            meta = connector_output.kv_connector_worker_meta
            self._failed_hybrid_tickets.update(
                set(getattr(meta, "failed_store_events", ())) & self._hybrid_tickets.keys()
            )
            if (joint := self.hybrid.joint) is not None:
                for (direction, _), (size, elapsed) in getattr(meta, "dma_samples", {}).items():
                    joint.physical.observe_dma(direction, size, elapsed)
                now = monotonic()
                poll_window = 0.0 if joint.last_poll_at is None else max(0.0, now - joint.last_poll_at)
                events = {}
                for rid in connector_output.finished_recving - failed:
                    state = self._reqs_to_load[rid]
                    if not state.finished and not state.request.is_finished():
                        if state.submit_time is not None:
                            event = state.load_event
                            pages = len(state.transfer_meta.cpu_block_ids)
                            pages += events[event][2] if event in events else 0
                            events[event] = state.submit_time, state.submit_step, pages
                        blocks = self.cpu_block_pool.blocks
                        joint.restored(
                            [
                                (blocks[i].block_hash, blocks[i].block_hash_num_tokens)
                                for i in state.transfer_meta.cpu_block_ids
                            ],
                            now,
                        )
                for submit, step, pages in events.values():
                    joint.physical.observe_restore_wall(
                        max(0.0, now - submit),
                        pages,
                        poll_window=poll_window,
                        steps_elapsed=None if step is None else joint.current_step - step,
                    )
            if (index := tree.v8) is not None and index.v9 is not None:
                for (direction, _), (size, elapsed) in getattr(meta, "dma_samples", {}).items():
                    index.v9.physical.observe_dma(direction, size, elapsed)
            if trace is not None:
                trace.counters["failed_receives"] += len(failed)
                for rid in connector_output.finished_recving:
                    state = self._reqs_to_load[rid]
                    trace.ack_load(state.load_event, rid)
            if getattr(meta, "workers_by_store", None):
                for ticket, workers in meta.workers_by_store.items():
                    if ticket not in self._hybrid_tickets:
                        continue
                    registered = self._hybrid_worker_acks.setdefault(ticket, set())
                    registered.update(workers)
                    if len(registered) >= self._expected_worker_count:
                        self._process_store_event(ticket)
                        del self._hybrid_worker_acks[ticket]
                connector_output.kv_connector_worker_meta = None
                try:
                    super().update_connector_output(connector_output)
                finally:
                    connector_output.kv_connector_worker_meta = meta
            else:
                super().update_connector_output(connector_output)
            return
        if self.calibrate_copy is not None:
            invalid = connector_output.invalid_block_ids or ()
            for ref in connector_output.finished_recving or ():
                if (state := self._reqs_to_load.get(ref)) is not None and state.load_event is not None:
                    event = state.load_event
                    pages = self._issued_h2d.pop(event, 0)
                    if pages:
                        self.inflight_h2d_pages -= pages
                        self.calibrate_copy("h2d", event, valid=not invalid)
        if (trace := self.policy_trace) is not None:
            trace.counters["invalid_transfer_pages"] += len(connector_output.invalid_block_ids or ())
            for ref in connector_output.finished_recving or ():
                if (state := self._reqs_to_load.get(ref)) is not None:
                    trace.ack_load(state.load_event, ref)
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

    def _process_store_event(self, event_idx: int) -> None:
        if self.hybrid is not None:
            self._ack_hybrid_writeback(event_idx, failed=event_idx in self._failed_hybrid_tickets)
            self._failed_hybrid_tickets.discard(event_idx)
            return
        trace = self.policy_trace
        if trace is None:
            super()._process_store_event(event_idx)
            return
        transfer = self._store_event_to_blocks.get(event_idx) or self._abandoned_store_event_to_blocks.get(event_idx)
        super()._process_store_event(event_idx)
        if transfer is not None:
            trace.ack_store(transfer.gpu_block_ids)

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
        # Native completion publishes hashes and events, then drops transfer refs.
        super()._process_store_completion(gpu_block_ids, cpu_block_ids, block_meta)
        self._eviction_store_gpu_ids.difference_update(eviction_sources)
        if tree is not None:
            tree.retire_writeback_sources(eviction_sources)

    def _release_transfer_refs(self, transfer: TransferMeta) -> None:
        self._eviction_store_gpu_ids.difference_update(transfer.gpu_block_ids)
        super()._release_transfer_refs(transfer)

    def request_finished(self, request: Request, block_ids: list[int]) -> tuple[bool, dict[str, Any] | None]:
        if self._tree is not None:
            self._tree.release_load(request.request_id)
        return super().request_finished(request, block_ids)

    def request_finished_all_groups(
        self, request: Request, block_ids: tuple[list[int], ...]
    ) -> tuple[bool, dict[str, Any] | None]:
        result = self.request_finished(request, block_ids=[])
        if self._tree is not None:
            self._tree.drain_exclusive_loads()
        return result

    def reset(self) -> bool:
        if self.hybrid_pending():
            pending = {id(job): job for job in self._hybrid_writes}
            for batch, _ in self._hybrid_tickets.values():
                pending.update((id(job), job) for job, _ in batch)
            self._hybrid_writes.clear()
            for job in pending.values():
                self._cancel_hybrid_writeback(job)
                if not job.pending:
                    self._finish_hybrid_writeback(job)
        if self._tree is not None:
            self._tree.reset_loads()
        reset = super().reset()
        return reset and not self.hybrid_pending()
