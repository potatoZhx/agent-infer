# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""Faithful MORI Hybrid Scheduler backed by authoritative HybridHiRadix."""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from threading import RLock, get_ident

from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator
from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.request_queue import FCFSRequestQueue, SchedulingPolicy
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec, SlidingWindowSpec
from vllm.v1.request import Request, RequestStatus

from agentinfer.agentcache.mori.engine.hybrid_connector import HybridMoriCPUOffloadConnector
from agentinfer.agentcache.mori.engine.hybrid_kv.block_pool import HybridMoriBlockPool
from agentinfer.agentcache.mori.engine.hybrid_kv.budget import HybridKVAdmissionBudget
from agentinfer.agentcache.mori.engine.hybrid_kv.hiradix import HybridHiRadix
from agentinfer.agentcache.mori.engine.hybrid_kv.kv_cache_manager import HybridMoriKVCacheManager
from agentinfer.scheduling.mori.config import MoriHybridKVLayout

logger = init_logger("vllm.agentinfer.mori.hybrid_scheduler")
_CONSTRUCTION_LOCK = RLock()
_COLD_PREFIX_TOKENS = 32
_ACTIVE_LPM_LIMIT = 128


def validate_hybrid_kv_layout(vllm_config, kv_cache_config) -> MoriHybridKVLayout:
    parallel = vllm_config.parallel_config
    if (parallel.tensor_parallel_size, parallel.data_parallel_size, parallel.prefill_context_parallel_size) != (
        1,
        1,
        1,
    ):
        raise ValueError("MORI hybrid requires TP=DP=PCP=1")
    if SchedulingPolicy(vllm_config.scheduler_config.policy) is not SchedulingPolicy.FCFS:
        raise ValueError("MORI hybrid requires FCFS scheduling")
    if not vllm_config.cache_config.enable_prefix_caching or vllm_config.speculative_config is not None:
        raise ValueError("MORI hybrid requires prefix caching and no speculative decoding")

    specs = tuple(group.kv_cache_spec for group in kv_cache_config.kv_cache_groups)
    if {type(spec) for spec in specs} not in ({FullAttentionSpec, SlidingWindowSpec}, {FullAttentionSpec, MambaSpec}):
        raise ValueError("MORI hybrid requires FullAttention and either SlidingWindow or Mamba groups")
    size, hash_size = resolve_kv_cache_block_sizes(kv_cache_config, vllm_config)
    if size != hash_size or any(spec.block_size != size for spec in specs):
        raise ValueError("MORI hybrid requires equal group, scheduler and hash block sizes")

    full = 0
    swa = []
    swa_steady = []
    swa_hits = []
    mamba = []
    for spec in specs:
        if isinstance(spec, FullAttentionSpec):
            if spec.sliding_window is not None or spec.attention_chunk_size is not None:
                raise ValueError("MORI hybrid requires unrestricted FullAttention groups")
            full += 1
        elif isinstance(spec, SlidingWindowSpec):
            admission = spec.max_admission_blocks_per_request(
                vllm_config.max_in_flight_tokens, vllm_config.model_config.max_model_len
            )
            swa.append(admission)
            swa_hits.append(max(1, cdiv(spec.sliding_window - 1, size)))
            swa_steady.append(min(admission, cdiv(spec.sliding_window - 1 + spec.extra_retained_tokens, size) + 1))
        else:
            if spec.mamba_cache_mode != "align" or spec.num_speculative_blocks:
                raise ValueError("MORI hybrid requires Mamba align mode without speculative blocks")
            bound = spec.max_memory_usage_bytes(vllm_config) // spec.page_size_bytes
            mamba.append(max(bound, 3) if vllm_config.scheduler_config.async_scheduling else bound)
    return MoriHybridKVLayout(
        size,
        full,
        tuple(swa),
        tuple(mamba),
        swa_steady_blocks=tuple(swa_steady),
        swa_hit_blocks=tuple(swa_hits),
    )


@contextmanager
def _hybrid_gpu_constructors(kv_cache_config):
    """Install HybridMoriKVCacheManager and HybridMoriBlockPool for hybrid engine creation."""
    from vllm.v1.core import kv_cache_coordinator
    from vllm.v1.core.sched import scheduler as vllm_scheduler

    thread_id = get_ident()
    with _CONSTRUCTION_LOCK:
        orig_mgr = vllm_scheduler.KVCacheManager
        orig_pool = kv_cache_coordinator.BlockPool

        def make_pool(*args, **kwargs):
            cls = HybridMoriBlockPool if get_ident() == thread_id else orig_pool
            return cls(*args, **kwargs)

        def make_mgr(*args, **kwargs):
            cfg = kwargs.get("kv_cache_config", args[0] if args else None)
            if get_ident() == thread_id and cfg is kv_cache_config:
                return HybridMoriKVCacheManager(*args, **kwargs)
            return orig_mgr(*args, **kwargs)

        kv_cache_coordinator.BlockPool = make_pool
        vllm_scheduler.KVCacheManager = make_mgr
        try:
            yield
        finally:
            vllm_scheduler.KVCacheManager = orig_mgr
            kv_cache_coordinator.BlockPool = orig_pool


class _HybridMoriSchedulerMixin:
    """Bind authoritative HybridHiRadix and physical-slot MORI admission around native vLLM."""

    program_admission = None

    def __init__(
        self, vllm_config, kv_cache_config, structured_output_manager, block_size, hash_block_size=None, *args, **kwargs
    ):
        self.kv_layout = validate_hybrid_kv_layout(vllm_config, kv_cache_config)
        if block_size != self.kv_layout.block_size or hash_block_size not in (None, block_size):
            raise ValueError("Hybrid MORI scheduler block sizes differ from resolved layout")
        with _hybrid_gpu_constructors(kv_cache_config):
            super().__init__(
                vllm_config, kv_cache_config, structured_output_manager, block_size, hash_block_size, *args, **kwargs
            )
        if not isinstance(self.waiting, FCFSRequestQueue) or not isinstance(self.kv_holding_waiting, FCFSRequestQueue):
            raise ValueError("Hybrid MORI requires native FCFS request queues")
        if not isinstance(self.kv_cache_manager, HybridMoriKVCacheManager):
            raise RuntimeError("Hybrid MORI scheduler requires HybridMoriKVCacheManager")
        if not isinstance(self.kv_cache_manager.coordinator, HybridKVCacheCoordinator):
            raise ValueError("Hybrid MORI requires native HybridKVCacheCoordinator")
        if not isinstance(self.connector, HybridMoriCPUOffloadConnector):
            raise ValueError("Hybrid MORI requires HybridMoriCPUOffloadConnector")

        self.kv_cache_manager.bind_hiradix(vllm_config, kv_cache_config, self.connector, page_size=block_size)
        self.hybrid_tree: HybridHiRadix = self.kv_cache_manager.hiradix
        self.hybrid_offload = self.connector.scheduler_manager
        self.hybrid_offload.scheduler = self
        self.hybrid_budget = HybridKVAdmissionBudget(self.kv_layout, vllm_config.max_in_flight_tokens)
        self.hybrid_counters = Counter()

    @property
    def tree_cache(self) -> HybridHiRadix:
        return self.hybrid_tree

    def _order_waiting(self, requests: list[Request]) -> list[Request]:
        """Rank ready waiting requests by HBM hit depth, then Mixed hit depth, deferring duplicate cold prefixes."""
        if len(requests) > _ACTIVE_LPM_LIMIT or len(requests) <= 1:
            return requests
        cold = set()
        page_size = self.block_size
        cold_page = _COLD_PREFIX_TOKENS // page_size - 1
        ranked = []
        cache = self.kv_cache_manager
        for idx, request in enumerate(requests):
            hbm_tokens = mixed_tokens = missing = 0
            if not request.skip_reading_prefix_cache and request.num_computed_tokens == 0:
                res = cache.lookup_cached(request)
                hbm_tokens = res.hbm_tokens
                mixed_tokens = res.mixed_tokens
                missing = res.missing_host_blocks
            duplicate = False
            if hbm_tokens <= _COLD_PREFIX_TOKENS <= request.num_tokens and not request.skip_reading_prefix_cache:
                if _COLD_PREFIX_TOKENS % page_size == 0 and cold_page < len(request.block_hashes):
                    key = request.block_hashes[cold_page]
                else:
                    lora = request.lora_request
                    key = (
                        request.cache_salt,
                        lora.lora_int_id if lora is not None else None,
                        tuple(request.all_token_ids[:_COLD_PREFIX_TOKENS]),
                    )
                duplicate = key in cold
                cold.add(key)
            ranked.append((duplicate, -hbm_tokens, -mixed_tokens, missing, idx, request))
        ranked.sort(key=lambda row: row[:5])
        return [row[-1] for row in ranked]

    def _incumbents_continuation(self, exclude: Request | None = None) -> int:
        cache = self.kv_cache_manager
        claimed_sparse: set[int] = set()
        quotes = []
        for req in self.running:
            if req is exclude or req.is_finished():
                continue
            lookup = cache.lookup_cached(req) if req.num_computed_tokens == 0 else None
            quotes.append(self.hybrid_budget.continuation(req, cache, lookup=lookup, claimed_sparse=claimed_sparse))
        return self.hybrid_budget.aggregate(quotes)

    def _waiting_fits_lifetime(self, request: Request) -> bool:
        """Joint physical-slot check across incumbents + async-loading waiters + incoming continuation."""
        cache = self.kv_cache_manager
        pool = cache.block_pool
        free = pool.get_num_free_blocks() - cache.watermark_blocks
        inc_cache = getattr(self, "_step_incumbent_cache", None)
        if inc_cache is None:
            claimed_base: set[int] = set()
            inc_quotes = []
            seen: set[str] = set()
            for req in self.running:
                if req.is_finished():
                    continue
                seen.add(req.request_id)
                inc_quotes.append(self.hybrid_budget.continuation(req, cache, claimed_sparse=claimed_base))
            for req in self.deferred_waiting:
                if req.request_id in seen or req.is_finished():
                    continue
                if req.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
                    seen.add(req.request_id)
                    inc_quotes.append(self.hybrid_budget.continuation(req, cache, claimed_sparse=claimed_base))
            base_quote = self.hybrid_budget.combine(inc_quotes)
            self._step_incumbent_cache = (base_quote, claimed_base)
        else:
            base_quote, claimed_base = inc_cache

        claimed_sparse = set(claimed_base)
        lookup = cache.lookup_cached(request) if request.num_computed_tokens == 0 else None
        inc_req = self.hybrid_budget.continuation(request, cache, lookup=lookup, claimed_sparse=claimed_sparse)
        total_demand = self.hybrid_budget.blocks(self.hybrid_budget.combine((base_quote, inc_req)))
        return total_demand <= free

    def _guard_allocate_slots(self, native_allocate, request: Request, num_new_tokens: int, **kwargs):
        waiting = request.status in (RequestStatus.WAITING, RequestStatus.PREEMPTED)
        if waiting and request not in self.running:
            if not self._waiting_fits_lifetime(request):
                self.hybrid_counters["physical_admission_rejections"] += 1
                return None
        blocks = native_allocate(request, num_new_tokens, **kwargs)
        if waiting and blocks is not None:
            self._step_incumbent_cache = None
        if blocks is None and waiting:
            self.hybrid_counters["allocation_failures"] += 1
        return blocks

    def schedule(self, throttle_prefills: bool = False):
        tree = self.hybrid_tree
        tree.epoch += 1
        self._step_incumbent_cache = None
        cache = self.kv_cache_manager
        free_before = cache.block_pool.get_num_free_blocks()

        # Apply read-only LPM ranking on waiting queue before native schedule picks candidates.
        if self.waiting and len(self.waiting) > 1:
            ready = [req for req in self.waiting if req.status in (RequestStatus.WAITING, RequestStatus.PREEMPTED)]
            if len(ready) > 1:
                ranked = iter(self._order_waiting(ready))
                ready_set = set(ready)
                old_waiting = list(self.waiting)
                self.waiting.clear()
                self.waiting.extend(next(ranked) if req in ready_set else req for req in old_waiting)

        native_allocate = cache.allocate_slots
        previous_alloc = vars(cache).get("allocate_slots")
        cache.allocate_slots = lambda req, n, **kw: self._guard_allocate_slots(native_allocate, req, n, **kw)
        try:
            output = super().schedule(throttle_prefills)
        finally:
            if previous_alloc is None:
                del cache.allocate_slots
            else:
                cache.allocate_slots = previous_alloc
            # Release any unconsumed lookup pins on requests deferred or skipped this step.
            self.hybrid_offload.release_unused_hits()

        self.hybrid_counters["preemptions"] += len(output.preempted_req_ids or ())
        meta = output.kv_connector_metadata
        if meta is not None:
            self.hybrid_counters["h2d_blocks"] += len(meta.load_gpu_blocks)
            self.hybrid_counters["d2h_blocks"] += len(meta.store_gpu_blocks)
            self.hybrid_counters["h2d_batches"] += int(bool(meta.load_gpu_blocks))
            self.hybrid_counters["d2h_batches"] += int(bool(meta.store_gpu_blocks))

        committed = {req_id for req_id, tokens in output.num_scheduled_tokens.items() if tokens > 0}
        if self.program_admission is not None:
            self.program_admission.on_native_step_complete(
                committed,
                computed_tokens={req_id: self.requests[req_id].num_computed_tokens for req_id in committed},
                capacity_changed=cache.block_pool.get_num_free_blocks() > free_before,
            )
        return output

    def finish_requests(self, request_ids, finished_status):
        finished = super().finish_requests(request_ids, finished_status)
        if finished and self.program_admission is not None:
            removed = [req.request_id for req in finished if req.request_id not in self.requests]
            if removed:
                self.program_admission.on_native_requests_finished(removed)
        return finished

    def update_from_output(self, scheduler_output, model_runner_output):
        cache = self.kv_cache_manager
        free_before = cache.block_pool.get_num_free_blocks()
        previous_outputs = {
            req_id: req.num_output_tokens
            for req_id in model_runner_output.req_ids
            if (req := self.requests.get(req_id)) is not None
        }
        connector_output = model_runner_output.kv_connector_output
        # A receive ACK can free an aborted request without emitting a request output.
        receiving = (
            self.requests.keys() & (connector_output.finished_recving or ()) if connector_output is not None else set()
        )
        result = super().update_from_output(scheduler_output, model_runner_output)

        for req_id, prev_out in previous_outputs.items():
            req = self.requests.get(req_id)
            if req is not None and not req.is_finished():
                confirmed = req.num_computed_tokens - getattr(req, "num_in_flight_tokens", 0)
                stamp_now = prev_out == 0 and req.num_output_tokens > 0
                cache.confirm_hiradix(req, confirmed, stamp=stamp_now)

        completed = {
            entry.request_id
            for batch in result.values()
            for entry in batch.outputs
            if entry.finish_reason is not None and entry.request_id not in self.requests
        }
        completed.update(receiving.difference(self.requests))
        if self.program_admission is not None:
            if completed:
                self.program_admission.on_native_requests_finished(completed)
            elif cache.block_pool.get_num_free_blocks() > free_before:
                self.program_admission.on_native_step_complete(capacity_changed=True)
        return result

    def shutdown(self) -> None:
        try:
            super().shutdown()
        finally:
            self.kv_cache_manager.close_hiradix(self.connector)


class HybridMoriScheduler(_HybridMoriSchedulerMixin, Scheduler):
    """Synchronous MORI Hybrid scheduler with authoritative HybridHiRadix."""


class HybridMoriAsyncScheduler(_HybridMoriSchedulerMixin, AsyncScheduler):
    """Asynchronous MORI Hybrid scheduler with authoritative HybridHiRadix."""


MoriHybridScheduler = HybridMoriScheduler
MoriHybridAsyncScheduler = HybridMoriAsyncScheduler
