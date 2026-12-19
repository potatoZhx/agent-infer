# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""MORI request selection and two-tier cache scheduling on native vLLM queues."""

from __future__ import annotations

from bisect import bisect_left
from collections import deque
from dataclasses import dataclass, field, replace
from itertools import chain
from time import monotonic, thread_time_ns

from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv, round_up
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.request_queue import FCFSRequestQueue
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs
from vllm.v1.request import Request, RequestStatus

from agentinfer.agentcache.mori.connector import MoriCPUOffloadConnector
from agentinfer.agentcache.mori.decision_trace import DecisionTrace
from agentinfer.agentcache.mori.hiradix import LOAD_BACK_THRESHOLD, HiRadix, V8Protection
from agentinfer.agentcache.mori.ipc import ATTEMPT_ARG
from agentinfer.agentcache.mori.kv_cache_manager import MoriKVCacheManager
from agentinfer.agentcache.mori.programs import request_program
from agentinfer.agentcache.mori.schedule_batch import ScheduleBatch
from agentinfer.agentcache.mori.vllm_compat import (
    install_mori_inline_eviction_writeback,
    install_mori_request_preprocessing,
    mori_gpu_constructors,
)
from agentinfer.scheduling.clean_joint.core import quadratic_prefill_cost
from agentinfer.scheduling.clean_joint.v8 import (
    WAITING_SCORE_AGE_S,
    DrainWitness,
    horizon_pages,
    page_deficit,
    tail_preference,
    waiting_score,
)
from agentinfer.scheduling.domain import ProgramRef

logger = init_logger("vllm.agentinfer.mori.scheduler")

_MAX_NEW_TOKENS = 4096
_INITIAL_NEW_TOKEN_RATIO = 0.7
_MIN_NEW_TOKEN_RATIO = _INITIAL_NEW_TOKEN_RATIO * 0.14
_RATIO_DECAY = (_INITIAL_NEW_TOKEN_RATIO - _MIN_NEW_TOKEN_RATIO) / 600
_COLD_PREFIX_TOKENS = 32
_ACTIVE_LPM_LIMIT = 128
_MAX_PREFILL_TOKENS = 16384
_RETRACT_DECODE_STEPS = 20
_WAITING_READY = (RequestStatus.WAITING, RequestStatus.PREEMPTED)


def prefill_output_reserve(request: Request) -> int:
    return min(max(request.max_tokens - request.num_output_tokens, 0), _MAX_NEW_TOKENS)


@dataclass
class PrefillBatch:
    tokens: int = 0
    token_caps: dict[str, int] = field(default_factory=dict)
    waiting: list[Request] = field(default_factory=list)
    holding: list[Request] = field(default_factory=list)
    protected: set[int] = field(default_factory=set)
    planned_host: set[int] = field(default_factory=set)
    needs_host_load: bool = False
    full: bool = False

    def add_extend(self, request: Request, tokens: int) -> None:
        self.token_caps[request.request_id] = tokens
        self.tokens += tokens


@dataclass(slots=True)
class _V8Offer:
    request: Request
    protection: V8Protection
    horizon: int
    demand: int
    issue: int
    host_pages: int
    repins: int
    tokens: int
    watermark: int
    reserve: int
    capped: bool


@dataclass(frozen=True, slots=True)
class _V8AdmissionMiss:
    revision: tuple[int, int]
    ready_ids: frozenset[str]
    ledger_ids: frozenset[str]
    drain: DrainWitness | None
    free: int
    unused: int
    host_free: int
    room: int
    hot: int
    external_slots: int
    limit: int
    wake_at: float


class _V8Commitments:
    """Claims remaining after the allocations already present in native tables."""

    def __init__(self, scheduler, chunked, decode, holding):
        self.owner = scheduler
        self.manager = scheduler.kv_cache_manager
        self.groups = {}
        self.requests = {}
        self.outstanding = {}
        self.pages = 0
        for group, requests in (
            ("chunked", chunked),
            ("decode", decode),
            ("holding", holding),
            ("holding", scheduler._inflight_prefills),
        ):
            for request in requests:
                rid = request.request_id
                if rid not in self.requests and not request.is_finished():
                    self.groups[rid] = group
                    self.update(request)

        self.external_slots = max(
            0,
            scheduler.num_waiting_for_streaming_input
            - sum(request.status == RequestStatus.WAITING_FOR_STREAMING_REQ for request in self.requests.values()),
        )

    def horizon(self, request, frontier, lookahead, *, solo=False):
        owner = self.owner
        tree = owner.tree_cache
        capacity = tree.device.pool.num_gpu_blocks - 1
        pages = horizon_pages(
            request.num_tokens,
            prefill_output_reserve(request),
            frontier,
            lookahead,
            owner.max_model_len,
            owner.block_size,
        )
        capped = (
            (solo or request.request_id in tree.v8.capped)
            and pages > capacity
            and max(frontier + lookahead, request.num_tokens) <= capacity * owner.block_size
        )
        return (capacity if capped else pages), capped

    def update(self, request, scheduled=0, group=None):
        owner = self.owner
        rid = request.request_id
        if group is not None:
            self.groups[rid] = group
        self.requests[rid] = request
        frontier = request.num_computed_tokens + scheduled
        if (
            not scheduled
            and request.status == RequestStatus.RUNNING
            and owner.current_step >= request.next_decode_eligible_step
        ):
            frontier += (
                max(
                    0,
                    min(
                        owner._prefill_step_budget(),
                        request.num_tokens + request.num_output_placeholders - frontier,
                        owner.max_model_len - frontier - owner.num_sampled_tokens_per_step,
                    ),
                )
                if not request.num_output_placeholders
                or (frontier + 2 - request.num_output_placeholders < request.num_prompt_tokens + request.max_tokens)
                else 0
            )
        horizon, _ = self.horizon(request, frontier, owner.num_lookahead_tokens)
        outstanding = max(0, horizon - self.manager.v8_attached(rid))
        if not owner.dense_kv:
            outstanding = max(outstanding, self.manager.v8_count(request, horizon * owner.block_size, 0))
        self.pages += outstanding - self.outstanding.get(rid, 0)
        self.outstanding[rid] = outstanding

    def totals(self):
        totals = dict.fromkeys(("chunked", "decode", "holding"), 0)
        for rid, pages in self.outstanding.items():
            totals[self.groups[rid]] += pages
        return totals


class MoriScheduler(Scheduler):
    """Choose MORI batches from native vLLM queues using the manager's HiRadix."""

    max_prefill_tokens = _MAX_PREFILL_TOKENS
    _full_prefill_running: set[Request] | None = None
    _overlap = True
    dense_kv = True
    _previous_step_had_forward = False
    _rebind_confirmed_pages = False
    decision_trace = None
    policy_trace = None

    def __init__(self, vllm_config, kv_cache_config, *args, **kwargs):
        async_enabled = isinstance(self, AsyncScheduler)
        if vllm_config.scheduler_config.async_scheduling is not async_enabled:
            raise ValueError("The MORI scheduler class must match vLLM's async scheduling mode")
        if vllm_config.parallel_config.data_parallel_size != 1:
            raise ValueError("MORI requires a single data-parallel rank")

        with mori_gpu_constructors(vllm_config, kv_cache_config):
            super().__init__(vllm_config, kv_cache_config, *args, **kwargs)

        manager = self.kv_cache_manager
        if not isinstance(manager, MoriKVCacheManager):
            raise RuntimeError("MORI scheduler requires its own KV cache manager")
        self._overlap = async_enabled
        self.pp_size = vllm_config.parallel_config.pipeline_parallel_size
        try:
            self._initialize_hiradix()
            tree = self.tree_cache
            self.prefix_hash_capacity = (
                tree.device.pool.num_gpu_blocks + tree.host.pool.num_gpu_blocks - 2
            ) * self.block_size
            install_mori_request_preprocessing()
            install_mori_inline_eviction_writeback()
        except BaseException:
            try:
                super().shutdown()
            finally:
                manager.close_hiradix(self.connector)
            raise

    @property
    def tree_cache(self) -> HiRadix:
        tree = self.kv_cache_manager.hiradix
        assert tree is not None
        return tree

    def _initialize_hiradix(self) -> None:
        step_budget = self._prefill_step_budget()
        if (layout := getattr(self, "kv_cache_config", None)) is not None:
            self.dense_kv = len(layout.kv_cache_groups) == 1
        if self.scheduler_config.enable_chunked_prefill:
            if step_budget <= 0 or self.dense_kv and step_budget % self.block_size:
                raise ValueError(
                    f"MORI chunked prefill requires a positive step budget divisible by block_size "
                    f"(step budget={step_budget}, block_size={self.block_size})"
                )
        elif step_budget < self.max_model_len:
            raise ValueError(
                f"MORI without chunked prefill requires the step budget ({step_budget}) "
                f"to cover max_model_len ({self.max_model_len})"
            )
        self.new_token_ratio = _INITIAL_NEW_TOKEN_RATIO
        self.failed_decodes: set[str] = set()
        settings = self.vllm_config.additional_config.get("agentcache", {})
        self.max_prefill_tokens = settings.get("mori_max_prefill_tokens", _MAX_PREFILL_TOKENS)
        if type(self.max_prefill_tokens) is not int or self.max_prefill_tokens <= 0:
            raise ValueError("mori_max_prefill_tokens must be a positive integer")
        if not isinstance(self.waiting, FCFSRequestQueue) or self.dense_kv and self.hash_block_size != self.block_size:
            raise ValueError("MORI HiRadix requires FCFS queues and one hash per allocation page")
        if self.vllm_config.speculative_config is not None:
            raise ValueError("MORI HiRadix currently supports non-speculative generation")
        connector = self.connector
        if not isinstance(connector, MoriCPUOffloadConnector):
            raise ValueError("MORI HiRadix requires MoriCPUOffloadConnector")
        if self.dense_kv and connector.mori_batch_loads and self.needs_kv_cache_zeroing:
            raise ValueError("MORI batch loads require dense KV without block zeroing")
        # EngineCore dispatches each forward before scheduling the next. Only
        # this local dense V2 path can borrow pages before the first H2D ACK.
        share_issued_loads = connector.mori_batch_loads and (
            self.use_v2_model_runner
            and self.defer_block_free
            and self.parallel_config.pipeline_parallel_size == 1
            and not self.recompute_kv_load_failures
        )
        self.kv_cache_manager.bind_hiradix(
            self.vllm_config,
            self.kv_cache_config,
            connector,
            page_size=self.block_size,
            dense=self.dense_kv,
            use_v2_model_runner=self.use_v2_model_runner,
            share_issued_loads=share_issued_loads,
            release_replaced=self._free_cow_retained_blocks,
        )
        if settings.get("strategy") == "clean_joint":
            self.tree_cache.prefer_backed_hbm_eviction = True
        self._hybrid_output_window: deque[int] = deque((1024,), maxlen=128)
        self._hybrid_output_q90: int = 1024
        self._rebind_confirmed_pages = self.kv_cache_manager.release_replaced_hiradix_blocks is not None
        self.decision_trace = DecisionTrace.from_environment()

    def _reset_idle_ratio(self) -> None:
        self.new_token_ratio = _INITIAL_NEW_TOKEN_RATIO
        self._previous_step_had_forward = False
        manager = getattr(self, "kv_cache_manager", None)
        tree = getattr(manager, "hiradix", None)
        v8 = getattr(tree, "v8", None)
        if v8 is not None and getattr(v8, "v9", None) is not None:
            v8.v9.previous_forward = False

    def _order_waiting(self, requests):
        """SGLang LPM ranks the device prefix, then defers duplicate cold prefixes."""
        if len(requests) > _ACTIVE_LPM_LIMIT:
            return requests
        cold = set()
        tree = self.tree_cache
        page_size = tree.page_size
        cold_page = _COLD_PREFIX_TOKENS // page_size - 1
        ranked = []
        for request in requests:
            device_tokens = 0
            if not request.skip_reading_prefix_cache:
                depth = request.num_tokens // page_size
                device_tokens = tree.touch_prefix(request.block_hashes, depth, for_lpm=True) * page_size
            duplicate = False
            if device_tokens <= _COLD_PREFIX_TOKENS <= request.num_tokens and not request.skip_reading_prefix_cache:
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
            ranked.append((duplicate, 0 if duplicate else -device_tokens, request))
        ranked.sort(key=lambda row: row[:2])
        return [request for _, _, request in ranked]

    def _ready(self, request) -> bool:
        if request.status == RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR:
            grammar = request.structured_output_request
            return grammar is not None and grammar.grammar is not None
        return request.status in _WAITING_READY

    def _prefill_step_budget(self) -> int:
        # The worker's input-buffer capacity and the scheduler's issue limit
        # both bound a single forward, including when one is overridden.
        return min(self.max_num_scheduled_tokens, self.scheduler_config.max_num_batched_tokens)

    def _dense_reserve(self, request, *, residual=False):
        if hasattr(self, "lifecycle"):
            return self.lifecycle.policy.outputs.blind_cap(request, self.max_model_len, _MAX_NEW_TOKENS)
        return prefill_output_reserve(request) if residual else min(request.max_tokens, _MAX_NEW_TOKENS)

    def _prefer_prefill(self, chunked, decode, waiting, holding, ranked=None):
        tree = self.tree_cache
        page = tree.page_size
        batch = PrefillBatch()
        if not chunked and (not waiting and not holding or len(decode) >= self.max_num_active_reqs):
            return batch

        reserve = sum(self._dense_reserve(request, residual=True) * self.new_token_ratio for request in decode)
        current = self.kv_cache_manager.block_pool.get_num_free_blocks() * page
        available = current - reserve
        budget = self._prefill_step_budget()
        chunking = self.scheduler_config.enable_chunked_prefill
        input_budget = self.max_prefill_tokens
        for request in chunked:
            remaining = request.num_tokens - request.num_computed_tokens
            chunk_space = min(budget, int(available))
            step = min(remaining, chunk_space if chunk_space > 0 else budget)
            if step > 0:
                batch.add_extend(request, step)
                padded = round_up(step, page)
                budget -= padded
                input_budget -= padded
                current -= padded + page
                available -= padded + page
                if step == remaining:
                    available -= self._dense_reserve(request)

        if ranked is None:
            ranked = self._order_waiting([request for request in waiting if self._ready(request)])
        holding_ranked = [request for request in holding if self._ready(request)]
        remaining_slots = self.max_num_active_reqs - len(decode) - len(chunked)
        # These prefills can join resident requests on the next decode step.
        lora_config = self.lora_config
        if lora_config is not None:
            active_loras = {req.lora_request.lora_int_id for req in self.running if req.lora_request is not None}
        for request in (*holding_ranked, *ranked):
            if remaining_slots <= 0:
                batch.full = bool(decode or batch.tokens)
                break
            if lora_config is not None and request.lora_request is not None:
                if len(active_loras) >= lora_config.max_loras and request.lora_request.lora_int_id not in active_loras:
                    continue
            # A waiter with attached KV resumes from its existing frontier.
            # For fresh admissions, the second lookup after LPM sets recency.
            computed = request.num_computed_tokens
            device, host = (
                ([], [])
                if computed
                else tree.request_match(request, mark_load=True, include_loading=True, plan_load=True)
            )
            if tree.waits_for_load(device, host):
                if self.policy_trace is not None:
                    self.policy_trace.blocked(request, "inflight_copy")
                continue
            borrowed = 0
            for block in host:
                if block.block_id not in batch.planned_host:
                    break
                borrowed += 1
            if borrowed:
                host = host[borrowed:]
            prefix_tokens = computed or (len(device) + borrowed) * page
            prefix_pages = min(prefix_tokens // page, len(request.block_hashes))
            program_id = request_program(request)
            if program_id is not None:
                tree.stamp_prefill(request.block_hashes[prefix_pages - 1] if prefix_pages else None, program_id)
            remaining = request.num_tokens - prefix_tokens
            host_hit = len(host) * page
            output = self._dense_reserve(request, residual=True)
            if remaining + output >= available:
                if self.policy_trace is not None:
                    self.policy_trace.blocked(request, "prefill_capacity")
                batch.full = bool(decode or batch.tokens)
                break
            has_prefill = bool(batch.tokens)
            if round_up(remaining - host_hit, page) >= input_budget and has_prefill:
                break
            new_pins = {
                block.block_id for block in device if block.ref_cnt == 0 and block.block_id not in batch.protected
            }
            pinned = len(new_pins) * page
            if remaining + output >= available - pinned:
                if self.policy_trace is not None:
                    self.policy_trace.blocked(request, "prefill_repins")
                batch.full = bool(decode or batch.tokens)
                break
            if host_hit and not self._can_plan_host_restore(batch, device, host, new_pins):
                host_hit = 0
            extend = remaining - host_hit
            padded = round_up(extend, page)
            if padded >= input_budget and has_prefill:
                break
            if chunking:
                allocated = padded if padded <= budget else budget // page * page
            else:
                # With no chunk cap SGLang admits a whole extend. vLLM's
                # forward still has a hard budget for actual input tokens.
                if extend > budget:
                    break
                allocated = padded
            if allocated <= 0:
                if host_hit and tree.share_issued_loads and tree.has_inline_writeback():
                    # HiRadix load_back runs before PrefillAdder checks the
                    # last chunk-budget constraint, even for this waiter.
                    tree.prefetch(request, device, host)
                break
            if request in holding:
                batch.holding.append(request)
            else:
                batch.waiting.append(request)
            if device and not host and not borrowed:
                tree.remember_hbm_match(request, device)
            batch.protected.update(new_pins)
            batch.needs_host_load |= bool(host_hit)
            if host_hit and tree.share_batch_loads:
                batch.planned_host.update(block.block_id for block in host)
            remaining_slots -= 1
            budget -= allocated if chunking else extend
            batch.add_extend(request, min(extend, allocated))
            if lora_config is not None and request.lora_request is not None:
                active_loras.add(request.lora_request.lora_int_id)
            input_budget -= allocated
            charge = allocated + host_hit + pinned + page
            current -= charge
            available -= charge
            if extend <= allocated:
                available -= self._dense_reserve(request)
            if current <= 0 or available <= 0:
                batch.full = True
                break
            if input_budget <= 0 or budget <= 0:
                break
        return batch

    def _can_plan_host_restore(self, batch, device, host, new_pins) -> bool:
        tree = self.tree_cache
        if not tree.has_inline_writeback() or not tree.share_batch_loads:
            return tree.can_load(device, host)
        pages = len(host)
        if pages * tree.page_size < LOAD_BACK_THRESHOLD:
            return False
        reserved = len(batch.planned_host)
        tier = tree.device
        free = tier.free_uncached()
        if pages + reserved > free:
            # HiCache first retries the whole restore after evicting for the
            # host path. Earlier planned loads occupy space and protect their
            # backing pages until the native slots and transfers are built.
            logger.debug(
                "MORI host restore requires eviction: %d new restore, %d reserved restore, %d uncached pages",
                pages,
                reserved,
                free,
            )
            tree.stage_evictions(
                pages,
                frozenset(batch.protected | new_pins),
                reserved_hbm=reserved,
                protected_host=frozenset(batch.planned_host.union(block.block_id for block in host)),
            )
        return pages + reserved <= tier.free_uncached()

    def _reserve_device_pages(self, pages: int, protected: frozenset[int] = frozenset()) -> bool:
        tree = self.tree_cache
        if pages > tree.device.free_uncached():
            tree.stage_evictions(pages, protected)
        return not tree.evictions_pending()

    def _prepare_prefill(self, chunked, batch: PrefillBatch) -> bool:
        if not self.dense_kv:
            return True
        tree = self.tree_cache
        pages = cdiv(batch.tokens, tree.page_size)
        if tree.page_size > 1:
            pages += len(chunked) + len(batch.waiting) + len(batch.holding)
        if batch.needs_host_load:
            free = tree.device.free_uncached()
            # HiRadix first allocates the restored prefix, then checks the
            # aggregate paged extend allocation against the remaining HBM.
            # If the restore itself needs eviction, the native slot path must
            # still stage it before we know which restores can be reserved.
            host_pages = len(batch.planned_host)
            if host_pages and host_pages <= free < host_pages + pages:
                logger.debug(
                    "MORI paged extend requires eviction: %d extend, %d planned restore, %d uncached pages",
                    pages,
                    host_pages,
                    free,
                )
                tree.stage_evictions(
                    pages,
                    frozenset(batch.protected),
                    reserved_hbm=host_pages,
                    protected_host=frozenset(batch.planned_host),
                )
                return not tree.evictions_pending()
            return True
        return self._reserve_device_pages(pages, frozenset(batch.protected))

    def _decode_requests(self, requests):
        return [
            request
            for request in requests
            if request.num_tokens + request.num_output_placeholders > request.num_computed_tokens
            and request.num_computed_tokens < self.max_model_len - self.num_sampled_tokens_per_step
            and self.current_step >= request.next_decode_eligible_step
            and (
                hasattr(self, "lifecycle")
                or not request.num_output_placeholders
                or request.num_computed_tokens + 2 - request.num_output_placeholders
                < request.num_prompt_tokens + request.max_tokens
            )
        ]

    def _decode_pages(self, requests) -> int:
        page_size = self.tree_cache.page_size
        return sum(request.num_computed_tokens % page_size == 0 for request in requests)

    def _prepare_decode(self, decode: list[Request]) -> list[Request]:
        """Reserve decode pages and return the requests that can safely advance."""
        if not self.dense_kv:
            return decode
        tree = self.tree_cache
        tier = tree.device
        # A dense non-speculative decode needs at most one new page per
        # request. Actual slot allocation still checks each request below.
        if len(decode) <= tier.free_uncached():
            return [] if tree.evictions_pending() else decode
        eligible = self._decode_requests(decode)
        needed = self._decode_pages(eligible)
        if not self._reserve_device_pages(needed):
            return []
        if needed <= tier.free_uncached():
            return decode if self._reserve_device_pages(len(eligible)) else []

        decode.sort(key=lambda request: (request.num_output_tokens, -request.num_prompt_tokens), reverse=True)
        timestamp = monotonic()
        while needed > tier.free_uncached():
            victim = decode[-1]
            if self.deferred_frees or not self._request_blocks_can_be_freed(victim):
                # Keep the planned victim off the next forward so its last
                # write can retire. Other decodes may use their private KV
                # slot without allocating a page or triggering copy-on-write.
                manager = self.kv_cache_manager
                if self.num_lookahead_tokens or not manager.mori_batch_loads:
                    return []
                return [
                    request
                    for request in eligible
                    if request is not victim
                    and request.status == RequestStatus.RUNNING
                    and request.num_tokens + request.num_output_placeholders == request.num_computed_tokens + 1
                    and manager._has_private_decode_slot(request)
                ]
            if len(decode) == 1:
                self.failed_decodes.add(victim.request_id)
                return []
            decode.pop()
            self.running.remove(victim)
            self._preempt_request(victim, timestamp, drop_stale_output=self.requires_kv_delivery)
            # Native vLLM prepends preempted requests. MORI enqueues each
            # retracted request at the tail, which breaks ties in the next LPM.
            self.waiting.remove_request(victim)
            self.waiting.add_request(victim)
            surviving = iter(decode)
            self.running[:] = [request if request.is_prefill_chunk else next(surviving) for request in self.running]
            eligible = self._decode_requests(decode)
            needed = self._decode_pages(eligible)
            # Releasing the victim evicts for future decode steps first. A
            # separate current-step check then sees the resulting leaf set.
            future = cdiv(_RETRACT_DECODE_STEPS * len(decode), self.tree_cache.page_size)
            if not self._reserve_device_pages(future) or not self._reserve_device_pages(needed):
                return []
        return decode if self._reserve_device_pages(len(eligible)) else []

    def _preempt_request(self, request: Request, timestamp: float, drop_stale_output: bool = False) -> None:
        if (trace := self.policy_trace) is not None:
            trace.preemption(request)
        super()._preempt_request(request, timestamp, drop_stale_output=drop_stale_output)
        if (index := self.tree_cache.v8) is not None:
            index.factors.global_factors.enqueue(request.request_id, timestamp, request_program(request))

    def _connector_finished(self, request):
        if self.tree_cache.hybrid is not None and request.status in (
            RequestStatus.FINISHED_STOPPED,
            RequestStatus.FINISHED_LENGTH_CAPPED,
        ):
            # Native cleanup can retire the oldest SWA dependency at E + 15.
            self.kv_cache_manager.finish_hybrid(request)
        return super()._connector_finished(request)

    def _finish_failed_decodes(self, outputs) -> None:
        if not self.failed_decodes:
            return
        failed = self.finish_requests(self.failed_decodes, RequestStatus.FINISHED_ERROR)
        self.failed_decodes.clear()
        for request in failed:
            batch = outputs.setdefault(request.client_index, EngineCoreOutputs())
            batch.outputs.append(
                EngineCoreOutput(
                    request_id=request.request_id,
                    new_token_ids=[],
                    finish_reason=request.get_finished_reason(),
                    events=request.take_events(),
                    trace_headers=request.trace_headers,
                )
            )

    def _plan_prefill(self, chunked, decode, waiting, holding) -> PrefillBatch:
        if self.pause_state == PauseState.UNPAUSED and (
            chunked or self._full_prefill_running is None and len(decode) < self.max_num_active_reqs
        ):
            ranked = self._order_waiting([request for request in waiting if self._ready(request)])
            ready = set(ranked)
            ordered = iter(ranked)
            self.waiting.clear()
            self.waiting.extend(next(ordered) if request in ready else request for request in waiting)
        else:
            waiting, holding, ranked = [], [], []
        return self._prefer_prefill(chunked, decode, waiting, holding, ranked)

    def _v8_ready(self, request):
        if not self._ready(request) or request.num_stale_output_tokens and not request.drop_stale_output:
            return False
        if request.status == RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR:
            if isinstance(request.structured_output_request.grammar, Exception):
                self.grammar_compile_error_reqs.add(request.request_id)
                return False
        return True

    def _v8_order(self, ready, now):
        tree = self.tree_cache
        index = tree.v8
        state = index.factors.global_factors
        if len(ready) <= 1:
            return ready
        queued = state.queued
        if len(ready) > _ACTIVE_LPM_LIMIT:
            present = {request.request_id: request for request in ready}
            aged = []
            for rid, age in queued.items():
                if now - age.queued_since < index.config.swap_wait_s:
                    break
                if rid in present:
                    aged.append(present.pop(rid))
            return aged + list(present.values())

        capacity = (tree.device.pool.num_gpu_blocks - 1) * tree.page_size

        def priority(request):
            age = queued[request.request_id]
            wait = now - age.queued_since
            tier = tail_preference(
                index.config,
                wait,
                request.num_tokens + prefill_output_reserve(request),
                capacity,
            )
            if tier == 0:
                return 0, 0.0, *age.order
            device, host, blocked = tree.peek_prefix(request, cache=True)
            program = index.factors.for_program(age.program)
            if blocked or host * tree.page_size < LOAD_BACK_THRESHOLD or host > tree.device.pool.get_num_free_blocks():
                host = 0
            score = waiting_score(
                request.num_tokens,
                device * tree.page_size,
                host * tree.page_size,
                program.maturity if program is not None else 1.0,
                wait,
            )
            if device > 0 and 2 * device * tree.page_size >= request.num_tokens:
                return 1, -score, *age.order
            if tier == 1:
                return 2, 0.0, *age.order
            return 3, -score, *age.order

        return sorted(ready, key=priority)

    def _v8_offer(self, request, ledger, limit, *, bypass=False, cold=False, match=None):
        tree = self.tree_cache
        manager = ledger.manager
        if request.num_tokens + self.num_sampled_tokens_per_step > self.max_model_len:
            return None, "native_prompt_limit"
        index = tree.v8
        memoize = index.v9 is not None and not cold and match is None and not request.num_computed_tokens
        if memoize:
            revision = (index.prefix_revision, index.readiness, bool(self.running), bool(ledger.requests))
            if revision != index.offer_revision:
                index.offers.clear()
                index.offer_revision = revision
            key = request.request_id, request.num_tokens, request.max_tokens, bypass
            if (entry := index.offers.get(key)) is not None:
                rem_needed, cached = entry
                if limit >= rem_needed or (self.scheduler_config.enable_chunked_prefill and cached.tokens == limit):
                    return cached, None
            if not self.dense_kv or tree._loading:
                # These offers skip the dense commitment check that records the frontier.
                tree.peek_prefix(request, cache=True)
        if match is None:
            match = tree.v8_match(request)
        device, host = match
        if tree.waits_for_load(device, host):
            return None, "inflight_copy"
        if cold or len(host) * tree.page_size < LOAD_BACK_THRESHOLD:
            host = []
        external = len(host) * self.block_size
        local = len(device) * self.block_size
        computed = request.num_computed_tokens + local + external
        asynchronous = bool(external and not manager.mori_batch_loads)
        remaining = request.num_tokens - computed
        scheduled = (
            0
            if asynchronous
            else min(remaining, limit, self.max_model_len - computed - self.num_sampled_tokens_per_step)
        )
        if not asynchronous and (
            scheduled <= 0 or not self.scheduler_config.enable_chunked_prefill and scheduled < remaining
        ):
            return None, "scheduler_budget"
        repins = frozenset(block.block_id for block in device if not block.ref_cnt and not block.is_null)
        context = V8Protection(repins, frozenset(block.block_id for block in host), not bypass, request, (device, host))
        lookahead = 0 if asynchronous else self.num_lookahead_tokens
        frontier = computed + scheduled
        horizon, capped = ledger.horizon(request, frontier, lookahead, solo=not ledger.requests)
        issue = manager.v8_count(request, frontier, lookahead, local, external, device)
        if self.dense_kv:
            attached = manager.v8_attached(request.request_id)
            geometric = max(
                0, cdiv(min(frontier + lookahead, self.max_model_len), self.block_size) - attached - len(device)
            )
            extra = max(0, issue - len(repins) - geometric)
            demand = max(0, horizon - attached - len(device) - len(host)) + len(host) + extra
        else:
            demand = manager.v8_count(request, horizon * self.block_size, 0, local, external, device) - len(repins)
        watermark = manager.watermark_blocks if self.running else 0
        reserve = self._inflight_prefill_reserved_blocks() if asynchronous else 0
        offer = _V8Offer(
            request, context, horizon, demand, issue, len(host), len(repins), scheduled, watermark, reserve, capped
        )
        if memoize and not asynchronous:
            index.offers[key] = min(remaining, self.max_model_len - computed - self.num_sampled_tokens_per_step), offer
        return offer, None

    def _v8_fit(self, offer, resident, *, released=frozenset(), guaranteed_private=0, check_reclaim=True, expired=None):
        tree = self.tree_cache
        context = offer.protection
        pool = tree.device.pool
        free = pool.get_num_free_blocks() + len(released) + guaranteed_private
        unused = tree.device.free_uncached() + guaranteed_private
        hot = overlap = 0
        if context.protect_hot and tree.v8.scale:
            hot = tree.v8.hot_count(pool.get_num_free_blocks(), tree.device.free_uncached(), pool.num_gpu_blocks - 1)
            overlap = (
                sum(
                    (page := tree.device.by_id.get(block_id)) is not None and tree.v8.is_hot(page)
                    for block_id in context.device
                )
                if hot
                else 0
            )
        deficit = page_deficit(free, resident + offer.demand, offer.repins, hot, overlap, offer.watermark)
        if deficit > 0:
            return "physical_commitment", deficit, overlap
        if offer.issue + offer.watermark + offer.reserve > free:
            return "native_issue_capacity", deficit, overlap
        device, host = context.match
        full = offer.request.num_tokens
        frontier = offer.request.num_computed_tokens + offer.tokens + (len(device) + len(host)) * self.block_size
        if self.scheduler_reserve_full_isl and frontier < full:
            count = self.kv_cache_manager.v8_count(
                offer.request,
                min(full, self.max_model_len),
                0,
                len(device) * self.block_size,
                len(host) * self.block_size,
                device,
                admission=True,
            )
            if count + offer.watermark > free:
                return "native_full_isl", deficit, overlap
        shortage = resident + offer.demand + offer.watermark - unused
        if shortage > free - unused:
            return "reclaim_unavailable", deficit, overlap
        if check_reclaim and shortage > 0:
            plan = tree.plan_v8(shortage, context, released_pins=released)
            if plan is None:
                return "reclaim_unavailable", deficit, overlap
        return None, deficit, overlap

    def _v9_breakout_credit(self, offer, gain, slack, unused, age):
        tree = self.tree_cache
        hits = len(offer.protection.match[0]) + offer.host_pages
        restored = hits * tree.page_size if offer.host_pages else 0
        needed = max(0, offer.issue - offer.repins - unused)
        return tree.v8.v9.breakout_credit(
            gain, slack, tree.host.free_uncached(), needed, restored, offer.request.num_prompt_tokens, age
        )

    def _v9_commitment_breach(self, request, ledger, free, resident, hot):
        """Check the dense commitment before fetching the native match."""
        tree = self.tree_cache
        if not self.dense_kv or tree._loading or request.num_tokens >= self.max_model_len:
            return None
        local, _, _ = tree.peek_prefix(request, cache=True)
        horizon, _ = ledger.horizon(request, 0, 0, solo=not ledger.requests)
        demand = max(0, horizon - local - ledger.manager.v8_attached(request.request_id))
        watermark = ledger.manager.watermark_blocks if self.running else 0
        if hot:
            free -= max(0, hot - local)
        return horizon if resident + demand + watermark > free else None

    def _v8_prepare_prefill(self, offer):
        tree = self.tree_cache
        context = offer.protection
        for block_id in context.host:
            tree.host.by_id[block_id].load_epoch = tree.epoch
        needed = offer.issue - offer.repins
        shortage = needed - tree.device.free_uncached()
        if shortage > 0 and (tree.stage_v8(shortage, context) != () or needed > tree.device.free_uncached()):
            return False
        device, host = context.match
        if device and not host and not tree._loading:
            tree.remember_hbm_match(offer.request, device)
        return True

    def _v8_resident(self, selected, requests, ledger, batch, *, prefill):
        tree = self.tree_cache
        if not requests:
            return
        outstanding = ledger.pages
        pool = tree.device.pool
        free = pool.get_num_free_blocks()
        unused = tree.device.free_uncached()
        hot = tree.v8.hot_count(free, unused, pool.num_gpu_blocks - 1)
        tree.v8.protection = V8Protection(protect_hot=outstanding + hot <= free)
        try:
            limit = selected.remaining(self._prefill_step_budget())
            if prefill:
                limit = min(limit, self.max_prefill_tokens)
            selected.running(requests, limit, pad_pages=prefill)
            if (
                tree.v8.v9 is not None
                and not prefill
                and tree.v8.protection.protect_hot
                and not tree.evictions_pending()
            ):
                unscheduled = [r for r in requests if r.request_id not in selected.tokens]
                if unscheduled and (rem_limit := selected.remaining(self._prefill_step_budget())) > 0:
                    tree.v8.protection = V8Protection(protect_hot=False)
                    selected.running(unscheduled, rem_limit, pad_pages=False)
            elif not selected.tokens and tree.v8.protection.protect_hot and not tree.evictions_pending():
                tree.v8.protection = V8Protection(protect_hot=False)
                selected.running(requests, limit, pad_pages=prefill)
        finally:
            tree.v8.protection = None
        for request in requests:
            if (tokens := selected.tokens.get(request.request_id)) is not None:
                ledger.update(request, tokens)
                if prefill:
                    batch.add_extend(request, tokens)

    def _v8_project_release(self, ledger, blockers, protected, expired=None):
        tree = self.tree_cache
        counts = {}
        for manager in ledger.manager.coordinator.single_type_managers:
            for rid in blockers:
                for block in manager.req_to_blocks.get(rid, ()):
                    if expired is not None and expired():
                        return None
                    if not block.is_null and block.block_id not in protected:
                        counts[block.block_id] = counts.get(block.block_id, 0) + 1
        pool = tree.device.pool
        return frozenset(
            block_id
            for block_id, references in counts.items()
            if pool.blocks[block_id].ref_cnt == references and block_id not in pool._reuse_watchers
        )

    def _v9_drain_room(self, ledger, witness, free):
        tree = self.tree_cache
        policy = tree.v8.v9
        retired = witness.retire(ledger.requests.keys())
        survivors = ledger.requests.keys() - retired.blockers
        attached = sum(ledger.manager.v8_attached(rid) for rid in survivors)
        if retired != tree.v8.drain:
            released = self._v8_project_release(ledger, retired.blockers, frozenset())
            policy.drain_room = min(tree.device.pool.num_gpu_blocks - 1, free + len(released) + attached)
        tree.v8.drain = retired
        charge = attached + sum(ledger.outstanding[rid] for rid in survivors)
        spare = len(survivors) + ledger.external_slots + 1 < self.max_num_active_reqs
        return policy.drain_room - charge - policy.tail_horizon - ledger.manager.watermark_blocks if spare else -1

    def _v8_drain_fits(self, tail, ledger, witness, younger=None, *, expired=None):
        tree = self.tree_cache
        survivors = ledger.requests.keys() - witness.blockers
        slots = len(survivors) + ledger.external_slots + (1 if younger else 0)
        if slots >= self.max_num_active_reqs:
            return False
        protected = tail.protection.device
        resident = sum(ledger.outstanding[rid] for rid in survivors)
        tail = replace(tail, watermark=ledger.manager.watermark_blocks if survivors or younger else 0)
        if tail.reserve:
            tail = replace(
                tail,
                reserve=sum(
                    self._request_remaining_blocks(request)
                    for request in self._inflight_prefills
                    if request.request_id in survivors
                ),
            )
        if younger is not None:
            # Each proposal is fully charged until its native commit.
            resident += younger.demand + younger.repins
            protected |= younger.protection.device
            tail = replace(
                tail,
                protection=replace(
                    tail.protection, device=protected, host=tail.protection.host | younger.protection.host
                ),
            )
        released = self._v8_project_release(ledger, witness.blockers, protected, expired)
        if released is None:
            return False
        # Unpublished positions can become cached before retirement. Certify
        # backing for them too, using only currently unused host capacity.
        private = frozenset(block_id for block_id in released if block_id not in tree.device.by_id)
        bound = released - private
        # Unpublished positions may all get hashes before retirement. The
        # smallest witness uses only currently unused host destinations.
        usable_private = min(len(private), tree.host.free_uncached())
        if resident + tail.demand + tail.watermark > tree.device.free_uncached() + usable_private:
            usable_private = 0
        options = {"expired": expired} if expired is not None else {}
        reason, _, _ = self._v8_fit(tail, resident, released=bound, guaranteed_private=usable_private, **options)
        return reason is None

    def _v8_try(self, selected, queue, request, offer, ledger, batch, *, holding=False):
        tree = self.tree_cache
        index = tree.v8
        context = offer.protection
        index.protection = context
        try:
            if not self._v8_prepare_prefill(offer):
                return "pending_writeback" if tree.evictions_pending() else "reclaim_unavailable"
            if not self._handle_blocked_waiting_request(request):
                return "inflight_copy"
            accepted = selected._admit(queue, request, offer.tokens)
        finally:
            index.protection = None
            tree.release_unused_hits()
        if accepted is None:
            return "allocator"
        if accepted == 0 and request not in self._inflight_prefills:
            return "inflight_copy"
        if offer.capped:
            index.capped.add(request.request_id)
        group = (
            "holding"
            if not accepted
            else "chunked"
            if request.num_computed_tokens + accepted < request.num_tokens
            else "decode"
        )
        ledger.update(request, accepted, group)
        (batch.holding if holding else batch.waiting).append(request)
        batch.add_extend(request, accepted)
        if index.drain is not None and index.drain.child == request.request_id:
            index.drain = None
        if index.drain_cohort is not None and index.drain_cohort.child == request.request_id:
            index.drain_cohort = None
        return None

    def _v8_admissions(self, selected, waiting, holding, ledger, batch):
        tree = self.tree_cache
        index = tree.v8
        state = index.factors.global_factors
        now = index.now
        ready = [request for request in waiting if self._v8_ready(request)]
        ready_holding = [request for request in holding if self._v8_ready(request)]
        for request in (*ready, *ready_holding):
            rid = request.request_id
            if rid not in state.queued:
                state.enqueue(rid, now, request_program(request))
        remaining = selected.remaining(self._prefill_step_budget())
        miss = None
        if (
            not ready_holding
            and ledger.requests
            and not batch.tokens
            and not tree.v8_transfers_pending()
            and all(group == "decode" for group in ledger.groups.values())
        ):
            revision = index.revision, state.revision
            ready_ids = frozenset(request.request_id for request in ready)
            ledger_ids = frozenset(ledger.requests)
            pool = tree.device.pool
            free, unused = pool.get_num_free_blocks(), tree.device.free_uncached()
            host_free = tree.host.free_uncached()
            room = free - ledger.pages
            hot = index.hot_count(free, unused, pool.num_gpu_blocks - 1)
            previous = index.last_no_admit_state
            if (
                previous is not None
                and revision == previous.revision
                and ready_ids == previous.ready_ids
                and ledger_ids == previous.ledger_ids
                and index.drain == previous.drain
                and free <= previous.free
                and unused <= previous.unused
                and host_free <= previous.host_free
                and room <= previous.room
                and hot >= previous.hot
                and ledger.external_slots >= previous.external_slots
                and remaining <= previous.limit
                and now < previous.wake_at
            ):
                return False
            thresholds = index.config.direct_fit_wait_s, WAITING_SCORE_AGE_S, index.config.swap_wait_s
            wake_at = index.next_heat_expiry()
            for rid in ready_ids:
                queued_at = state.queued[rid].queued_since
                for threshold in thresholds:
                    deadline = queued_at + threshold
                    if now < deadline < wake_at:
                        wake_at = deadline
            miss = _V8AdmissionMiss(
                revision,
                ready_ids,
                ledger_ids,
                index.drain,
                free,
                unused,
                host_free,
                room,
                hot,
                ledger.external_slots,
                remaining,
                wake_at,
            )
        index.last_no_admit_state = None
        ranked = self._v8_order(ready, now)
        oldest = None
        if ranked and now - state.queued[ranked[0].request_id].queued_since >= index.config.swap_wait_s:
            oldest = ranked[0]
        if index.drain_cohort is not None:
            if oldest is None or index.drain_cohort.child != oldest.request_id:
                index.drain = index.drain_cohort = None
            else:
                index.drain_cohort = index.drain_cohort.retire(set(ledger.requests))
                if index.drain is not None:
                    index.drain = index.drain_cohort
        active_loras = set()
        if self.lora_config is not None:
            active_loras = {
                request.lora_request.lora_int_id for request in ledger.requests.values() if request.lora_request
            }
        tail_offer = None
        bypass_used = False
        normal_failures = []
        input_room = self.max_prefill_tokens - sum(
            round_up(tokens, self.block_size) for tokens in batch.token_caps.values()
        )
        chunking = self.scheduler_config.enable_chunked_prefill
        trace = self.policy_trace
        for request in (*ready_holding, *ranked):
            rid = request.request_id
            is_holding = rid in ledger.requests
            age = now - state.queued[rid].queued_since
            aged = not is_holding and age >= index.config.swap_wait_s
            lora = request.lora_request
            if (
                self.lora_config is not None
                and lora is not None
                and (len(active_loras) >= self.lora_config.max_loras and lora.lora_int_id not in active_loras)
            ):
                if request is oldest:
                    index.drain = None
                continue
            slots = len(ledger.requests) + ledger.external_slots
            limit = remaining
            if batch.tokens:
                limit = min(limit, input_room)
                if chunking:
                    limit = limit // self.block_size * self.block_size
            if limit <= 0:
                break
            if slots >= self.max_num_active_reqs and not is_holding and request is not oldest:
                break
            match = tree.v8_match(request) if trace is not None else None
            audit = self._v8_audit(request, match) if trace is not None else None
            offer, blocked = self._v8_offer(request, ledger, limit, match=match)
            overlap = 0
            deficit = None
            resident = ledger.pages - ledger.outstanding.get(rid, 0)
            mode = "normal"
            if offer is not None:
                if slots >= self.max_num_active_reqs and not is_holding:
                    blocked = "active_slots"
                elif not is_holding:
                    blocked, deficit, overlap = self._v8_fit(offer, resident)
                    device_pages = len(offer.protection.match[0])
                    if (
                        blocked in ("physical_commitment", "reclaim_unavailable")
                        and device_pages > 0
                        and 2 * device_pages * self.block_size >= request.num_tokens
                    ):
                        protection = replace(offer.protection, protect_hot=False, hbm_return=True)
                        bypass = replace(offer, protection=protection)
                        if self._v8_fit(bypass, resident)[0] is None:
                            offer, blocked, mode = bypass, None, "hbm_return_bypass"
                if blocked and not bypass_used and aged:
                    bypass, _ = self._v8_offer(request, ledger, limit, bypass=True, match=offer.protection.match)
                    if blocked != "active_slots":
                        blocked, _, _ = self._v8_fit(bypass, resident)
                    offer = bypass
                    mode = "aged_bypass"
                if blocked in ("reclaim_unavailable", "native_issue_capacity") and offer.host_pages:
                    cold, cold_reason = self._v8_offer(
                        request,
                        ledger,
                        limit,
                        bypass=not offer.protection.protect_hot,
                        cold=True,
                        match=offer.protection.match,
                    )
                    if cold is not None:
                        cold_reason, _, _ = self._v8_fit(cold, resident)
                    if cold_reason is None:
                        offer, blocked = cold, None
                if request is oldest:
                    if blocked in {
                        "physical_commitment",
                        "native_issue_capacity",
                        "native_full_isl",
                        "reclaim_unavailable",
                        "active_slots",
                    }:
                        witness = index.drain_cohort or DrainWitness(
                            rid,
                            frozenset(
                                blocker
                                for blocker, row in ledger.requests.items()
                                if row.status != RequestStatus.WAITING_FOR_STREAMING_REQ
                            ),
                        )
                        if witness.blockers and witness.child == rid and self._v8_drain_fits(offer, ledger, witness):
                            index.drain_cohort = index.drain = witness
                            tail_offer = offer
                        else:
                            index.drain = None
                    else:
                        index.drain = None
                if blocked is None and tail_offer is not None and not is_holding and request is not oldest:
                    if not self._v8_drain_fits(tail_offer, ledger, index.drain, offer):
                        blocked = "tail_drain"
                if blocked is None:
                    # Native allocation or a transfer may change feasibility
                    # independently of the conditions checked by the miss cache.
                    miss = None
                    if mode == "aged_bypass" and offer.issue - offer.repins > tree.device.free_uncached():
                        bypass_used = True
                    if (
                        mode == "normal"
                        and not is_holding
                        and tail_preference(
                            index.config,
                            age,
                            request.num_tokens + prefill_output_reserve(request),
                            (tree.device.pool.num_gpu_blocks - 1) * self.block_size,
                        )
                        == 1
                    ):
                        mode = "large_direct_fit"
                    blocked = self._v8_try(
                        selected,
                        self.kv_holding_waiting if is_holding else self.waiting,
                        request,
                        offer,
                        ledger,
                        batch,
                        holding=is_holding,
                    )
                    if blocked is None:
                        remaining -= offer.tokens
                        input_room -= round_up(offer.tokens, self.block_size)
                        if lora is not None:
                            active_loras.add(lora.lora_int_id)
                if not ledger.requests and blocked in {
                    "physical_commitment",
                    "reclaim_unavailable",
                    "native_issue_capacity",
                    "native_full_isl",
                }:
                    normal_failures.append(request)
            else:
                if request is oldest:
                    index.drain = None
                if blocked == "native_prompt_limit":
                    self.failed_decodes.add(rid)
            if trace is not None:
                trace.v8_candidate(
                    request, age, mode, blocked, offer, audit, deficit, overlap, ledger.pages, index.drain
                )

        if not ledger.requests and not bypass_used and remaining > 0:
            self._v8_retry_reclaim(selected, normal_failures, ledger, batch)
        if miss is not None and not tree.v8_transfers_pending():
            index.last_no_admit_state = replace(miss, drain=index.drain)
        return True

    def _v8_audit(self, request, match):
        tree = self.tree_cache
        pool = tree.device.pool
        free = pool.get_num_free_blocks()
        unused = tree.device.free_uncached()
        hot = tree.v8.hot_count(free, unused, pool.num_gpu_blocks - 1)
        if tree._loading:
            # The physical offer can include unpublished H2D destinations.
            prefix = tree.peek_prefix(request, cache=True)
        elif request.num_computed_tokens:
            limit = max(0, (request.num_tokens - 1) // tree.page_size)
            prefix = min(limit, request.num_computed_tokens // tree.page_size), 0, False
        else:
            device, host = match
            prefix = len(device), len(host), False
        return free, unused, hot, prefix

    def _v8_retry_reclaim(self, selected, failures, ledger, batch):
        tree = self.tree_cache
        index = tree.v8
        assert not ledger.requests
        for request in failures:
            if len(ledger.requests) + ledger.external_slots >= self.max_num_active_reqs:
                break
            match = tree.v8_match(request)
            offer, _ = self._v8_offer(
                request, ledger, selected.remaining(self._prefill_step_budget()), bypass=True, match=match
            )
            if offer is None:
                continue
            reason, _, _ = self._v8_fit(offer, ledger.pages)
            if reason and offer.host_pages:
                offer, _ = self._v8_offer(
                    request,
                    ledger,
                    selected.remaining(self._prefill_step_budget()),
                    bypass=True,
                    cold=True,
                    match=offer.protection.match,
                )
                if offer is not None:
                    reason, _, _ = self._v8_fit(offer, ledger.pages)
            if offer is None or reason:
                if not self.deferred_frees and not tree.v8_transfers_pending() and not tree.has_inflight_stores():
                    # Repeated feasibility on this owner snapshot exhausted both
                    # protection modes and any independent cold opportunity.
                    self.failed_decodes.add(request.request_id)
                    if self.policy_trace is not None:
                        self.policy_trace.blocked(request, "resource_exhausted")
                continue
            trace = self.policy_trace
            if trace is not None:
                age = index.now - index.factors.global_factors.queued[request.request_id].queued_since
                audit = self._v8_audit(request, match)
            blocked = self._v8_try(selected, self.waiting, request, offer, ledger, batch)
            if trace is not None:
                trace.v8_candidate(
                    request, age, "no_normal_fit", blocked, offer, audit, None, 0, ledger.pages, index.drain
                )
            break

    def _v8_exhausted_resident(self, chunked, decode, selected):
        tree = self.tree_cache
        if (
            selected.tokens
            or self.deferred_frees
            or tree.v8_transfers_pending()
            or tree.has_inflight_stores()
            or any(request.num_in_flight_tokens for request in self.running)
        ):
            return
        # Give the native allocator an opportunity first. Only issue a
        # terminal result for an executable resident with no legal next page.
        for request in self._decode_requests([*chunked, *decode]):
            if request.request_id in self.failed_decodes:
                continue
            issue = self.kv_cache_manager.v8_count(request, request.num_computed_tokens + 1, self.num_lookahead_tokens)
            shortage = issue - tree.device.free_uncached()
            if shortage > 0 and tree.plan_v8(shortage, V8Protection(protect_hot=False)) is None:
                self.failed_decodes.add(request.request_id)
                if self.policy_trace is not None:
                    self.policy_trace.blocked(request, "resident_resource_exhausted")
                break

    def _v8_running_refs(self, index):
        running_refs = set()
        for request in self.running:
            ref = request_program(request)
            program = index.factors.for_program(ref)
            if program is not None and program.acting_since is None and not request.is_finished():
                running_refs.add(ref)
        return running_refs

    def _schedule_v8(self, chunked, decode, waiting, holding, throttle_prefills):
        tree = self.tree_cache
        index = tree.v8
        v9 = index.v9
        started = thread_time_ns() if v9 is not None else 0
        selected = ScheduleBatch(self, throttle_prefills)
        if v9 is not None:
            v9.start_step(started, selected.timestamp)
        batch = PrefillBatch()
        index.begin(selected.timestamp, self._v8_running_refs(index))
        pool = tree.device.pool
        free, unused = pool.get_num_free_blocks(), tree.device.free_uncached()
        hot = index.hot_count(free, unused, pool.num_gpu_blocks - 1)
        tree.native_schedule_active = True
        try:
            if selected.budget and not self.failed_decodes and (self.running or waiting or holding):
                ledger = _V8Commitments(self, chunked, decode, holding)
                admissions_skipped = False
                if v9 is None and index.drain is not None and index.drain.blockers.isdisjoint(ledger.requests):
                    index.drain = None
                if index.decode_due and index.drain is not None:
                    self._v8_resident(selected, decode, ledger, batch, prefill=False)
                if not selected.tokens and not selected.defer_prefills:
                    self._v8_resident(selected, chunked, ledger, batch, prefill=True)
                    if self.pause_state == PauseState.UNPAUSED and (waiting or holding):
                        admissions_skipped = not (
                            self._v8_admissions(selected, waiting, holding, ledger, batch)
                            if v9 is None
                            else v9.admissions(self, selected, waiting, holding, ledger, batch)
                        )
                    _, outstanding = self.get_request_counts()
                    self.prefill_capacity_bound = outstanding > len(self.deferred_waiting)
                if not selected.tokens:
                    self._v8_resident(selected, decode, ledger, batch, prefill=False)
                if self.policy_trace is not None:
                    self.policy_trace.v8_step(
                        free=free,
                        unused=unused,
                        hot=hot,
                        outstanding=ledger.totals(),
                        debt=max(0, ledger.pages - pool.get_num_free_blocks()),
                        tokens=selected.tokens,
                        drain=index.drain,
                        admissions_skipped=admissions_skipped,
                    )
                if self.pause_state == PauseState.UNPAUSED and not selected.defer_prefills:
                    self._v8_exhausted_resident(chunked, decode, selected)
                if selected.tokens:
                    index.decode_due = bool(batch.tokens) and not any(
                        request.request_id in selected.tokens for request in decode
                    )
            if v9 is not None:
                marginal, prefill, decode_reqs = 0.0, 0, 0
                for rid, tokens in selected.tokens.items():
                    request = self.requests[rid]
                    cached = request.num_computed_tokens
                    chunk = min(tokens, max(0, request.num_prompt_tokens - cached))
                    if chunk:
                        prefill += chunk
                        marginal += quadratic_prefill_cost(cached + chunk) - quadratic_prefill_cost(cached)
                    else:
                        decode_reqs += 1
            output = selected.finish()
            if v9 is not None:
                v9.scheduled_forward(output, prefill, decode_reqs, marginal)
            return output, batch
        finally:
            index.protection = None
            tree.finish_native_schedule()
            tree.release_unused_hits()
            if v9 is not None:
                v9.finish_step()

    def _v3_need(self, request, *, attached=None, matched=0, chunk=1024):
        policy = self.lifecycle.policy
        manager = self.kv_cache_manager
        reserve = policy.outputs.blind_cap(request, self.max_model_len, _MAX_NEW_TOKENS)
        frontier = min(self.max_model_len, request.num_tokens + reserve + self.num_lookahead_tokens)
        peaks = manager.completion_peak(request, frontier, chunk=chunk, overlap=self.defer_block_free, matched=matched)
        if attached is None:
            attached = manager.hybrid_occupancy(request.request_id)
        return sum(max(0, target - used) for target, used in zip(peaks, attached, strict=True))

    def _v3_safe_prefix(self, request, prefix, summary, tokens, residents, *, reserve=0, cache=None, gaps=None):
        """Certify an unstarted prefix without constructing native tables."""
        attached, external, pins = summary
        if tokens:
            growth = self.kv_cache_manager.prefix_growth(request, prefix, tokens, self.num_lookahead_tokens)
            if growth is None:
                return None
        else:
            growth = [0] * len(attached)
        return self._v3_project(
            request,
            tokens,
            residents,
            reserve,
            cache,
            prefix.L if tokens else prefix.T,
            attached,
            growth,
            sum(external),
            pins.repins,
            lambda: pins.ids(pins.pinned),
            gaps,
        )

    def _v3_safe(self, request, offer, tokens, residents, *, reserve=0, cache=None):
        """Revalidate the exact native allocation immediately before commit."""
        manager = self.kv_cache_manager
        pool = manager.block_pool
        growth = manager.immediate_groups(request, tokens, self.num_lookahead_tokens, offer)
        matched = request.num_computed_tokens
        repins, pinned, external = set(), set(), 0
        if offer:
            matched = offer.total
            attached = [0] * len(growth)
            for i, group in enumerate(manager.offer_spans(offer)):
                for b in group:
                    if b.is_null:
                        continue
                    attached[i] += 1
                    if b.pool is not pool:
                        external += 1
                        growth[i] -= 1
                    elif not b.ref_cnt:
                        repins.add(b.block_id)
                        growth[i] -= 1
                    else:
                        pinned.add(b.block_id)
        else:
            attached = manager.hybrid_occupancy(request.request_id)
        demand = self._v3_project(
            request, tokens, residents, reserve, cache, matched, attached, growth, external, len(repins), lambda: pinned
        )
        return None if demand is None else (demand, frozenset(repins), external)

    def _v3_project(
        self,
        request,
        tokens,
        residents,
        reserve,
        cache,
        matched,
        attached,
        growth,
        external,
        repins,
        pinned_hits,
        gaps=None,
    ):
        manager = self.kv_cache_manager
        pool = manager.block_pool
        policy = self.lifecycle.policy
        amount = sum(growth) + external + repins
        work = pool.get_num_free_blocks() - amount - reserve
        if self.running and request not in self.running:
            work -= manager.watermark_blocks
        if work < 0:
            if gaps is not None:
                gaps.append(-work)
            return None
        if any(n < 0 for n in growth):
            return None
        if self.defer_block_free and tokens and not manager.hiradix.hybrid.mamba:
            next_chunk = min(tokens, max(0, request.num_tokens - matched - tokens))
            if work < sum(
                cdiv(matched + tokens + next_chunk, m.block_size) - cdiv(matched + tokens, m.block_size)
                for i, m in enumerate(manager.hiradix.hybrid.managers)
                if i in manager.hiradix.hybrid.windows
            ):
                return None
        if cache is None:
            cache = {}
        needs = {}
        for r in residents:
            if r is not request:
                if r not in cache:
                    cache[r] = self._v3_need(r)
                needs[r] = cache[r]
        after = [n + delta for n, delta in zip(attached, growth, strict=True)]
        needs[request] = self._v3_need(request, attached=after, matched=matched + tokens)
        maximum = max(needs.values())
        if work < min(needs.values()):
            if gaps is not None:
                gaps.append(min(needs.values()) - work)
            return None
        # A re-pin was free before this admission, so the candidate alone
        # releases it. Only previously pinned hits can change resident credit.
        hits = pinned_hits() if work < maximum else frozenset()

        def release(r, released):
            rid = r.request_id
            counts = manager._resident_block_counts.get(rid, {})
            credit, shared = manager.resident_credit(rid, hits)
            if r is request:
                credit += amount
                for bid in hits:
                    released[bid] = released.get(bid, 0) + 1
                    credit += released[bid] == pool.blocks[bid].ref_cnt + 1
            for bid in shared:
                released[bid] = released.get(bid, 0) + counts[bid]
                credit += released[bid] == pool.blocks[bid].ref_cnt + (bid in hits)
            return credit

        if not policy.certify_residents(work, needs, maximum, release):
            return None
        minimum = self._v3_need(request, attached=attached, matched=matched)
        return max(amount - repins, minimum + external)

    def _v3_candidates(self, waiting, holding, now):
        if self.pause_state != PauseState.UNPAUSED:
            return []
        life, hybrid = self.lifecycle, self.tree_cache.hybrid
        policy = life.policy
        ranked = []
        for req in chain(holding, waiting):
            if (
                not self._handle_blocked_waiting_request(req)
                or req.num_stale_output_tokens
                and not req.drop_stale_output
            ):
                continue
            rid = req.request_id
            child = life.children[rid]
            prog = life.program(child.ref)
            wait = max(0.0, now - child.queued_since)
            local = total = req.num_computed_tokens
            if not local:
                prefix = hybrid.lookup(req)
                local = prefix.L
                total = prefix.T if hybrid.can_restore(req, prefix) else local
            tier = 0 if req.num_computed_tokens or req in holding else 1 if local else 2 if total else 3
            rem = max(0, req.num_tokens - total)
            load = 0.0
            if total > local:
                _, external, _ = hybrid.restore_summary(prefix, use_mixed=True)
                load = policy.physical.h2d(sum(external))
            key = policy.key(
                tier, req.num_prompt_tokens if tier == 3 else rem, prog.turns if prog else 0, wait, child.seq, load
            )
            ranked.append((key, req, wait, rem, total > local))
        ranked.sort(key=lambda row: row[0])
        return ranked

    def _v3_chunks(self, request, limit, *, local=0, restore=False):
        if restore:
            yield 0
            return
        remaining = request.num_tokens - request.num_computed_tokens - local
        if not self.scheduler_config.enable_chunked_prefill and remaining > limit:
            return
        previous = 0
        for cap in (limit, 4096, 2048, 1024):
            n = min(cap, limit, remaining)
            if self.need_mamba_block_aligned_split:
                n = self._mamba_block_aligned_split(request, n, local, 0)
            if n > 0 and n != previous and (self.scheduler_config.enable_chunked_prefill or n == remaining):
                yield n
            previous = n

    def _v3_pending_growth(self, request, scheduled):
        """Outstanding physical prompt slots, excluding already attached slots."""
        start = request.num_computed_tokens + scheduled
        if start >= request.num_prompt_tokens:
            return 0
        manager = self.kv_cache_manager
        peaks = manager.completion_peak(
            request, request.num_prompt_tokens, chunk=1024, overlap=self.defer_block_free, matched=start
        )
        used = manager.hybrid_occupancy(request.request_id)
        return sum(max(0, target - n) for target, n in zip(peaks, used, strict=True))

    def _v3_prefills(self, selected, batch, chunked, waiting, holding, decode, limit, reserve):
        life, tree = self.lifecycle, self.tree_cache
        manager, policy, hybrid = self.kv_cache_manager, life.policy, tree.hybrid
        pool, now = manager.block_pool, selected.timestamp
        width = len(decode)
        residents = set(self.running) | self._inflight_prefills
        pending_growth_by_req = {
            r.request_id: self._v3_pending_growth(r, 0) for r in set(chunked) | self._inflight_prefills | set(holding)
        }
        pending_chunk_growth = sum(pending_growth_by_req.values())
        cacheable = not chunked and bool(waiting or holding) and bool(residents)
        if cacheable:
            miss_key = (
                hybrid.admission_epoch,
                hybrid.frontier_expand_epoch,
                hybrid.valuation_revision,
                policy.price_epoch,
                policy.banker_drain_rid,
                len(residents),
                hybrid.free_uncached(1) < 1,
                pending_chunk_growth,
                width,
                tuple((r.request_id, r.status, r.num_computed_tokens) for r in chain(holding, waiting)),
            )
            room = pool.get_num_free_blocks() - reserve, hybrid.free_uncached(0), limit
            if hybrid.admission_miss is not None:
                saved_key, saved_room, wake = hybrid.admission_miss
                if now < wake and miss_key == saved_key and all(a <= b for a, b in zip(room, saved_room, strict=True)):
                    policy.counters["admission_miss_hits"] += 1
                    return
        hybrid.admission_miss = None
        ranked = self._v3_candidates(waiting, holding, now)
        wake_at = now + 4.0
        short, later, tier2, tier3 = [], [], [], []
        head = None
        for row in ranked:
            key, req, wait, rem, restore = row
            if key[0] < 2:
                (short if restore or rem <= 2048 else later).append(row)
                continue
            if key[0] == 2:
                tier2.append(row)
            else:
                tier3.append(row)
                queued = life.children[req.request_id].queued_since
                for delay in (policy.swap_wait_s, 2 * policy.swap_wait_s):
                    if queued + delay > now:
                        wake_at = min(wake_at, queued + delay)
                if wait >= policy.swap_wait_s and (head is None or wait > head[2]):
                    head = row
        emergency_head = head is not None and head[2] >= 2 * policy.swap_wait_s
        # A cancelled waiter or a newly available prefix retires the drain.
        if head is None or head[1].request_id != policy.banker_drain_rid:
            policy.banker_drain_rid = None
        rejected, cold_misses, gaps = [], [], []
        quote_bounds = {}
        leaders = set()
        claims_cache = {}
        next_complete = None
        admitted = False

        def try_one(row, available):
            nonlocal next_complete, pending_chunk_growth, admitted
            key, req, wait, _, restore = row
            tier = key[0]
            if not available and not restore:
                return None
            if (
                req not in residents
                and len(residents) + self.num_waiting_for_streaming_input >= self.max_num_active_reqs
            ):
                return None
            if req.num_tokens + self.num_sampled_tokens_per_step > self.max_model_len:
                self.failed_decodes.add(req.request_id)
                return None
            prefix = None
            matched = req.num_computed_tokens
            if not matched:
                prefix = hybrid.lookup(req)
                restore = hybrid.can_restore(req, prefix)
                matched = prefix.T if restore else prefix.L
                summary = hybrid.restore_summary(prefix, use_mixed=restore)
                _, external, pins = summary
            leader = None
            if hybrid.mamba and prefix and matched:
                leader = req.block_hashes[matched // hybrid.hash_size - 1]
                if leader in leaders:
                    return None
            tried_chunk = False
            for n in self._v3_chunks(req, available, local=prefix.L if prefix else 0, restore=restore):
                tried_chunk = True
                if prefix:
                    demand = self._v3_safe_prefix(
                        req, prefix, summary, n, residents, reserve=reserve, cache=claims_cache, gaps=gaps
                    )
                    if demand is not None:
                        pages = sum(external)
                        break
                else:
                    result = self._v3_safe(req, None, n, residents, reserve=reserve, cache=claims_cache)
                    if result is not None:
                        demand, repins, pages = result
                        break
            else:
                # Only a failed resident safety check can start a drain.
                # No chunk, insufficient credit or a failed commit cannot.
                if (
                    row is head
                    and tried_chunk
                    and emergency_head
                    and len(self.running) > 2
                    and policy.banker_drain_rid is None
                    and self._v3_need(req) <= pool.num_gpu_blocks - 1 - manager.watermark_blocks
                ):
                    policy.banker_drain_rid = req.request_id
                    policy.counters["banker_drains"] += 1
                return None
            other_growth = pending_chunk_growth - pending_growth_by_req.get(req.request_id, 0)
            demand += other_growth
            needed = max(0, demand - hybrid.free_uncached(0))
            credit = None
            if needed and residents and req not in residents:
                if next_complete is None:
                    next_complete = policy.outputs.expected_min_residual([r.num_output_tokens for r in decode])
                credit = policy.gain(
                    req.num_output_tokens,
                    width,
                    needed,
                    wait,
                    next_complete=next_complete,
                    tier=tier,
                    aged_cold=row is head,
                    emergency_cold=row is head and emergency_head,
                    host_full=hybrid.free_uncached(1) < max(1, pages),
                    load=policy.physical.h2d(pages),
                    cliff=policy.physical.prefill(matched),
                )
                if prefix:
                    repins = pins.ids(pins.idle)
                for threshold, price in quote_bounds.get(repins, ()):
                    if demand >= threshold and credit <= price:
                        gaps.append(demand - threshold + 1)
                        policy.counters["quote_prefix_hits"] += 1
                        return None
                if any(demand >= d and credit <= c and excluded <= repins for d, c, excluded in rejected):
                    gaps.append(1)
                    return None
                if (
                    tier == 3
                    and len(cold_misses) >= 3
                    and (len(cold_misses) >= 6 or demand > min(cold_misses) * 3 // 4)
                ):
                    return None
                quote = hybrid.plan_eviction(
                    0,
                    demand,
                    repins=repins,
                    policy=policy,
                    max_price=credit,
                    quote_only=True,
                    max_priority=4,
                    repin_masks=pins.masks if prefix else None,
                )
                if quote is None or quote.price >= credit:
                    rejected.append((demand, credit, repins))
                    if tier == 3:
                        cold_misses.append(demand)
                    if hybrid.quote_miss is not None:
                        quote_bounds.setdefault(repins, []).append(hybrid.quote_miss)
                        gaps.append(demand - hybrid.quote_miss[0] + 1)
                    else:
                        gaps.append(max(1, demand - pool.get_num_free_blocks()))
                    return None
            offer = None
            if prefix:
                offer = manager.hybrid_offer(req)
                if offer.epoch != hybrid.revision or offer.local != prefix.L or offer.total != matched:
                    return None
                exact = self._v3_safe(req, offer, n, residents, reserve=reserve, cache=claims_cache)
                if exact is None or exact[0] + other_growth != demand or exact[2] != pages:
                    return None
                if credit is not None and exact[1] != repins:
                    return None
            queue = self.kv_holding_waiting if req in holding else self.waiting
            manager.hybrid_admission_quote = (policy, credit) if credit is not None else None
            try:
                accepted = selected._admit(queue, req, n, hybrid_offer=offer)
            finally:
                manager.hybrid_admission_quote = None
                claims_cache.clear()
            if accepted is None or not accepted and req.status != RequestStatus.WAITING_FOR_REMOTE_KVS:
                return None
            if leader is not None and restore:
                leaders.add(leader)
            admitted = True
            hybrid.admission_miss = None
            residents.add(req)
            growth = pending_growth_by_req[req.request_id] = self._v3_pending_growth(req, accepted)
            pending_chunk_growth = other_growth + growth
            (batch.holding if req in holding else batch.waiting).append(req)
            batch.tokens += accepted
            rejected.clear()
            quote_bounds.clear()
            cold_misses.clear()
            return accepted

        def attempt(row, available):
            if row is head:
                policy.counters["aged_cold_attempts"] += 1
                available = min(available, 1024)
            before = len(gaps)
            accepted = try_one(row, available)
            if accepted is None and len(gaps) == before:
                gaps.append(1)
            if row is head and accepted is not None:
                policy.counters["aged_cold_admissions"] += 1
                policy.banker_drain_rid = None
            return accepted

        chunked.sort(key=lambda r: -policy.chunk_wait.get(r.request_id, 0))
        guaranteed = 0
        if chunked and policy.chunk_wait.get(chunked[0].request_id, 0):
            guaranteed = min(limit, max(1024, limit // 2), chunked[0].num_tokens - chunked[0].num_computed_tokens)
        for row in short:
            limit -= attempt(row, max(0, limit - guaranteed)) or 0
        for req in chunked:
            rid = req.request_id
            before = pending_growth_by_req[rid]
            for n in self._v3_chunks(req, limit):
                if self._v3_safe(req, None, n, residents, reserve=reserve, cache=claims_cache) is None:
                    continue
                selected.running([req], n)
                claims_cache.clear()
                if rid in selected.tokens:
                    limit -= selected.tokens[rid]
                    batch.tokens += selected.tokens[rid]
                    growth = pending_growth_by_req[rid] = self._v3_pending_growth(req, selected.tokens[rid])
                    pending_chunk_growth += growth - before
                    policy.chunk_wait.pop(rid, None)
                    rejected.clear()
                    quote_bounds.clear()
                    break
            else:
                policy.chunk_wait[rid] = policy.chunk_wait.get(rid, 0) + 1
        for row in later:
            if not limit:
                break
            limit -= attempt(row, limit) or 0
        if emergency_head and limit:
            limit -= attempt(head, limit) or 0
        if policy.banker_drain_rid is None:
            for row in tier2:
                # A host restore can still be submitted with no token budget.
                if limit or row[4]:
                    limit -= attempt(row, limit) or 0
            if head is not None and not emergency_head and limit:
                limit -= attempt(head, limit) or 0
            for row in tier3:
                if not limit:
                    break
                if row is not head:
                    limit -= attempt(row, limit) or 0

        if cacheable and not admitted:
            hybrid.admission_miss = miss_key, room, wake_at

    def _schedule_joint_v3(self, chunked, decode, waiting, holding, throttle_prefills):
        selected, batch = ScheduleBatch(self, throttle_prefills), PrefillBatch()
        policy = self.lifecycle.policy
        tree = self.tree_cache
        model = policy.physical
        now = selected.timestamp
        policy.start(now, tree.device.pool.num_gpu_blocks - 1, tree.host.pool.num_gpu_blocks - 1)
        width = len(decode)
        eligible = (
            width
            and self.use_v2_model_runner
            and self.pp_size == 1
            and not selected.defer_prefills
            and not policy.consecutive_decode_deferrals
            and model.mixed
            and model.pure
            and model.decode
        )
        if selected.budget and not self.failed_decodes:
            reserve = 0
            oom = False
            if not eligible:
                _, oom = self._hybrid_residents(
                    selected, decode, selected.remaining(selected.budget), frozenset(), peers=chunked
                )
            else:
                reserve = sum(self.kv_cache_manager.immediate_slots(r, 1, self.num_lookahead_tokens) for r in decode)
            if not oom and (chunked or waiting or holding):
                limit = (
                    0
                    if selected.defer_prefills
                    else max(
                        0,
                        min(
                            8192,
                            self.max_prefill_tokens,
                            selected.remaining(selected.budget) - (width if eligible else 0),
                        ),
                    )
                )
                self._v3_prefills(selected, batch, chunked, waiting, holding, decode, limit, reserve)
            if eligible:
                added = sum(
                    self.requests[rid].num_computed_tokens + n >= self.requests[rid].num_tokens
                    for rid, n in selected.tokens.items()
                )
                age = max(now - policy.last_token.get(r.request_id, 0.0) for r in decode)
                if model.split(width, batch.tokens, added, eligible=True, age=age, itl_cap=policy.itl_cap):
                    policy.consecutive_decode_deferrals = 1
                else:
                    self._hybrid_residents(
                        selected, decode, selected.remaining(selected.budget), frozenset(), peers=chunked
                    )
            else:
                policy.consecutive_decode_deferrals = 0
        actual = sum(r.request_id in selected.tokens for r in decode)
        marginal = 0.0
        if batch.tokens:
            for rid, count in selected.tokens.items():
                req = self.requests[rid]
                start = req.num_computed_tokens
                end = min(req.num_prompt_tokens, start + count)
                if end > start:
                    marginal += quadratic_prefill_cost(end) - quadratic_prefill_cost(start)
        output = selected.finish()
        policy.scheduled(output, monotonic(), actual, batch.tokens, marginal)
        return output, batch

    def _hybrid_output_reserve(self, request: Request, policy) -> int:
        if hasattr(self, "lifecycle"):
            return self.lifecycle.policy.outputs.blind_cap(request, self.max_model_len, _MAX_NEW_TOKENS)
        if policy is None:
            return prefill_output_reserve(request)
        q90 = getattr(self, "_hybrid_output_q90", 1024)
        page_size = self.tree_cache.page_size
        q90 = min(_MAX_NEW_TOKENS, max(max(256, page_size), q90))
        floor = max(256, 2 * page_size)
        rem_max = max(request.max_tokens - request.num_output_tokens, 0)
        return min(rem_max, max(floor, q90 - request.num_output_tokens))

    def _hybrid_slots(self, request, frontier):
        hybrid = self.tree_cache.hybrid
        blocks = 0
        for g, group in enumerate(hybrid.managers):
            n = cdiv(frontier, group.block_size)
            if g in hybrid.full_groups:
                blocks += n
            elif hybrid.mamba:
                blocks += int(n > 0) * (3 if self._overlap else 1)
            else:
                blocks += min(n, hybrid.bands[g] + 1)
        return blocks

    def _hybrid_outstanding(self, request, policy=None):
        if hasattr(self, "lifecycle"):
            return self._v3_need(request)
        manager = self.kv_cache_manager
        frontier = min(self.max_model_len, request.num_tokens + self._hybrid_output_reserve(request, policy))
        hybrid = self.tree_cache.hybrid
        tables = manager.get_blocks(request.request_id).blocks
        attached = len(tables[hybrid.full_group])
        for g in hybrid.sparse_groups:
            table = tables[g]
            if hybrid.mamba:
                attached += sum(not b.is_null for b in table[-3:])
            else:
                first_live = bisect_left(table, True, key=lambda block: not block.is_null)
                attached += min(len(table) - first_live, hybrid.windows[g] + 2)
                attached += manager.swa_detached_blocks(request.request_id, g, table, first_live=first_live)
        return max(0, self._hybrid_slots(request, frontier) - attached)

    def _v3_decode_guard(self, selected, requests, limit):
        """Do not let simultaneous decode growth consume the last safe completion.

        An unchanged private slot cannot consume work. If all claims still fit
        after the batch, any release order is safe. Otherwise check the growing
        requests one at a time against the actual post-allocation tables.
        """
        manager = self.kv_cache_manager
        growth = {}
        for req in requests:
            tokens = min(req.num_tokens + req.num_output_placeholders - req.num_computed_tokens, limit)
            if tokens > 0 and self.current_step >= req.next_decode_eligible_step:
                pages = manager.immediate_slots(req, tokens, self.num_lookahead_tokens)
                if pages:
                    growth[req] = tokens, pages
        if not growth:
            return None
        work = manager.block_pool.get_num_free_blocks() - sum(pages for _, pages in growth.values())
        residents = set(self.running) | self._inflight_prefills
        needs = {r: self._v3_need(r) for r in residents}
        if work >= max(needs.values(), default=0):
            return None
        start = limit
        for r in sorted(requests, key=needs.get):
            if limit <= 0:
                break
            if r in growth and self._v3_safe(r, None, growth[r][0], residents) is None:
                continue
            limit = selected.running([r], limit)
        if start == limit:
            # A streaming observation can raise Q99 after admission. If the
            # envelope has grown beyond the old certificate, advance just the
            # shortest causal residual and re-evaluate after the next token.
            if self.deferred_frees:
                return limit, True
            outputs = self.lifecycle.policy.outputs
            recovery = min(growth, key=lambda r: (outputs.residual(r.num_output_tokens), needs[r]))
            left = selected.running([recovery], limit)
            if left < limit:
                self.lifecycle.policy.counters["growth_recoveries"] += 1
                return left, True
            return None
        return limit, False

    def _hybrid_residents(self, selected, requests, limit, hot, *, peers=()) -> tuple[int, bool]:
        pool = self.tree_cache.device.pool
        pool.hybrid_protected = hot
        if hasattr(self, "lifecycle") and requests:
            guarded = self._v3_decode_guard(selected, requests, limit)
            if guarded is not None:
                return guarded
        oom: list[Request] = []
        joint = hasattr(self, "lifecycle")
        left = selected.running(requests, limit, oom=oom, stop_on_oom=not joint)
        if not oom:
            return left, False
        if joint and (left < limit or selected.tokens):
            # Free-queue length can include ancestors blocked by a live Mamba
            # checkpoint. Let the other residents advance and release the
            # dependency before treating a failed page request as a deadlock.
            self.lifecycle.policy.counters["blocked_allocations"] += len(oom)
            return left, True

        try:
            pool.hybrid_protected = frozenset()
            blocked_oom = False
            recovered = False
            while left > 0:
                unscheduled = [r for r in requests if r.request_id not in selected.tokens]
                if not unscheduled:
                    break
                oom = []
                left = selected.running(unscheduled, left, oom=oom, stop_on_oom=True)
                if not oom:
                    break
                blocked_oom = True
                blocked_req = oom[0]
                unscheduled_peers = [r for r in reversed(peers) if r.request_id not in selected.tokens]
                if hasattr(self, "lifecycle"):
                    if self.deferred_frees or blocked_req.is_prefill_chunk:
                        break
                    candidates = [r for r in (*unscheduled_peers, *unscheduled) if self._request_blocks_can_be_freed(r)]
                    if not candidates or len(self.running) <= 1:
                        if (
                            not recovered
                            and len(self.running) == 1
                            and candidates
                            and not self._inflight_prefills
                            and not self.kv_holding_waiting
                            and not self.tree_cache.cache_controller._reqs_to_load
                        ):
                            self.lifecycle.policy.counters["safety_violations"] += 1
                            self.failed_decodes.add(blocked_req.request_id)
                        break

                    def cost(r):
                        child = self.lifecycle.children.get(r.request_id)
                        backed = child and (child.restored or child.initial[1] > child.initial[0])
                        return (
                            not r.is_prefill_chunk,
                            bool(backed) if r.is_prefill_chunk else not backed,
                            r.num_output_tokens,
                        )

                    victim = min(candidates, key=cost)
                    recovered = True
                    self.lifecycle.policy.counters["safety_violations"] += 1
                elif unscheduled_peers:
                    victim = unscheduled_peers[0]
                elif len(self.running) <= 1:
                    if (
                        not self.deferred_frees
                        and not self.tree_cache.cache_controller._reqs_to_load
                        and not self.kv_holding_waiting
                        and not any(r.num_in_flight_tokens for r in self.running)
                        and self._request_blocks_can_be_freed(blocked_req)
                    ):
                        self.failed_decodes.add(blocked_req.request_id)
                    break
                elif not blocked_req.is_prefill_chunk:
                    victim = min(unscheduled, key=lambda r: (r.num_output_tokens, -r.num_prompt_tokens))
                else:
                    victim = unscheduled[-1]
                if not self._request_blocks_can_be_freed(victim):
                    break
                self.running.remove(victim)
                if victim in peers:
                    peers.remove(victim)
                elif victim in requests:
                    requests.remove(victim)
                self._preempt_request(victim, selected.timestamp, drop_stale_output=self.requires_kv_delivery)
                if victim is blocked_req and len(unscheduled) == 1:
                    break
            return left, blocked_oom
        finally:
            pool.hybrid_protected = hot

    def _schedule_hybrid(self, chunked, decode, waiting, holding, throttle_prefills):
        if hasattr(self, "lifecycle"):
            return self._schedule_joint_v3(chunked, decode, waiting, holding, throttle_prefills)
        tree, selected, batch = self.tree_cache, ScheduleBatch(self, throttle_prefills), PrefillBatch()
        hybrid, index = tree.hybrid, tree.v8
        policy = index.v9 if index is not None else None
        now = selected.timestamp
        if policy is not None:
            policy.start_step(thread_time_ns(), now)
        if index is not None:
            index.begin(now, self._v8_running_refs(index))
        pool = tree.device.pool
        hot = hybrid.hard_acting_hot_slots(index, policy)
        try:
            if selected.budget and not self.failed_decodes:
                _, decode_oom = self._hybrid_residents(
                    selected, decode, selected.remaining(selected.budget), hot, peers=chunked
                )
                if not selected.defer_prefills and not decode_oom:
                    self._hybrid_prefills(selected, batch, chunked, waiting, holding, policy)
            prefill = sum(selected.tokens.values()) - sum(selected.tokens.get(r.request_id, 0) for r in decode)
            width = sum(r.request_id in selected.tokens for r in decode)
            marginal = 0.0
            if policy is not None and prefill:
                for rid, count in selected.tokens.items():
                    request = self.requests[rid]
                    pos = request.num_computed_tokens
                    if pos < request.num_prompt_tokens:
                        marginal += quadratic_prefill_cost(pos + count) - quadratic_prefill_cost(pos)
            output = selected.finish()
            if policy is not None:
                policy.scheduled_forward(output, prefill, width, marginal)
            return output, batch
        finally:
            pool.hybrid_protected = frozenset()
            if policy is not None:
                policy.finish_step()

    def _hybrid_prefills(self, selected, batch, chunked, waiting, holding, policy):
        tree, now = self.tree_cache, selected.timestamp
        hybrid, manager = tree.hybrid, self.kv_cache_manager
        limit = selected.remaining(min(self.max_prefill_tokens, self._prefill_step_budget()))
        if chunked:
            left, chunked_oom = self._hybrid_residents(
                selected, chunked, limit, hybrid.hard_acting_hot_slots(tree.v8, policy)
            )
            batch.tokens += limit - left
            limit = left
            if chunked_oom:
                return
        if self.pause_state != PauseState.UNPAUSED or limit <= 0 or not (waiting or holding):
            return
        pool = tree.device.pool
        index = tree.v8
        claims, outstanding, slots, first, width = self._hybrid_budget(policy)
        hot = hybrid.hard_acting_hot_slots(index, policy)
        hot_ready = hybrid.hot_ready_count(index, hot)
        queue_state = tuple((r.request_id, r.status, r.num_computed_tokens) for r in chain(holding, waiting))
        revision = (
            hybrid.admission_epoch,
            hybrid.frontier_expand_epoch,
            hybrid.valuation_revision,
            hot,
            slots,
            queue_state,
            policy.state.revision if policy else 0,
        )
        free = pool.get_num_free_blocks()
        room = (
            free - outstanding - hot_ready - manager.watermark_blocks,
            free,
            hybrid.free_uncached(0),
            tree.host.pool.get_num_free_blocks(),
            hybrid.free_uncached(1),
            limit,
        )
        if (selected.tokens or self.running) and (miss := hybrid.admission_miss) is not None:
            previous, old_room, wake, host_blocked = miss
            if (
                revision == previous
                and now < wake
                and room[0] <= old_room[0]
                and room[1] <= old_room[1]
                and room[2] <= old_room[2]
                and (not host_blocked or (room[3] <= old_room[3] and room[4] <= old_room[4]))
                and room[5] <= old_room[5]
            ):
                return
        hybrid.admission_miss = None
        wake_at = now + (policy.h_hbm / 2 if policy else 1)
        admitted = False
        min_deficit = None
        min_quote_gap = None
        non_slack_block = False
        host_blocked = False
        watched_hot = hot
        watches_host = False
        has_acting_hot = bool(hot)
        cohort = {r.request_id for r in self.running}
        if index is not None and index.drain is not None:
            index.drain = index.drain.retire(cohort)
        remaining = dict.fromkeys(chain(holding, waiting))
        holding = set(holding)
        for fallback in (False, True):
            if fallback:
                if admitted or selected.tokens or self.running or tree.cache_controller._reqs_to_load:
                    break
                pool.hybrid_protected = frozenset()
            failed = set()
            while remaining and limit > 0:
                epoch = hybrid.revision
                keys, prefixes, hot_by_request = {}, {}, {}
                for request in remaining:
                    if not self._handle_blocked_waiting_request(request):
                        continue
                    if request.num_stale_output_tokens and not request.drop_stale_output:
                        continue
                    prefix = None if request.num_computed_tokens else hybrid.lookup(request)
                    use_mixed = prefix is not None and hybrid.can_restore(request, prefix)
                    keys[request] = self._hybrid_waiting_key(
                        request, prefix, index, holding=holding, use_mixed=use_mixed, policy=policy
                    )
                    if prefix is not None:
                        prefixes[request] = prefix, use_mixed
                    hot_by_request[request] = hybrid.waiter_hot(request, prefix, use_mixed)
                # Completing a parked restore can publish KV while building the rank.
                if epoch != hybrid.revision:
                    continue
                acting_hot = frozenset() if fallback else hybrid.hard_acting_hot_slots(index, policy)
                has_acting_hot = bool(acting_hot)
                watched_hot = acting_hot.union(*hot_by_request.values())
                watches_host = any(um for _, um in prefixes.values())
                higher_hot = acting_hot
                higher_ready = hybrid.hot_ready_count(index, acting_hot)
                watermark = 0 if fallback else manager.watermark_blocks
                ready = hybrid.ready[0]
                skipped_hot = frozenset()
                skipped_is_hbm = False
                pending_hot = []
                skipped_hbm = 0
                synced_waiting = False
                rejected_quotes: list[tuple[int, float, frozenset[int]]] = []
                cold_quote_rejects = 0
                min_cold_rejected_demand: int | None = None
                min_deficit = None
                min_quote_gap = None
                non_slack_block = False
                host_blocked = False
                running_n = max(1, len(self.running))
                for request in sorted(keys, key=keys.__getitem__):
                    # Reaching this candidate means the previous one was skipped.
                    if not fallback and skipped_hot and skipped_is_hbm and skipped_hbm < 2:
                        pending_hot.append(skipped_hot)
                        skipped_hbm += 1
                    waiter_hot = skipped_hot = hot_by_request[request]
                    prefix, use_mixed = prefixes.get(request, (None, False))
                    skipped_is_hbm = (prefix is not None and prefix.L > 0) or request.num_computed_tokens > 0
                    rid = request.request_id
                    if request in failed or rid not in claims and slots >= self.max_num_active_reqs:
                        continue
                    if request.num_tokens + self.num_sampled_tokens_per_step > self.max_model_len:
                        self.failed_decodes.add(rid)
                        continue
                    if prefix is None:
                        full_demand = self._hybrid_outstanding(request, policy)
                    else:
                        full = min(
                            self.max_model_len, request.num_tokens + self._hybrid_output_reserve(request, policy)
                        )
                        full_demand = self._hybrid_slots(request, full)
                    repins = waiter_hot if waiter_hot <= ready else waiter_hot & ready
                    resident = outstanding - claims.get(rid, 0)
                    queued = policy.state.queued.get(rid) if policy is not None else None
                    queue = self.kv_holding_waiting if request in holding else self.waiting
                    offer = accepted = None
                    attempted = False
                    while True:
                        demand = max(0, full_demand - len(waiter_hot))
                        transient_swa = 0
                        if not fallback and not hybrid.mamba and hybrid.windows:
                            matched = (
                                prefix.T
                                if (prefix is not None and use_mixed)
                                else (prefix.L if prefix is not None else request.num_computed_tokens)
                            )
                            chunk_toks = min(limit, max(0, request.num_prompt_tokens - matched))
                            if chunk_toks > 0:
                                for g in hybrid.windows:
                                    bs = hybrid.managers[g].block_size
                                    transient_swa += max(0, (chunk_toks + bs - 1) // bs - (hybrid.bands[g] + 1))
                        room_for_hot = pool.get_num_free_blocks() - (
                            resident + demand + transient_swa + len(repins) + watermark
                        )
                        slack = room_for_hot
                        if slack >= 0:
                            for blocked_hot in pending_hot:
                                if added := blocked_hot - higher_hot:
                                    higher_ready += len(added & ready)
                                    higher_hot = higher_hot.union(added)
                            pending_hot.clear()
                            slack -= higher_ready - len(repins & higher_hot)
                        if slack < 0:
                            deficit = -slack
                            min_deficit = deficit if min_deficit is None else min(min_deficit, deficit)
                            if (
                                queued is not None
                                and (deadline := queued.queued_since + index.config.swap_wait_s) > now
                            ):
                                wake_at = min(wake_at, deadline)
                            if (
                                queued is not None
                                and now - queued.queued_since >= index.config.swap_wait_s
                                and index.drain is None
                                and cohort
                                and demand + transient_swa + len(repins) <= pool.num_gpu_blocks - 1
                            ):
                                index.drain = DrainWitness(rid, frozenset(cohort))
                            break
                        if not fallback and index is not None and index.drain is not None and index.drain.child != rid:
                            tail_request = self.requests.get(index.drain.child)
                            if tail_request is not None:
                                drain_need = self._hybrid_slots(
                                    tail_request,
                                    min(
                                        self.max_model_len,
                                        tail_request.num_tokens + self._hybrid_output_reserve(tail_request, policy),
                                    ),
                                )
                                if slack < drain_need:
                                    non_slack_block = True
                                    break
                        needed = max(0, demand - hybrid.free_uncached(0))
                        credit = gain = 0
                        quote = policy is not None and first and needed
                        if quote:
                            is_cold = (
                                request not in holding
                                and request.num_computed_tokens == 0
                                and (prefix is None or (prefix.L == 0 and not use_mixed))
                            )
                            age = now - queued.queued_since if queued is not None else 0.0
                            gain = policy.physical.admission_gain(policy.remaining(request), first, width)
                            host_free = tree.host.pool.get_num_free_blocks()
                            dma = sum(policy.physical.transfer(needed, tree.page_size, d) for d in ("h2d", "d2h"))
                            wait_credit = min(dma, age / running_n) if (slack >= 0 and host_free >= needed) else 0.0
                            credit = gain + wait_credit
                            if not fallback and not synced_waiting:
                                hybrid.sync_waiting_tips((r, *match) for r, match in prefixes.items())
                                synced_waiting = True
                            excluded = higher_hot | repins
                            if (
                                is_cold
                                and cold_quote_rejects >= 3
                                and (
                                    cold_quote_rejects >= 6
                                    or min_cold_rejected_demand is None
                                    or demand > min_cold_rejected_demand * 3 // 4
                                )
                            ) or any(
                                demand >= d0 and credit <= c0 and e0 <= excluded for d0, c0, e0 in rejected_quotes
                            ):
                                wake_at = min(wake_at, now + 4.0)
                                break
                            # The planner already counts unused slots at zero price.
                            pre_plan = hybrid.plan_eviction(
                                0,
                                demand,
                                protected=higher_hot,
                                policy=policy,
                                repins=repins,
                                max_price=credit,
                                quote_only=True,
                                max_priority=None if fallback else 4,
                            )
                            if pre_plan is None or credit <= pre_plan.price:
                                rejected_quotes.append((demand, credit, excluded))
                                if is_cold:
                                    cold_quote_rejects += 1
                                    if min_cold_rejected_demand is None or demand < min_cold_rejected_demand:
                                        min_cold_rejected_demand = demand
                                evict_need = max(1, demand - hybrid.free_uncached(0))
                                if pre_plan is not None:
                                    h2d_1 = max(1e-9, policy.physical.transfer(1, tree.page_size, "h2d"))
                                    gap_b = max(1, min(evict_need, int((pre_plan.price - credit) / h2d_1)))
                                else:
                                    gap_b = max(1, min(evict_need, max(16, needed // 16)))
                                min_quote_gap = gap_b if min_quote_gap is None else min(min_quote_gap, gap_b)
                                if queued is not None and pre_plan is not None and slack >= 0:
                                    gap = max(0.0, pre_plan.price - gain)
                                    if gap <= dma:
                                        if host_free >= needed:
                                            needed_age = gap * running_n
                                            wake_at = min(wake_at, max(now + 1.0, queued.queued_since + needed_age))
                                        else:
                                            host_blocked = True
                                            wake_at = min(wake_at, now + 2.0)
                                    else:
                                        wake_at = min(wake_at, now + 4.0)
                                else:
                                    wake_at = min(wake_at, now + 4.0)
                                break
                        if prefix is not None and offer is None:
                            offer = manager.hybrid_offer(request)
                            if hybrid.revision != epoch or offer.epoch != epoch:
                                non_slack_block = True
                                break
                            validated_hot = hybrid.waiter_hot(request, offer)
                            mixed = offer.mixed is not None
                            expected_total = prefix.T if use_mixed else prefix.L
                            if validated_hot != waiter_hot or offer.local != prefix.L or offer.total != expected_total:
                                if offer.local != prefix.L:
                                    prefixes.pop(request)
                                else:
                                    prefixes[request] = prefix, mixed
                                synced_waiting = False
                                rejected_quotes.clear()
                                cold_quote_rejects = 0
                                min_cold_rejected_demand = None
                                hot_by_request[request] = waiter_hot = skipped_hot = validated_hot
                                skipped_is_hbm = offer.local > 0 or request.num_computed_tokens > 0
                                repins = {bid for bid in waiter_hot if not pool.blocks[bid].ref_cnt}
                                continue
                        pool.hybrid_protected = higher_hot
                        if not quote:
                            all_hot = frozenset() if fallback else acting_hot.union(*hot_by_request.values())
                            if room_for_hot >= len((all_hot & ready) - repins):
                                pool.hybrid_protected = all_hot
                        attempted = True
                        # The native capacity check knows the exact number of
                        # slots this chunk needs, after accounting for repins.
                        manager.hybrid_admission_quote = (policy, credit) if quote else None
                        try:
                            accepted = selected._admit(queue, request, limit, hybrid_offer=offer)
                        finally:
                            manager.hybrid_admission_quote = None
                        break
                    if accepted is None or not accepted and request.status != RequestStatus.WAITING_FOR_REMOTE_KVS:
                        if attempted:
                            non_slack_block = True
                        if hybrid.revision != epoch:
                            if attempted:
                                failed.add(request)
                            break
                        continue
                    if policy is not None and credit > gain:
                        policy.breakout_used = True
                    admitted = True
                    remaining.pop(request)
                    if index is not None and index.drain is not None and index.drain.child == rid:
                        index.drain = None
                    limit -= accepted
                    batch.tokens += accepted
                    (batch.holding if queue is self.kv_holding_waiting else batch.waiting).append(request)
                    if fallback:
                        break
                    claims, outstanding, slots, first, width = self._hybrid_budget(policy)
                    failed.clear()
                    break
                else:
                    break
                if fallback and admitted:
                    break
            if admitted:
                break

        hybrid.sync_waiting_tips(())
        if admitted:
            hybrid.clear_admission_watch()
        if not admitted and (selected.tokens or self.running):
            hybrid.set_admission_watch(watched_hot, watches_host)
            if has_acting_hot and policy is not None:
                wake_at = min(wake_at, now + max(2.0, min(4.0, policy.h_hbm / 2)))
            expiry = index.next_heat_expiry() if index is not None else float("inf")
            # The transient quote owners bump valuation when added and removed.
            revision = (revision[0], revision[1], hybrid.valuation_revision, *revision[3:])
            gaps = [g for g in (min_deficit, min_quote_gap) if g is not None]
            bump = max(0, min(gaps) - 1) if (not non_slack_block and gaps) else 0
            saved_room = (room[0] + bump, room[1] + bump, room[2] + bump, *room[3:]) if bump else room
            hybrid.admission_miss = revision, saved_room, min(expiry, wake_at), host_blocked

    def _hybrid_budget(self, policy):
        claims = {
            r.request_id: self._hybrid_outstanding(r, policy)
            for r in (set(self.running) | self._inflight_prefills)
            if not r.is_finished()
        }
        first = min((policy.remaining(r) for r in self.running), default=0) if policy is not None else 0
        width = sum(not r.is_prefill_chunk for r in self.running)
        return claims, sum(claims.values()), len(claims) + self.num_waiting_for_streaming_input, first, width

    def _hybrid_waiting_key(self, request, prefix, index, *, holding=(), use_mixed=False, policy=None):
        assert not use_mixed or prefix.T > prefix.L
        local = request.num_computed_tokens if prefix is None else prefix.L
        turns = 0
        if index is not None and (program := index.factors.for_program(request_program(request))) is not None:
            turns = program.turns_observed
        drain_head = index is not None and index.drain is not None and index.drain.child == request.request_id
        holds_kv = request in holding or request.num_computed_tokens > 0
        page_size = self.tree_cache.page_size
        if holds_kv or local:
            tier = 0 if holds_kv else 1
            rem = max(0, request.num_prompt_tokens - local)
            return (not drain_head, tier, 0, rem, -(local // page_size), -turns, request.arrival_time)
        if use_mixed:
            rem = max(0, request.num_prompt_tokens - prefix.T)
            return (not drain_head, 2, 1, -turns, rem, -(prefix.T // page_size), request.arrival_time)
        return (not drain_head, 3, 1, -turns, request.num_prompt_tokens, 0, request.arrival_time)

    def _schedule_batch(self, chunked, decode, waiting, holding, throttle_prefills):
        tree = self.tree_cache
        selected = ScheduleBatch(self, throttle_prefills)
        batch = PrefillBatch()
        tree.native_schedule_active = True
        try:
            if selected.budget and not self.failed_decodes:
                if (chunked or waiting or holding) and not selected.defer_prefills and not tree.evictions_pending():
                    batch = self._plan_prefill(chunked, decode, waiting, holding)
                    if batch.tokens and self._prepare_prefill(chunked, batch):
                        tree.prefill_host_sources = frozenset(batch.planned_host)
                        try:
                            remaining = selected.running(
                                chunked, selected.remaining(batch.tokens), token_caps=batch.token_caps
                            )
                            if self.pause_state == PauseState.UNPAUSED:
                                remaining = selected.waiting(
                                    self.kv_holding_waiting, batch.holding, remaining, batch.token_caps
                                )
                                selected.waiting(self.waiting, batch.waiting, remaining, batch.token_caps)
                        finally:
                            tree.prefill_host_sources = frozenset()
                        _, outstanding = self.get_request_counts()
                        self.prefill_capacity_bound = outstanding > len(self.deferred_waiting)
                if not selected.tokens:
                    # Async prefill can have staged a transfer even when it
                    # committed no compute. Decode can still use free pages
                    # without reallocating pinned blocks or preempting a peer.
                    ready = [] if tree.evictions_pending() else self._prepare_decode(decode)
                    pending = tree.evictions_pending()
                    if pending:
                        ready = self._decode_requests(decode)
                    selected.running(
                        ready,
                        selected.remaining(selected.budget),
                        existing_block_only=pending,
                    )
                    # Keep a zero-token capacity rejection while the same
                    # running batch decodes. Discard a failed nonempty plan.
                    if selected.tokens and batch.tokens:
                        batch = PrefillBatch()
            output = selected.finish()
        finally:
            tree.finish_native_schedule()
            tree.release_unused_hits()
        return output, batch

    def schedule(self, throttle_prefills: bool = False):
        lifecycle = getattr(self, "lifecycle", None)
        if lifecycle:
            started = thread_time_ns()
        tree = self.tree_cache
        trace = self.decision_trace
        before = trace.snapshot(self) if trace is not None else None
        tree.epoch += 1
        self.current_step += 1
        if lifecycle:
            lifecycle.policy.current_step = self.current_step
        self.kv_cache_manager.new_step_starts()
        if self._full_prefill_running is not None and not self._full_prefill_running.issubset(self.running):
            self._full_prefill_running = None
        chunked: list[Request] = []
        decode: list[Request] = []
        for request in self.running:
            target = chunked if request.is_prefill_chunk else decode
            target.append(request)
        if chunked and tree.has_inline_writeback():
            for request in chunked:
                if request.last_sched_seq > self.processed_step_seq:
                    self.kv_cache_manager.stash_hiradix_chunk(
                        request, latest_forward=request.last_sched_seq == self.sched_step_seq
                    )
        v8 = getattr(tree, "v8", None)
        v9 = v8 is not None and v8.v9 is not None
        if v9 and not self.finished_recving_kv_req_ids:
            waiting, holding = self.waiting, self.kv_holding_waiting
        else:
            waiting, holding = list(self.waiting), list(self.kv_holding_waiting)
        if self.finished_recving_kv_req_ids:
            # Complete native ACK handling before LPM and batch budgeting.
            for request in (*holding, *waiting):
                if request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
                    failed = lifecycle and request.request_id in self.failed_recving_kv_req_ids
                    if self._handle_blocked_waiting_request(request) and lifecycle:
                        lifecycle.on_restore(request, monotonic(), success=not failed)
            tree.drain_exclusive_loads()
            if v8 is not None:
                waiting, holding = list(self.waiting), list(self.kv_holding_waiting)
        if getattr(tree, "hybrid", None) is not None:
            output, batch = self._schedule_hybrid(chunked, decode, waiting, holding, throttle_prefills)
        elif v8 is not None:
            output, batch = self._schedule_v8(chunked, decode, waiting, holding, throttle_prefills)
        else:
            output, batch = self._schedule_batch(chunked, decode, waiting, holding, throttle_prefills)
        if self._rebind_confirmed_pages:
            updates = self.kv_cache_manager.take_hiradix_block_table_updates(output.num_scheduled_tokens)
            if updates:
                output.block_table_updates = {**(output.block_table_updates or {}), **updates}
        # SGLang clears batch_is_full when it filters the unfinished chunk
        # out of last_batch or replaces an empty running batch with prefill.
        prefill_refreshes_running = (
            batch.tokens
            and output.num_scheduled_tokens
            and (
                not decode
                or any(
                    request.is_prefill_chunk and request.request_id in output.num_scheduled_tokens
                    for request in self.running
                )
            )
        )
        if output.preempted_req_ids or prefill_refreshes_running:
            self._full_prefill_running = None
        elif v8 is None and batch.full and self.running and not tree.evictions_pending():
            self._full_prefill_running = set(self.running)
        has_forward = bool(output.num_scheduled_tokens)
        if self.failed_decodes:
            self.new_token_ratio = 0.0
        elif not lifecycle and not batch.tokens and output.preempted_req_ids:
            survivors = [request for request in self.running if not request.is_prefill_chunk]
            generated = sum(request.num_output_tokens for request in survivors)
            maximum = sum(request.max_tokens for request in survivors)
            self.new_token_ratio = min(1.0, (generated + _RETRACT_DECODE_STEPS * len(survivors)) / (maximum + 1))
        elif not batch.tokens and has_forward:
            self.new_token_ratio = max(self.new_token_ratio - _RATIO_DECAY, _MIN_NEW_TOKEN_RATIO)
        elif (
            not has_forward
            and (not self._overlap or not self._previous_step_had_forward)
            and self.pause_state == PauseState.UNPAUSED
        ):
            # SGLang's overlap loop also considers the prior forward batch.
            self._reset_idle_ratio()
        self._previous_step_had_forward = has_forward
        if self.policy_trace is not None:
            self.policy_trace.scheduled(output, decode)
            self.policy_trace.check_native_capacity()
        if trace is not None:
            trace.emit(
                "schedule",
                step=tree.epoch,
                before=before,
                decision={
                    "scheduled": [
                        [trace.request_keys.get(request_id, request_id), tokens]
                        for request_id, tokens in output.num_scheduled_tokens.items()
                    ],
                    "retracted": sorted(
                        trace.request_keys.get(request_id, request_id) for request_id in output.preempted_req_ids or ()
                    ),
                },
                prefill_candidates=[trace.key(request) for request in (*batch.holding, *batch.waiting)],
                prefill_tokens=batch.tokens,
                after=trace.snapshot(self),
            )
        if lifecycle:
            lifecycle.policy.last_poll_at = monotonic()
            lifecycle.policy.sched_cpu_ns.append(thread_time_ns() - started)
        return output

    def has_requests(self) -> bool:
        pending = super().has_requests()
        if (
            not pending
            and not self.requests
            and self.pause_state == PauseState.UNPAUSED
            and self.processed_step_seq == self.sched_step_seq
        ):
            # A quiescent EngineCore can block for input without scheduling
            # another empty forward. Reset the policy at that idle boundary.
            self._reset_idle_ratio()
        return pending

    def add_request(self, request: Request) -> None:
        new = request.request_id not in self.requests
        super().add_request(request)
        index = self.tree_cache.v8
        if new and index is not None and index.v9 is not None:
            index.v9.note_arrival(request)

    def update_from_output(self, scheduler_output, model_runner_output):
        index = self.tree_cache.v8
        if index is not None and index.v9 is not None:
            index.v9.completed_forward(scheduler_output, monotonic())
        previous_outputs = {
            request_id: (request, request.num_output_tokens, request_program(request) if index else None)
            for request_id in model_runner_output.req_ids
            if (request := self.requests.get(request_id)) is not None and not request.is_finished()
        }
        outputs = super().update_from_output(scheduler_output, model_runner_output)
        if hasattr(self, "lifecycle"):
            self.lifecycle.on_step_completed(scheduler_output, model_runner_output, monotonic())
        if self.policy_trace is not None:
            self.policy_trace.completed(scheduler_output)
        self._finish_failed_decodes(outputs)
        completed = {}
        for request_id, (prior, previous_output_tokens, ref) in previous_outputs.items():
            request = self.requests.get(request_id)
            if request is not None and not request.is_finished():
                confirmed = request.num_computed_tokens - request.num_in_flight_tokens
                self.kv_cache_manager.confirm_hiradix(
                    request,
                    confirmed,
                    refresh_existing=previous_output_tokens == 0 and request.num_output_tokens > 0,
                )
            elif prior.status in (RequestStatus.FINISHED_STOPPED, RequestStatus.FINISHED_LENGTH_CAPPED):
                window = getattr(self, "_hybrid_output_window", None)
                if window is None:
                    window = self._hybrid_output_window = deque((1024,), maxlen=128)
                window.append(int(prior.num_output_tokens))
                vals = sorted(window)
                self._hybrid_output_q90 = vals[min(len(vals) - 1, int(0.90 * (len(vals) - 1)))]
                if index is not None and index.v9 is not None:
                    index.v9.note_completion(ref, prior)
                if isinstance(ref, ProgramRef):
                    params = prior.sampling_params
                    attempt = (params.extra_args or {}).get(ATTEMPT_ARG) if params is not None else None
                    # The retained Request includes the final accepted output tokens.
                    if isinstance(attempt, str):
                        completed[ref] = max(completed.get(ref, (0, "")), (prior.num_tokens, attempt))
        if completed:
            for request in self.requests.values():
                if not request.is_finished():
                    completed.pop(request_program(request), None)
            if completed:
                now = monotonic()
                index.begin(now, self._v8_running_refs(index))
                for ref, (total_tokens, attempt) in completed.items():
                    index.note_native_completion(ref, attempt, total_tokens, now)
        if (trace := self.decision_trace) is not None:
            trace.emit(
                "result",
                results=[
                    [
                        trace.request_keys.get(output.request_id, output.request_id),
                        output.new_token_ids,
                        output.finished,
                    ]
                    for batch in outputs.values()
                    for output in batch.outputs
                ],
            )
        return outputs

    def shutdown(self) -> None:
        try:
            super().shutdown()
        finally:
            self.kv_cache_manager.close_hiradix(self.connector)


class MoriAsyncScheduler(MoriScheduler, AsyncScheduler):
    """Share MORI selection and keep vLLM's async request bookkeeping."""
