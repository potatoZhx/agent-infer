# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""P0 MORI policy around the native hybrid scheduler and CPU offloader."""

from __future__ import annotations

import os
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass, replace
from itertools import chain
from time import monotonic
from typing import TYPE_CHECKING

from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1, KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.simple_cpu_offload_connector import (
    DEFAULT_CPU_CAPACITY_BYTES,
    SimpleCPUOffloadConnector,
)
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator
from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.request_queue import FCFSRequestQueue, RequestQueue, SchedulingPolicy
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec, SlidingWindowSpec
from vllm.v1.request import Request, RequestStatus
from vllm.v1.simple_kv_offload.manager import SimpleCPUOffloadScheduler

from agentinfer.scheduling.domain import ProgramRef
from agentinfer.scheduling.mori.config import MoriHybridKVLayout

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.outputs import KVConnectorOutput

DEFAULT_REMOTE_PARKING_CAP = 4
MAX_REMOTE_DEFER_STEPS = 64
MIN_DEFER_CPU_HIT_TOKENS = 1024


def validate_hybrid_kv_layout(vllm_config: VllmConfig, kv_cache_config: KVCacheConfig) -> MoriHybridKVLayout:
    parallel = vllm_config.parallel_config
    if (parallel.tensor_parallel_size, parallel.data_parallel_size, parallel.prefill_context_parallel_size) != (
        1,
        1,
        1,
    ):
        raise ValueError("MORI hybrid P0 requires TP=DP=PCP=1")
    if SchedulingPolicy(vllm_config.scheduler_config.policy) is not SchedulingPolicy.FCFS:
        raise ValueError("MORI hybrid P0 requires FCFS scheduling")
    if not vllm_config.cache_config.enable_prefix_caching or vllm_config.speculative_config is not None:
        raise ValueError("MORI hybrid P0 requires prefix caching and no speculative decoding")

    specs = tuple(group.kv_cache_spec for group in kv_cache_config.kv_cache_groups)
    if {type(spec) for spec in specs} not in ({FullAttentionSpec, SlidingWindowSpec}, {FullAttentionSpec, MambaSpec}):
        raise ValueError("MORI hybrid P0 requires FullAttention and either SlidingWindow or Mamba groups")
    size, hash_size = resolve_kv_cache_block_sizes(kv_cache_config, vllm_config)
    if size != hash_size or any(spec.block_size != size for spec in specs):
        raise ValueError("MORI hybrid P0 requires equal group, scheduler and hash block sizes")

    full = 0
    swa = []
    swa_steady = []
    mamba = []
    for spec in specs:
        if isinstance(spec, FullAttentionSpec):
            if spec.sliding_window is not None or spec.attention_chunk_size is not None:
                raise ValueError("MORI hybrid P0 requires unrestricted FullAttention groups")
            full += 1
        elif isinstance(spec, SlidingWindowSpec):
            admission = spec.max_admission_blocks_per_request(
                vllm_config.max_in_flight_tokens, vllm_config.model_config.max_model_len
            )
            swa.append(admission)
            swa_steady.append(min(admission, cdiv(spec.sliding_window - 1 + spec.extra_retained_tokens, size) + 1))
        else:
            if spec.mamba_cache_mode != "align" or spec.num_speculative_blocks:
                raise ValueError("MORI hybrid P0 requires Mamba align mode without speculative blocks")
            mamba.append(spec.max_memory_usage_bytes(vllm_config) // spec.page_size_bytes)
    return MoriHybridKVLayout(
        size,
        full,
        tuple(swa),
        tuple(mamba),
        swa_steady_blocks=tuple(swa_steady),
    )


def _agentcache_settings(vllm_config):
    return getattr(vllm_config, "additional_config", {}).get("agentcache", {})


def _remote_parking_cap(vllm_config) -> int:
    extra = vllm_config.kv_transfer_config.kv_connector_extra_config
    settings = _agentcache_settings(vllm_config)
    cap = extra.get("remote_parking_cap")
    if cap is None:
        cap = settings.get("mori_remote_parking_cap")
    if cap is None:
        cap = settings.get("mori", {}).get("remote_parking_cap")
    if cap is None:
        return DEFAULT_REMOTE_PARKING_CAP
    if type(cap) is not int or cap < 1:
        raise ValueError("MORI remote_parking_cap must be null or a positive integer")
    return cap


def conservative_request_blocks(cache, layout, request, local_hit=None) -> int:
    """Free blocks needed to reach the working set, using only read-only cache facts."""
    coordinator = cache.coordinator
    resident = coordinator.get_blocks(request.request_id)
    if local_hit is None and not request.num_computed_tokens and not request.skip_reading_prefix_cache:
        local_hit, _, _ = coordinator.find_longest_cache_hit(request.block_hashes, request.num_tokens - 1)
    # Already-pinned full-attention hits can be shared. A SWA/Mamba hit
    # can rotate out before the next boundary, so credit only owned slots there.
    pages = layout.sequence_blocks(min(request.num_tokens + 1, cache.max_model_len))
    swa_bounds = iter(layout.swa_window_blocks)
    mamba_bounds = iter(layout.mamba_active_blocks)
    required = 0
    for idx, group in enumerate(cache.kv_cache_config.kv_cache_groups):
        credits = sum(not block.is_null for block in resident[idx])
        if local_hit and isinstance(group.kv_cache_spec, FullAttentionSpec) and not resident[idx]:
            credits += sum(not block.is_null and block.ref_cnt > 0 for block in local_hit[idx])
        bound = pages
        if isinstance(group.kv_cache_spec, SlidingWindowSpec):
            bound = next(swa_bounds)
        elif isinstance(group.kv_cache_spec, MambaSpec):
            bound = next(mamba_bounds)
        required += max(0, min(pages, bound) - credits)
    return required


def _capped_prefill_tokens(remaining: int, cap: int) -> int:
    return min(remaining, cap) if cap > 0 else remaining


class MoriHybridOffloadScheduler(SimpleCPUOffloadScheduler):
    """Limit parked H2D loads while leaving compute runway after their ACK."""

    def __init__(
        self, *args, kv_layout: MoriHybridKVLayout, remote_parking_cap: int = DEFAULT_REMOTE_PARKING_CAP, **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.kv_layout = kv_layout
        self.remote_parking_cap = remote_parking_cap
        self.active_remote_lanes: set[str] = set()
        self._acked_remote_lanes: set[str] = set()
        self._bypass_remote_loads: set[str] = set()
        self._failed_remote_loads: set[str] = set()
        self.outstanding_reserves: Callable[[Request], int] = lambda request: 0
        self.scheduler: _MoriHybridSchedulerMixin | None = None

    def bind_kv_cache_manager(self, cache):
        self.gpu_cache_manager = cache

    def _conservative_continuation_blocks(self, request, destination, local_blocks) -> int:
        # Budget the full prompt and the next decode, including when the
        # native promotion runs its full-sequence admission check.
        working = conservative_request_blocks(self.gpu_cache_manager, self.kv_layout, request, local_blocks)
        return max(0, working - destination)

    @property
    def promotion_margin_blocks(self) -> int:
        return self.kv_layout.buffer_blocks + self.gpu_cache_manager.watermark_blocks

    def _remote_lookup_allowed(self, req_id):
        return req_id not in self._bypass_remote_loads and (
            req_id in self.active_remote_lanes or len(self.reserving_remote_lanes()) < self.remote_parking_cap
        )

    def reserving_remote_lanes(self) -> set[str]:
        """Return lanes that need a parking credit and a promotion slot."""
        if self.scheduler is None or not self._acked_remote_lanes:
            return self.active_remote_lanes
        # Completed restores retain their KV and runway accounting even while
        # their compute tails are too large to promote.
        return self.active_remote_lanes - {
            req_id for req_id in self._acked_remote_lanes if not self.scheduler._ack_lane_has_quantum(req_id)
        }

    def _remote_tail_fits(self, request, num_computed_tokens, hit_length):
        config = self.vllm_config.scheduler_config
        if config.enable_chunked_prefill:
            return True
        if self.scheduler is not None:
            return self.scheduler._loaded_tail_fits(request, num_computed_tokens, hit_length)
        input_budget = config.max_num_batched_tokens
        step_budget = min(input_budget, config.max_num_scheduled_tokens or input_budget)
        replay = max(group.kv_cache_spec.prefix_replay_tokens for group in self.kv_cache_config.kv_cache_groups)
        return 0 < request.num_tokens - max(0, num_computed_tokens + hit_length - replay) <= step_budget

    def _remote_load_fits(self, request, num_computed_tokens, hit_length, groups):
        if not self._remote_tail_fits(request, num_computed_tokens, hit_length):
            return False
        assert self._gpu_block_pool is not None
        total_tokens = num_computed_tokens + hit_length
        managers = self.gpu_cache_manager.coordinator.single_type_managers
        destination = sum(
            max(
                sum(not block.is_null for block in group),
                total_tokens // self.block_size
                - max(num_computed_tokens, manager.get_num_skipped_tokens(total_tokens)) // self.block_size,
            )
            for group, manager in zip(groups, managers, strict=True)
        )
        local_blocks = ()
        if num_computed_tokens:
            local_blocks, _, _ = self.gpu_cache_manager.coordinator.find_longest_cache_hit(
                request.block_hashes, num_computed_tokens
            )
        local_pins = sum(not block.is_null and block.ref_cnt == 0 for group in local_blocks for block in group)
        runway = self._conservative_continuation_blocks(request, destination, local_blocks)
        needed = (
            destination + max(runway, local_pins) + self.outstanding_reserves(request) + self.promotion_margin_blocks
        )
        return needed <= self._gpu_block_pool.get_num_free_blocks()

    def peek_remote_hit_tokens(self, request, local):
        """Check whether a parked restore can shorten an unchunked prefill."""
        max_hit_length = request.num_tokens - 1 - local
        if max_hit_length <= 0 or not self._remote_lookup_allowed(request.request_id):
            return 0
        hashes = request.block_hashes[local // self.hash_block_size :]
        if not hashes:
            return 0
        groups, hit, _ = self.cpu_coordinator.find_longest_cache_hit(hashes, max_hit_length)
        return hit if hit and self._remote_load_fits(request, local, hit, groups) else 0

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        req_id = request.request_id
        if not self._remote_lookup_allowed(req_id):
            self.discard_pending_hit(req_id)
            return 0, False
        hit_length, asynchronous = super().get_num_new_matched_tokens(request, num_computed_tokens)
        if (
            asynchronous
            and hit_length
            and not self._remote_load_fits(request, num_computed_tokens, hit_length, self._pending_cpu_hits[req_id][0])
        ):
            self.discard_pending_hit(req_id)
            return 0, False
        return hit_length, asynchronous

    def discard_pending_hit(self, req_id: str) -> None:
        if (pending := self._pending_cpu_hits.pop(req_id, None)) is not None:
            self._free_pending_cpu_hit(pending)

    def update_state_after_alloc(self, request, blocks, num_external_tokens):
        req_id = request.request_id
        if blocks is not None:
            super().update_state_after_alloc(request, blocks, num_external_tokens)
        else:
            self.discard_pending_hit(req_id)
        if blocks is not None and num_external_tokens > 0 and req_id in self._reqs_to_load:
            self.active_remote_lanes.add(req_id)
        elif blocks is None or not self.is_ack_ready(req_id):
            # An ACK-ready lane stays owned until schedule() sees positive
            # compute. A zero-external allocation alone is not that commit.
            self.release_remote_lane(req_id)

    def has_active_remote_lane(self, req_id: str) -> bool:
        return req_id in self.active_remote_lanes

    def is_ack_ready(self, req_id: str) -> bool:
        return req_id in self._acked_remote_lanes

    def release_remote_lane(self, req_id: str) -> None:
        self.active_remote_lanes.discard(req_id)
        self._acked_remote_lanes.discard(req_id)

    def request_finished(self, request, block_ids):
        self.release_remote_lane(request.request_id)
        self._bypass_remote_loads.discard(request.request_id)
        self._failed_remote_loads.discard(request.request_id)
        return super().request_finished(request, block_ids)

    def resolve_load_failures(self, output: KVConnectorOutput) -> KVConnectorOutput:
        if not (output.invalid_block_ids or output.failed_recving or self._failed_remote_loads):
            return output
        if output.failed_recving:
            known = self._reqs_to_load.keys() | self._abandoned_reqs_to_load.keys() | self.active_remote_lanes
            self._failed_remote_loads.update(output.failed_recving & known)
        if output.invalid_block_ids:
            # Transfer metadata identifies the actual destinations in this
            # connector's shared GPU pool. Native hybrid accepts request IDs.
            self._failed_remote_loads.update(
                req_id
                for req_id, state in chain(self._reqs_to_load.items(), self._abandoned_reqs_to_load.items())
                if not output.invalid_block_ids.isdisjoint(state.transfer_meta.gpu_block_ids)
            )
        # Faults can arrive before the DMA fence. Hand native the failure
        # together with the real completion so neither tier is reused early.
        failed = self._failed_remote_loads.intersection(output.finished_recving or ())
        return replace(
            output,
            invalid_block_ids=set(),
            failed_recving=failed,
        )

    def update_connector_output(self, connector_output):
        connector_output = self.resolve_load_failures(connector_output)
        self._bypass_remote_loads.update(self.active_remote_lanes.intersection(connector_output.failed_recving))
        self._failed_remote_loads.difference_update(connector_output.finished_recving or ())
        super().update_connector_output(connector_output)
        for req_id in connector_output.failed_recving:
            self.release_remote_lane(req_id)
        self._acked_remote_lanes.update(self.active_remote_lanes.intersection(connector_output.finished_recving or ()))


class MoriHybridCPUOffloadConnector(SimpleCPUOffloadConnector):
    """Run native asynchronous CPU DMA with a bounded scheduler-side parking lane."""

    def __init__(self, vllm_config, role, kv_cache_config):
        extra = vllm_config.kv_transfer_config.kv_connector_extra_config
        if extra.get("kv_offload_backend", "cpu") != "cpu":
            raise ValueError("MORI hybrid P0 requires RAM CPU offload")
        if role != KVConnectorRole.SCHEDULER:
            super().__init__(vllm_config, role, kv_cache_config)
            return

        layout = validate_hybrid_kv_layout(vllm_config, kv_cache_config)
        # Install the subclass directly to avoid constructing a second native
        # CPU block pool and coordinator just to replace the first.
        KVConnectorBase_V1.__init__(self, vllm_config, role, kv_cache_config)
        cpu_bytes = int(extra.get("cpu_bytes_to_use", DEFAULT_CPU_CAPACITY_BYTES))
        per_rank = int(extra.get("cpu_bytes_to_use_per_rank", cpu_bytes // vllm_config.parallel_config.world_size))
        self.worker_handler = None
        self.scheduler_manager = MoriHybridOffloadScheduler(
            vllm_config,
            kv_cache_config,
            per_rank,
            scheduler_block_size=layout.block_size,
            hash_block_size=layout.block_size,
            lazy_offload=bool(extra.get("lazy_offload", False)),
            kv_layout=layout,
            remote_parking_cap=_remote_parking_cap(vllm_config),
        )

    def bind_kv_cache_manager(self, kv_cache_manager):
        super().bind_kv_cache_manager(kv_cache_manager)
        self.scheduler_manager.bind_kv_cache_manager(kv_cache_manager)


class _HolderQueue(RequestQueue):
    """A step-local FCFS view. Mutations always reach the original queues."""

    def __init__(self, queue, visible, *, peer=None, priority=()):
        self.queue = queue
        self.visible = visible
        self.peer = peer
        self.priority = priority

    def _entries(self):
        for request in self.priority:
            if request in self.queue:
                yield request, self.queue
            elif self.peer is not None and request in self.peer:
                yield request, self.peer
        for request in self.queue:
            if request not in self.priority and self.visible(request):
                yield request, self.queue

    def peek_request(self):
        return next(self._entries())[0]

    def pop_request(self):
        request, origin = next(self._entries())
        origin.remove_request(request)
        return request

    def add_request(self, request):
        self.queue.add_request(request)

    def prepend_request(self, request):
        self.queue.prepend_request(request)

    def prepend_requests(self, requests):
        self.queue.prepend_requests(requests)

    def remove_request(self, request):
        self.queue.remove_request(request)

    def remove_requests(self, requests):
        self.queue.remove_requests(requests)

    def __iter__(self):
        return (request for request, _ in self._entries())

    def __bool__(self):
        return next(self._entries(), None) is not None

    def __len__(self):
        return sum(1 for _ in self._entries())


@dataclass
class _HolderStep:
    ref: ProgramRef
    children: frozenset[str]
    reserve: int
    quantum: int
    drain: Callable[[Request], bool]
    selected: Request | None
    drain_ready: tuple[Request, ...]
    deferred: bool = False


@dataclass
class _StepBudget:
    remaining: int
    prefill_cap: int
    waiting_tokens: int = 0


class _MoriHybridSchedulerMixin:
    program_admission = None

    def __init__(
        self, vllm_config, kv_cache_config, structured_output_manager, block_size, hash_block_size=None, *args, **kwargs
    ):
        self.kv_layout = validate_hybrid_kv_layout(vllm_config, kv_cache_config)
        if block_size != self.kv_layout.block_size or hash_block_size not in (None, block_size):
            raise ValueError("MORI hybrid P0 scheduler block sizes differ from the resolved layout")
        super().__init__(
            vllm_config, kv_cache_config, structured_output_manager, block_size, hash_block_size, *args, **kwargs
        )
        if not isinstance(self.waiting, FCFSRequestQueue) or not isinstance(self.kv_holding_waiting, FCFSRequestQueue):
            raise ValueError("MORI hybrid P0 requires native FCFS request queues")
        if not isinstance(self.kv_cache_manager.coordinator, HybridKVCacheCoordinator):
            raise ValueError("MORI hybrid P0 requires the native HybridKVCacheCoordinator")
        if not isinstance(self.connector, MoriHybridCPUOffloadConnector):
            raise ValueError("MORI hybrid P0 requires MoriHybridCPUOffloadConnector")
        self.hybrid_offload = self.connector.scheduler_manager
        self.hybrid_offload.outstanding_reserves = self._outstanding_remote_reserves
        self.hybrid_offload.scheduler = self
        self._holder_step = None
        self._step_budget = None
        self._running_remote_reserve = 0
        self._remote_defer_steps: dict[str, int] = {}
        self.hybrid_counters = Counter()
        enabled = os.environ.get("AGENTINFER_MORI_HYBRID_TRACE", "").lower() in ("1", "true", "yes")
        self.hybrid_trace = deque(maxlen=256 if enabled else 0)

    def _runway(self, request):
        return conservative_request_blocks(self.kv_cache_manager, self.kv_layout, request)

    def _outstanding_remote_reserves(self, request, *, include_holder=True):
        lanes = self.hybrid_offload.active_remote_lanes
        other = set(self.running)
        other.update(self.requests[req_id] for req_id in lanes if req_id in self.requests)
        other.discard(request)
        reserve = sum(
            self._runway(incumbent)
            + (self.hybrid_offload.promotion_margin_blocks if incumbent.request_id in lanes else 0)
            for incumbent in other
        )
        holder = self._holder_step
        if (
            include_holder
            and holder is not None
            and request.request_id not in holder.children
            and holder.selected not in other
        ):
            reserve += holder.reserve
        return reserve

    def _can_drain_lane(self, request):
        req_id = request.request_id
        return self.hybrid_offload.is_ack_ready(req_id) or req_id in self.failed_recving_kv_req_ids

    def _runnable_lane(self, request, step_budget):
        return (
            self._can_drain_lane(request)
            and self._has_waiting_slot(request)
            and not self._has_same_step_mamba_hit(request)
            and self._holder_quantum(request, step_budget) > 0
        )

    @staticmethod
    def _has_grammar_error(request):
        return (
            request.status == RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
            and request.structured_output_request is not None
            and isinstance(request.structured_output_request.grammar, Exception)
        )

    def _holder_fits(self, request, runway):
        cache = self.kv_cache_manager
        needed = runway + (cache.watermark_blocks if self.running else 0)
        if self.hybrid_offload.active_remote_lanes and not self.hybrid_offload.has_active_remote_lane(
            request.request_id
        ):
            needed += self._outstanding_remote_reserves(request, include_holder=False)
        return needed <= cache.block_pool.get_num_free_blocks()

    def _has_waiting_slot(self, request):
        occupied = len(self.running) + self.num_waiting_for_streaming_input
        lanes = self.hybrid_offload.reserving_remote_lanes()
        if request.request_id in lanes:
            # Previously stalled lanes can become runnable together. Each
            # owner may use a real slot as soon as one is available.
            return occupied < self.max_num_active_reqs
        running_lanes = sum(resident.request_id in lanes for resident in self.running) if lanes else 0
        parked = len(lanes) - running_lanes
        return occupied + parked < self.max_num_active_reqs

    def get_request_counts(self):
        # The queue views change which work native can pop this step. The
        # prefill cap still uses the original queue lengths as its load signal.
        if isinstance(self.waiting, _HolderQueue):
            return len(self.running), len(self.waiting.queue) + len(self.kv_holding_waiting.queue)
        return super().get_request_counts()

    def native_program_refs(self) -> set[ProgramRef | None]:
        return {
            getattr(request, "_mori_program_ref", None)
            for request in self.requests.values()
            if not request.is_finished()
        }

    def _long_prefill_cap(self, eligible=None):
        if eligible is None:
            eligible = sum(self.get_request_counts())
        cap = self.scheduler_config.long_prefill_token_threshold if eligible > 1 else 0
        if cap > 0 and self.adaptive_long_prefill_threshold:
            cap = max(cap, self.scheduler_config.max_num_batched_tokens // eligible)
        return cap

    def _max_step_tokens(self):
        return min(self.max_num_scheduled_tokens, self.scheduler_config.max_num_batched_tokens)

    def _current_prefill_cap(self):
        return self._step_budget.prefill_cap if self._step_budget is not None else self._long_prefill_cap()

    def _loaded_tail_fits(self, request, local, remote):
        computed = max(0, local + remote - self.prefix_replay_tokens)
        tokens = _capped_prefill_tokens(request.num_tokens - computed, self._current_prefill_cap())
        if not 0 < tokens <= self._max_step_tokens():
            return False
        return (
            not self.need_mamba_block_aligned_split
            or self._mamba_block_aligned_split(request, tokens, local, remote) > 0
        )

    def _ack_lane_has_quantum(self, req_id):
        request = self.requests.get(req_id)
        # A promoted owner counts until schedule() observes its compute commit.
        return request is not None and (
            request.status == RequestStatus.RUNNING
            or self._holder_quantum(request, self._max_step_tokens(), allow_remote=False) > 0
        )

    def holder_needs_peer(self, child_ids: frozenset[str]) -> bool:
        """Check whether a second native queue entry makes the holder runnable."""
        if (
            self._step_budget is not None
            or self.scheduler_config.enable_chunked_prefill
            or self.get_request_counts() != (0, 1)
            or not (peer_cap := self._long_prefill_cap(2))
        ):
            return False
        request = next(iter(chain(self.kv_holding_waiting, self.waiting)))
        budget = self._max_step_tokens()
        return (
            request.request_id in child_ids
            and self._holder_ready(request)
            and (not request.num_stale_output_tokens or request.drop_stale_output)
            and self._has_waiting_slot(request)
            and self._holder_fits(request, self._runway(request))
            and self._holder_quantum(request, budget) == 0
            and self._holder_quantum(request, budget, allow_remote=False, prefill_cap=peer_cap) > 0
        )

    def _holder_snapshot(self):
        admission = self.program_admission
        if admission is None:
            return None
        ref, reserved = admission.safe_reservation()
        if ref is None or not (children := admission.holder_child_ids(ref)):
            return None
        candidates = (*self.kv_holding_waiting, *self.waiting)
        step_budget = self._max_step_tokens()
        drain_ready = tuple(
            request
            for request in candidates
            if self._runnable_lane(request, step_budget)
            or (request.request_id in children and self._has_grammar_error(request))
        )
        selected = None
        quantum = 0
        reserve = reserved
        for request in candidates:
            if request.request_id not in children:
                continue
            own_runway = self._runway(request)
            if request.num_computed_tokens:
                reserve = min(reserve, own_runway)
            if (
                not self._has_waiting_slot(request)
                or not self._holder_ready(request)
                or not self._holder_fits(request, own_runway)
            ):
                continue
            quantum = self._holder_quantum(request, step_budget)
            if quantum > 0:
                selected = request
                reserve = own_runway
                break

        waiting, holding = self.waiting, self.kv_holding_waiting

        def drain(request):
            if self._can_drain_lane(request) or admission.safe_drain_prerequisite(
                getattr(request, "_mori_program_ref", None)
            ):
                return True
            return (
                request.request_id not in children
                and request in holding
                and self._holder_ready(request)
                and (
                    selected is None
                    or self._holder_step.deferred
                    or (
                        selected.status != RequestStatus.RUNNING and selected not in holding and selected not in waiting
                    )
                )
            )

        return _HolderStep(ref, children, reserve, quantum, drain, selected, drain_ready)

    def _holder_ready(self, request):
        if request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
            return request.request_id in self.finished_recving_kv_req_ids
        if request.status == RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR:
            grammar = request.structured_output_request
            return grammar is not None and grammar.grammar is not None and not isinstance(grammar.grammar, Exception)
        return request.status in (RequestStatus.WAITING, RequestStatus.PREEMPTED)

    def _has_same_step_mamba_hit(self, request):
        if not self.kv_layout.mamba_active_blocks or request.num_computed_tokens or request.skip_reading_prefix_cache:
            return False
        coordinator = self.kv_cache_manager.coordinator
        managers = coordinator.single_type_managers
        if not any(
            isinstance(manager.kv_cache_spec, MambaSpec) and manager.cached_blocks_this_step for manager in managers
        ):
            return False
        hits, _, _ = coordinator.find_longest_cache_hit(request.block_hashes, request.num_tokens - 1)
        return any(
            blocks
            and isinstance(manager.kv_cache_spec, MambaSpec)
            and blocks[-1].block_hash in manager.cached_blocks_this_step
            for manager, blocks in zip(managers, hits, strict=True)
        )

    def _handle_blocked_waiting_request(self, request):
        holder = self._holder_step
        step = self._step_budget
        selected = holder is not None and request is holder.selected
        lane_ready = self._can_drain_lane(request)
        if (
            not self._has_waiting_slot(request)
            or (selected and not self._holder_fits(request, self._runway(request)))
            or (holder is not None and self._has_same_step_mamba_hit(request))
            or (step is not None and lane_ready and not self._runnable_lane(request, step.remaining))
            or (
                not lane_ready
                and not self.scheduler_config.enable_chunked_prefill
                and self._holder_ready(request)
                and self._holder_quantum(request, self._max_step_tokens()) == 0
            )
        ):
            # The native waiting loop can continue past a blocked request.
            # A rejected allocate_slots call would stop that loop.
            if selected:
                holder.deferred = True
            return False
        ready = super()._handle_blocked_waiting_request(request)
        if selected and (not ready or (request.num_stale_output_tokens and not request.drop_stale_output)):
            holder.deferred = True
        return ready and (selected or not self._defer_remote_hit(request))

    def _defer_remote_hit(self, request: Request) -> bool:
        offload = self.hybrid_offload
        req_id = request.request_id
        minimum = max(2 * self.block_size, MIN_DEFER_CPU_HIT_TOKENS)
        deferrals = self._remote_defer_steps.get(req_id, 0)
        if (
            request.status != RequestStatus.WAITING
            or request.num_computed_tokens
            or request.skip_reading_prefix_cache
            or request.num_tokens - 1 < minimum
            or req_id in offload.active_remote_lanes
            or req_id in offload._bypass_remote_loads
            or req_id in offload._failed_remote_loads
            or not (self.running or offload.active_remote_lanes)
            or deferrals >= MAX_REMOTE_DEFER_STEPS
        ):
            return False
        coordinator = self.kv_cache_manager.coordinator
        _, local, _ = coordinator.find_longest_cache_hit(request.block_hashes, request.num_tokens - 1)
        local -= local % offload.hash_block_size
        max_hit = request.num_tokens - 1 - local
        if max_hit < minimum:
            return False
        groups, hit, _ = offload.cpu_coordinator.find_longest_cache_hit(
            request.block_hashes[local // offload.hash_block_size :], max_hit
        )
        if (
            hit < minimum
            or not offload._remote_tail_fits(request, local, hit)
            or (offload._remote_lookup_allowed(req_id) and offload._remote_load_fits(request, local, hit, groups))
        ):
            return False
        # The native waiting loop restores its skipped requests before the next step.
        self._remote_defer_steps[req_id] = deferrals + 1
        self.hybrid_counters["remote_hit_deferrals"] += 1
        return True

    def _holder_quantum(self, request, step_budget, *, allow_remote=True, prefill_cap=None):
        # A cached prefix can leave a legal short tail. Use the same native
        # alignment procedure without touching request or allocator state.
        if step_budget <= 0:
            return 0
        local = remote = 0
        can_lookup = not request.num_computed_tokens and not request.skip_reading_prefix_cache
        if can_lookup:
            _, local, _ = self.kv_cache_manager.coordinator.find_longest_cache_hit(
                request.block_hashes, request.num_tokens - 1
            )
        computed = request.num_computed_tokens or local
        if not request.num_computed_tokens or request.status == RequestStatus.WAITING_FOR_REMOTE_KVS:
            computed = max(0, computed - self.prefix_replay_tokens)
        remaining = request.num_tokens - computed
        chunked = self.scheduler_config.enable_chunked_prefill
        if not chunked and remaining > step_budget and can_lookup and allow_remote:
            remote = self.hybrid_offload.peek_remote_hit_tokens(request, local)
            if remote:
                remaining = request.num_tokens - max(0, local + remote - self.prefix_replay_tokens)
        cap = self._current_prefill_cap() if prefill_cap is None else prefill_cap
        candidate = _capped_prefill_tokens(remaining, cap)
        if not chunked and candidate > step_budget:
            return 0
        quantum = min(candidate, step_budget)
        if chunked:
            quantum = min(quantum, self.kv_layout.block_size)
        if self.need_mamba_block_aligned_split and quantum > 0:
            quantum = self._mamba_block_aligned_split(request, quantum, local, remote)
        return max(0, quantum)

    def _reserve_prefill_lookahead(self, request, num_computed_tokens, num_new_tokens):
        num_new_tokens = super()._reserve_prefill_lookahead(request, num_computed_tokens, num_new_tokens)
        step = self._step_budget
        if request.status != RequestStatus.RUNNING:
            if step is not None:
                step.waiting_tokens = num_new_tokens
            return num_new_tokens
        holder = self._holder_step
        protect_holder = self._protect_running_holder(request)
        reserved = self._running_reserve(protect_holder)
        if not protect_holder and not reserved:
            return num_new_tokens
        tokens = num_new_tokens
        if protect_holder:
            available = max(0, step.remaining - holder.quantum)
            tokens = min(tokens, available)
            if self.need_mamba_block_aligned_split and tokens:
                tokens = self._mamba_block_aligned_split(request, tokens)
        if not tokens:
            return 0

        # Upper-bound additional pages without calling an allocator estimator
        # that can mutate Mamba checkpoint state. If it cannot preserve the
        # protected runway, skip this RUNNING request at the native continue.
        cache = self.kv_cache_manager
        pages = self.kv_layout.sequence_blocks(num_computed_tokens + tokens)
        growth = 0
        for group, blocks in zip(
            cache.kv_cache_config.kv_cache_groups, cache.coordinator.get_blocks(request.request_id), strict=True
        ):
            growth += max(0, pages - len(blocks))
            if isinstance(group.kv_cache_spec, MambaSpec):
                growth += int(group.kv_cache_spec.num_prefill_checkpoint_blocks > 0 and request.is_prefill_chunk)
        if growth > max(0, cache.block_pool.get_num_free_blocks() - reserved):
            return 0
        return tokens

    def _protect_running_holder(self, request):
        holder = self._holder_step
        return (
            holder is not None
            and holder.selected is not None
            and request.request_id not in holder.children
            and not holder.drain(request)
        )

    def _running_reserve(self, protect_holder):
        reserved = self._running_remote_reserve
        if protect_holder:
            holder = self._holder_step
            if not self.hybrid_offload.has_active_remote_lane(holder.selected.request_id):
                reserved += holder.reserve
        return reserved

    def _guard_allocation(self, allocate, request, num_new_tokens, **kwargs):
        cache = self.kv_cache_manager
        holder = self._holder_step
        reserved = kwargs.get("reserved_blocks", 0)
        running = request.status == RequestStatus.RUNNING
        protect_holder = holder is not None and request.request_id not in holder.children and not holder.drain(request)
        if not running and not self.hybrid_offload.has_active_remote_lane(request.request_id):
            if self.hybrid_offload.active_remote_lanes:
                reserved = max(reserved, self._outstanding_remote_reserves(request, include_holder=protect_holder))
                kwargs["full_sequence_must_fit"] = True
        if running:
            running_reserve = self._running_reserve(self._protect_running_holder(request))
            if running_reserve:
                reserved = min(running_reserve, cache.block_pool.get_num_free_blocks())
        elif protect_holder and not self.hybrid_offload.active_remote_lanes:
            reserved += holder.reserve
        kwargs["reserved_blocks"] = reserved

        # Native allocate_slots checks reserved_blocks for the step only.
        # Add it to the native full-sequence demand at its existing check so
        # watermark, prefix adoption and Mamba alignment remain native.
        coordinator = cache.coordinator
        estimate = coordinator.get_num_blocks_to_allocate
        previous_estimate = vars(coordinator).get("get_num_blocks_to_allocate")
        trace = self.hybrid_trace.maxlen > 0
        demand = None
        phase = "running" if running else ("h2d" if kwargs.get("delay_cache_blocks") else "waiting")

        def estimate_with_reserve(*args, **options):
            nonlocal demand, phase
            blocks = estimate(*args, **options)
            if options.get("apply_admission_cap"):
                phase = "full_sequence"
                blocks += reserved
            elif not running:
                phase = "h2d" if kwargs.get("delay_cache_blocks") else "waiting"
            demand = blocks
            return blocks

        wrap_estimate = trace or (reserved and kwargs.get("full_sequence_must_fit"))
        if wrap_estimate:
            coordinator.get_num_blocks_to_allocate = estimate_with_reserve
        try:
            blocks = allocate(request, num_new_tokens, **kwargs)
        finally:
            if wrap_estimate:
                if previous_estimate is None:
                    del coordinator.get_num_blocks_to_allocate
                else:
                    coordinator.get_num_blocks_to_allocate = previous_estimate

        if blocks is None:
            self.hybrid_offload.discard_pending_hit(request.request_id)
            self.hybrid_counters["allocation_failures"] += 1
            if trace:
                self.hybrid_trace.append(
                    {
                        "step": self.current_step,
                        "event": "allocation_failure",
                        "request_id": request.request_id,
                        "phase": phase,
                        "demand": demand,
                        "free": cache.block_pool.get_num_free_blocks(),
                        "reserved": reserved,
                        "active_remote_lanes": len(self.hybrid_offload.active_remote_lanes),
                        "holder": holder.ref if holder else None,
                        "holder_feasible": holder is not None and holder.selected is not None,
                    }
                )
        elif self._step_budget is not None and not kwargs.get("delay_cache_blocks"):
            # Waiting replays spend input budget even when they reuse slots.
            step = self._step_budget
            step.remaining -= num_new_tokens if running else step.waiting_tokens
        return blocks

    def schedule(self, throttle_prefills=False):
        step_budget = self._max_step_tokens()
        self._step_budget = _StepBudget(step_budget, self._long_prefill_cap())
        holder = self._holder_snapshot()
        self._holder_step = holder
        self._running_remote_reserve = sum(
            self._runway(self.requests[req_id]) + self.hybrid_offload.promotion_margin_blocks
            for req_id in self.hybrid_offload.active_remote_lanes
        )
        waiting, holding = self.waiting, self.kv_holding_waiting
        cache = self.kv_cache_manager
        allocate = cache.allocate_slots
        previous_allocate = vars(cache).get("allocate_slots")
        if holder is not None:
            self.hybrid_counters["holder_pending_steps"] += 1
            self.hybrid_counters["holder_blocked_steps"] += holder.selected is None
            priority = ((holder.selected,) if holder.selected is not None else ()) + tuple(
                request for request in holder.drain_ready if request is not holder.selected
            )
        elif self.hybrid_offload.active_remote_lanes or self.failed_recving_kv_req_ids:
            priority = tuple(
                request for request in chain(holding, waiting) if self._runnable_lane(request, step_budget)
            )
        else:
            priority = ()
        if holder is not None or priority:

            def visible(request):
                return holder is None or holder.drain(request)

            self.kv_holding_waiting = _HolderQueue(holding, visible, peer=waiting, priority=priority)
            self.waiting = _HolderQueue(waiting, lambda request: request not in priority and visible(request))
        cache.allocate_slots = lambda request, num_new_tokens, **kwargs: self._guard_allocation(
            allocate, request, num_new_tokens, **kwargs
        )
        try:
            output = super().schedule(throttle_prefills)
        finally:
            self.waiting, self.kv_holding_waiting = waiting, holding
            if previous_allocate is None:
                del cache.allocate_slots
            else:
                cache.allocate_slots = previous_allocate
            self._holder_step = None
            self._step_budget = None
            self._running_remote_reserve = 0
            # Native can skip after a CPU lookup and before allocate_slots.
            for req_id in tuple(self.hybrid_offload._pending_cpu_hits):
                self.hybrid_offload.discard_pending_hit(req_id)

        self.hybrid_counters["preemptions"] += len(output.preempted_req_ids or ())
        meta = output.kv_connector_metadata
        if meta is not None:
            self.hybrid_counters["h2d_blocks"] += len(meta.load_gpu_blocks)
            self.hybrid_counters["d2h_blocks"] += len(meta.store_gpu_blocks)
            self.hybrid_counters["h2d_batches"] += bool(meta.load_gpu_blocks)
            self.hybrid_counters["d2h_batches"] += bool(meta.store_gpu_blocks)
        committed = {req_id for req_id, tokens in output.num_scheduled_tokens.items() if tokens > 0}
        if self._remote_defer_steps:
            for req_id in committed | self.hybrid_offload.active_remote_lanes:
                self._remote_defer_steps.pop(req_id, None)
        released = bool(committed & self.hybrid_offload.active_remote_lanes)
        for req_id in committed & self.hybrid_offload.active_remote_lanes:
            self.hybrid_offload.release_remote_lane(req_id)
        admission = self.program_admission
        if admission is not None:
            holder_committed = (
                holder is not None
                and admission.safe_reservation()[0] == holder.ref
                and bool(holder.children & committed)
            )
            if holder_committed:
                queued_at = admission.holder_queued_since(holder.ref)
                elapsed = monotonic() - queued_at if queued_at is not None else 0
                self.hybrid_counters["holder_commits"] += 1
                self.hybrid_counters["holder_wait_seconds"] += elapsed
                if self.hybrid_trace.maxlen:
                    self.hybrid_trace.append({"event": "holder_commit", "holder": holder.ref, "wait_seconds": elapsed})
                admission.native_first_step(holder.ref)
            admission.on_native_step_complete(
                committed,
                computed_tokens={req_id: self.requests[req_id].num_computed_tokens for req_id in committed},
                capacity_changed=released or holder_committed,
            )
        return output

    def finish_requests(self, request_ids, finished_status):
        finished = super().finish_requests(request_ids, finished_status)
        for request in finished:
            self._remote_defer_steps.pop(request.request_id, None)
            self.hybrid_offload.release_remote_lane(request.request_id)
        if finished and self.program_admission is not None:
            removed = []
            awaiting_ack = []
            for request in finished:
                # Native retains the request and its blocks during an in-flight transfer.
                req_id = request.request_id
                if req_id in self.requests:
                    awaiting_ack.append(req_id)
                else:
                    removed.append(req_id)
            if awaiting_ack:
                self.program_admission.on_native_requests_aborting(awaiting_ack)
            if removed:
                self.program_admission.on_native_requests_finished(removed, aborted=True)
        return finished

    def update_from_output(self, scheduler_output, model_runner_output):
        connector_output = model_runner_output.kv_connector_output
        if connector_output is not None:
            resolved = self.hybrid_offload.resolve_load_failures(connector_output)
            if resolved is not connector_output:
                model_runner_output = replace(model_runner_output, kv_connector_output=resolved)
                connector_output = resolved
        result = super().update_from_output(scheduler_output, model_runner_output)
        if self.program_admission is not None:
            completed = [
                entry.request_id
                for batch in result.values()
                for entry in batch.outputs
                if entry.finish_reason is not None and entry.request_id not in self.requests
            ]
            acknowledged = set()
            if connector_output is not None:
                acknowledged.update(connector_output.finished_recving or ())
                acknowledged.update(connector_output.finished_sending or ())
                # Canceled restores may disappear without emitting another response.
                completed.extend(acknowledged - self.requests.keys() - set(completed))
            if completed or acknowledged or (connector_output and connector_output.failed_recving):
                self.program_admission.on_native_requests_finished(completed)
        return result


class MoriHybridScheduler(_MoriHybridSchedulerMixin, Scheduler):
    """Synchronous native vLLM scheduling with the MORI hybrid holder gate."""


class MoriHybridAsyncScheduler(_MoriHybridSchedulerMixin, AsyncScheduler):
    """Asynchronous native vLLM scheduling with the MORI hybrid holder gate."""
