# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""Retain native vLLM ADDs until their logical Chat is admitted by MORI."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

from agentinfer.agentcache.mori.ipc import (
    ATTEMPT_ARG,
    CHILD_COUNT_ARG,
    CONTEXT_CHARS_ARG,
    PREFIX_ARG,
    PREPARATION_NS_ARG,
    PROGRAM_ARG,
    TRACE_CLIENT_ARG,
    TRACE_INGRESS_ARG,
)
from agentinfer.agentcache.mori.policy_trace import PolicyTrace
from agentinfer.scheduling.backend import BackendInfo, BackendPoolInfo, DpRankInfo
from agentinfer.scheduling.clean_joint import CleanJointConfig, build_clean_joint_strategy
from agentinfer.scheduling.clean_joint.v8 import ActivationRejected
from agentinfer.scheduling.domain import ProgramRef
from agentinfer.scheduling.identity import AgentIdentity, JsonMapping
from agentinfer.scheduling.mori import MoriConfig, build_mori_strategy
from agentinfer.scheduling.runtime import ProgramScheduler
from agentinfer.scheduling.transitions import ProgramPlacement, TransitionKind, TransitionRequest

if TYPE_CHECKING:
    from vllm.v1.request import Request, RequestStatus

logger = logging.getLogger(__name__)

PROGRAM_STRATEGIES = {
    "mori": (MoriConfig, build_mori_strategy),
    "clean_joint": (CleanJointConfig, build_clean_joint_strategy),
}


class InvalidMoriAdmission(ValueError):
    """The native child cannot join this logical Chat attempt."""


@dataclass(frozen=True)
class BackendObservation:
    """Effective capacities and health already computed by the host."""

    healthy: bool
    hbm_capacity_tokens: int | None
    dram_capacity_tokens: int | None


@dataclass(frozen=True)
class ProgramOperation:
    """Place a Program or release it when placement is absent."""

    program: ProgramRef
    placement: ProgramPlacement | None
    force_cold: bool = False


class ProgramCacheAdapter(Protocol):
    """Read effective cache facts and apply cache operations in the local engine.

    Operations set placement or release an exact Program generation. The
    adapter must allow reapplying a batch after a partial failure.
    """

    def observe_backend(self) -> BackendObservation: ...

    def apply_program_ops(self, operations: tuple[ProgramOperation, ...]) -> None: ...

    def admission_tokens(self, request: Request) -> tuple[int, int]: ...

    def apply_program_ops_atomic(self, operations: tuple[ProgramOperation, ...]) -> None: ...


@dataclass
class _Admission:
    """One Chat arrival and its native sampling children, all on the Core owner."""

    program: ProgramRef
    context_chars: int
    prefix_group: str
    child_count: int | None
    preparation_ns: int | None
    waiting: dict[str, tuple[Request, Callable[[Request], None]]]
    seen: set[str] = field(default_factory=set)
    admitted: bool = False
    cancelled: bool = False


class MoriProgramAdmissionController:
    """Hand native children to vLLM after their Program placement is acknowledged."""

    def __init__(
        self, cache: ProgramCacheAdapter, config: MoriConfig | CleanJointConfig, backend_id: str = "vllm-local"
    ) -> None:
        self.cache = cache
        self.config = config
        self.backend_id = backend_id
        self._attempts: dict[str, _Admission] = {}
        self._aborted: list[Request] = []
        self._operations: list[ProgramOperation] = []
        self._inactive: set[ProgramRef] = set()
        self._admitted: dict[str, None] = {}
        self.observation = cache.observe_backend()
        self._backend = self._backend_pool()
        self.clean_joint = isinstance(config, CleanJointConfig)
        self.v8 = self.clean_joint and config.version in ("v8", "v9")
        strategy = "clean_joint" if self.clean_joint else "mori"
        self.policy_trace = PolicyTrace.from_environment(f"clean_joint_{config.version}" if self.v8 else strategy)
        _, builder = PROGRAM_STRATEGIES[strategy]
        components = builder(config)
        self.runtime = ProgramScheduler(
            components.strategy,
            components.initial_factors,
            self._backend,
            on_transition=self._on_transition,
            on_atomic_transition=self._on_atomic_transition if self.clean_joint and not self.v8 else None,
            schedule_interval_seconds=config.interval_seconds,
            observe_policy=self._observe_policy if self.policy_trace is not None else None,
        )

    @classmethod
    def from_settings(
        cls, cache: ProgramCacheAdapter, settings: JsonMapping, backend_id: str
    ) -> MoriProgramAdmissionController:
        strategy = settings.get("strategy", "mori")
        if strategy == "clean_joint":
            return cls(cache, CleanJointConfig.from_options(settings.get(strategy, {})), backend_id)
        if strategy != "mori":
            raise ValueError(f"Unknown MORI bridge Program strategy {strategy!r}")
        options = settings.get("mori", {})
        if not isinstance(options, dict) or set(options) - {"interval_seconds"}:
            raise ValueError("agentcache.mori accepts only interval_seconds")
        interval = options.get("interval_seconds", MoriConfig().interval_seconds)
        if isinstance(interval, bool) or not isinstance(interval, (int, float)):
            raise ValueError("mori.interval_seconds must be numeric")
        try:
            config = MoriConfig(float(interval))
        except OverflowError as exc:
            raise ValueError("mori.interval_seconds must be finite") from exc
        return cls(cache, config, backend_id)

    def _backend_pool(self) -> BackendPoolInfo:
        facts = self.observation
        now = time.monotonic()
        return BackendPoolInfo(
            (
                BackendInfo(
                    self.backend_id,
                    "embedded://vllm",
                    facts.healthy,
                    (
                        DpRankInfo(
                            0,
                            facts.healthy,
                            facts.hbm_capacity_tokens is not None,
                            total_hbm_kv_tokens=facts.hbm_capacity_tokens,
                            total_dram_kv_tokens=facts.dram_capacity_tokens,
                        ),
                    ),
                    now,
                ),
            ),
            observed_at_monotonic_s=now,
        )

    def observe_backend(self) -> None:
        self.observation = self.cache.observe_backend()
        self._backend = self._backend_pool()

    @property
    def v8_factors(self):
        return self.runtime.strategy_factors if self.v8 else None

    def add_request(
        self, request: Request, native_add: Callable[[Request], None], *, queued_at=None, is_published=None
    ) -> None:
        params = request.sampling_params
        extra = (params.extra_args or {}) if params is not None else {}
        if self.v8:
            request._mori_queued_at = time.monotonic() if queued_at is None else queued_at
        request._mori_program_ref = None
        if ATTEMPT_ARG not in extra:
            if self.v8:
                self._publish_v8_child(None, request, native_add, is_published)
            else:
                native_add(request)
            return
        attempt = extra[ATTEMPT_ARG]
        program_id = extra.get(PROGRAM_ARG)
        context_chars = extra.get(CONTEXT_CHARS_ARG)
        prefix_group = extra.get(PREFIX_ARG)
        child_count = extra.get(CHILD_COUNT_ARG)
        preparation_ns = extra.get(PREPARATION_NS_ARG)
        if (
            not isinstance(attempt, str)
            or not attempt
            or not isinstance(program_id, str)
            or not program_id.strip()
            or type(context_chars) is not int
            or context_chars < 0
            or (preparation_ns is not None and (type(preparation_ns) is not int or not 0 <= preparation_ns < 1 << 63))
            or not isinstance(prefix_group, str)
            or not prefix_group
            or (child_count is not None and (type(child_count) is not int or child_count < 1))
        ):
            raise InvalidMoriAdmission("Invalid MORI Chat admission metadata")

        group = self._attempts.get(attempt)
        first_child = group is None
        if first_child:
            if self.policy_trace is not None:
                self.policy_trace.arrival(attempt, request, extra.get(TRACE_CLIENT_ARG), extra.get(TRACE_INGRESS_ARG))
            if self.v8 and (not self.observation.healthy or self.observation.hbm_capacity_tokens is None):
                if self.policy_trace is not None:
                    self.policy_trace.end_attempt(attempt, "rejected")
                raise InvalidMoriAdmission("CleanJoint V8 backend unavailable")
            waiting: dict[str, tuple[Request, Callable[[Request], None]]] = {}
            estimates = ()
            if self.clean_joint and not self.v8:
                prefix_tokens, demand_tokens = self.cache.admission_tokens(request)
                estimates = (("clean_joint_prefix_tokens", prefix_tokens), ("clean_joint_demand_tokens", demand_tokens))
            previous_ref = self.runtime.registry.current_ref(program_id) if self.v8 else None
            try:
                admitted = self.runtime.on_request_arrival(
                    attempt,
                    AgentIdentity(program_id),
                    request.num_prompt_tokens,
                    self._backend,
                    waiting,
                    context_chars=context_chars,
                    prefix_group=prefix_group,
                    frontend_preparation_ns=preparation_ns,
                    admission_fields=estimates,
                )
            except ActivationRejected as exc:
                self._reject_v8_attempt(attempt, program_id, previous_ref)
                raise InvalidMoriAdmission(str(exc)) from exc
            ref = self.runtime.registry.current_ref(program_id)
            assert ref is not None
            group = self._attempts[attempt] = _Admission(
                ref, context_chars, prefix_group, child_count, preparation_ns, waiting
            )
            if admitted:
                if self.clean_joint and not self.v8:
                    # A pressure plan may have promoted earlier, higher-ranked attempts.
                    for entry, _ in self.runtime.consume_admitted_requests():
                        self._admitted[entry.request_id] = None
                self._admitted[attempt] = None
        elif (
            group.program.program_id != program_id
            or group.context_chars != context_chars
            or group.prefix_group != prefix_group
            or group.child_count != child_count
            or group.preparation_ns != preparation_ns
            or request.request_id in group.seen
            or (child_count is not None and len(group.seen) >= child_count)
        ):
            raise InvalidMoriAdmission("Inconsistent or duplicate MORI sampling child")

        group.seen.add(request.request_id)
        if self.policy_trace is not None:
            request._mori_trace_attempt = attempt
        if group.cancelled:
            raise InvalidMoriAdmission("MORI sampling group was cancelled before admission")
        if self.v8:

            def publish(child):
                self._publish_v8_child(group.program, child, native_add, is_published)

            try:
                if group.admitted:
                    publish(request)
                else:
                    group.waiting[request.request_id] = (request, publish)
                    self._flush_and_publish()
            except Exception:
                if request.request_id not in self.v8_factors.global_factors.queued:
                    group.seen.discard(request.request_id)
                    group.waiting.pop(request.request_id, None)
                    if first_child:
                        self._reject_v8_attempt(attempt, program_id, previous_ref)
                raise
        else:
            if group.admitted:
                self._publish_child(group.program, request, native_add)
                return
            group.waiting[request.request_id] = (request, native_add)
            self._flush_and_publish()
        if self.policy_trace is not None:
            self._observe_policy("admission_after")

    def _reject_v8_attempt(self, attempt, program_id, previous_ref):
        self._attempts.pop(attempt, None)
        self._admitted.pop(attempt, None)
        self.runtime.cancel_request(attempt)
        if previous_ref is None and (ref := self.runtime.registry.current_ref(program_id)) is not None:
            self.cache.retire_v8(ref)
            self.runtime.release_program(ref)
        if self.policy_trace is not None:
            self.policy_trace.end_attempt(attempt, "rejected")

    def progress(self, attempt: str, delta: int) -> None:
        if delta <= 0:
            raise ValueError("MORI progress must be positive")
        self.runtime.on_response_progress(attempt, delta)

    def finish(self, attempt: str, total: int | None, prompt: int, cached: int) -> None:
        group = self._attempts.get(attempt)
        if group is None:
            return
        if not group.admitted:
            self.cancel(attempt)
            return
        del self._attempts[attempt]
        self.runtime.on_reported_completion(attempt, total, prompt, cached)
        self._flush_and_publish()
        if self.policy_trace is not None:
            self.policy_trace.end_attempt(attempt, "completed" if total is not None else "incomplete")
            self._observe_policy("completion_after")

    def _cancel_waiting(self, attempt: str, group: _Admission) -> None:
        self._admitted.pop(attempt, None)
        group.cancelled = True
        self._aborted.extend(request for request, _ in group.waiting.values())
        group.waiting.clear()

    def cancel(self, attempt: str) -> None:
        group = self._attempts.pop(attempt, None)
        if group is not None:
            self._cancel_waiting(attempt, group)
            self.runtime.cancel_request(attempt)
            self._flush_and_publish()
            if self.policy_trace is not None:
                self.policy_trace.end_attempt(attempt, "cancelled")
                self._observe_policy("cancel")

    def take_aborted_requests(self) -> list[Request]:
        """Transfer utility-triggered cancellations to the native Core output channel."""
        aborted, self._aborted = self._aborted, []
        return aborted

    def finish_requests(self, request_ids: str | Iterable[str] | None, finished_status: RequestStatus) -> list[Request]:
        """Return native children the engine cannot find in its own waiting/running queues."""
        ids = None if request_ids is None else {request_ids} if isinstance(request_ids, str) else set(request_ids)
        finished = []
        for attempt, group in self._attempts.items():
            children = tuple(group.waiting) if ids is None else group.waiting.keys() & ids
            for request_id in children:
                request, _ = group.waiting.pop(request_id)
                request.status = finished_status
                finished.append(request)
            if (ids is None or children) and not group.waiting and not group.cancelled and not group.admitted:
                group.cancelled = True
                self._admitted.pop(attempt, None)
                self.runtime.cancel_request(attempt)
                if self.policy_trace is not None:
                    self.policy_trace.end_attempt(attempt, "cancelled")
        self._flush_and_publish()
        return finished

    def tick(self) -> bool:
        prior = self._flush_operations()
        if prior is None:
            return False
        self.runtime.run_host_check(self._backend)
        applied = self._flush_and_publish()
        if self.policy_trace is not None:
            self._observe_policy("tick_after")
        return bool(prior or applied)

    def release(self, program_id: str) -> bool:
        ref = self.runtime.registry.current_ref(program_id)
        if ref is None:
            return False

        # ThunderAgent removes a Program from its queues and releases its cache.
        # Commit the local release after acknowledgement so this caller can retry
        # a failed release, and leave already-granted native dispatches valid.
        if any(op.program == ref for op in self._operations) and self._flush_operations() is None:
            return False
        if self.v8:
            try:
                self.cache.retire_v8(ref)
            except Exception:
                logger.warning("CleanJoint V8 cache retirement rejected", exc_info=True)
                return False
        else:
            factors = self.runtime.strategy_factors.global_factors
            if ref in factors.active or ref in factors.warm or ref in self._inactive:
                if not self._send_operations((ProgramOperation(ref, None),)):
                    return False
                self._inactive.discard(ref)

        # All calls run on the Core owner. release_program cancels this generation's
        # runtime bindings before it commits RELEASE, including admitted dispatches.
        # Keep both those bindings and the generation intact until the cache ACK.
        if not self.runtime.release_program(ref):
            return False
        for attempt, group in self._attempts.items():
            if group.program == ref and not group.admitted:
                self._cancel_waiting(attempt, group)
                if self.policy_trace is not None:
                    self.policy_trace.end_attempt(attempt, "released")
        if self.clean_joint and not self.v8:
            self.tick()
        else:
            self._flush_and_publish()
        if self.policy_trace is not None:
            self._observe_policy("release")
        return True

    def _observe_policy(self, boundary, snapshot=None):
        self.policy_trace.observe(self, boundary, snapshot)

    def _on_atomic_transition(self, requests: tuple[TransitionRequest, ...]) -> bool:
        trace = self.policy_trace
        if self._flush_operations() is None:
            if trace is not None:
                trace.atomic(requests, "pending_prior_operations")
            return False

        tree = getattr(self.cache, "tree", None) if trace is not None else None
        before = (tree.placement.placements(), set(tree.forced_cold_programs)) if tree is not None else None
        operations = tuple(
            ProgramOperation(
                request.program, request.placement, force_cold=request.placement is ProgramPlacement.INACTIVE
            )
            for request in requests
        )
        try:
            self.cache.apply_program_ops_atomic(operations)
        except Exception:
            logger.warning("Program cache placement transaction rejected", exc_info=True)
            if trace is not None:
                residue = before is not None and before != (tree.placement.placements(), tree.forced_cold_programs)
                trace.atomic(requests, "rollback", residue)
            return False
        for operation in operations:
            self._track_placement(operation.program, operation.placement)
        if trace is not None:
            trace.atomic(requests, "committed")
            for request in requests:
                trace.transition(request, atomic=True)
        return True

    def _track_placement(self, program, placement):
        if placement is ProgramPlacement.INACTIVE:
            self._inactive.add(program)
        else:
            self._inactive.discard(program)

    def _on_transition(self, transition: TransitionRequest) -> None:
        if self.v8 and transition.kind is TransitionKind.ADMIT:
            try:
                self.cache.activate_v8(transition.program)
            except Exception as exc:
                raise ActivationRejected("CleanJoint V8 cache registration failed") from exc
        if self.policy_trace is not None:
            self.policy_trace.transition(transition)
        if transition.placement is not None:
            self._operations.append(ProgramOperation(transition.program, transition.placement))
            self._track_placement(transition.program, transition.placement)
        elif transition.kind is TransitionKind.RELEASE and transition.program in self._inactive:
            # Cancellation of the last pending attempt can retire an inactive Program.
            self._inactive.remove(transition.program)
            self._operations.append(ProgramOperation(transition.program, None))

    def _flush_and_publish(self) -> int | None:
        applied = self._flush_operations()
        if applied is None:
            return None
        for entry, _ in self.runtime.consume_admitted_requests():
            self._admitted[entry.request_id] = None
        if self.v8:
            for attempt in tuple(self._admitted):
                group = self._attempts[attempt]
                group.admitted = True
                try:
                    for child, (request, publish) in tuple(group.waiting.items()):
                        try:
                            publish(request)
                        finally:
                            if child in self.v8_factors.global_factors.queued:
                                del group.waiting[child]
                finally:
                    if not group.waiting:
                        self._admitted.pop(attempt, None)
            return applied
        for attempt in self._admitted:
            group = self._attempts[attempt]
            group.admitted = True
            for request, native_add in group.waiting.values():
                self._publish_child(group.program, request, native_add)
            group.waiting.clear()
        self._admitted.clear()
        return applied

    def _publish_child(self, ref, request, native_add):
        request._mori_program_ref = ref
        if self.policy_trace is not None:
            attempt = request._mori_trace_attempt
            arrived, _ = self.policy_trace.requests.get(attempt, (None, None))
            self.policy_trace.emit("native_enqueue", attempt=attempt, request=request.request_id, queued_ns=arrived)
        native_add(request)

    def _publish_v8_child(self, ref, request, native_add, is_published):
        request._mori_program_ref = ref
        request._mori_v8_granted = ref is not None
        try:
            native_add(request)
        except Exception as exc:
            if is_published is not None and is_published(request):
                self._record_v8_enqueue(request, ref)
                raise RuntimeError("native ADD inserted the child before a callback failed") from exc
            raise
        if is_published is None or is_published(request):
            self._record_v8_enqueue(request, ref)

    def _record_v8_enqueue(self, request, ref):
        queued_at = request._mori_queued_at
        factors = self.v8_factors
        state = factors.global_factors
        state.enqueue(request.request_id, queued_at, ref)
        program = factors.for_program(ref)
        if program is not None and program.native_acting:
            # Another child of the same API attempt can reach the native queue
            # after its first child finishes, without a second API arrival.
            program.acting_since = None
            program.native_attempt = None
            state.update(ref, program)
        if self.policy_trace is not None:
            self.policy_trace.native_enqueue(request, queued_at, ref)

    def shutdown_v8(self):
        for attempt in tuple(self._attempts):
            self.cancel(attempt)
        self.v8_factors.global_factors.queued.clear()

    def native_first_step(self, request: Request) -> None:
        if self.v8:
            self.v8_factors.global_factors.dequeue(request.request_id)
        elif self.clean_joint and (ref := getattr(request, "_mori_program_ref", None)) is not None:
            runtime = self.runtime
            runtime.strategy.on_native_first_step(runtime.strategy_factors, ref, time.monotonic())

    def _flush_operations(self) -> int | None:
        if not self._operations:
            return 0
        operations = tuple(self._operations)
        if not self._send_operations(operations):
            return None
        self._operations.clear()
        return len(operations)

    def _send_operations(self, operations: tuple[ProgramOperation, ...]) -> bool:
        try:
            self.cache.apply_program_ops(operations)
        except Exception:
            logger.warning("MORI Program cache operation was not acknowledged", exc_info=True)
            return False
        return True
