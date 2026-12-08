# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""Retain native vLLM ADDs until their logical Chat is admitted by MORI."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Protocol

from agentinfer.agentcache.mori.ipc import (
    ATTEMPT_ARG,
    CHILD_COUNT_ARG,
    CONTEXT_CHARS_ARG,
    PREFIX_ARG,
    PREPARATION_NS_ARG,
    PROGRAM_ARG,
)
from agentinfer.scheduling.backend import BackendInfo, BackendPoolInfo, DpRankInfo
from agentinfer.scheduling.domain import ProgramRef, ProgramState, ProgramStatus
from agentinfer.scheduling.identity import AgentIdentity, JsonMapping
from agentinfer.scheduling.mori import MoriConfig, build_mori_strategy
from agentinfer.scheduling.mori.config import MoriHybridKVLayout, parse_mori_program_config
from agentinfer.scheduling.mori.ledger import MoriHybridProgramFactors, MoriLedger
from agentinfer.scheduling.mori.safe.fairness import PlainWaiter
from agentinfer.scheduling.mori.safe.relief import HYBRID_HOLDER_PEER
from agentinfer.scheduling.runtime import ProgramScheduler
from agentinfer.scheduling.transitions import ProgramPlacement, TransitionKind, TransitionRequest

if TYPE_CHECKING:
    from vllm.v1.request import Request, RequestStatus

logger = logging.getLogger(__name__)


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

    def first_step_tokens(self, request: Request) -> int: ...

    def apply_program_ops_atomic(self, operations: tuple[ProgramOperation, ...]) -> None: ...


@dataclass(frozen=True, slots=True)
class _UnbornSibling:
    request_id: str
    num_prompt_tokens: int
    num_tokens: int
    max_tokens: int | None
    num_computed_tokens: int
    skip_reading_prefix_cache: bool
    block_hashes: tuple

    def is_finished(self) -> bool:
        return False


@dataclass
class _Admission:
    """One Chat arrival and its native sampling children, all on the Core owner."""

    program: ProgramRef
    context_chars: int
    prefix_group: str
    child_count: int | None
    preparation_ns: int | None
    waiting: dict[str, tuple[Request, Callable[[Request], None]]]
    prompt_tokens: int = 0
    first_step_tokens: int | None = None
    computed_tokens: int = 0
    output_tokens: int = 0
    seen: set[str] = field(default_factory=set)
    native_pending: set[str] = field(default_factory=set)
    native_live: set[str] = field(default_factory=set)
    native_aborting: set[str] = field(default_factory=set)
    admitted: bool = False
    dispatched_child: bool = False
    cancelled: bool = False
    sibling_template: _UnbornSibling | None = None


class MoriProgramAdmissionController:
    """Hand native children to vLLM after their Program placement is acknowledged."""

    def __init__(
        self,
        cache: ProgramCacheAdapter,
        config: MoriConfig,
        backend_id: str = "vllm-local",
        *,
        holder_needs_peer: Callable[[frozenset[str]], bool] | None = None,
        native_program_refs: Callable[[], set[ProgramRef | None]] | None = None,
    ) -> None:
        self.cache = cache
        self.config = config
        self.backend_id = backend_id
        self._attempts: dict[str, _Admission] = {}
        self._aborted: list[Request] = []
        self._operations: list[ProgramOperation] = []
        self._inactive: set[ProgramRef] = set()
        self._admitted: dict[str, None] = {}
        self._unbound_turns: dict[str, None] = {}
        self._native_attempts: dict[str, str] = {}
        self._native_program_refs = native_program_refs
        self._native_holder_needs_peer = holder_needs_peer
        self._holder_peers: dict[ProgramRef, ProgramRef] = {}
        self._binding_request: tuple[str, Request] | None = None
        self.observation = cache.observe_backend()
        self._backend = self._backend_pool()
        components = build_mori_strategy(config)
        if config.kv_layout is not None and config.hybrid_admission is not None:
            components.strategy.hybrid_cache = cache
            cache.pending_requests = self._pending_requests
            cache.fairness = components.strategy.fairness
        if config.kv_layout is not None and holder_needs_peer is not None:
            components.strategy.holder_needs_peer = self._holder_needs_peer
        self.runtime = ProgramScheduler(
            components.strategy,
            components.initial_factors,
            self._backend,
            on_transition=self._on_transition,
            on_atomic_transition=self._on_atomic_transition if config.relief_enabled else None,
        )

    @classmethod
    def from_settings(
        cls,
        cache: ProgramCacheAdapter,
        settings: JsonMapping,
        backend_id: str,
        *,
        kv_layout: MoriHybridKVLayout | None = None,
        holder_needs_peer: Callable[[frozenset[str]], bool] | None = None,
        native_program_refs: Callable[[], set[ProgramRef | None]] | None = None,
    ) -> MoriProgramAdmissionController:
        strategy = settings.get("strategy", "mori")
        if strategy != "mori":
            raise ValueError(f"Unknown MORI bridge Program strategy {strategy!r}")
        options = settings.get("mori", {})
        if kv_layout is not None and isinstance(options, dict):
            options = {**options, "hybrid_admission": options.get("hybrid_admission", "fair")}
            if options["hybrid_admission"] is None:
                raise ValueError("Hybrid MORI requires a hybrid_admission mode")
        config = parse_mori_program_config(options)
        if kv_layout is None and config.hybrid_admission is not None:
            raise ValueError("hybrid_admission requires a hybrid KV layout")
        return cls(
            cache,
            replace(config, kv_layout=kv_layout) if kv_layout is not None else config,
            backend_id,
            holder_needs_peer=holder_needs_peer,
            native_program_refs=native_program_refs,
        )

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

    def add_request(self, request: Request, native_add: Callable[[Request], None]) -> None:
        params = request.sampling_params
        extra = (params.extra_args or {}) if params is not None else {}
        if ATTEMPT_ARG not in extra:
            request._mori_program_ref = None
            if (fairness := self.runtime.strategy.fairness) is not None:
                fairness.enqueue(PlainWaiter(request.request_id), time.monotonic())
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
        if group is None:
            waiting: dict[str, tuple[Request, Callable[[Request], None]]] = {}
            prompt = request.num_prompt_tokens
            sibling_template = None
            if child_count is not None and child_count > 1:
                raw_hashes = tuple(getattr(request, "block_hashes", ()))
                layout = self.config.kv_layout
                sibling_template = _UnbornSibling(
                    request_id=f"__mori_unborn__{attempt}",
                    num_prompt_tokens=prompt,
                    num_tokens=prompt,
                    max_tokens=getattr(request, "max_tokens", None),
                    num_computed_tokens=0,
                    skip_reading_prefix_cache=getattr(request, "skip_reading_prefix_cache", False),
                    block_hashes=raw_hashes[: prompt // layout.block_size] if layout is not None else raw_hashes,
                )
            first_step = (
                self.cache.first_step_tokens(request)
                if self.config.relief_enabled or self.config.kv_layout is not None
                else None
            )
            ref = self.runtime.registry.current_ref(program_id) if self.config.kv_layout is not None else None
            if ref is not None:
                request._mori_program_ref = ref
            if ref is not None and not self._can_bind_turn(ref, prompt, first_step or 0, request):
                self._unbound_turns[attempt] = None
            else:
                self._binding_request = (program_id, request)
                try:
                    self._bind_turn(
                        attempt, program_id, prompt, first_step, waiting, context_chars, prefix_group, preparation_ns
                    )
                finally:
                    self._binding_request = None
                ref = self.runtime.registry.current_ref(program_id)
            assert ref is not None
            group = self._attempts[attempt] = _Admission(
                ref,
                context_chars,
                prefix_group,
                child_count,
                preparation_ns,
                waiting,
                prompt,
                first_step,
                sibling_template=sibling_template,
            )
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

        if group.cancelled:
            raise InvalidMoriAdmission("MORI sampling group was cancelled before admission")
        if self.config.kv_layout is not None and (
            (program := self.runtime.registry.get(group.program)) is None or program.state is ProgramState.TERMINATED
        ):
            raise InvalidMoriAdmission("MORI Program generation was released before child admission")
        request._mori_program_ref = group.program
        group.seen.add(request.request_id)
        if group.admitted:
            if self.config.kv_layout is None or (
                not group.waiting
                and self.safe_reservation()[0] is None
                and not self._native_teardown_pending(group.program)
                and self._can_dispatch_child(group, request)
            ):
                self._dispatch_child(attempt, group, request, native_add)
                return
            self._admitted[attempt] = None
        group.waiting[request.request_id] = (request, native_add)
        self._flush_and_publish()

    def _bind_turn(
        self, attempt, program_id, prompt, first_step, waiting, context_chars, prefix_group, preparation_ns
    ) -> None:
        estimates = (("mori_safe_first_step_tokens", first_step),) if first_step is not None else ()
        if self.runtime.on_request_arrival(
            attempt,
            AgentIdentity(program_id),
            prompt,
            self._backend,
            waiting,
            context_chars=context_chars,
            prefix_group=prefix_group,
            frontend_preparation_ns=preparation_ns,
            admission_fields=estimates,
        ):
            self._admitted[attempt] = None

    def progress(self, attempt: str, delta: int) -> None:
        if delta <= 0:
            raise ValueError("MORI progress must be positive")
        if self.config.kv_layout is not None and (group := self._attempts.get(attempt)) is not None and group.admitted:
            group.output_tokens += delta
            self._record_computed_tokens(group, group.prompt_tokens + group.output_tokens)
        self.runtime.on_response_progress(attempt, delta)

    def finish(self, attempt: str, total: int | None, prompt: int, cached: int) -> None:
        group = self._attempts.get(attempt)
        if group is None:
            return
        if not group.admitted:
            self.cancel(attempt)
            return
        if self.config.kv_layout is not None:
            if total is not None and not group.cancelled:
                self._record_computed_tokens(group, total)
            self._discard_waiting(attempt, group)
        self._close_attempt(attempt, group)
        self.runtime.on_reported_completion(attempt, total, prompt, cached)
        self._flush_and_publish()
        self.on_native_step_complete(capacity_changed=True)

    def _discard_waiting(self, attempt: str, group: _Admission) -> None:
        self._admitted.pop(attempt, None)
        self._unbound_turns.pop(attempt, None)
        self._aborted.extend(request for request, _ in group.waiting.values())
        group.waiting.clear()

    def _cancel_waiting(self, attempt: str, group: _Admission) -> None:
        group.cancelled = True
        self._discard_waiting(attempt, group)
        self._forget_group_children(group)

    def cancel(self, attempt: str) -> None:
        group = self._attempts.get(attempt)
        if group is not None:
            self._discard_waiting(attempt, group)
            self._close_attempt(attempt, group)
            self.runtime.cancel_request(attempt)
            self._flush_and_publish()
            self.on_native_step_complete(capacity_changed=True)

    def take_aborted_requests(self) -> list[Request]:
        """Transfer utility-triggered cancellations to the native Core output channel."""
        aborted, self._aborted = self._aborted, []
        return aborted

    def finish_requests(self, request_ids: str | Iterable[str] | None, finished_status: RequestStatus) -> list[Request]:
        """Return native children the engine cannot find in its own waiting/running queues."""
        ids = None if request_ids is None else {request_ids} if isinstance(request_ids, str) else set(request_ids)
        finished = []
        affected = []
        for attempt, group in self._attempts.items():
            children = tuple(group.waiting) if ids is None else group.waiting.keys() & ids
            for request_id in children:
                request, _ = group.waiting.pop(request_id)
                request.status = finished_status
                finished.append(request)
            if self.config.kv_layout is not None:
                if children:
                    affected.append(attempt)
            elif (ids is None or children) and not group.waiting and not group.cancelled and not group.admitted:
                group.cancelled = True
                self._admitted.pop(attempt, None)
                self.runtime.cancel_request(attempt)
        self._cancel_orphaned_attempts(affected)
        self._flush_and_publish()
        if affected:
            self.on_native_step_complete(capacity_changed=True)
        return finished

    def tick(self) -> bool:
        self._pause_idle_holder_peers()
        if self._unbound_turns and self.config.hybrid_admission is not None:
            self._retry_unbound_turns()
        prior = self._flush_operations()
        if prior is None:
            return False
        self.runtime.run_host_check(self._backend)
        applied = self._flush_and_publish()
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
            if group.program == ref:
                if not group.admitted:
                    self._cancel_waiting(attempt, group)
                elif self.config.kv_layout is not None:
                    self._discard_waiting(attempt, group)
        if self.config.relief_enabled:
            self.tick()
        else:
            self._flush_and_publish()
        return True

    def safe_reservation(self) -> tuple[ProgramRef | None, int]:
        factors = self.runtime.strategy_factors.global_factors
        if self.config.kv_layout is not None and not factors.holder_dispatched:
            return None, 0
        holder = factors.drain_holder
        return (holder, factors.first_step_tokens.get(holder, 0)) if holder is not None else (None, 0)

    def holder_child_ids(self, holder_ref: ProgramRef) -> frozenset[str]:
        if self.config.kv_layout is None:
            return frozenset()
        fairness = self.runtime.strategy.fairness
        if self.safe_reservation()[0] != holder_ref and (fairness is None or not fairness.holds_dispatched(holder_ref)):
            return frozenset()
        return frozenset(
            req_id
            for group in self._attempts.values()
            if group.program == holder_ref and not group.cancelled
            for req_id in group.native_pending
        )

    def _holder_needs_peer(self, holder: ProgramRef | PlainWaiter) -> bool:
        children = frozenset((holder.request_id,)) if isinstance(holder, PlainWaiter) else self.holder_child_ids(holder)
        if not children or self._native_holder_needs_peer is None or not self._native_holder_needs_peer(children):
            return False
        # A cache acknowledgement can delay publishing an admitted peer.
        active = self.runtime.strategy_factors.global_factors.active
        return not any(
            attempt not in self._unbound_turns and group.program != holder and group.program in active and group.waiting
            for attempt, group in self._attempts.items()
        )

    def _live_program_refs(self) -> set[ProgramRef | None]:
        if self._native_program_refs is not None:
            return self._native_program_refs()
        return {group.program for group in self._attempts.values() if group.native_live}

    def _native_teardown_pending(self, ref: ProgramRef) -> bool:
        program = self.runtime.strategy_factors.for_program(ref)
        return isinstance(program, MoriHybridProgramFactors) and program.native_teardown_pending

    def _pending_requests(self, ref: ProgramRef | None, *, grants_only=False, include_unborn=False):
        """With no Program filter, include all waiters, even turns waiting to bind."""
        if self._binding_request is not None and (ref is None or self._binding_request[0] == ref.program_id):
            yield self._binding_request[1]
        for attempt, group in self._attempts.items():
            if (
                not group.cancelled
                and (ref is None or (group.program == ref and attempt not in self._unbound_turns))
                and (not grants_only or not group.admitted)
            ):
                yield from (request for request, _ in group.waiting.values())
                if (
                    include_unborn
                    and group.sibling_template is not None
                    and group.child_count is not None
                    and len(group.seen) < group.child_count
                    and (program := self.runtime.registry.get(group.program)) is not None
                    and program.state is not ProgramState.TERMINATED
                ):
                    yield group.sibling_template

    def _holder_fits(self, held, transaction) -> bool:
        if isinstance(held, PlainWaiter):
            return self.cache.plain_waiter_fits(held.request_id)
        return transaction.fits(held)

    def _can_bind_turn(self, ref: ProgramRef, prompt: int, first_step: int, request) -> bool:
        program = self.runtime.registry.require(ref)
        if program.state is not ProgramState.ACTIVE:
            return True
        if self.config.hybrid_admission in ("physical", "fair"):
            fairness = self.runtime.strategy.fairness
            if self._native_teardown_pending(ref):
                return False
            fits = self.cache.can_dispatch(request)
            idle = program.status is ProgramStatus.ACTING
            live = self._live_program_refs() if idle else ()
            hot = idle and ref not in live and self.cache.is_hot_return(ref, request)
            if self.cache.soft_bundles:
                request._mori_hot_return = hot
            if fits and (fairness is None or not fairness.blocks(ref)):
                return True
            if hot and self.cache.soft_bundles and fits:
                held = fairness.holding
                if fairness.holds_dispatched(held):
                    # A Runtime grant can be waiting for publication. Give the
                    # holder its native queue position before binding hot retries.
                    return held in live
                transaction = self.cache.transaction(self.runtime.strategy_factors.global_factors.active)
                if fairness.allow_hot_bypass(holder_fits=self._holder_fits(held, transaction)):
                    return True
            if hot and not self.cache.soft_bundles:
                # A fitting held waiter takes its grant first. A dispatched
                # waiter already has its physical continuation reserved.
                if fits and fairness is not None and fairness.blocks(ref):
                    held = fairness.holding
                    if isinstance(held, PlainWaiter):
                        return not self.cache.plain_waiter_fits(held.request_id)
                    room = self.cache.admission_room(self.runtime.strategy_factors.global_factors.active)
                    need = self.cache.admission_need(held, self.runtime.strategy_factors.global_factors.active)
                    if fairness.holds_dispatched(held) or (need is not None and need > room):
                        return True
                return False
            # An idle return can queue its own turn; unrelated hot Programs
            # never change placement to make room for this turn.
            return idle and ref not in live and self._pause_idle_program(ref, "mori_hybrid_queue_return")
        holder, _ = self.safe_reservation()
        idle = program.status is ProgramStatus.ACTING
        if self._native_teardown_pending(ref) or (idle and ref in self._live_program_refs()):
            return False
        if holder is not None and holder != ref:
            if idle:
                return self._pause_idle_program(ref, "mori_hybrid_park_returning_program")
            if not self._holder_needs_peer(holder):
                return False

        layout = self.config.kv_layout
        assert layout is not None
        ledger = MoriLedger(self.runtime._snapshot(), self.runtime.strategy_factors, layout)
        room = ledger.holder_peer_room(holder) if holder is not None and holder != ref else ledger.hbm_room
        # The existing charge can be steady, but a new turn needs admission runway.
        demand = layout.hbm_working_set_blocks(prompt) + layout.buffer_blocks
        if max(demand, first_step, ledger.safety_required(ref)) <= room + ledger.required(ref):
            return True
        # Bind idle returns as parked demand so Runtime can reclaim space for them.
        return idle and self._pause_idle_program(ref, "mori_hybrid_park_returning_program")

    def _retry_unbound_turns(self) -> None:
        for attempt in tuple(self._unbound_turns):
            group = self._attempts[attempt]
            if self.runtime.registry.get(group.program) is None:
                self._cancel_waiting(attempt, group)
            elif group.waiting and self._can_bind_turn(
                group.program, group.prompt_tokens, group.first_step_tokens or 0, next(iter(group.waiting.values()))[0]
            ):
                del self._unbound_turns[attempt]
                if self.cache.soft_bundles:
                    self._binding_request = (group.program.program_id, next(iter(group.waiting.values()))[0])
                try:
                    self._bind_turn(
                        attempt,
                        group.program.program_id,
                        group.prompt_tokens,
                        group.first_step_tokens,
                        group.waiting,
                        group.context_chars,
                        group.prefix_group,
                        group.preparation_ns,
                    )
                finally:
                    if self.cache.soft_bundles:
                        self._binding_request = None

    def _record_computed_tokens(self, group: _Admission, tokens: int) -> None:
        program = self.runtime.strategy_factors.for_program(group.program)
        if isinstance(program, MoriHybridProgramFactors):
            group.computed_tokens = max(group.computed_tokens, tokens)
            program.materialized_tokens = max(program.materialized_tokens, group.computed_tokens)
            program.tokens = max(program.tokens, group.computed_tokens)

    def _refresh_program_demand(self, ref: ProgramRef) -> None:
        program = self.runtime.strategy_factors.for_program(ref)
        if not isinstance(program, MoriHybridProgramFactors):
            return
        live = [
            group
            for attempt, group in self._attempts.items()
            if group.program == ref
            and attempt not in self._unbound_turns
            and (not group.cancelled or group.native_live)
        ]
        program.tokens = max(
            (max(group.prompt_tokens, group.computed_tokens) for group in live), default=program.materialized_tokens
        )
        program.native_teardown_pending = any(
            group.native_aborting or (group.cancelled and group.native_live) for group in live
        )
        state = self.runtime.strategy_factors.global_factors
        if self.config.relief_enabled and live and (ref in state.queued_since or ref == state.drain_holder):
            state.first_step_tokens[ref] = max(group.first_step_tokens or 0 for group in live)

    def _pause_idle_program(self, ref: ProgramRef, reason: str) -> bool:
        placement = ProgramPlacement.INACTIVE
        program = self.runtime.strategy_factors.for_program(ref)
        if isinstance(program, MoriHybridProgramFactors):
            if program.native_teardown_pending:
                return False
            if program.materialized_tokens > 0:
                ledger = MoriLedger(self.runtime._snapshot(), self.runtime.strategy_factors, self.config.kv_layout)
                if ledger.program_dram_blocks(ref) <= ledger.dram_room:
                    placement = ProgramPlacement.ASYNC
        return (
            self.runtime.transition_controller()
            .apply(TransitionRequest(TransitionKind.PAUSE, ref, reason, placement=placement))
            .applied
        )

    def _pause_idle_holder_peers(self) -> None:
        if not self._holder_peers:
            return
        holder, _ = self.safe_reservation()
        live = self._live_program_refs() if holder is not None else set()
        for ref, owner in tuple(self._holder_peers.items()):
            program = self.runtime.registry.get(ref)
            if owner != holder or program is None or program.state is not ProgramState.ACTIVE:
                del self._holder_peers[ref]
            elif (
                ref not in live
                and program.status is ProgramStatus.ACTING
                and self._pause_idle_program(ref, "mori_hybrid_idle_holder_peer")
            ):
                del self._holder_peers[ref]

    def holder_queued_since(self, holder_ref: ProgramRef) -> float | None:
        return self.runtime.strategy_factors.global_factors.queued_since.get(holder_ref)

    def _forget_group_children(self, group: _Admission) -> None:
        for req_id in group.native_live:
            self._native_attempts.pop(req_id, None)
        group.native_live.clear()
        group.native_pending.clear()
        group.native_aborting.clear()

    def _close_attempt(self, attempt: str, group: _Admission) -> None:
        if self.config.kv_layout is not None and group.native_live:
            # Utility cancellation can precede the native abort. Charge the turn until native teardown.
            group.cancelled = True
        else:
            del self._attempts[attempt]
            self._forget_group_children(group)
        if self.config.kv_layout is not None:
            self._refresh_program_demand(group.program)

    def _can_dispatch_child(self, group, request):
        if self.config.hybrid_admission not in ("physical", "fair"):
            return True
        fairness = self.runtime.strategy.fairness
        if group.dispatched_child and fairness is not None and fairness.blocks(group.program):
            return False
        hold = fairness.holding if fairness is not None else None
        if isinstance(hold, PlainWaiter) and self.cache.dispatch_hold_peer(hold, request):
            return True
        if self.cache.can_dispatch(request):
            return True
        return (
            not group.dispatched_child
            and hold is not None
            and not isinstance(hold, PlainWaiter)
            and hold != group.program
            and fairness.holds_dispatched(hold)
            and self.cache.dispatch_hold_peer(hold, request)
        )

    def _dispatch_child(
        self, attempt: str, group: _Admission, request: Request, native_add: Callable[[Request], None]
    ) -> None:
        request._mori_program_ref = group.program
        native_add(request)
        if self.config.kv_layout is not None:
            group.dispatched_child = True
            group.native_pending.add(request.request_id)
            group.native_live.add(request.request_id)
            self._native_attempts[request.request_id] = attempt
            holder, _ = self.safe_reservation()
            if holder is not None and group.program != holder:
                self._holder_peers[group.program] = holder

    def _cancel_orphaned_attempts(self, attempts: Iterable[str]) -> None:
        for attempt in attempts:
            group = self._attempts.get(attempt)
            if (
                group is None
                or group.cancelled
                or group.waiting
                or group.native_live
                or (group.child_count is not None and len(group.seen) < group.child_count)
            ):
                continue
            was_holder = self.safe_reservation()[0] == group.program
            # Keep a canceled group until its frontend closes the attempt.
            self._cancel_waiting(attempt, group)
            self._refresh_program_demand(group.program)
            self.runtime.cancel_request(attempt)
            program = self.runtime.registry.get(group.program)
            if (
                was_holder
                and program is not None
                and program.state is ProgramState.ACTIVE
                and program.status is ProgramStatus.ACTING
            ):
                if not self._pause_idle_program(group.program, "mori_hybrid_orphaned_holder"):
                    logger.warning("MORI could not pause orphaned holder %s", group.program)

    def on_native_requests_aborting(self, child_ids: Iterable[str]) -> None:
        """Keep an aborted child's charge until native transfer teardown."""
        affected = set()
        for req_id in child_ids:
            if (attempt := self._native_attempts.get(req_id)) is not None:
                group = self._attempts[attempt]
                group.native_aborting.add(req_id)
                group.native_pending.discard(req_id)
                affected.add(group.program)
        for ref in affected:
            self._refresh_program_demand(ref)

    def on_native_requests_finished(self, child_ids: Iterable[str], *, aborted: bool = False) -> None:
        if self.config.kv_layout is None:
            return
        affected = set()
        aborted_attempts = set()
        completed_teardowns = set()
        for req_id in child_ids:
            attempt = self._native_attempts.pop(req_id, None)
            if attempt is None:
                continue
            group = self._attempts[attempt]
            group.native_live.discard(req_id)
            group.native_pending.discard(req_id)
            if aborted or req_id in group.native_aborting:
                aborted_attempts.add(attempt)
            if req_id in group.native_aborting:
                group.native_aborting.remove(req_id)
                completed_teardowns.add(group.program)
            affected.add(attempt)
            if group.cancelled and not group.native_live:
                self._close_attempt(attempt, group)
        self._cancel_orphaned_attempts(aborted_attempts)
        for ref in completed_teardowns:
            self._refresh_program_demand(ref)
        if aborted or completed_teardowns or (affected and (self._admitted or self._holder_peers)):
            self._flush_and_publish()
        self.on_native_step_complete(capacity_changed=True)

    def on_native_plain_started(self, waiter: PlainWaiter) -> bool:
        strategy = self.runtime.strategy
        fairness = strategy.fairness
        factors = self.runtime.strategy_factors
        state = factors.global_factors
        ledger = strategy.ledger(self.runtime._snapshot(), factors)
        transaction = (
            self.cache.transaction(state.active) if self.cache.soft_bundles and (state.warm or state.waiting) else None
        )
        if transaction is not None:
            ledger = ledger.with_admission_transaction(transaction)
        ready = (ref for ref in (*state.warm, *state.waiting) if ledger.is_reasoning(ref))
        feasible = strategy._feasible_waiters(ledger, ready)
        oldest = fairness.oldest(feasible)
        fairness.admit(waiter, oldest, consumes_quota=True)
        hold = fairness.held(oldest, feasible=feasible)
        if (
            transaction is not None
            and hold is not None
            and not isinstance(hold, PlainWaiter)
            and hold not in state.active
        ):
            self.cache.cheapest_parked_blocks = transaction.free_threshold(hold)
        return hold is not None

    def on_native_step_complete(
        self,
        child_ids: Iterable[str] = (),
        *,
        computed_tokens: Mapping[str, int] | None = None,
        capacity_changed: bool = False,
    ) -> None:
        if self.config.kv_layout is None:
            return
        for req_id in child_ids:
            if (attempt := self._native_attempts.get(req_id)) is not None:
                group = self._attempts[attempt]
                if req_id in group.native_pending and self.runtime.strategy.fairness is not None:
                    capacity_changed |= self.runtime.strategy.fairness.first_compute(group.program)
                group.native_pending.discard(req_id)
                if computed_tokens is not None:
                    self._record_computed_tokens(group, computed_tokens[req_id])
        factors = self.runtime.strategy_factors.global_factors
        if capacity_changed and (
            factors.waiting or factors.warm or self._operations or self._admitted or self._unbound_turns
        ):
            self.tick()

    def safe_drain_prerequisite(self, ref: ProgramRef | None) -> bool:
        factors = self.runtime.strategy_factors
        program = factors.for_program(ref)
        return program is not None and ref in factors.global_factors.active and program.future_credit is not None

    def native_first_step(self, ref: ProgramRef | None) -> None:
        if self.config.relief_enabled and ref is not None:
            self.runtime.strategy.native_first_step(self.runtime.strategy_factors, ref)
            if self.config.kv_layout is not None and self.safe_reservation()[0] is None:
                self._flush_and_publish()

    def _on_atomic_transition(self, requests: tuple[TransitionRequest, ...]) -> bool:
        if self._flush_operations() is None:
            return False
        operations = tuple(
            ProgramOperation(
                request.program, request.placement, force_cold=request.placement is ProgramPlacement.INACTIVE
            )
            for request in requests
        )
        try:
            self.cache.apply_program_ops_atomic(operations)
        except Exception:
            logger.warning("MORI safe placement transaction rejected", exc_info=True)
            return False
        for request, operation in zip(requests, operations, strict=True):
            self._track_placement(operation.program, operation.placement)
            self._track_holder_peer(request)
        return True

    def _track_placement(self, program: ProgramRef, placement: ProgramPlacement | None) -> None:
        if placement is ProgramPlacement.INACTIVE:
            self._inactive.add(program)
        else:
            self._inactive.discard(program)

    def _track_holder_peer(self, transition: TransitionRequest) -> None:
        if self.config.kv_layout is not None and transition.reason == HYBRID_HOLDER_PEER:
            holder, _ = self.safe_reservation()
            if holder is not None:
                self._holder_peers[transition.program] = holder

    def _on_transition(self, transition: TransitionRequest) -> None:
        self._track_holder_peer(transition)
        if transition.placement is not None:
            self._operations.append(ProgramOperation(transition.program, transition.placement))
            self._track_placement(transition.program, transition.placement)
        elif transition.kind is TransitionKind.RELEASE and transition.program in self._inactive:
            # Cancellation of the last pending attempt can retire an inactive Program.
            self._inactive.remove(transition.program)
            self._operations.append(ProgramOperation(transition.program, None))

    def _flush_and_publish(self) -> int | None:
        self._pause_idle_holder_peers()
        if self._unbound_turns:
            self._retry_unbound_turns()
        applied = self._flush_operations()
        if applied is None:
            return None
        for entry, _ in self.runtime.consume_admitted_requests():
            self._admitted[entry.request_id] = None
        holder = self.safe_reservation()[0] if self.config.kv_layout is not None and self._admitted else None
        live = self._live_program_refs() if holder is not None else set()
        deferred = []
        for attempt in self._admitted:
            group = self._attempts[attempt]
            if group.waiting and (
                (self.config.kv_layout is not None and self._native_teardown_pending(group.program))
                or (holder is not None and group.program != holder and live - {holder, group.program})
            ):
                # Keep late children in Runtime while another Program is the native peer.
                deferred.append(attempt)
                continue
            group.admitted = True
            for req_id, (request, native_add) in tuple(group.waiting.items()):
                if not self._can_dispatch_child(group, request):
                    continue
                self._dispatch_child(attempt, group, request, native_add)
                del group.waiting[req_id]
                if holder is not None:
                    live.add(group.program)
            if group.waiting:
                deferred.append(attempt)
        self._admitted = dict.fromkeys(deferred)
        return applied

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
