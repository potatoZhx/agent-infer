# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Online working-set policy shared by embedded admission and CPU simulations."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import ClassVar

from agentinfer.scheduling.admission_outcome import AdmissionDisposition, AdmissionOutcome
from agentinfer.scheduling.clean_joint.config import CleanJointConfig
from agentinfer.scheduling.domain import ProgramRef, ProgramStatus
from agentinfer.scheduling.events import SchedulingEvent
from agentinfer.scheduling.factors import StrategyFactors
from agentinfer.scheduling.snapshot import SchedulingSnapshot
from agentinfer.scheduling.strategy import SchedulingStrategy
from agentinfer.scheduling.transitions import ProgramPlacement, TransitionController, TransitionKind, TransitionRequest

_DEFAULT_GAP_S = 3.5
_REFERENCE_PREFIX_TOKENS = 32_768


class EmpiricalHazard:
    """Return events divided by at-risk person-seconds in an elapsed-time bin."""

    def __init__(self) -> None:
        self._spells: deque[tuple[float, bool]] = deque(maxlen=64)

    def observe(self, seconds: float, *, returned: bool = True) -> None:
        """Close an observed tool wait or record a right-censoring boundary."""
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("tool exposure must be finite and non-negative")
        self._spells.append((seconds, returned))

    def rate(self, elapsed_s: float, *, live_exposure_s: float = 0.0) -> float:
        """Estimate the instantaneous return rate in 1/s using only observed exposure."""
        returns = sum(returned for _, returned in self._spells)
        total_exposure = sum(seconds for seconds, _ in self._spells) + live_exposure_s
        if returns:
            scale = max(0.25, total_exposure / returns)
        else:
            scale = max(_DEFAULT_GAP_S, total_exposure / (len(self._spells) + 1))

        # Adaptive bins preserve the time scale of the data. One prior unit
        # of exposure stabilizes sparse bins and gives the unresolved tail
        # a declining rate. Right-censored spells contribute exposure only.
        width = 1.5 * scale
        start = elapsed_s // width * width
        end = start + width
        exposure = max(0.0, min(end, live_exposure_s) - start)
        events = 0
        for seconds, returned in self._spells:
            exposure += max(0.0, min(end, seconds) - start)
            events += returned and start <= seconds < end
        return (events + math.exp(-elapsed_s / scale)) / (exposure + scale)


def _restore_cost(tokens: int) -> float:
    return 2e-6 * tokens


def quadratic_prefill_cost(tokens: int) -> float:
    """Estimate cold prefill seconds, including a quadratic attention term."""
    return 1e-6 * tokens + 1e-10 * tokens**2


def acting_hold_ttl(tokens: int, turns_observed: int, hazard: float) -> float:
    """Return the hold budget in seconds at the start of an ACTING spell."""
    prefix_scale = math.sqrt(_restore_cost(max(1, tokens)) / _restore_cost(_REFERENCE_PREFIX_TOKENS))
    return_scale = (hazard * _DEFAULT_GAP_S) ** 0.2
    if turns_observed <= 1:
        return min(1.5, max(0.5, prefix_scale * return_scale))
    return min(5.0, max(1.5, 3.0 * prefix_scale * return_scale))


class EmpiricalOutputReserve:
    """Estimate decode headroom from the last 128 reported completions."""

    def __init__(self) -> None:
        self._window: deque[int] = deque(maxlen=128)

    def observe(self, output_tokens: int) -> None:
        self._window.append(output_tokens)

    def reserve_tokens(self, page_size: int = 16) -> int:
        if len(self._window) < 16:
            return math.ceil(1024 / page_size) * page_size

        # Nearest-rank empirical percentile, including zero-token completions.
        rank = math.ceil(0.95 * len(self._window))
        p95 = sorted(self._window)[rank - 1]
        headroom = min(4096, max(512, 1.25 * p95))
        alignment = max(64, page_size)
        return math.ceil(headroom / alignment) * alignment


@dataclass
class CleanJointProgram:
    hazard: EmpiricalHazard = field(default_factory=EmpiricalHazard)
    turns_observed: int = 0
    tokens: int = 0
    requests: dict[str, tuple[int, int]] = field(default_factory=dict)
    prompt_tokens: int = 0
    demand_tokens: int = 0
    acting_since: float | None = None
    queued_since: float = 0.0
    hold_s: float = 0.0
    open_tool_gap: bool = False

    @property
    def maturity(self) -> float:
        return 1.0 + math.log1p(self.turns_observed)

    def elapsed(self, now: float) -> float:
        return max(0.0, now - self.acting_since) if self.acting_since is not None else 0.0


@dataclass
class CleanJointState:
    hazard: EmpiricalHazard = field(default_factory=EmpiricalHazard)
    output_reserve: EmpiricalOutputReserve = field(default_factory=EmpiricalOutputReserve)
    active: dict[ProgramRef, int] = field(default_factory=dict)
    acting: set[ProgramRef] = field(default_factory=set)
    warm: dict[ProgramRef, int] = field(default_factory=dict)
    ready: dict[ProgramRef, None] = field(default_factory=dict)
    hbm_tokens: int = 0
    dram_tokens: int = 0
    atomic_rejections: int = 0
    drain_holder: ProgramRef | None = None
    holder_dispatched: bool = False
    drain_marked: set[ProgramRef] = field(default_factory=set)
    cooldown_until: float = 0.0
    drain_holders: int = 0
    future_oracle_reads: ClassVar[int] = 0

    @property
    def active_reasoning(self) -> int:
        return len(self.active) - len(self.acting)

    def charge_hbm(self, ref: ProgramRef, tokens: int) -> None:
        self.hbm_tokens += tokens - self.active.get(ref, 0)
        self.active[ref] = tokens

    def hbm_room(self, snapshot: SchedulingSnapshot) -> int | float:
        if snapshot.total_kv_tokens is None:
            return math.inf
        return snapshot.total_kv_tokens - self.hbm_tokens

    def dram_room(self, snapshot: SchedulingSnapshot) -> int:
        return (snapshot.total_dram_kv_tokens or 0) - self.dram_tokens


CleanJointFactors = StrategyFactors[CleanJointState, CleanJointProgram]


class CleanJointStrategy(SchedulingStrategy[CleanJointState, CleanJointProgram]):
    observes_request_arrivals = True
    host_driven_checks = True
    uses_capacity_only_snapshot = True
    resolve_marked_pause = True

    def __init__(self, config: CleanJointConfig | None = None) -> None:
        self.config = config if config is not None else CleanJointConfig()

    def output_reserve_tokens(self, factors: CleanJointFactors, page_size: int = 16) -> int:
        return factors.global_factors.output_reserve.reserve_tokens(page_size)

    def on_request_arrived(self, factors: CleanJointFactors, event: SchedulingEvent) -> None:
        ref = event.program
        assert ref is not None
        state = factors.global_factors
        program = factors.for_program(ref)
        if program is None:
            program = CleanJointProgram()
            factors.set_program_factors(ref, program)

        now = event.occurred_at_monotonic_s
        if program.open_tool_gap:
            elapsed = program.elapsed(now)
            program.hazard.observe(elapsed)
            state.hazard.observe(elapsed)
            program.open_tool_gap = False
        program.acting_since = None
        state.acting.discard(ref)

        prompt = event.field("clean_joint_prefix_tokens")
        if prompt is None:
            prompt = event.field("prompt_tokens") or 0
        demand = event.field("clean_joint_demand_tokens") or prompt
        request_id = event.field("request_id")
        assert isinstance(request_id, str)
        program.requests[request_id] = (prompt, demand)
        program.prompt_tokens = max(prompt, program.prompt_tokens)
        program.demand_tokens = max(demand, program.demand_tokens)
        if ref in state.active:
            # The native engine serializes overlapping children if they
            # cannot coexist. Reserve the largest outstanding request.
            state.charge_hbm(ref, max(program.tokens, program.demand_tokens))
        elif ref not in state.ready:
            program.queued_since = now
            state.ready[ref] = None

    def on_request_finished(self, factors: CleanJointFactors, event: SchedulingEvent) -> None:
        reported = event.field("reported_total_tokens")
        if reported is not None:
            prompt = event.field("prompt_tokens")
            assert isinstance(prompt, int)
            factors.global_factors.output_reserve.observe(max(0, reported - prompt))
        self._retire_attempt(factors, event, reported if reported is not None else event.field("total_tokens"))

    def on_request_cancelled(self, factors: CleanJointFactors, event: SchedulingEvent) -> None:
        self._retire_attempt(factors, event, None)

    def _retire_attempt(self, factors: CleanJointFactors, event: SchedulingEvent, reported: int | None) -> None:
        ref = event.program
        program = factors.for_program(ref)
        if program is None:
            return
        request_id = event.field("request_id")
        program.requests.pop(request_id, None)
        program.prompt_tokens = max((prompt for prompt, _ in program.requests.values()), default=0)
        program.demand_tokens = max((demand for _, demand in program.requests.values()), default=0)
        if reported is not None:
            program.tokens = reported
            program.turns_observed += 1
        if event.current_status is ProgramStatus.ACTING:
            self._start_acting(factors, ref, program, event.occurred_at_monotonic_s, completed=reported is not None)
            self.on_native_first_step(factors, ref, event.occurred_at_monotonic_s)
        elif ref in factors.global_factors.active:
            factors.global_factors.charge_hbm(ref, max(program.tokens, program.demand_tokens))

    @staticmethod
    def _start_acting(
        factors: CleanJointFactors, ref: ProgramRef, program: CleanJointProgram, now: float, *, completed: bool
    ) -> None:
        state = factors.global_factors
        state.ready.pop(ref, None)
        program.acting_since = now
        program.open_tool_gap = completed
        hazard = program.hazard if program.turns_observed >= 2 else state.hazard
        program.hold_s = acting_hold_ttl(program.tokens, program.turns_observed, hazard.rate(0.0))
        if ref in state.active:
            state.acting.add(ref)
            state.charge_hbm(ref, program.tokens)

    def on_program_resumed(self, factors: CleanJointFactors, event: SchedulingEvent) -> None:
        ref = event.program
        program = factors.for_program(ref)
        assert ref is not None and program is not None
        state = factors.global_factors
        state.ready.pop(ref, None)
        state.dram_tokens -= state.warm.pop(ref, 0)
        state.charge_hbm(ref, program.demand_tokens)
        if ref == state.drain_holder:
            state.holder_dispatched = True

    def on_native_first_step(self, factors: CleanJointFactors, ref: ProgramRef, now: float) -> None:
        state = factors.global_factors
        if ref == state.drain_holder and state.holder_dispatched:
            state.drain_holder = None
            state.holder_dispatched = False
            state.cooldown_until = now + self.config.cooldown_s

    def on_program_paused(self, factors: CleanJointFactors, event: SchedulingEvent) -> None:
        ref = event.program
        program = factors.for_program(ref)
        assert ref is not None and program is not None
        state = factors.global_factors
        state.acting.discard(ref)
        state.drain_marked.discard(ref)
        state.hbm_tokens -= state.active.pop(ref, 0)
        state.dram_tokens -= state.warm.pop(ref, 0)
        if event.field("placement") == ProgramPlacement.ASYNC.value:
            state.warm[ref] = program.tokens
            state.dram_tokens += program.tokens

    def on_program_released(self, factors: CleanJointFactors, event: SchedulingEvent) -> None:
        ref = event.program
        program = factors.for_program(ref)
        if program is None:
            return
        state = factors.global_factors
        if program.open_tool_gap:
            state.hazard.observe(program.elapsed(event.occurred_at_monotonic_s), returned=False)
        state.ready.pop(ref, None)
        state.acting.discard(ref)
        state.drain_marked.discard(ref)
        state.hbm_tokens -= state.active.pop(ref, 0)
        state.dram_tokens -= state.warm.pop(ref, 0)
        self.on_native_first_step(factors, ref, event.occurred_at_monotonic_s)
        factors.remove_program_factors(ref)

    def handle_admission(
        self,
        snapshot: SchedulingSnapshot,
        factors: CleanJointFactors,
        transitions: TransitionController,
        candidate: ProgramRef,
    ) -> AdmissionOutcome:
        state = factors.global_factors
        program = factors.for_program(candidate)
        assert program is not None
        if candidate in state.active:
            self.schedule_resume(snapshot, factors, transitions)
            return AdmissionOutcome(AdmissionDisposition.ADMITTED, "clean_joint_active_return")

        demand = program.demand_tokens
        room = state.hbm_room(snapshot)
        if snapshot.backend_healthy:
            if state.drain_holder is None and len(state.ready) == 1 and demand <= room:
                self._commit(transitions, state, (self._promotion(snapshot, candidate),))
            else:
                self.schedule_resume(snapshot, factors, transitions)
        if candidate in state.active:
            return AdmissionOutcome(AdmissionDisposition.ADMITTED, "clean_joint_promote", demand)
        return AdmissionOutcome(
            AdmissionDisposition.QUEUED,
            "clean_joint_wait",
            demand,
            deficit_tokens=max(0, demand - int(room)) if math.isfinite(room) else 0,
        )

    def handle_request_completion(
        self,
        snapshot: SchedulingSnapshot,
        factors: CleanJointFactors,
        transitions: TransitionController,
        completed: ProgramRef,
    ) -> None:
        self.schedule_resume(snapshot, factors, transitions)

    def handle_scheduled_check(
        self, snapshot: SchedulingSnapshot, factors: CleanJointFactors, transitions: TransitionController
    ) -> None:
        self.schedule_resume(snapshot, factors, transitions)

    def repair_capacity(
        self, snapshot: SchedulingSnapshot, factors: CleanJointFactors, transitions: TransitionController
    ) -> None:
        """Capacity repair runs with ready-work promotion, in a single transaction."""

    @staticmethod
    def _promotion(
        snapshot: SchedulingSnapshot, ref: ProgramRef, *, reason: str = "clean_joint_promote"
    ) -> TransitionRequest:
        return TransitionRequest(TransitionKind.RESUME, ref, reason, snapshot.backend_id, ProgramPlacement.INTERACTIVE)

    @staticmethod
    def _commit(transitions: TransitionController, state: CleanJointState, plan: tuple[TransitionRequest, ...]) -> bool:
        if transitions.apply_atomic(plan):
            return True
        state.atomic_rejections += 1
        return False

    def schedule_resume(
        self, snapshot: SchedulingSnapshot, factors: CleanJointFactors, transitions: TransitionController
    ) -> None:
        state = factors.global_factors
        if not snapshot.backend_healthy:
            return

        now = snapshot.observed_at_monotonic_s
        capacity = snapshot.total_kv_tokens if snapshot.total_kv_tokens is not None else math.inf
        holder = state.drain_holder
        if (
            holder is not None
            and not state.holder_dispatched
            and (holder not in state.ready or factors.for_program(holder).demand_tokens > capacity)
        ):
            state.drain_holder = None
            self._clear_drain_marks(transitions, state)
        if state.drain_holder is None and now >= state.cooldown_until and snapshot.total_kv_tokens:
            state.drain_holder = self._select_drain_holder(factors, snapshot.total_kv_tokens, now)
            if state.drain_holder is not None:
                state.drain_holders += 1
        if state.drain_holder is not None and not state.holder_dispatched:
            if not self._drain(snapshot, factors, transitions):
                return
        if not state.ready:
            return

        for ref in self._rank_ready(factors, now):
            program = factors.for_program(ref)
            if program.demand_tokens > capacity:
                continue
            room = state.hbm_room(snapshot)
            needed = program.demand_tokens - room
            promotion = self._promotion(snapshot, ref)
            if needed <= 0:
                if not self._commit(transitions, state, (promotion,)):
                    return
                continue
            dram_headroom = state.dram_room(snapshot) + state.warm.get(ref, 0)
            selected = self._acting_plan(factors, now, needed, dram_pressured=dram_headroom < needed)
            if selected:
                plan = self._demotions(snapshot, factors, ref, selected, now)
                if not self._commit(transitions, state, (*plan, promotion)):
                    return

    def _rank_ready(self, factors: CleanJointFactors, now: float) -> list[ProgramRef]:
        state = factors.global_factors
        return sorted(
            state.ready,
            key=lambda ref: (-self._promote_score(factors.for_program(ref), ref in state.warm, now), ref),
        )

    def _select_drain_holder(self, factors: CleanJointFactors, capacity: int, now: float) -> ProgramRef | None:
        selected = None
        best = (False, -1.0)
        for ref in factors.global_factors.ready:
            program = factors.for_program(ref)
            if program.demand_tokens > capacity:
                continue
            wait_s = now - program.queued_since
            if wait_s < self.config.starvation_wait_s and (
                wait_s < self.config.large_wait_s or program.demand_tokens < self.config.large_fraction * capacity
            ):
                continue
            priority = (program.turns_observed >= 2, wait_s)
            if priority > best:
                selected, best = ref, priority
        return selected

    def _drain(
        self, snapshot: SchedulingSnapshot, factors: CleanJointFactors, transitions: TransitionController
    ) -> bool:
        state = factors.global_factors
        holder = state.drain_holder
        assert holder is not None
        now = snapshot.observed_at_monotonic_s
        required = factors.for_program(holder).demand_tokens

        completed = sorted(state.drain_marked & state.acting)
        needed = required - state.hbm_room(snapshot) - sum(state.active[ref] for ref in completed)
        selected = []
        if needed > 0:
            selected = self._acting_plan(factors, now, needed, force=False)
            if not selected:
                selected = self._acting_plan(factors, now, needed, force=True)
        if needed <= 0 or selected:
            plan = self._demotions(snapshot, factors, holder, completed + selected, now)
            if self._commit(transitions, state, (*plan, self._promotion(snapshot, holder, reason="clean_joint_drain"))):
                self._clear_drain_marks(transitions, state)
                return True
            return False

        if completed:
            plan = self._demotions(snapshot, factors, None, completed, now)
            if not self._commit(transitions, state, tuple(plan)):
                return False

        future_release = sum(state.active[ref] for ref in state.drain_marked)
        if future_release < needed:
            reasoning = state.active.keys() - state.acting - state.drain_marked
            for ref in sorted(reasoning, key=lambda ref: (factors.for_program(ref).turns_observed, ref)):
                if transitions.mark_for_pause(ref, reason="clean_joint_drain").applied:
                    state.drain_marked.add(ref)
                    future_release += state.active[ref]
                    if future_release >= needed:
                        break

        # A backfill must fit now and leave the holder enough room after
        # the already marked turns finish, even if the backfill keeps running.
        room = state.hbm_room(snapshot)
        backfill_room = min(room, room + future_release - required)
        if backfill_room <= 0:
            return False
        for ref in self._rank_ready(factors, now):
            demand = factors.for_program(ref).demand_tokens
            if ref != holder and demand < backfill_room:
                if not self._commit(
                    transitions, state, (self._promotion(snapshot, ref, reason="clean_joint_backfill"),)
                ):
                    break
                backfill_room -= demand
        return False

    @staticmethod
    def _clear_drain_marks(transitions: TransitionController, state: CleanJointState) -> None:
        for ref in sorted(state.drain_marked):
            transitions.apply(TransitionRequest(TransitionKind.CLEAR_PAUSE_MARK, ref, "clean_joint_drain_end"))
        state.drain_marked.clear()

    def _acting_plan(
        self,
        factors: CleanJointFactors,
        now: float,
        needed: float,
        *,
        force: bool = False,
        dram_pressured: bool = False,
    ) -> list[ProgramRef]:
        state = factors.global_factors
        selected = []
        victims = self.eligible_acting(factors, now, force=force, dram_pressured=dram_pressured)
        for victim in sorted(
            (ref for ref in victims if ref not in state.drain_marked),
            key=lambda ref: self._victim_key(factors, ref, now, dram=False),
        ):
            selected.append(victim)
            needed -= state.active[victim]
            if needed <= 0:
                return selected
        return []

    @staticmethod
    def eligible_acting(
        factors: CleanJointFactors, now: float, *, force: bool = False, dram_pressured: bool = False
    ) -> list[ProgramRef]:
        state = factors.global_factors
        reasoning = state.active_reasoning
        if force or reasoning == 0:
            return list(state.acting)
        victims = []
        for ref in state.acting:
            program = factors.for_program(ref)
            hold_s = program.hold_s
            if reasoning == 1:
                hold_s = 0.5 * hold_s if dram_pressured else min(0.25, 0.1 * hold_s)
            elif reasoning == 2 and not dram_pressured:
                hold_s = min(0.75, 0.25 * hold_s)
            if now >= program.acting_since + hold_s:
                victims.append(ref)
        return victims

    @staticmethod
    def _victim_key(factors: CleanJointFactors, ref: ProgramRef, now: float, *, dram: bool) -> tuple:
        program = factors.for_program(ref)
        elapsed = program.elapsed(now)
        if dram:
            density = quadratic_prefill_cost(program.tokens) / max(1, program.tokens)
            recency = 0.5 + 0.5 / (1.0 + elapsed / 60.0)
            return program.maturity * density * recency, -elapsed, ref

        hazard = program.hazard if program.turns_observed >= 2 else factors.global_factors.hazard
        rate = hazard.rate(elapsed, live_exposure_s=elapsed if program.open_tool_gap else 0.0)
        return program.maturity * rate * _restore_cost(program.tokens) / max(1, program.tokens), -elapsed, ref

    @staticmethod
    def _promote_score(program: CleanJointProgram, in_dram: bool, now: float) -> float:
        prefix = min(program.tokens, program.prompt_tokens) if in_dram else 0
        exposed_cost = _restore_cost(prefix) + quadratic_prefill_cost(program.prompt_tokens - prefix)
        wait_s = max(0.0, now - program.queued_since)
        return program.maturity / (0.25 + exposed_cost) * (1.0 + 0.6 * in_dram) + 0.005 * max(0.0, wait_s - 180.0)

    def _demotions(
        self,
        snapshot: SchedulingSnapshot,
        factors: CleanJointFactors,
        candidate: ProgramRef | None,
        victims: list[ProgramRef],
        now: float,
    ) -> list[TransitionRequest]:
        state = factors.global_factors
        room = state.dram_room(snapshot)
        if candidate is not None:
            room += state.warm.get(candidate, 0)
        non_ready = None
        protected = {candidate, state.drain_holder}
        evicted_set: set[ProgramRef] = set()
        reclaimable = 0
        plan = []
        for victim in victims:
            tokens = state.active[victim]
            if tokens > room and non_ready is None:
                warm = (ref for ref in state.warm if ref not in state.ready and ref not in protected)
                # Pop the lowest retention entry first.
                non_ready = sorted(warm, key=lambda ref: self._victim_key(factors, ref, now, dram=True), reverse=True)
                reclaimable = sum(state.warm[ref] for ref in non_ready)
            ready_evictions = []
            ready_reclaimable = 0
            if tokens > room + reclaimable:
                victim_key = self._victim_key(factors, victim, now, dram=True)
                ranked = []
                for ref in state.warm:
                    if ref in state.ready and ref not in protected and ref not in evicted_set:
                        key = self._victim_key(factors, ref, now, dram=True)
                        if key < victim_key:
                            ranked.append((key, ref))
                            ready_reclaimable += state.warm[ref]
                if tokens <= room + reclaimable + ready_reclaimable:
                    ready_evictions = [ref for _, ref in sorted(ranked, reverse=True)]
            if tokens <= room + reclaimable + ready_reclaimable:
                while tokens > room:
                    evicted = non_ready.pop() if non_ready else ready_evictions.pop()
                    reclaimed = state.warm[evicted]
                    room += reclaimed
                    if evicted not in state.ready:
                        reclaimable -= reclaimed
                    evicted_set.add(evicted)
                    plan.append(
                        TransitionRequest(
                            TransitionKind.PAUSE, evicted, "clean_joint_dram_evict", placement=ProgramPlacement.INACTIVE
                        )
                    )
                placement = ProgramPlacement.ASYNC
                room -= tokens
            else:
                # A victim larger than the available Host budget must give
                # up its prefix so a feasible ready Program can still run.
                placement = ProgramPlacement.INACTIVE
            plan.append(TransitionRequest(TransitionKind.PAUSE, victim, "clean_joint_hbm_demote", placement=placement))
        return plan


@dataclass(frozen=True)
class CleanJointComponents:
    strategy: CleanJointStrategy
    initial_factors: CleanJointFactors


def build_clean_joint_strategy(config: CleanJointConfig | None = None) -> CleanJointComponents:
    return CleanJointComponents(CleanJointStrategy(config), StrategyFactors(CleanJointState()))
