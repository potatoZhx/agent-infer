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


def root_session(ref: ProgramRef) -> str:
    return ref.program_id.split(":", 1)[0]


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
        return min(1.5, max(0.75, prefix_scale * return_scale))
    return min(6.0, max(2.0, _DEFAULT_GAP_S * prefix_scale * return_scale))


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
    active: dict[ProgramRef, int] = field(default_factory=dict)
    acting: set[ProgramRef] = field(default_factory=set)
    warm: dict[ProgramRef, int] = field(default_factory=dict)
    ready: dict[ProgramRef, None] = field(default_factory=dict)
    hbm_tokens: int = 0
    dram_tokens: int = 0
    atomic_rejections: int = 0
    tail_direct_fits: int = 0
    tail_swaps: int = 0
    cohort_active: set[str] = field(default_factory=set)
    cohort_first_seen: dict[str, float] = field(default_factory=dict)
    cohort_deferred_since: dict[str, float] = field(default_factory=dict)
    cohort_turns: dict[str, int] = field(default_factory=dict)
    cohort_grace: dict[str, int] = field(default_factory=dict)
    cohort_live_programs: dict[str, set[ProgramRef]] = field(default_factory=dict)
    cohort_admissions: int = 0
    cohort_suspensions: int = 0
    cohort_escapes: int = 0
    cohort_deadlines: int = 0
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

    def __init__(self, config: CleanJointConfig | None = None) -> None:
        self.config = config if config is not None else CleanJointConfig()

    def on_request_arrived(self, factors: CleanJointFactors, event: SchedulingEvent) -> None:
        ref = event.program
        assert ref is not None
        state = factors.global_factors
        program = factors.for_program(ref)
        if program is None:
            program = CleanJointProgram()
            factors.set_program_factors(ref, program)

        now = event.occurred_at_monotonic_s
        session = root_session(ref)
        state.cohort_live_programs.setdefault(session, set()).add(ref)
        state.cohort_first_seen.setdefault(session, now)
        if session not in state.cohort_active:
            state.cohort_deferred_since.setdefault(session, now)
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
            turns = factors.global_factors.cohort_turns
            session = root_session(ref)
            turns[session] = turns.get(session, 0) + 1
        if event.current_status is ProgramStatus.ACTING:
            self._start_acting(factors, ref, program, event.occurred_at_monotonic_s, completed=reported is not None)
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

    def on_native_first_step(self, factors: CleanJointFactors, ref: ProgramRef, now: float) -> None:
        """Compatibility hook for native admission."""
        pass

    def on_program_paused(self, factors: CleanJointFactors, event: SchedulingEvent) -> None:
        ref = event.program
        program = factors.for_program(ref)
        assert ref is not None and program is not None
        state = factors.global_factors
        state.acting.discard(ref)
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
        state.hbm_tokens -= state.active.pop(ref, 0)
        state.dram_tokens -= state.warm.pop(ref, 0)
        factors.remove_program_factors(ref)
        session = root_session(ref)
        live = state.cohort_live_programs.get(session)
        if live is not None:
            live.discard(ref)
            if not live:
                del state.cohort_live_programs[session]
                state.cohort_active.discard(session)
                state.cohort_deferred_since.pop(session, None)
                state.cohort_first_seen.pop(session, None)
                state.cohort_turns.pop(session, None)
                state.cohort_grace.pop(session, None)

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

    def _select_cohort_ready(
        self, snapshot: SchedulingSnapshot, factors: CleanJointFactors, now: float
    ) -> set[ProgramRef]:
        state = factors.global_factors
        hbm_cap = snapshot.total_kv_tokens
        dram_cap = snapshot.total_dram_kv_tokens
        if hbm_cap is None or dram_cap is None or hbm_cap <= 0 or dram_cap <= 0:
            return set(state.ready)

        tier_capacity = hbm_cap + dram_cap
        admit_limit = self.config.cohort_admit_fraction * tier_capacity
        suspend_limit = self.config.cohort_suspend_fraction * tier_capacity
        # Live programs retain their observed footprint even after eviction.
        footprints = {
            session: sum(
                max(program.tokens, program.prompt_tokens)
                for ref in refs
                if (program := factors.for_program(ref)) is not None
            )
            for session, refs in state.cohort_live_programs.items()
        }
        reasoning_roots = {root_session(ref) for ref in state.active if ref not in state.acting}
        ready_roots = {root_session(ref) for ref in state.ready}
        working = sum(footprints.get(session, 0) for session in state.cohort_active)
        suspended: set[str] = set()
        if working > suspend_limit:
            ranked = sorted(
                state.cohort_active,
                key=lambda s: (-state.cohort_turns.get(s, 0), state.cohort_first_seen.get(s, 0.0), s),
            )
            grace_protected = {
                s for s, turn in state.cohort_grace.items() if s in ready_roots and turn == state.cohort_turns.get(s, 0)
            }
            protected = reasoning_roots | grace_protected | set(ranked[: self.config.cohort_min_protected])
            bucket = self.config.cohort_wave_bucket_s
            victims = sorted(
                state.cohort_active - protected,
                key=lambda s: (
                    -int(state.cohort_first_seen.get(s, 0.0) // bucket) if bucket > 0 else 0,
                    state.cohort_turns.get(s, 0),
                    -state.cohort_first_seen.get(s, 0.0),
                    s,
                ),
            )
            for session in victims:
                if working <= admit_limit:
                    break
                footprint = footprints.get(session, 0)
                if footprint == 0 and session not in ready_roots:
                    continue
                state.cohort_active.remove(session)
                state.cohort_deferred_since[session] = now
                state.cohort_grace.pop(session, None)
                suspended.add(session)
                state.cohort_suspensions += 1
                working -= footprint

        ready_wait_by_root: dict[str, float] = {}
        for ref in state.ready:
            session = root_session(ref)
            wait_s = max(0.0, now - factors.for_program(ref).queued_since)
            if wait_s > ready_wait_by_root.get(session, -1.0):
                ready_wait_by_root[session] = wait_s

        deferred = sorted(ready_roots - state.cohort_active, key=lambda s: (state.cohort_deferred_since.get(s, now), s))
        for session in deferred:
            escape = len(reasoning_roots & state.cohort_active) < self.config.cohort_escape_concurrency and not (
                state.cohort_active & ready_roots
            )
            expired = ready_wait_by_root.get(session, 0.0) >= self.config.cohort_max_defer_s
            if session in suspended and not escape and not expired:
                continue
            if working > admit_limit and not escape and not expired and state.cohort_active:
                continue
            state.cohort_active.add(session)
            state.cohort_deferred_since.pop(session, None)
            state.cohort_admissions += 1
            if expired:
                state.cohort_grace[session] = state.cohort_turns.get(session, 0)
                state.cohort_deadlines += 1
            elif escape and working > admit_limit:
                state.cohort_escapes += 1
            working += footprints.get(session, 0)

        return {ref for ref in state.ready if root_session(ref) in state.cohort_active}

    def schedule_resume(
        self, snapshot: SchedulingSnapshot, factors: CleanJointFactors, transitions: TransitionController
    ) -> None:
        state = factors.global_factors
        if not snapshot.backend_healthy:
            return

        now = snapshot.observed_at_monotonic_s
        capacity = snapshot.total_kv_tokens if snapshot.total_kv_tokens is not None else math.inf
        if not state.ready:
            return
        eligible_ready = self._select_cohort_ready(snapshot, factors, now)
        self._try_tail_opportunity(snapshot, factors, transitions, capacity, now, eligible_ready)

        for ref in self._rank_ready(factors, now, eligible_ready):
            program = factors.for_program(ref)
            if program.demand_tokens > capacity:
                continue
            room = state.hbm_room(snapshot)
            promotion = self._promotion(snapshot, ref)
            if program.demand_tokens <= room:
                if not self._commit(transitions, state, (promotion,)):
                    return
                continue
            dram_room = state.dram_room(snapshot) + state.warm.get(ref, 0)
            selected = self._acting_plan(factors, now, program.demand_tokens - room, dram_room=dram_room)
            if selected:
                plan = self._demotions(snapshot, factors, ref, selected, now)
                if not self._commit(transitions, state, (*plan, promotion)):
                    return

    def _rank_ready(self, factors: CleanJointFactors, now: float, eligible_ready: set[ProgramRef]) -> list[ProgramRef]:
        state = factors.global_factors
        return sorted(
            eligible_ready.intersection(state.ready),
            key=lambda ref: (-self._promote_score(factors.for_program(ref), ref in state.warm, now), ref),
        )

    def _try_tail_opportunity(
        self,
        snapshot: SchedulingSnapshot,
        factors: CleanJointFactors,
        transitions: TransitionController,
        capacity: float,
        now: float,
        eligible_ready: set[ProgramRef],
    ) -> None:
        state = factors.global_factors
        hbm_room = state.hbm_room(snapshot)
        minimum_demand = self.config.large_fraction * capacity
        direct_fit = None
        swap = None
        for ref in eligible_ready:
            if ref in state.warm:
                continue
            program = factors.for_program(ref)
            demand = program.demand_tokens
            if not minimum_demand <= demand <= capacity:
                continue
            wait_s = max(0.0, now - program.queued_since)
            priority = (wait_s, -demand, ref)
            if wait_s >= self.config.direct_fit_wait_s and demand <= hbm_room:
                if direct_fit is None or priority > direct_fit:
                    direct_fit = priority
            if wait_s >= self.config.swap_wait_s and (swap is None or priority > swap):
                swap = priority

        if direct_fit is None and swap is None:
            return
        _, negated_demand, ref = direct_fit if direct_fit is not None else swap
        needed = -negated_demand - hbm_room
        if needed <= 0:
            if self._commit(transitions, state, (self._promotion(snapshot, ref, reason="clean_joint_tail_fit"),)):
                state.tail_direct_fits += 1
            return

        dram_room = state.dram_room(snapshot)
        selected = self._acting_plan(factors, now, needed, dram_room=dram_room, force=False)
        if not selected:
            selected = self._acting_plan(factors, now, needed, dram_room=dram_room, force=True)
        if selected:
            plan = self._demotions(snapshot, factors, ref, selected, now)
            if self._commit(
                transitions, state, (*plan, self._promotion(snapshot, ref, reason="clean_joint_tail_swap"))
            ):
                state.tail_swaps += 1

    def _acting_plan(
        self,
        factors: CleanJointFactors,
        now: float,
        needed: float,
        *,
        dram_room: float = math.inf,
        force: bool = False,
    ) -> list[ProgramRef]:
        state = factors.global_factors
        victims = [
            (ref, state.active[ref], self._hbm_offload_loss(factors, ref, now))
            for ref in self.eligible_acting(factors, now, force=force)
        ]
        total_size = sum(size for _, size, _ in victims)
        if needed <= 0 or total_size < needed:
            return []

        if len(victims) > 12:
            victims.sort(key=lambda v: (v[2] / max(1, v[1]), -factors.for_program(v[0]).elapsed(now), v[0]))

            def greedy(room: float) -> list[ProgramRef]:
                selected = []
                covered = 0
                for ref, size, _ in victims:
                    if covered + size <= room:
                        selected.append(ref)
                        covered += size
                        if covered >= needed:
                            return selected
                return []

            return (greedy(dram_room) if dram_room >= needed else []) or greedy(math.inf)

        # Visiting refs in order keeps each subset in canonical tie-break order.
        victims.sort()

        def exact(room: float, *, minimal: bool = False) -> list[ProgramRef]:
            best = None
            selected = []

            def search(index: int, size: int, loss: float, remaining: int, smallest: float) -> None:
                nonlocal best
                if size > room or size + remaining < needed or (best is not None and loss > best[0]):
                    return
                if size >= needed:
                    # The fallback only needs subsets with no removable victim.
                    if not minimal or size - smallest < needed:
                        key = (loss, size, tuple(selected))
                        if best is None or key < best:
                            best = key
                    return
                ref, victim_size, victim_loss = victims[index]
                remaining -= victim_size
                selected.append(ref)
                search(index + 1, size + victim_size, loss + victim_loss, remaining, min(smallest, victim_size))
                selected.pop()
                search(index + 1, size, loss, remaining, smallest)

            search(0, 0, 0.0, total_size, math.inf)
            return list(best[2]) if best is not None else []

        return (exact(dram_room) if dram_room >= needed else []) or exact(math.inf, minimal=True)

    @staticmethod
    def eligible_acting(factors: CleanJointFactors, now: float, *, force: bool = False) -> list[ProgramRef]:
        state = factors.global_factors
        reasoning = state.active_reasoning
        if force or reasoning == 0:
            return list(state.acting)
        fraction = 0.5 if reasoning == 1 else 1.0
        victims = []
        for ref in state.acting:
            program = factors.for_program(ref)
            if now >= program.acting_since + fraction * program.hold_s:
                victims.append(ref)
        return victims

    @staticmethod
    def _hbm_offload_loss(factors: CleanJointFactors, ref: ProgramRef, now: float) -> float:
        program = factors.for_program(ref)
        elapsed = program.elapsed(now)
        hazard = program.hazard if program.turns_observed >= 2 else factors.global_factors.hazard
        rate = hazard.rate(elapsed, live_exposure_s=elapsed if program.open_tool_gap else 0.0)
        return program.maturity * rate * _restore_cost(program.tokens)

    @staticmethod
    def _dram_evict_loss(factors: CleanJointFactors, ref: ProgramRef, now: float) -> float:
        program = factors.for_program(ref)
        elapsed = program.elapsed(now)
        hazard = program.hazard if program.turns_observed >= 2 else factors.global_factors.hazard
        rate = hazard.rate(elapsed, live_exposure_s=elapsed if program.open_tool_gap else 0.0)
        p5 = 1.0 - math.exp(-5.0 * rate)
        recompute_delta = max(0.0, quadratic_prefill_cost(program.tokens) - _restore_cost(program.tokens))
        return p5 * recompute_delta

    @staticmethod
    def _promote_score(program: CleanJointProgram, in_dram: bool, now: float) -> float:
        prefix = min(program.tokens, program.prompt_tokens) if in_dram else 0
        exposed_cost = (
            _restore_cost(prefix) + quadratic_prefill_cost(program.prompt_tokens) - quadratic_prefill_cost(prefix)
        )
        wait_s = max(0.0, now - program.queued_since)
        return program.maturity / (0.25 + exposed_cost) * (1.0 + 0.6 * in_dram) + 0.005 * max(0.0, wait_s - 180.0)

    def _demotions(
        self,
        snapshot: SchedulingSnapshot,
        factors: CleanJointFactors,
        candidate: ProgramRef,
        victims: list[ProgramRef],
        now: float,
    ) -> list[TransitionRequest]:
        state = factors.global_factors
        room = state.dram_room(snapshot) + state.warm.get(candidate, 0)
        evictable = None
        evicted_set = set()
        plan = []
        for victim in victims:
            tokens = state.active[victim]
            if tokens > room:
                if evictable is None:
                    evictable = [
                        (ref, size, self._dram_evict_loss(factors, ref, now))
                        for ref, size in state.warm.items()
                        if ref not in state.ready and ref != candidate
                    ]
                    evictable.sort(key=lambda v: (v[2] / max(1, v[1]), -factors.for_program(v[0]).elapsed(now), v[0]))
                evict_batch = []
                reclaimed = 0
                evict_loss = 0.0
                for ref, size, loss in evictable:
                    if ref in evicted_set:
                        continue
                    evict_batch.append(ref)
                    reclaimed += size
                    evict_loss += loss
                    if tokens <= room + reclaimed:
                        break
                if tokens <= room + reclaimed and evict_loss < self._dram_evict_loss(factors, victim, now):
                    for ref in evict_batch:
                        plan.append(
                            TransitionRequest(
                                TransitionKind.PAUSE, ref, "clean_joint_dram_evict", placement=ProgramPlacement.INACTIVE
                            )
                        )
                    evicted_set.update(evict_batch)
                    room += reclaimed
            placement = ProgramPlacement.INACTIVE
            if tokens <= room:
                placement = ProgramPlacement.ASYNC
                room -= tokens
            plan.append(TransitionRequest(TransitionKind.PAUSE, victim, "clean_joint_hbm_demote", placement=placement))
        return plan


@dataclass(frozen=True)
class CleanJointComponents:
    strategy: CleanJointStrategy
    initial_factors: CleanJointFactors


def build_clean_joint_strategy(config: CleanJointConfig | None = None) -> CleanJointComponents:
    return CleanJointComponents(CleanJointStrategy(config), StrategyFactors(CleanJointState()))
