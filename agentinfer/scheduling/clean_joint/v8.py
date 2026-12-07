# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""CleanJoint V8 online policy and physical page arithmetic."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import count
from typing import ClassVar

from agentinfer.scheduling.admission_outcome import AdmissionDisposition, AdmissionOutcome
from agentinfer.scheduling.clean_joint.config import CleanJointConfig
from agentinfer.scheduling.clean_joint.core import EmpiricalHazard, acting_hold_ttl, quadratic_prefill_cost
from agentinfer.scheduling.domain import ProgramRef, ProgramStatus
from agentinfer.scheduling.factors import StrategyFactors
from agentinfer.scheduling.strategy import SchedulingStrategy


class ActivationRejected(ValueError):
    """The local runtime could not activate the generation."""


@dataclass
class CleanJointV8Program:
    hazard: EmpiricalHazard = field(default_factory=EmpiricalHazard)
    attempts: set[str] = field(default_factory=set)
    turns_observed: int = 0
    acting_since: float | None = None
    native_attempt: str | None = None
    hold_s: float = 0.0
    last_tokens: int = 0
    open_tool_gap: bool = False
    activated: bool = False

    @property
    def maturity(self) -> float:
        return 1.0 + math.log1p(self.turns_observed)

    @property
    def native_acting(self) -> bool:
        return self.native_attempt is not None


@dataclass(frozen=True, slots=True)
class QueueAge:
    queued_since: float
    sequence: int
    program: ProgramRef | None

    @property
    def order(self) -> tuple[float, int]:
        return self.queued_since, self.sequence


@dataclass
class CleanJointV8State:
    future_oracle_reads: ClassVar[int] = 0
    hazard: EmpiricalHazard = field(default_factory=EmpiricalHazard)
    queued: dict[str, QueueAge] = field(default_factory=dict)
    revision: int = 0
    changed: Callable[[ProgramRef, CleanJointV8Program | None], None] | None = None
    _sequence: count = field(default_factory=count)

    def enqueue(self, child: str, now: float, ref: ProgramRef | None) -> None:
        self.queued[child] = QueueAge(now, next(self._sequence), ref)
        self.revision += 1

    def dequeue(self, child: str) -> None:
        if self.queued.pop(child, None) is not None:
            self.revision += 1

    def update(self, ref: ProgramRef, program: CleanJointV8Program | None) -> None:
        self.revision += 1
        if self.changed is not None:
            self.changed(ref, program)

    def hold_time(self, program: CleanJointV8Program, turns: int) -> float:
        hazard = program.hazard if turns >= 2 else self.hazard
        return acting_hold_ttl(program.last_tokens, turns, hazard.rate(0.0))

    def note_native_completion(self, ref, program, attempt, total_tokens, now) -> None:
        if program is None or attempt not in program.attempts or program.acting_since is not None:
            return
        program.acting_since = now
        program.native_attempt = attempt
        program.last_tokens = max(program.last_tokens, total_tokens)
        program.hold_s = self.hold_time(program, program.turns_observed + 1)
        self.update(ref, program)


CleanJointV8Factors = StrategyFactors[CleanJointV8State, CleanJointV8Program]


class CleanJointV8Strategy(SchedulingStrategy[CleanJointV8State, CleanJointV8Program]):
    observes_request_arrivals = True
    host_driven_checks = True
    uses_capacity_only_snapshot = True

    def __init__(self, config: CleanJointConfig) -> None:
        self.config = config

    def handle_admission(self, snapshot, factors, transitions, candidate):
        if not snapshot.backend_healthy or snapshot.total_kv_tokens is None:
            raise ActivationRejected("CleanJoint V8 backend unavailable")
        program = factors.for_program(candidate)
        assert program is not None
        if not program.activated:
            result = transitions.admit(candidate, reason="clean_joint_v8_activate", backend_id=snapshot.backend_id)
            if not result.applied or not program.activated:
                raise ActivationRejected(f"CleanJoint V8 activation failed: {result.reason}")
        return AdmissionOutcome(AdmissionDisposition.ADMITTED, "clean_joint_v8_native_queue")

    def on_program_admitted(self, factors, event):
        program = factors.for_program(event.program)
        assert program is not None and not program.activated
        program.activated = True
        factors.global_factors.update(event.program, program)

    def on_request_arrived(self, factors, event):
        ref = event.program
        program = factors.for_program(ref)
        if program is None:
            program = CleanJointV8Program()
            factors.set_program_factors(ref, program)
        if program.open_tool_gap:
            self._close_gap(factors, program, event.occurred_at_monotonic_s, returned=True)
        program.attempts.add(event.field("request_id"))
        program.acting_since = None
        program.native_attempt = None
        factors.global_factors.update(ref, program)

    def on_request_finished(self, factors, event):
        self._retire(factors, event, event.field("reported_total_tokens"))

    def on_request_cancelled(self, factors, event):
        self._retire(factors, event, None)

    def _retire(self, factors, event, tokens):
        ref = event.program
        program = factors.for_program(ref)
        attempt = event.field("request_id")
        if program is None or attempt not in program.attempts:
            return
        program.attempts.remove(attempt)
        completed = type(tokens) is int and tokens >= 0
        if completed:
            program.last_tokens = tokens
            program.turns_observed += 1
        state = factors.global_factors
        if program.native_attempt == attempt:
            # The owner already opened the hold at the native completion boundary.
            program.native_attempt = None
            program.open_tool_gap = completed
            program.hold_s = state.hold_time(program, program.turns_observed)
        elif program.acting_since is None and not program.attempts and event.current_status is ProgramStatus.ACTING:
            program.acting_since = event.occurred_at_monotonic_s
            program.open_tool_gap = completed
            program.hold_s = state.hold_time(program, program.turns_observed)
        state.update(ref, program)

    @staticmethod
    def _close_gap(factors, program, now, *, returned):
        elapsed = max(0.0, now - program.acting_since)
        program.hazard.observe(elapsed, returned=returned)
        factors.global_factors.hazard.observe(elapsed, returned=returned)
        program.open_tool_gap = False

    def on_program_released(self, factors, event):
        ref = event.program
        program = factors.for_program(ref)
        if program is not None and program.open_tool_gap:
            self._close_gap(factors, program, event.occurred_at_monotonic_s, returned=False)
        factors.remove_program_factors(ref)
        factors.global_factors.update(ref, None)

    def schedule_resume(self, snapshot, strategy_factors, transitions):
        pass

    def repair_capacity(self, snapshot, strategy_factors, transitions):
        pass


@dataclass(frozen=True)
class CleanJointV8Components:
    strategy: CleanJointV8Strategy
    initial_factors: CleanJointV8Factors


def build_v8_strategy(config: CleanJointConfig) -> CleanJointV8Components:
    return CleanJointV8Components(CleanJointV8Strategy(config), StrategyFactors(CleanJointV8State()))


def acting_densities(program: CleanJointV8Program, pooled: EmpiricalHazard, now: float) -> tuple[float, float]:
    if program.acting_since is None:
        return 0.0, 0.0
    elapsed = max(0.0, now - program.acting_since)
    hazard = program.hazard if program.turns_observed >= 2 else pooled
    rate = hazard.rate(elapsed, live_exposure_s=elapsed if program.open_tool_gap else 0.0)
    tokens = program.last_tokens
    saving = max(0.0, quadratic_prefill_cost(tokens) - 2e-6 * tokens)
    return program.maturity * rate, -math.expm1(-5 * rate) * saving / max(1, tokens)


WAITING_SCORE_AGE_S = 45.0
WAITING_SCORE_AGE_SLOPE = 0.02


def waiting_score(tokens: int, device: int, host: int, maturity: float, wait_s: float) -> float:
    covers = device + host
    cost = 2e-6 * host + quadratic_prefill_cost(tokens) - quadratic_prefill_cost(covers)
    return maturity * (1.0 + 0.6 * covers / max(1, tokens)) / (0.25 + cost) + WAITING_SCORE_AGE_SLOPE * max(
        0.0, wait_s - WAITING_SCORE_AGE_S
    )


def horizon_pages(fill: int, output: int, frontier: int, lookahead: int, maximum: int, page: int) -> int:
    return (min(maximum, max(fill + output, frontier) + lookahead) + page - 1) // page


def page_deficit(free: int, demand: int, repins: int, hot: int, overlap: int, watermark: int) -> int:
    assert min(free, demand, repins, hot, overlap, watermark) >= 0 and overlap <= min(hot, repins)
    return demand + repins + hot - overlap + watermark - free


def tail_preference(config: CleanJointConfig, wait_s: float, tokens: int, capacity: int) -> int:
    if wait_s >= config.swap_wait_s:
        return 0
    if wait_s >= config.direct_fit_wait_s and tokens >= config.large_fraction * capacity:
        return 1
    return 2


@dataclass(frozen=True, slots=True)
class DrainWitness:
    child: str
    blockers: frozenset[str]

    def retire(self, residents: set[str]) -> DrainWitness:
        return DrainWitness(self.child, self.blockers & residents)
