# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

import json
import math
import time
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from agentinfer.agentcache.mori.admission import BackendObservation, MoriProgramAdmissionController
from agentinfer.agentcache.mori.ipc import (
    ATTEMPT_ARG,
    CHILD_COUNT_ARG,
    CONTEXT_CHARS_ARG,
    PREFIX_ARG,
    PROGRAM_ARG,
    TRACE_CLIENT_ARG,
)
from agentinfer.agentcache.mori.policy_trace import TRACE_ENV, TRACE_VERSION_ENV
from agentinfer.agentcache.mori.programs import CacheClass, MoriProgramRegistry
from agentinfer.agentcache.mori.timer import MoriTimer
from agentinfer.scheduling.clean_joint.core import (
    CleanJointProgram,
    CleanJointStrategy,
    EmpiricalHazard,
    acting_hold_ttl,
    build_clean_joint_strategy,
    quadratic_prefill_cost,
)
from agentinfer.scheduling.domain import ProgramRef, ProgramState
from agentinfer.scheduling.snapshot import SchedulingSnapshot
from agentinfer.scheduling.strategy import SchedulingStrategy
from agentinfer.scheduling.transitions import ProgramPlacement
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu")
K = 1024


@dataclass
class Clock:
    now: float = 10.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class Cache:
    """CPU host with the production exact-generation placement transaction."""

    def __init__(self, hbm, dram):
        self.observation = BackendObservation(True, hbm, dram)
        self.tree = SimpleNamespace(placement=MoriProgramRegistry(), forced_cold_programs=set())
        self.committed = []

    def observe_backend(self):
        return self.observation

    def admission_tokens(self, request):
        return request.num_prompt_tokens, request.num_prompt_tokens

    def apply_program_ops_atomic(self, operations):
        self.tree.placement.mark_atomic(tuple((op.program, op.placement.value) for op in operations))
        for op in operations:
            if op.force_cold:
                self.tree.forced_cold_programs.add(op.program)
            else:
                self.tree.forced_cold_programs.discard(op.program)
        self.committed.append(operations)

    def apply_program_ops(self, operations):
        for op in operations:
            assert op.placement is None
            self.tree.placement.release(op.program)
            self.tree.forced_cold_programs.discard(op.program)


class Session:
    def __init__(self, clock, hbm, dram, *, cache=None):
        self.clock = clock
        self.cache = cache if cache is not None else Cache(hbm, dram)
        self.host = MoriProgramAdmissionController.from_settings(
            self.cache, {"strategy": "clean_joint", "mori": {"interval_seconds": 5}}, "cpu"
        )
        self.cache.tree.placement.current_ref = self.host.runtime.registry.current_ref
        self.native = []
        self.attempts = {}

    @property
    def state(self):
        return self.host.runtime.strategy_factors.global_factors

    def ref(self, name):
        return self.host.runtime.registry.current_ref(name)

    def program(self, name):
        return self.host.runtime.strategy_factors.for_program(self.ref(name))

    def request(self, name, tokens):
        attempt = f"{name}-{len(self.attempts)}"
        self.attempts[attempt] = tokens
        request = SimpleNamespace(
            request_id=attempt,
            num_prompt_tokens=tokens,
            num_output_tokens=0,
            max_tokens=1,
            sampling_params=SimpleNamespace(
                extra_args={
                    ATTEMPT_ARG: attempt,
                    PROGRAM_ARG: name,
                    CONTEXT_CHARS_ARG: tokens * 3,
                    PREFIX_ARG: "prefix",
                    CHILD_COUNT_ARG: 1,
                    TRACE_CLIENT_ARG: f"client-{attempt}",
                }
            ),
        )
        self.host.add_request(request, self.native.append)
        return attempt

    def first_step(self, attempt):
        request = next(request for request in self.native if request.request_id == attempt)
        self.host.native_first_step(request)

    def finish(self, attempt):
        self.first_step(attempt)
        tokens = self.attempts[attempt]
        self.host.finish(attempt, tokens, tokens, 0)

    def train(self, name, tokens, *, turns=3, gap_s=1.0):
        for turn in range(turns):
            if turn:
                self.clock.advance(gap_s)
            self.finish(self.request(name, tokens))

    def placements(self):
        return {row["program_id"]: row["class"] for row in self.cache.tree.placement.placements()}

    def last_plan(self):
        return [(op.program.program_id, op.placement) for op in self.cache.committed[-1]]


@pytest.fixture
def session(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(time, "monotonic", clock)
    monkeypatch.delenv(TRACE_ENV, raising=False)

    def create(hbm=96 * K, dram=96 * K, *, cache=None):
        return Session(clock, hbm, dram, cache=cache)

    return create


def test_online_hazard_distinguishes_seconds_and_censored_exposure():
    short, long = EmpiricalHazard(), EmpiricalHazard()
    for _ in range(2):
        short.observe(1)
        long.observe(100)
    assert short.rate(0) == pytest.approx(100 * long.rate(0))
    assert short.rate(1) == pytest.approx(100 * long.rate(100))
    assert short.rate(100) < long.rate(100)
    assert short.rate(1, live_exposure_s=1) < short.rate(1)
    old_rate = short.rate(0)
    short.observe(10, returned=False)
    assert short.rate(0) < old_rate


def test_ttl_default_bounds_and_scale_awareness():
    assert acting_hold_ttl(32 * K, 2, 1 / 3.5) == pytest.approx(3.5)
    assert acting_hold_ttl(32 * K, 3, 1) > acting_hold_ttl(32 * K, 3, 0.01)
    assert acting_hold_ttl(64 * K, 3, 0.5) > acting_hold_ttl(8 * K, 3, 0.5)
    assert acting_hold_ttl(1, 2, 0) == 2
    assert acting_hold_ttl(128 * K, 2, 10) == 6
    assert acting_hold_ttl(1, 1, 0) == 0.75
    assert acting_hold_ttl(128 * K, 1, 10) == 1.5


def test_actual_host_timer_checks_first_quarter_second_after_expiry(session, monkeypatch):
    run = session()
    run.train("lead", 32 * K)
    run.request("first-running", 16 * K)
    run.request("second-running", 16 * K)
    queued = run.request("queued", 48 * K)
    assert queued not in [request.request_id for request in run.native]
    assert type(run.host.runtime.strategy).__bases__ == (SchedulingStrategy,)

    # Drive the real owner-thread timer without starting any worker threads.
    wake_delays = []
    monkeypatch.setattr(MoriTimer, "_arm", lambda self, absolute: wake_delays.append(absolute - run.clock()))
    timer = MoriTimer(run.host, lambda: None)
    timer.start()
    ttl = run.program("lead").hold_s
    expires_at = run.clock() + ttl
    for _ in range(math.ceil(ttl / 0.25)):
        run.clock.advance(wake_delays[-1])
        timer.on_deadline()
        if run.clock() < expires_at:
            assert run.placements()["lead"] == CacheClass.BUSY
    assert wake_delays == pytest.approx([0.25] * len(wake_delays))
    assert 0 <= run.clock() - expires_at < 0.25
    assert run.last_plan() == [("lead", ProgramPlacement.ASYNC), ("queued", ProgramPlacement.INTERACTIVE)]


def test_short_to_long_regime_shift_evicts_on_the_first_expired_gap(session):
    run = session()
    run.train("lead", 32 * K, turns=3, gap_s=1)
    run.request("one", 16 * K)
    run.request("two", 16 * K)
    run.request("queued", 48 * K)
    program = run.program("lead")
    deadline = program.acting_since + program.hold_s
    run.clock.now = math.nextafter(deadline, 0)
    run.host.tick()
    assert run.ref("lead") in run.state.active
    run.clock.now = deadline
    run.host.tick()
    assert run.ref("lead") in run.state.warm
    assert run.ref("queued") in run.state.active
    assert program.turns_observed == 3
    assert program.hazard.rate(0) == pytest.approx(1)
    assert run.state.future_oracle_reads == 0


def test_hbm_evicts_immature_program_before_mature_one(session):
    run = session(64 * K)
    run.train("lead", 32 * K)
    run.train("subagent", 16 * K, turns=1)
    run.request("ready", 32 * K)
    assert run.last_plan() == [("subagent", ProgramPlacement.ASYNC), ("ready", ProgramPlacement.INTERACTIVE)]
    assert run.placements()["lead"] == CacheClass.BUSY


def test_dram_quadratic_eviction_protects_64k_chain_from_16k_subagent(session):
    run = session(96 * K, 80 * K)
    run.train("lead", 64 * K)
    run.request("place-lead", 64 * K)
    assert run.host.release("place-lead")
    run.train("subagent", 16 * K, turns=1)
    run.request("place-subagent", 92 * K)
    assert run.host.release("place-subagent")
    assert run.state.warm == {run.ref("lead"): 64 * K, run.ref("subagent"): 16 * K}

    run.clock.advance(60)
    run.train("hbm-victim", 16 * K, turns=1)
    run.request("ready", 92 * K)
    assert run.last_plan() == [
        ("subagent", ProgramPlacement.INACTIVE),
        ("hbm-victim", ProgramPlacement.ASYNC),
        ("ready", ProgramPlacement.INTERACTIVE),
    ]
    assert run.placements()["lead"] == CacheClass.IDLE
    assert run.state.dram_tokens == 80 * K


@pytest.mark.parametrize("reasoning", [0, 1, 2])
def test_utilization_overrides(session, reasoning):
    run = session()
    run.train("lead", 48 * K)
    for index in range(reasoning):
        run.request(f"running-{index}", 16 * K)
    run.request("ready", 64 * K)
    assert (run.ref("ready") in run.state.active) == (reasoning == 0)
    if reasoning:
        program = run.program("lead")
        run.clock.now = program.acting_since + 0.5 * program.hold_s
        run.host.tick()
        assert (run.ref("ready") in run.state.active) == (reasoning == 1)
        if reasoning == 2:
            assert run.ref("lead") in run.state.active


def test_low_pressure_path_neither_scans_victims_nor_demotes(session, monkeypatch):
    run = session()
    run.train("lead", 32 * K)
    run.clock.advance(60)

    def fail(*args):
        pytest.fail("free-fit admission or an empty queue scanned the victim set")

    monkeypatch.setattr(run.host.runtime.strategy, "eligible_acting", fail)
    run.host.tick()
    ready = run.request("ready", 64 * K)
    assert run.native[-1].request_id == ready
    assert run.last_plan() == [("ready", ProgramPlacement.INTERACTIVE)]
    assert run.placements()["lead"] == CacheClass.BUSY


def test_work_density_ranks_ready_warm_return_before_cold_and_ages_mildly(session):
    run = session(96 * K, 64 * K)
    run.train("lead", 64 * K)
    blocking = run.request("blocking", 96 * K)
    cold = run.request("fresh", 8 * K)
    warm = run.request("lead", 64 * K)
    assert list(run.state.ready) == [run.ref("fresh"), run.ref("lead")]
    run.finish(blocking)
    assert [request.request_id for request in run.native[-2:]] == [warm, cold]
    assert run.cache.committed[-2][-1].program == run.ref("lead")
    assert run.cache.committed[-2][0].placement is ProgramPlacement.INACTIVE
    assert run.state.active_reasoning == 2

    score = run.host.runtime.strategy._promote_score
    program = run.program("fresh")
    assert score(program, False, program.queued_since + 179) == score(program, False, program.queued_since + 180)
    assert score(program, False, program.queued_since + 190) - score(
        program, False, program.queued_since
    ) == pytest.approx(0.05)


@pytest.mark.parametrize("extra_victims", [0, 10])
def test_acting_plan_prefers_a_whole_set_that_fits_dram(extra_victims, monkeypatch):
    components = build_clean_joint_strategy()
    strategy, factors = components.strategy, components.initial_factors
    state = factors.global_factors
    oversized = ProgramRef("oversized", 0)
    fitting = [ProgramRef("first", 0), ProgramRef("second", 0)]
    sizes = {oversized: 70, fitting[0]: 26, fitting[1]: 24}
    losses = {oversized: 1.0, fitting[0]: 2.0, fitting[1]: 2.0}
    for index in range(extra_victims):
        ref = ProgramRef(f"extra-{index}", 0)
        sizes[ref] = 2
        losses[ref] = 100.0
    for ref, size in sizes.items():
        factors.set_program_factors(ref, CleanJointProgram(tokens=size, acting_since=0))
        state.charge_hbm(ref, size)
        state.acting.add(ref)
    monkeypatch.setattr(strategy, "_hbm_offload_loss", lambda factors, ref, now: losses[ref])

    assert strategy._acting_plan(factors, 0, 50, dram_room=50) == fitting
    assert strategy._acting_plan(factors, 0, 50, dram_room=49) == [oversized]
    assert strategy._acting_plan(factors, 0, sum(sizes.values()) + 1, dram_room=50) == []


def test_warm_promotion_counts_its_released_dram_in_acting_plan(session, monkeypatch):
    run = session(96 * K, 32 * K)
    run.train("warm", 32 * K)
    run.request("fill", 96 * K)
    assert run.host.release("fill")
    run.train("oversized", 48 * K, turns=1)
    run.train("fitting", 32 * K, turns=1)
    assert run.state.dram_tokens == 32 * K

    monkeypatch.setattr(
        run.host.runtime.strategy, "_hbm_offload_loss", lambda factors, ref, now: float(ref == run.ref("fitting"))
    )
    warm = run.request("warm", 48 * K)
    assert run.native[-1].request_id == warm
    assert run.last_plan() == [("fitting", ProgramPlacement.ASYNC), ("warm", ProgramPlacement.INTERACTIVE)]
    assert run.state.dram_tokens == 32 * K
    assert run.ref("oversized") in run.state.acting


def test_exact_acting_plan_minimizes_total_loss_and_breaks_ties_by_size_then_ref(monkeypatch):
    components = build_clean_joint_strategy()
    strategy, factors = components.strategy, components.initial_factors
    state = factors.global_factors
    first, second, greedy, exact, tied = (ProgramRef(name, 0) for name in ("a", "b", "c", "d", "e"))
    losses = {first: 2.0, second: 2.0, greedy: 2.0, exact: 3.0, tied: 3.0}
    for ref, size in {first: 6, second: 6, greedy: 7, exact: 10, tied: 10}.items():
        factors.set_program_factors(ref, CleanJointProgram(tokens=size, acting_since=0))
        state.charge_hbm(ref, size)
        state.acting.add(ref)
    monkeypatch.setattr(strategy, "_hbm_offload_loss", lambda factors, ref, now: losses[ref])

    assert strategy._acting_plan(factors, 0, 10, dram_room=13) == [exact]
    assert strategy._acting_plan(factors, 0, 10, dram_room=9) == [exact]
    losses[exact] = losses[tied] = 4.0
    assert strategy._acting_plan(factors, 0, 10, dram_room=13) == [exact]
    losses[exact] = losses[tied] = 5.0
    assert strategy._acting_plan(factors, 0, 10, dram_room=13) == [first, second]


@pytest.mark.parametrize("warm_elapsed, evicts", [(0.0, False), (60.0, True)])
def test_dram_eviction_compares_the_whole_batch_with_discarding_victim(warm_elapsed, evicts):
    components = build_clean_joint_strategy()
    strategy, factors = components.strategy, components.initial_factors
    state = factors.global_factors
    now = 60.0
    warm = [ProgramRef(name, 0) for name in ("a", "b")]
    victim = ProgramRef("victim", 0)
    candidate = ProgramRef("ready", 0)
    snapshot = SchedulingSnapshot(now, "cpu", 64 * K, (), (), total_dram_kv_tokens=32 * K)

    for ref in [*warm, victim]:
        is_victim = ref == victim
        elapsed = (0.0 if evicts else 6.0) if is_victim else warm_elapsed
        program = CleanJointProgram(
            turns_observed=3, tokens=(32 if is_victim else 16) * K, acting_since=now - elapsed, open_tool_gap=True
        )
        for _ in range(2):
            program.hazard.observe(1)
        factors.set_program_factors(ref, program)
    # Either entry alone is too small to fit the victim in DRAM.
    state.warm.update(dict.fromkeys(warm, 16 * K))
    state.dram_tokens = 32 * K
    state.charge_hbm(victim, 32 * K)
    state.acting.add(victim)

    losses = [strategy._dram_evict_loss(factors, ref, now) for ref in warm]
    victim_loss = strategy._dram_evict_loss(factors, victim, now)
    assert (sum(losses) < victim_loss) == evicts
    if not evicts:
        assert max(losses) < victim_loss < sum(losses)
    plan = strategy._demotions(snapshot, factors, candidate, [victim], now)
    assert [(request.program, request.placement) for request in plan] == (
        [(warm[0], ProgramPlacement.INACTIVE), (warm[1], ProgramPlacement.INACTIVE), (victim, ProgramPlacement.ASYNC)]
        if evicts
        else [(victim, ProgramPlacement.INACTIVE)]
    )


@pytest.mark.parametrize("wait_s, tail_wins", [(59.75, False), (60.0, True)])
def test_tail_direct_fit_at_60_seconds_runs_before_smaller_ready_work(session, wait_s, tail_wins):
    run = session(100_000)
    run.request("running", 62_000)
    run.request("release", 38_000)
    large = run.request("large", 38_000)
    small = run.request("small", 12_000)
    run.clock.advance(wait_s)
    assert run.host.release("release")

    assert run.native[-1].request_id == (large if tail_wins else small)
    assert run.state.tail_direct_fits == int(tail_wins)
    assert run.state.tail_swaps == 0
    assert not run.host.runtime.registry.get(run.ref("running")).marked_for_pause
    assert run.last_plan() == [(("large" if tail_wins else "small"), ProgramPlacement.INTERACTIVE)]


def test_tail_direct_fit_selects_only_the_oldest_then_runs_normal_order(session):
    run = session(100_000)
    run.request("release", 100_000)
    oldest = run.request("oldest", 40_000)
    run.clock.advance(1)
    newer = run.request("newer", 38_000)
    small = run.request("small", 12_000)
    run.clock.advance(60)
    assert run.host.release("release")

    assert [request.request_id for request in run.native[-3:]] == [oldest, small, newer]
    assert run.state.tail_direct_fits == 1
    assert run.state.tail_swaps == 0


def test_tail_swap_at_280_seconds_forces_only_acting_victim(session):
    run = session(120 * K)
    victim = run.request("victim", 60 * K)
    run.request("running", 60 * K)
    large = run.request("large", 60 * K)
    run.clock.advance(279.75)
    run.finish(victim)
    assert run.state.tail_swaps == 0
    assert run.ref("victim") in run.state.active

    run.clock.advance(0.25)
    run.host.tick()
    assert run.native[-1].request_id == large
    assert run.last_plan() == [("victim", ProgramPlacement.ASYNC), ("large", ProgramPlacement.INTERACTIVE)]
    assert run.state.tail_direct_fits == 0
    assert run.state.tail_swaps == 1
    assert not run.host.runtime.registry.get(run.ref("running")).marked_for_pause


@pytest.mark.parametrize("reject_swap", [False, True])
def test_failed_tail_swap_leaves_free_hbm_for_normal_scheduling(session, monkeypatch, reject_swap):
    run = session(120 * K)
    run.request("running", 50 * K)
    victim = run.request("victim", 40 * K)
    run.request("release", 30 * K)
    large = run.request("large", 60 * K)
    small = run.request("small", 20 * K)

    def reject(operations):
        if any(op.program == run.ref("large") for op in operations):
            raise RuntimeError("injected tail swap rejection")
        apply(operations)

    if reject_swap:
        apply = run.cache.apply_program_ops_atomic
        monkeypatch.setattr(run.cache, "apply_program_ops_atomic", reject)
        run.clock.advance(279.75)
        run.finish(victim)
        run.clock.advance(0.25)
    else:
        run.clock.advance(280.0)
    assert run.host.release("release")

    assert run.native[-1].request_id == small
    assert large not in [request.request_id for request in run.native]
    assert run.last_plan() == [("small", ProgramPlacement.INTERACTIVE)]
    assert run.state.tail_direct_fits == run.state.tail_swaps == 0
    assert run.state.atomic_rejections == int(reject_swap)
    for name in ("running", "victim"):
        assert run.ref(name) in run.state.active
        assert not run.host.runtime.registry.get(run.ref(name)).marked_for_pause


def test_agentx_like_low_pressure_never_uses_tail_protection_or_suspends_cohorts(session):
    run = session(122 * K, 349 * K)
    for turn in range(4):
        for start in (0, 32):
            attempts = [run.request(f"session-{index}", (2 + turn // 2) * K) for index in range(start, start + 32)]
            for _ in range(4):
                run.clock.advance(5)
                run.host.tick()
            assert {request.request_id for request in run.native[-32:]} == set(attempts)
            for attempt in attempts:
                run.finish(attempt)
    assert run.state.tail_direct_fits == run.state.tail_swaps == 0
    assert run.state.cohort_admissions == 64
    assert run.state.cohort_suspensions == run.state.cohort_escapes == 0
    assert run.state.future_oracle_reads == 0


def test_v7_active_root_admits_child_while_new_root_is_gated(session):
    run = session(100 * K, 8 * K)
    run.train("parked", 60 * K, turns=1)
    run.request("sessA:lead", 20 * K)
    run.clock.advance(10)
    run.request("running", 22 * K)
    assert run.placements()["parked"] == CacheClass.INACTIVE
    assert run.state.active_reasoning == 2

    deferred = run.request("deferred", 40 * K)
    child = run.request("sessA:sub1", 16 * K)
    assert run.native[-1].request_id == child
    assert run.state.cohort_live_programs["sessA"] == {run.ref("sessA:lead"), run.ref("sessA:sub1")}
    assert run.state.cohort_active == {"parked", "sessA", "running"}
    assert run.state.cohort_admissions == 3

    # Before the 65s anti-starvation deadline, the deferred root stays gated
    # even though it fits HBM and exceeds the 60s direct-fit wait.
    run.clock.advance(64.75)
    run.host.tick()
    assert deferred not in [request.request_id for request in run.native]
    assert run.ref("deferred") in run.state.ready
    assert run.state.cohort_deadlines == 0

    # At 65s, the anti-starvation deadline admits the deferred root with grace.
    run.clock.advance(0.25)
    run.host.tick()
    assert deferred in [request.request_id for request in run.native]
    assert run.state.cohort_deadlines == 1
    assert "deferred" in run.state.cohort_active
    assert run.host.release("deferred")
    assert "deferred" not in run.state.cohort_deferred_since
    assert "deferred" not in run.state.cohort_grace


def test_v7_suspends_youngest_unprotected_root_after_working_set_growth(session):
    run = session(64 * K, 16 * K)
    run.train("older", 4 * K, turns=1)
    run.clock.advance(1)
    run.train("younger", 14 * K, turns=1)
    protected = {f"progress-{index}" for index in range(6)}
    for root in sorted(protected):
        run.clock.advance(1)
        run.train(root, 6 * K, turns=2)
    run.clock.advance(1)
    run.request("reasoning", 10 * K)
    assert run.state.cohort_active == protected | {"older", "younger", "reasoning"}

    # The child grows the working set from 64K to 85K. Suspending the
    # younger 14K root brings it down to 71K, below the 72K admit limit.
    run.clock.advance(10)
    child = run.request("progress-0:sub1", 21 * K)
    assert run.native[-1].request_id == child
    assert run.state.cohort_suspensions == 1
    assert run.state.cohort_active == protected | {"older", "reasoning"}
    assert run.state.cohort_deferred_since == {"younger": run.clock()}


def test_v7_escape_admits_ready_root_above_working_set_limit(session):
    run = session(64 * K, 16 * K)
    run.train("evicted", 32 * K, turns=1)
    run.request("running", 48 * K)
    assert run.placements()["evicted"] == CacheClass.INACTIVE
    assert run.state.active_reasoning == 1
    assert not run.state.ready

    # The evicted program still contributes 32K to the 80K working set.
    attempt = run.request("escape", 8 * K)
    assert run.native[-1].request_id == attempt
    assert run.state.cohort_active == {"evicted", "running", "escape"}
    assert run.state.cohort_admissions == 3
    assert run.state.cohort_escapes == 1
    assert run.state.cohort_suspensions == 0


def test_v7_release_cleans_cohort_only_after_final_live_program(session):
    run = session()
    run.train("sessA:lead", 8 * K, turns=1)
    first_seen = run.clock()
    run.clock.advance(1)
    run.train("sessA:sub1", 8 * K, turns=1)
    assert run.state.cohort_turns == {"sessA": 2}

    assert run.host.release("sessA:lead")
    assert run.state.cohort_live_programs == {"sessA": {run.ref("sessA:sub1")}}
    assert run.state.cohort_active == {"sessA"}
    assert run.state.cohort_first_seen == {"sessA": first_seen}
    assert run.state.cohort_turns == {"sessA": 2}

    assert run.host.release("sessA:sub1")
    assert not run.state.cohort_live_programs
    assert not run.state.cohort_active
    assert not run.state.cohort_deferred_since
    assert not run.state.cohort_first_seen
    assert not run.state.cohort_turns


def test_v4_promotion_score_charges_linear_restore_and_incremental_prefill():
    warm = CleanJointProgram(turns_observed=2, tokens=50 * K, prompt_tokens=85 * K)
    small = CleanJointProgram(prompt_tokens=2 * K)
    score = CleanJointStrategy._promote_score
    incremental_cost = quadratic_prefill_cost(85 * K) - quadratic_prefill_cost(50 * K)
    assert score(warm, True, 190) == pytest.approx(
        warm.maturity * 1.6 / (0.25 + 2e-6 * 50 * K + incremental_cost) + 0.05
    )
    assert score(small, False, 0) > score(warm, True, 0) > score(warm, False, 0)
    warm.prompt_tokens = 8 * K
    assert score(warm, True, 0) == pytest.approx(warm.maturity * 1.6 / (0.25 + 2e-6 * 8 * K))


def test_unplaceable_host_victim_cannot_stall_feasible_gpu_admission(session):
    run = session(64 * K, 0)
    run.train("too-large-for-host", 64 * K, turns=1)
    queued = run.request("ready", 32 * K)
    assert run.native[-1].request_id == queued
    assert run.last_plan() == [
        ("too-large-for-host", ProgramPlacement.INACTIVE),
        ("ready", ProgramPlacement.INTERACTIVE),
    ]
    assert run.state.active_reasoning == 1


def test_cancelled_overlapping_attempt_does_not_keep_an_infeasible_queue_charge(session):
    run = session(64 * K)
    blocked = run.request("running", 64 * K)
    feasible = run.request("queued", 32 * K)
    oversized = run.request("queued", 65 * K)
    assert run.program("queued").demand_tokens == 65 * K
    run.host.cancel(oversized)
    assert run.program("queued").demand_tokens == 32 * K
    run.finish(blocked)
    assert run.native[-1].request_id == feasible


def test_atomic_rollback_keeps_eviction_victim_and_native_queue_unchanged(session, monkeypatch, tmp_path):
    trace = tmp_path / "v6-policy.jsonl"
    monkeypatch.setenv(TRACE_ENV, str(trace))
    monkeypatch.setenv(TRACE_VERSION_ENV, "2")
    run = session(64 * K, 16 * K)
    run.train("warm", 16 * K, turns=1)
    run.request("fill", 60 * K)
    assert run.host.release("fill")
    run.clock.advance(60)
    run.train("hbm", 16 * K, turns=1)
    before = run.placements()
    mark = run.cache.tree.placement.mark

    def reject_promotion(ref, placement):
        if ref.program_id == "ready":
            raise RuntimeError("injected failure after both victim marks")
        mark(ref, placement)

    monkeypatch.setattr(run.cache.tree.placement, "mark", reject_promotion)
    ready = run.request("ready", 60 * K)
    assert run.placements() == before
    assert run.state.hbm_tokens == 16 * K and run.state.dram_tokens == 16 * K
    assert run.cache.tree.forced_cold_programs == set()
    assert run.host.runtime.request_pool.waiting_count == 1
    assert run.host.runtime.registry.get(run.ref("ready")).state is ProgramState.PAUSED
    assert ready not in [request.request_id for request in run.native]
    assert run.state.atomic_rejections == 1

    monkeypatch.setattr(run.cache.tree.placement, "mark", mark)
    run.host.tick()
    assert run.native[-1].request_id == ready
    assert run.placements()["hbm"] == CacheClass.IDLE
    assert run.placements()["warm"] == CacheClass.INACTIVE
    assert run.state.future_oracle_reads == 0

    run.host.policy_trace.summary(run.host)
    run.host.policy_trace.close()
    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    assert any(row["event"] == "atomic" and row["status"] == "rollback" and not row["residue"] for row in rows)
    assert any(row["event"] == "attempt_start" and row["client_request_id"] == f"client-{ready}" for row in rows)
    assert any(row["event"] == "native_enqueue" and row["attempt"] == ready for row in rows)
    assert rows[-2]["future_oracle_reads"] == 0


def test_native_hiradix_preserves_dram_when_discard_cost_is_equal(session):
    output = pytest.importorskip("vllm.v1.core.sched.output")
    if not hasattr(output, "KVConnectorBlockState"):
        pytest.skip("requires the native MORI connector ABI")
    from agentinfer.agentcache.mori.block_pool import MoriBlockPool
    from agentinfer.agentcache.mori.hiradix import HiRadix
    from agentinfer.agentcache.mori.program_cache import HiRadixProgramCache
    from tests.agentcache.mori.helpers import backup, insert, key

    def pool(pages):
        return MoriBlockPool(num_gpu_blocks=pages, enable_caching=True, hash_block_size=16)

    device, host = pool(11), pool(3)
    tree = HiRadix(device, host, 16)
    device.bind_hiradix_index(tree.device)
    host.bind_hiradix_index(tree.host)
    run = session(cache=HiRadixProgramCache(tree))

    first = run.request("first", 32)
    blocks = insert(tree, (1, 2), program=run.ref("first"))
    run.finish(first)
    filler = run.request("filler", 128)
    assert run.native[-1].request_id == filler
    assert tree.placement.type_for_id(run.ref("first")) is CacheClass.IDLE
    host_copies = backup(tree, blocks)
    device.evict_blocks({block.block_id for block in blocks})
    assert tree.match([key(1), key(2)], touch=False) == ([], host_copies)
    assert run.host.release("filler")

    second = run.request("second", 32)
    run.finish(second)
    final = run.request("final", 128)
    assert run.native[-1].request_id == final
    assert tree.placement.type_for_id(run.ref("first")) is CacheClass.IDLE
    assert tree.placement.type_for_id(run.ref("second")) is CacheClass.INACTIVE
    assert run.ref("second") in tree.forced_cold_programs
    assert tree.match([key(1), key(2)], touch=False) == ([], host_copies)
