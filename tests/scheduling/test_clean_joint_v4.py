# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

import json
import math
import time
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import Mock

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
from agentinfer.scheduling.clean_joint.config import CleanJointConfig
from agentinfer.scheduling.clean_joint.core import (
    CleanJointProgram,
    CleanJointStrategy,
    EmpiricalHazard,
    EmpiricalOutputReserve,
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

    page_size = 16

    def __init__(self, hbm, dram):
        self.observation = BackendObservation(True, hbm, dram)
        self.tree = SimpleNamespace(placement=MoriProgramRegistry(), forced_cold_programs=set())
        self.committed = []

    def observe_backend(self):
        return self.observation

    def admission_tokens(self, request, *, output_cap=None):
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

    def request(self, name, tokens, *, max_tokens=1):
        attempt = f"{name}-{len(self.attempts)}"
        self.attempts[attempt] = tokens
        request = SimpleNamespace(
            request_id=attempt,
            num_prompt_tokens=tokens,
            num_output_tokens=0,
            max_tokens=max_tokens,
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

    def finish(self, attempt, output_tokens=0):
        self.first_step(attempt)
        tokens = self.attempts[attempt]
        self.host.finish(attempt, None if output_tokens is None else tokens + output_tokens, tokens, 0)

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


@pytest.fixture
def mori_native_abi():
    output = pytest.importorskip("vllm.v1.core.sched.output")
    if not hasattr(output, "KVConnectorBlockState"):
        pytest.skip("MORI engine tests require the native KVConnectorBlockState ABI")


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
    assert acting_hold_ttl(32 * K, 1, 1 / 3.5) == pytest.approx(1)
    assert acting_hold_ttl(32 * K, 2, 1 / 3.5) == pytest.approx(3)
    assert acting_hold_ttl(32 * K, 3, 1) > acting_hold_ttl(32 * K, 3, 0.01)
    assert acting_hold_ttl(64 * K, 3, 0.5) > acting_hold_ttl(8 * K, 3, 0.5)
    assert acting_hold_ttl(1, 2, 0) == 1.5
    assert acting_hold_ttl(128 * K, 2, 10) == 5
    assert acting_hold_ttl(1, 1, 0) == 0.5
    assert acting_hold_ttl(128 * K, 1, 10) == 1.5


def test_empirical_output_reserve_uses_bounded_history_and_page_alignment():
    reserve = EmpiricalOutputReserve()
    assert reserve.reserve_tokens() == 1024
    assert reserve.reserve_tokens(page_size=48) == 1056
    for tokens in [110] * 12 + [472] * 2 + [670]:
        reserve.observe(tokens)
    assert reserve.reserve_tokens() == 1024
    reserve.observe(1022)
    assert reserve.reserve_tokens() == 1280

    for tokens in [110] * 112 + [472] * 8 + [670] * 7 + [1022]:
        reserve.observe(tokens)
    assert reserve.reserve_tokens() == 896
    assert reserve.reserve_tokens(page_size=256) == 1024

    for _ in range(128):
        reserve.observe(4000)
    assert reserve.reserve_tokens() == 4096
    for _ in range(128):
        reserve.observe(0)
    assert reserve.reserve_tokens() == 512


@pytest.mark.usefixtures("mori_native_abi")
def test_reported_completions_train_reserve_before_the_next_cache_admission(session, monkeypatch):
    from agentinfer.agentcache.mori.program_cache import HiRadixProgramCache

    run = session()
    cache = HiRadixProgramCache(SimpleNamespace(page_size=16))
    monkeypatch.setattr(run.cache, "admission_tokens", cache.admission_tokens)
    assert run.host.clean_joint_output_reserve() == 1024
    cancelled = run.request("cancelled", 2 * K, max_tokens=8192)
    run.host.cancel(cancelled)
    run.finish(run.request("incomplete", 2 * K), output_tokens=None)
    for _ in range(15):
        run.finish(run.request("train", 2 * K, max_tokens=8192), output_tokens=670)

    pending = run.request("pending", 2 * K, max_tokens=8192)
    assert run.host.clean_joint_output_reserve() == 1024
    assert run.program("pending").requests[pending] == (2 * K, 2 * K + 1024 + 16)
    run.finish(pending, output_tokens=670)
    assert run.host.clean_joint_output_reserve() == 896

    next_attempt = run.request("next", 2 * K, max_tokens=8192)
    assert run.program("next").requests[next_attempt] == (2 * K, 2 * K + 896 + 16)
    assert cache.admission_tokens(run.native[-1]) == (2 * K, 2 * K + 4096 + 16)
    assert run.state.future_oracle_reads == 0


@pytest.mark.parametrize("mode", ["clean_joint", "mori", "native"])
@pytest.mark.usefixtures("mori_native_abi")
def test_native_scheduler_reserve_covers_all_prefill_capacity_charges(session, mode):
    from agentinfer.agentcache.mori.scheduler import _MAX_NEW_TOKENS, MoriScheduler, prefill_output_reserve

    run = session()
    for _ in range(16):
        run.finish(run.request("train", 2 * K), output_tokens=670)
    scheduler = MoriScheduler.__new__(MoriScheduler)
    if mode == "clean_joint":
        scheduler.program_admission = run.host
    elif mode == "mori":
        scheduler.program_admission = MoriProgramAdmissionController.from_settings(
            run.cache, {"strategy": "mori"}, "cpu"
        )
    tree = SimpleNamespace(page_size=16, waits_for_load=lambda device, host: False)
    scheduler.kv_cache_manager = SimpleNamespace(
        hiradix=tree, block_pool=SimpleNamespace(get_num_free_blocks=lambda: 96)
    )
    scheduler.max_num_active_reqs = 8
    scheduler.max_num_scheduled_tokens = 4096
    scheduler.scheduler_config = SimpleNamespace(enable_chunked_prefill=True, max_num_batched_tokens=4096)
    scheduler.lora_config = None
    scheduler.new_token_ratio = 1

    def request(request_id, max_tokens):
        return SimpleNamespace(
            request_id=request_id,
            num_tokens=32,
            num_computed_tokens=16,
            num_output_tokens=0,
            max_tokens=max_tokens,
            block_hashes=[],
            sampling_params=None,
        )

    big, small = request("big", 8192), request("small", 1)
    assert prefill_output_reserve(big) == _MAX_NEW_TOKENS == 4096
    adaptive = mode == "clean_joint"
    for chunked, decode in [([big], []), ([], [big])]:
        batch = scheduler._prefer_prefill(chunked, decode, [small], [], ranked=[small])
        assert batch.waiting == ([small] if adaptive else [])
    batch = scheduler._prefer_prefill([], [], [big, small], [], ranked=[big, small])
    assert batch.waiting == ([big, small] if adaptive else [])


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
    ttl = 0.75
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
    for index in range(3):
        run.request(f"running-{index}", 16 * K)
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


def test_dram_retains_stale_68k_mature_lead_over_recent_15k_subagent(session):
    run = session(96 * K, 83 * K)
    run.train("lead", 68 * K, turns=15)
    run.request("place-lead", 64 * K)
    assert run.host.release("place-lead")
    run.clock.advance(115)
    run.train("subagent", 15 * K, turns=1)
    run.request("place-subagent", 92 * K)
    assert run.host.release("place-subagent")
    assert run.state.warm == {run.ref("lead"): 68 * K, run.ref("subagent"): 15 * K}

    run.clock.advance(5)
    lead, subagent = run.program("lead"), run.program("subagent")
    assert (lead.turns_observed, lead.elapsed(run.clock())) == (15, 120)
    assert (subagent.turns_observed, subagent.elapsed(run.clock())) == (1, 5)
    strategy = run.host.runtime.strategy
    factors = run.host.runtime.strategy_factors
    lead_score = strategy._victim_key(factors, run.ref("lead"), run.clock(), dram=True)[0]
    subagent_score = strategy._victim_key(factors, run.ref("subagent"), run.clock(), dram=True)[0]
    assert lead_score == pytest.approx((1 + math.log(16)) * (1e-6 + 1e-10 * 68 * K) * (2 / 3))
    assert subagent_score == pytest.approx((1 + math.log(2)) * (1e-6 + 1e-10 * 15 * K) * (25 / 26))
    assert lead_score > subagent_score

    run.train("hbm-victim", 15 * K, turns=1)
    run.request("ready", 92 * K)
    assert run.last_plan() == [
        ("subagent", ProgramPlacement.INACTIVE),
        ("hbm-victim", ProgramPlacement.ASYNC),
        ("ready", ProgramPlacement.INTERACTIVE),
    ]
    assert run.placements()["lead"] == CacheClass.IDLE
    assert run.state.dram_tokens == 83 * K


def test_dram_fallback_evicts_lower_value_ready_entries_once_and_keeps_protected_entries():
    components = build_clean_joint_strategy()
    strategy, factors = components.strategy, components.initial_factors
    state = factors.global_factors
    candidate, holder, parked = (ProgramRef(name, 1) for name in ("candidate", "holder", "parked"))
    subagents = [ProgramRef(f"subagent-{index}", 1) for index in range(6)]
    lead, second, third = (ProgramRef(name, 1) for name in ("lead", "second", "third"))
    state.drain_holder = holder
    for ref in reversed([candidate, holder, *subagents]):
        state.warm[ref] = 15 * K
        state.ready[ref] = None
        factors.set_program_factors(ref, CleanJointProgram(tokens=15 * K, turns_observed=int(ref in subagents)))
    state.warm[parked] = 10 * K
    factors.set_program_factors(parked, CleanJointProgram(tokens=10 * K, turns_observed=15))
    state.dram_tokens = sum(state.warm.values())
    for ref, tokens in ((lead, 70 * K), (second, 29 * K), (third, 40 * K)):
        state.charge_hbm(ref, tokens)
        factors.set_program_factors(ref, CleanJointProgram(tokens=tokens, turns_observed=15))
    snapshot = SchedulingSnapshot(10, "cpu", state.hbm_tokens, (), (), total_dram_kv_tokens=state.dram_tokens)

    plan = strategy._demotions(snapshot, factors, candidate, [lead, second, third], 10)

    assert [(op.program, op.placement) for op in plan] == [
        (parked, ProgramPlacement.INACTIVE),
        *((ref, ProgramPlacement.INACTIVE) for ref in subagents[:3]),
        (lead, ProgramPlacement.ASYNC),
        *((ref, ProgramPlacement.INACTIVE) for ref in subagents[3:5]),
        (second, ProgramPlacement.ASYNC),
        (third, ProgramPlacement.INACTIVE),
    ]


def test_dram_fallback_preserves_higher_value_ready_lead():
    components = build_clean_joint_strategy()
    factors = components.initial_factors
    state = factors.global_factors
    lead = ProgramRef("lead", 1)
    victim = ProgramRef("victim", 1)
    state.warm[lead] = state.dram_tokens = 70 * K
    state.ready[lead] = None
    state.charge_hbm(victim, 12 * K)
    factors.set_program_factors(lead, CleanJointProgram(tokens=70 * K, turns_observed=15))
    factors.set_program_factors(victim, CleanJointProgram(tokens=12 * K, turns_observed=1))
    snapshot = SchedulingSnapshot(10, "cpu", state.hbm_tokens, (), (), total_dram_kv_tokens=state.dram_tokens)

    plan = components.strategy._demotions(snapshot, factors, None, [victim], 10)

    assert [(op.program, op.placement) for op in plan] == [(victim, ProgramPlacement.INACTIVE)]


@pytest.mark.parametrize(
    ("reasoning", "turns", "expected_hold_s"),
    [
        (0, 3, 0),
        (1, 1, 0.1 * math.sqrt(48 / 32)),
        (1, 3, 0.25),
        (2, 1, 0.25 * math.sqrt(48 / 32)),
        (2, 3, 0.75),
        (3, 3, None),
    ],
)
def test_acting_hold_couples_to_reasoning_concurrency(session, reasoning, turns, expected_hold_s):
    run = session()
    run.train("lead", 48 * K, turns=turns)
    for index in range(reasoning):
        run.request(f"running-{index}", 12 * K)
    run.request("ready", 64 * K if reasoning < 3 else 48 * K)
    if expected_hold_s != 0:
        assert run.state.active_reasoning == reasoning
        assert run.ref("ready") not in run.state.active
        lead = run.program("lead")
        deadline = lead.acting_since + (lead.hold_s if expected_hold_s is None else expected_hold_s)
        run.clock.now = math.nextafter(deadline, 0)
        run.host.tick()
        assert run.ref("lead") in run.state.acting
        assert run.ref("ready") not in run.state.active
        run.clock.now = deadline
        run.host.tick()
    assert run.ref("lead") in run.state.warm
    assert run.ref("ready") in run.state.active
    assert run.state.active_reasoning == reasoning + 1


@pytest.mark.parametrize(
    ("dram", "reasoning", "hold_fraction"),
    [
        ("free", 2, None),
        ("warm-return", 2, None),
        ("cold-return", 0, 0),
        ("cold-return", 1, 0.5),
        ("cold-return", 2, 1),
    ],
)
def test_acting_hold_accounts_for_candidate_dram_headroom(session, dram, reasoning, hold_fraction):
    hbm = (48 + 12 * reasoning) * K
    run = session(hbm, 48 * K)
    candidate = "parked" if dram == "warm-return" else "new"
    if dram != "free":
        run.train("parked", 48 * K, turns=1)
        run.request("place-parked", hbm)
        assert run.host.release("place-parked")
        assert run.state.warm == {run.ref("parked"): 48 * K}

    run.train("lead", 48 * K)
    for index in range(reasoning):
        run.request(f"running-{index}", 12 * K)
    assert run.state.active_reasoning == reasoning
    queued = run.request(candidate, 48 * K)
    if hold_fraction != 0:
        lead = run.program("lead")
        hold_s = 0.75 if hold_fraction is None else hold_fraction * lead.hold_s
        assert lead.hold_s > 0.75
        deadline = lead.acting_since + hold_s
        run.clock.now = math.nextafter(deadline, 0)
        run.host.tick()
        assert run.ref("lead") in run.state.acting
        assert run.ref(candidate) in run.state.ready
        run.clock.now = deadline
        run.host.tick()

    assert run.native[-1].request_id == queued
    assert run.state.warm == {run.ref("lead"): 48 * K}
    expected_plan = [("lead", ProgramPlacement.ASYNC), (candidate, ProgramPlacement.INTERACTIVE)]
    if dram == "cold-return":
        expected_plan.insert(0, ("parked", ProgramPlacement.INACTIVE))
    assert run.last_plan() == expected_plan
    assert run.state.future_oracle_reads == 0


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


def test_large_holder_marks_young_turn_and_protects_backfill(session):
    run = session(122 * K)
    assert run.host.runtime.strategy.config == CleanJointConfig(
        large_fraction=0.36, large_wait_s=90.0, starvation_wait_s=180.0, cooldown_s=40.0
    )
    run.train("a-mature", 66 * K)
    run.request("a-mature", 66 * K)
    victim = run.request("z-young", 32 * K)
    holder = run.request("holder", 44 * K)
    run.clock.advance(89.75)
    run.host.tick()
    assert run.state.drain_holders == 0

    run.clock.advance(0.25)
    run.host.tick()
    assert run.state.drain_holder == run.ref("holder")
    assert run.state.drain_marked == {run.ref("z-young")}
    assert run.host.runtime.registry.get(run.ref("z-young")).marked_for_pause

    # 24K is free, but only 12K is left after accounting for the holder.
    boundary = run.request("boundary", 12 * K)
    backfill = run.request("backfill", 8 * K)
    assert run.native[-1].request_id == backfill
    assert {boundary, holder}.isdisjoint(request.request_id for request in run.native)
    assert run.state.drain_marked == {run.ref("z-young")}

    run.finish(victim)
    assert run.native[-1].request_id == holder
    assert run.last_plan() == [("z-young", ProgramPlacement.ASYNC), ("holder", ProgramPlacement.INTERACTIVE)]
    assert run.state.drain_holder == run.ref("holder")
    assert run.state.holder_dispatched
    assert not run.state.drain_marked
    run.first_step(holder)
    assert run.state.drain_holder is None
    assert run.state.drain_holders == 1
    assert run.state.future_oracle_reads == 0


def test_mature_holder_native_first_step_starts_a_full_cooldown(session):
    run = session(120 * K, 192 * K)
    run.train("mature", 64 * K)
    blocking = run.request("blocking", 96 * K)
    run.request("infeasible", 121 * K)
    run.request("older", 60 * K)
    run.clock.advance(4)
    holder = run.request("mature", 64 * K)

    run.clock.advance(90)
    run.host.tick()
    assert run.state.drain_holder == run.ref("mature")
    run.clock.advance(2)
    run.finish(blocking)
    assert run.native[-1].request_id == holder
    assert run.state.drain_holder == run.ref("mature")
    assert run.state.holder_dispatched
    run.clock.advance(16)
    run.host.tick()
    assert run.state.drain_holders == 1
    assert not run.state.drain_marked
    run.first_step(holder)
    assert run.state.drain_holder is None
    assert not run.state.holder_dispatched
    assert run.state.cooldown_until == run.clock() + 40
    assert run.state.drain_holders == 1

    run.clock.advance(39.75)
    run.host.tick()
    assert run.state.drain_holders == 1
    assert not run.state.drain_marked
    run.clock.advance(0.25)
    run.host.tick()
    assert run.state.drain_holders == 2
    assert run.state.drain_holder == run.ref("older")
    assert run.state.drain_marked == {run.ref("mature")}
    assert run.state.future_oracle_reads == 0


@pytest.mark.parametrize("holder_k", [32, 43])
def test_starvation_backstop_resumes_holder_by_forcing_acting_demotion(session, monkeypatch, holder_k):
    run = session(120 * K)
    victim = run.request("victim", 60 * K)
    run.request("running", 60 * K)
    holder = run.request("holder", holder_k * K)
    run.clock.advance(90)
    run.host.tick()
    assert run.state.drain_holders == 0
    run.clock.advance(89.875)
    run.finish(victim)
    assert run.native[-1].request_id != holder
    assert run.state.drain_holders == 0

    strategy = run.host.runtime.strategy
    acting_plan = Mock(wraps=strategy._acting_plan)
    monkeypatch.setattr(strategy, "_acting_plan", acting_plan)
    run.clock.advance(0.125)
    run.host.tick()
    assert [call.kwargs["force"] for call in acting_plan.call_args_list] == [False, True]
    assert run.native[-1].request_id == holder
    assert run.last_plan() == [("victim", ProgramPlacement.ASYNC), ("holder", ProgramPlacement.INTERACTIVE)]
    assert run.state.drain_holders == 1
    assert not run.state.drain_marked


def test_large_drain_uses_expired_acting_victim_and_preserves_fresh_hold(session, monkeypatch):
    run = session(120 * K)
    run.request("running-first", 20 * K)
    run.request("running-second", 20 * K)
    expired = run.request("expired", 48 * K)
    fresh = run.request("fresh", 32 * K)
    holder = run.request("holder", 48 * K)

    run.clock.advance(89.625)
    run.finish(expired)
    run.clock.advance(0.25)
    run.finish(fresh)
    run.clock.advance(0.125)

    strategy = run.host.runtime.strategy
    acting_plan = Mock(wraps=strategy._acting_plan)
    monkeypatch.setattr(strategy, "_acting_plan", acting_plan)
    run.host.tick()

    assert [call.kwargs["force"] for call in acting_plan.call_args_list] == [False]
    assert run.native[-1].request_id == holder
    assert run.state.drain_holders == 1
    assert run.ref("fresh") in run.state.acting
    assert run.last_plan() == [("expired", ProgramPlacement.ASYNC), ("holder", ProgramPlacement.INTERACTIVE)]


def test_cancelled_holder_clears_outstanding_victim_marks(session):
    run = session(120 * K)
    victim = run.request("victim", 100 * K)
    holder = run.request("holder", 60 * K)
    run.clock.advance(90)
    run.host.tick()
    assert run.state.drain_marked == {run.ref("victim")}

    run.host.cancel(holder)
    run.host.tick()
    assert run.state.drain_holder is None
    assert not run.state.drain_marked
    assert not run.host.runtime.registry.get(run.ref("victim")).marked_for_pause
    run.finish(victim)
    assert run.placements()["victim"] == CacheClass.BUSY


def test_agentx_like_low_pressure_never_starts_a_drain(session):
    run = session(122 * K)
    for turn in range(4):
        for start in (0, 32):
            attempts = [run.request(f"session-{index}", (2 + turn // 2) * K) for index in range(start, start + 32)]
            for _ in range(4):
                run.clock.advance(5)
                run.host.tick()
            assert {request.request_id for request in run.native[-32:]} == set(attempts)
            for attempt in attempts:
                run.finish(attempt)
    assert run.state.drain_holders == 0
    assert run.state.future_oracle_reads == 0


def test_dram_warm_promotion_charges_linear_restore_and_suffix_prefill():
    warm = CleanJointProgram(turns_observed=2, tokens=50 * K, prompt_tokens=85 * K)
    small = CleanJointProgram(prompt_tokens=2 * K)
    score = CleanJointStrategy._promote_score
    expected = warm.maturity * 1.6 / (0.25 + 2e-6 * 50 * K + quadratic_prefill_cost(35 * K))
    assert score(warm, True, 0) == pytest.approx(expected)
    assert score(warm, True, 0) > score(small, False, 0) > score(warm, False, 0)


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
    trace = tmp_path / "v4-policy.jsonl"
    monkeypatch.setenv(TRACE_ENV, str(trace))
    monkeypatch.setenv(TRACE_VERSION_ENV, "2")
    run = session(64 * K, 8 * K)
    run.train("warm", 8 * K, turns=1)
    run.request("fill", 60 * K)
    assert run.host.release("fill")
    run.train("hbm", 8 * K, turns=1)
    before = run.placements()
    mark = run.cache.tree.placement.mark

    def reject_promotion(ref, placement):
        if ref.program_id == "ready":
            raise RuntimeError("injected failure after both victim marks")
        mark(ref, placement)

    monkeypatch.setattr(run.cache.tree.placement, "mark", reject_promotion)
    ready = run.request("ready", 60 * K)
    assert run.placements() == before
    assert run.state.hbm_tokens == 8 * K and run.state.dram_tokens == 8 * K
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


def test_native_hiradix_consumes_v4_placement_on_cpu_pools(session):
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
    assert tree.placement.type_for_id(run.ref("first")) is CacheClass.INACTIVE
    assert tree.placement.type_for_id(run.ref("second")) is CacheClass.IDLE
    assert run.ref("first") in tree.forced_cold_programs
    assert {block_id for group in tree.host.plan(1, include_uncached=False) for block_id in group} == {
        block.block_id for block in host_copies
    }
