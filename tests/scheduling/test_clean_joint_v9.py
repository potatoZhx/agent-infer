# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

from types import SimpleNamespace

import pytest

from agentinfer.agentcache.mori.clean_joint_v9 import quote_curve
from agentinfer.scheduling.clean_joint import CleanJointConfig
from agentinfer.scheduling.clean_joint.v8 import CleanJointV8Program
from agentinfer.scheduling.clean_joint.v9 import (
    CleanJointV9State,
    PhysicalSeconds,
    batching_gain,
    build_v9_strategy,
    deficits,
    small_cover,
)
from agentinfer.scheduling.domain import ProgramRef
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu")


def test_r6_continuous_batching_exact_step_counts():
    assert batching_gain(30, 100, 30, 0.008) == 0
    assert batching_gain(100, 100, 100, 0.008) == 0.8
    assert batching_gain(30, 100, 30, 0.008, 0.1, 0.2) == pytest.approx(0.1)


def test_r6_finite_release_100_96_and_closed_cover():
    assert deficits(100, 0, 3, 1) == (100, 96)
    assert small_cover(((4, 4), (3, 3.1), (3, 3.1)), 6) == pytest.approx(6.2)


def test_r6_quote_consumes_free_and_distinct_host_slots_once():
    rows = [(1, 3, 1, 0.1, 5.0, 0.5), (0, 3, 1, 0.1, 5.0, 1.0)]
    loss = quote_curve(rows, 1, 0.1, 0)
    now, delayed = loss(7), loss(4)
    assert now == pytest.approx(17.2)
    assert delayed == pytest.approx(2.2)
    protected = quote_curve(rows, 0, 0.1, 2)
    assert (protected(2), protected(1)) == pytest.approx((5.1, 0.1))


def test_r6_quote_curve_orders_all_three_supplies_by_cost():
    rows = [(1, 0, 0, 0.6, 3, 0), (2, 2, 1, 0.1, 1, 0.25), (0, 2, 2, 0.2, 2, 0.05), (0, 0, 1, 0, 0, 0.75)]
    for order in (rows, rows[::-1], rows[2:] + rows[:2]):
        loss = quote_curve(order, host_free=1, write=0.1, protected_host=1)
        assert [loss(n) for n in range(1, 8)] == pytest.approx([0.1, 0.2, 0.4, 0.65, 1.2, 1.8, 2.85])
        assert loss(8) == float("inf")


def test_r6_return_survival_limits_heavy_tail_updates():
    components = build_v9_strategy(CleanJointConfig(version="v9"))
    strategy, factors = components.strategy, components.initial_factors
    ref = ProgramRef("returner", 0)
    program = CleanJointV8Program(acting_since=2.0)
    factors.set_program_factors(ref, program)
    survival = factors.global_factors.survival
    previous = survival.within(1.0, 5.0)
    event = SimpleNamespace(program=ref, occurred_at_monotonic_s=830.0, field=lambda _: "child")
    strategy.on_request_arrived(factors, event)
    assert survival.scale == pytest.approx(3.5 * (120 / 3.5) ** 0.1)
    assert survival.within(1.0, 5.0) > previous * 0.8
    assert survival.within(2.0, 5.0) > 0.4
    for _ in range(100):
        program.acting_since = 2.0
        strategy.on_request_arrived(factors, event)
    assert survival.scale == 60.0


def test_r6_step_calibration_recovers_both_scalars_and_timed_dma():
    model = PhysicalSeconds()
    for _ in range(80):
        for width in (1, 4, 8):
            model.observe_step(0.007 + width * 0.002, 0, width, 0)
    assert model.t0 == pytest.approx(0.007)
    assert model.cb == pytest.approx(0.002)
    model.observe_step(0.009 + 0.2, 2000, 1, 0.01)
    assert model.s_pf == pytest.approx(11)
    model.observe_dma("h2d", 10_000_000, 0.2)
    model.observe_dma("d2h", 10_000_000, 0)
    assert model.bw_h2d == pytest.approx(27.5e9)
    assert model.bw_d2h == 25e9


def test_r6_continuation_observes_only_structural_prefix():
    state = CleanJointV9State()
    assert state.observe_prefix("program", (b"a",)) == 0
    assert state.p_cont("program") == 0.85
    state.prefixes["program"] = (b"a", b"ab")
    assert state.observe_prefix("program", (b"a", b"ac")) == 1
    assert state.p_cont("program") == pytest.approx(0.815)
