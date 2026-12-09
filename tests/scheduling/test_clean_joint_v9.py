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
)
from agentinfer.scheduling.domain import ProgramRef
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu")


def test_r6_continuous_batching_exact_step_counts():
    assert batching_gain(30, 100, 30, 0.008) == 0
    assert batching_gain(100, 100, 100, 0.008) == 0.8


def quote_row(backed, unbacked, host, cb, cold, ch):
    now = cb, cold, ch, 1.0
    return backed, unbacked, host, now, tuple(cost / 10 for cost in now)


def test_r6_quote_consumes_free_and_distinct_host_slots_once():
    rows = [quote_row(1, 3, 1, 0.1, 5.0, 0.5), quote_row(0, 3, 1, 0.1, 5.0, 1.0)]
    quote = quote_curve(rows, 1, 0.1)
    assert quote(7, 0) == pytest.approx(17.2)
    assert quote(7, 4) == pytest.approx(15.22)
    assert quote(2, 1, True) == pytest.approx(0.21)
    full_host = quote_curve(rows, 0, 0.1)
    assert full_host(2, 1, True) == pytest.approx(1.21)
    assert full_host(2, 1, False) == pytest.approx(0.71)
    assert full_host(2, 1, True) == pytest.approx(1.21)
    assert quote_curve([], 0, float("inf"))(0, 0) == 0.0


def test_r61_host_slot_goes_to_the_largest_store_saving():
    rows = [quote_row(0, 1, 0, 0.1, 0.3, 0), quote_row(0, 1, 0, 0.2, 10.0, 0)]
    assert quote_curve(rows, host_free=1, write=0.1)(2, 1) == pytest.approx(0.33)


def test_r6_quote_curve_orders_all_three_supplies_by_cost():
    rows = [
        quote_row(*row)
        for row in [(1, 0, 0, 0.6, 3, 0), (2, 2, 1, 0.1, 1, 0.25), (0, 2, 2, 0.2, 2, 0.05), (0, 0, 1, 0, 0, 0.75)]
    ]
    for order in (rows, rows[::-1], rows[2:] + rows[:2]):
        quote = quote_curve(order, host_free=1, write=0.1)
        assert [quote(n, 0, True) for n in range(1, 8)] == pytest.approx([0.1, 0.2, 0.5, 0.85, 1.3, 1.9, 2.85])
        assert quote(8, 0, True) == float("inf")


def test_r6_return_survival_limits_heavy_tail_updates():
    components = build_v9_strategy(CleanJointConfig(version="v9"))
    strategy, factors = components.strategy, components.initial_factors
    ref = ProgramRef("returner", 0)
    program = CleanJointV8Program(acting_since=2.0)
    factors.set_program_factors(ref, program)
    survival = factors.global_factors.survival
    event = SimpleNamespace(program=ref, occurred_at_monotonic_s=830.0, field=lambda _: "child")
    for _ in range(100):
        program.acting_since = event.occurred_at_monotonic_s - 0.001
        strategy.on_request_arrived(factors, event)
        survival.refresh(0)
        assert survival.scale == 1.0
    returns, exposure = survival.closed_returns, survival.closed_exposure
    assert returns == pytest.approx((1 - 0.98**100) / 0.02)
    program.acting_since = 2.0
    strategy.on_request_arrived(factors, event)
    assert survival.closed_exposure == pytest.approx(0.98 * exposure + 120.0)
    assert survival.closed_returns == pytest.approx(0.98 * returns + 1)
    exposure, returns = survival.closed_exposure, survival.closed_returns
    survival.close(-1.0, False)
    assert survival.closed_exposure == pytest.approx(0.98 * exposure)
    assert survival.closed_returns == pytest.approx(0.98 * returns)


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
