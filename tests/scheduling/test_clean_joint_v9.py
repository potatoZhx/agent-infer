# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

import pytest

from agentinfer.agentcache.mori.clean_joint_v9 import quote_curve
from agentinfer.scheduling.clean_joint.v9 import (
    CleanJointV9State,
    PhysicalSeconds,
    batching_gain,
    deficits,
    small_cover,
)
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
