# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

from types import SimpleNamespace

import pytest

from agentinfer.scheduling.clean_joint import CleanJointConfig
from agentinfer.scheduling.clean_joint.v8 import CleanJointV8Program
from agentinfer.scheduling.clean_joint.v9 import (
    CleanJointV9State,
    Latency,
    PhysicalSeconds,
    batching_gain,
    build_v9_strategy,
)
from agentinfer.scheduling.domain import ProgramRef
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu")


def test_r63b_v9_config_defaults():
    config = CleanJointConfig(version="v9")
    assert (config.large_fraction, config.direct_fit_wait_s, config.swap_wait_s) == (0.0, 65.0, 80.0)


def test_r63b_latency_summary_includes_p95():
    latency = Latency()
    assert latency.summary() == {"count": 0, "max": 0, "p50": 0, "p95": 0, "p99": 0}
    for sample in [16] * 50 + [64] * 45 + [256] * 5:
        latency.observe(sample)
    assert latency.summary() == {"count": 100, "max": 256, "p50": 17, "p95": 67, "p99": 256}


def test_r6_continuous_batching_exact_step_counts():
    assert batching_gain(30, 100, 30, 0.008) == 0
    assert batching_gain(100, 100, 100, 0.008) == 0.8


def test_r63_return_survival_updates_on_observed_returns():
    components = build_v9_strategy(CleanJointConfig(version="v9"))
    strategy, factors = components.strategy, components.initial_factors
    ref = ProgramRef("returner", 0)
    program = CleanJointV8Program(acting_since=2.0)
    factors.set_program_factors(ref, program)
    survival = factors.global_factors.survival
    event = SimpleNamespace(program=ref, occurred_at_monotonic_s=830.0, field=lambda _: "child")
    strategy.on_request_arrived(factors, event)
    assert survival.returned == pytest.approx(0.865)
    strategy.on_request_arrived(factors, event)
    assert survival.returned == pytest.approx(0.865)
    survival.close(False)
    assert survival.returned == pytest.approx(0.7785)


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
    state.prefixes["program"] = (b"a", b"ab")
    assert state.observe_prefix("program", (b"a", b"ac")) == 1
