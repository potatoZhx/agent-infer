# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

import time

import pytest

from agentinfer.scheduling.backend import BackendInfo, BackendPoolInfo, DpRankInfo
from agentinfer.scheduling.clean_joint import CleanJointConfig, CleanJointStrategy, build_clean_joint_strategy
from agentinfer.scheduling.clean_joint.v8 import (
    ActivationRejected,
    CleanJointV8Program,
    CleanJointV8Strategy,
    acting_densities,
    horizon_pages,
    page_deficit,
    tail_preference,
    waiting_score,
)
from agentinfer.scheduling.domain import ProgramState, ProgramStatus
from agentinfer.scheduling.identity import AgentIdentity
from agentinfer.scheduling.runtime import ProgramScheduler
from agentinfer.scheduling.transitions import TransitionKind
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu")


@pytest.mark.parametrize(
    "invalid", [None, [], "v8", True, {"foo": 1}, {"version": []}, {"version": True}, {"version": "v7"}]
)
def test_version_parser_rejects_invalid_options(invalid):
    with pytest.raises(ValueError, match="clean_joint"):
        CleanJointConfig.from_options(invalid)


def test_version_builder_preserves_legacy_default():
    assert type(build_clean_joint_strategy().strategy) is CleanJointStrategy
    assert type(build_clean_joint_strategy(CleanJointConfig.from_options({})).strategy) is CleanJointStrategy
    assert (
        type(build_clean_joint_strategy(CleanJointConfig.from_options({"version": "v6"})).strategy)
        is CleanJointStrategy
    )
    assert (
        type(build_clean_joint_strategy(CleanJointConfig.from_options({"version": "v8"})).strategy)
        is CleanJointV8Strategy
    )


def runtime_at(clock, healthy=True):
    backend = BackendPoolInfo(
        (BackendInfo("backend", "local", healthy, (DpRankInfo(0, healthy, True, total_hbm_kv_tokens=16),), clock[0]),),
        clock[0],
    )
    transitions = []
    components = build_clean_joint_strategy(CleanJointConfig(version="v8"))
    runtime = ProgramScheduler(
        components.strategy, components.initial_factors, backend, on_transition=transitions.append
    )
    return runtime, backend, transitions


def test_lifecycle_uses_committed_admit_and_observes_one_spell_per_turn(monkeypatch):
    clock = [10.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    runtime, backend, transitions = runtime_at(clock)

    def arrive(request):
        return runtime.on_request_arrival(request, AgentIdentity("same"), 52_000, backend, None)

    assert arrive("a") and arrive("b")
    ref = runtime.registry.current_ref("same")
    record = runtime.registry.get(ref)
    program = runtime.strategy_factors.for_program(ref)
    state = runtime.strategy_factors.global_factors
    assert record.state is ProgramState.ACTIVE and program.attempts == {"a", "b"}
    assert runtime.retained_request_count == 0
    assert [(event.kind, event.backend_id, event.placement) for event in transitions] == [
        (TransitionKind.ADMIT, "backend", None)
    ]

    runtime.on_reported_completion("a", 50_001, 50_000, 0)
    assert program.turns_observed == 1 and program.acting_since is None
    runtime.on_reported_completion("a", 20, 10, 0)
    runtime.on_response_progress("b", 7)
    clock[0] = 20.0
    runtime.on_reported_completion("b", 52_001, 52_000, 0)
    assert record.status is ProgramStatus.ACTING
    assert (program.last_tokens, program.turns_observed, program.acting_since) == (52_001, 2, 20)
    assert program.open_tool_gap and program.hold_s >= 2

    clock[0] = 23.0
    assert arrive("c") and arrive("d")
    assert list(state.hazard._spells) == [(3, True)]
    runtime.on_reported_completion("c", None, 0, 0)
    runtime.cancel_request("d")
    assert record.status is ProgramStatus.ACTING and not program.open_tool_gap
    assert program.acting_since == 23 and program.turns_observed == 2

    assert arrive("e")
    runtime.on_reported_completion("e", 52_002, 52_000, 0)
    clock[0] = 27.0
    assert runtime.release_program(ref)
    assert list(program.hazard._spells) == [(3, True), (4, False)]
    assert list(state.hazard._spells) == [(3, True), (4, False)]
    assert arrive("f")
    successor = runtime.registry.current_ref("same")
    assert successor != ref and runtime.strategy_factors.for_program(ref) is None
    runtime.on_reported_completion("e", 99, 0, 0)
    assert runtime.strategy_factors.for_program(successor).turns_observed == 0


def test_unhealthy_backend_fails_without_admit():
    runtime, backend, transitions = runtime_at([10.0], healthy=False)
    with pytest.raises(ActivationRejected, match="unavailable"):
        runtime.on_request_arrival("a", AgentIdentity("candidate"), 1, backend, None)
    assert not transitions


@pytest.mark.parametrize("page", [1, 16])
def test_physical_page_deficit_and_partial_tail(page):
    horizon = horizon_pages(50_000, 4096, 8192, 0, 60_000, page)
    assert horizon == 54_096 // page
    assert page_deficit(10, 5, 3, 3, 2, 1) == 0
    assert page_deficit(9, 5, 3, 3, 2, 1) == 1
    assert horizon_pages(page, 1, page + 1, 0, 60_000, page) == 2
    assert horizon_pages(page + 1, 0, page + 1, 0, 60_000, page) == 2
    assert horizon_pages(5000, 4096, 10_000, 32, 10_016, page) == 10_016 // page


def test_tail_boundaries_and_eviction_densities():
    config = CleanJointConfig(version="v8")
    assert tail_preference(config, 64.999, 38, 100) == 2
    assert tail_preference(config, 65.0, 1, 100) == 1
    assert tail_preference(config, 79.999, 1, 100) == 1
    assert tail_preference(config, 80.0, 1, 100) == 0
    v6_like = CleanJointConfig(version="v8", large_fraction=0.38, direct_fit_wait_s=60.0, swap_wait_s=280.0)
    assert tail_preference(v6_like, 60.0, 37, 100) == 2
    assert tail_preference(v6_like, 60.0, 38, 100) == 1
    lead = CleanJointV8Program(acting_since=5, last_tokens=52_000)
    small = CleanJointV8Program(acting_since=5, last_tokens=5000)
    device, host = acting_densities(lead, lead.hazard, 6)
    assert device == acting_densities(small, lead.hazard, 6)[0]
    assert host > acting_densities(small, lead.hazard, 6)[1] == 0
    assert waiting_score(52_000, 0, 24_576, 1, 0) > waiting_score(52_000, 0, 8192, 1, 0)
