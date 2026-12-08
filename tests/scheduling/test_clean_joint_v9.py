# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

import pytest

from agentinfer.scheduling.clean_joint.v9 import (
    CleanJointV9State,
    Closure,
    Holder,
    PhysicalSeconds,
    ProtectionWaste,
    Release,
    Survival,
    Turnover,
    Victim,
    best_action,
    best_residual,
    cover_loss,
    cover_options,
    release_calendar,
    service_seconds,
    stratum,
)
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu")


def closure(ids, price):
    slots = frozenset(ids)
    per_page = (("owner", -1.0, Survival(), 1.0, price / len(slots), 30.0),)
    return Closure(tuple(Victim(("hbm", page), per_page) for page in sorted(slots)), slots)


def test_minimum_cover_considers_the_cheapest_single_residual_unit():
    large = closure({10, 11, 12}, 3)
    small = closure({20, 21}, 2.2)
    result = best_action((large, small), 2, ((0.04, 2.5, ()),))
    assert result[0] == pytest.approx(0.3)
    assert result[1] == (small,)


def test_cover_can_complete_a_prefix_with_one_unit_and_deduplicates_physical_slots():
    one = closure({1}, 0.5)
    two = closure({2, 3}, 2.5)
    overlapping = Closure((*one.victims, *two.victims), frozenset({1, 2, 3}))
    options = cover_options((one, two, overlapping), 3, lambda unit: unit.cost(1, False))
    assert (one, two) in options
    assert cover_loss((one, overlapping), (), 1) == pytest.approx(3.0)
    assert all(len(set().union(*(unit.supply for unit in option))) >= 3 for option in options)


def test_release_credit_is_cumulative_once_and_native_completions_are_priced():
    fresh = closure({20, 21}, 5)
    events = release_calendar(
        (
            Release(0.012, garbage=frozenset({1}), ack=True),
            Release(1, frozenset({"x"}), 4, frozenset({1, 2, 20}), (fresh,)),
            Release(1.5, frozenset({"x"}), 4, frozenset({1, 2}), (fresh,)),
        )
    )
    dma, finish, duplicate = events
    assert dma.ack and dma.garbage == {1}
    assert finish.unused_reserve == duplicate.unused_reserve == 4
    assert finish.garbage == duplicate.garbage == {1, 2}
    assert finish.fresh == duplicate.fresh == (fresh,)
    assert cover_loss(finish.fresh, (), 1) == pytest.approx(5.0)


def test_competing_risks_have_a_continuous_tail_and_masked_release_cure():
    fit = Survival.fit([(1.0, "return"), (3.0, "return"), (5.0, "terminal"), (8.0, "censor")])
    assert fit.at(1.0) == pytest.approx(0.75)
    assert fit.returns_within(1.0, 2.0) == pytest.approx(1 / 3)
    assert fit.at(8.0000001) == pytest.approx(fit.at(8.0))
    assert 0 < fit.returns_within(828.54, 60) < fit.returns_within(828.54, 120) < 1
    ages = [0, 1, 3, 5, 8, 30, 100, 828.54]
    assert [fit.at(age) for age in ages] == sorted((fit.at(age) for age in ages), reverse=True)
    exhausted = Survival.fit([(5.0, "return")])
    assert exhausted.returns_within(5.0, 1) == 0
    assert fit.returns_within(1.5, 0.015) > 0
    assert fit.cure > 0
    competing = Survival.fit([(1.0, "return"), (2.0, "terminal"), (3.0, "return")])
    assert competing.at(2.0) == pytest.approx(1 / 3)
    assert competing.returns_within(1.0, 2.0) == pytest.approx(0.5)
    assert [stratum(turns, 0.75)[0] for turns in range(1, 6)] == [0, 1, 1, 2, 2]


def test_common_victim_is_charged_for_differential_window_only():
    survival = Survival()
    p = Victim(("hbm", 1), (("owner", 0.0, survival, 0.8, 5.0, 30.0),))
    unit = Closure((p,), frozenset({1}))
    assert cover_loss((unit,), (unit,), 0.04) == pytest.approx(4 * survival.returns_within(0, 0.04))
    assert cover_loss((unit,), (), 0.04) == pytest.approx(4 * survival.returns_within(0, 30))


def test_waste_requires_actual_admission_and_classifies_all_four_outcomes():
    ledger = ProtectionWaste()
    for owner in "abcdef":
        ledger.protect(Holder("hbm", owner, owner.encode(), 4, 1.0))
    ledger.remove(b"a", "hbm", 3.0)
    ledger.arrive("a")
    ledger.arrive("b")
    ledger.remove(b"b", "hbm", 3.0)
    ledger.arrive("c")
    ledger.consume("c", lambda *_: False, 3.0)
    ledger.terminal("d", 3.0)
    ledger.arrive("e")
    ledger.consume("e", lambda *_: True, 3.0)
    ledger.remove(b"f", "hbm", 3.0)
    assert ledger.snapshot(4.0, 16) == {
        "expired_before_return": 128,
        "shrunk_while_queued": 128,
        "diverged_lcp": 128,
        "never_returned_or_terminal": 256,
    }


def test_disjoint_native_cover_never_scans_slot_sets_in_comparator():
    class Slots(frozenset):
        readable = True

        def __iter__(self):
            assert self.readable, "the comparator scanned a materialized physical-slot set"
            return super().__iter__()

        def __sub__(self, other):
            pytest.fail("the comparator copied a materialized physical-slot set")

    supplies = (Slots(range(10_000)), Slots(range(10_000, 22_000)))
    quotes = []
    for slots in supplies:
        unit = closure(slots, 1)
        quotes.append(Closure(unit.victims, slots))
        slots.readable = False
    assert best_action(quotes, 10_001, ((1.0, 3, (quotes[0],)),), disjoint=True)[1] == (quotes[1],)


def test_cover_finds_pair_cheaper_than_density_prefix():
    units = (closure(range(4), 4), closure(range(4, 7), 3.1), closure(range(7, 10), 3.1))
    options = cover_options(units, 6, lambda unit: unit.cost(0, False), disjoint=True)
    assert min(sum(unit.cost(0, False) for unit in option) for option in options) == pytest.approx(6.2)


def test_residual_uses_survival_discounted_full_horizon_loss():
    fit = Survival()
    expensive = Victim(("hbm", 1), (("owner", 0.0, fit, 1.0, 2.0, 100.0),))
    cheap = Victim(("hbm", 2), (("owner", 0.0, fit, 1.0, 3.0, 0.1),))
    units = (Closure((expensive,), frozenset({1})), Closure((cheap,), frozenset({2})))
    assert best_residual(units, 1, 0.05, disjoint=True) == (units[1],)
    expected = 2.0 * (1 - fit.returns_within(0.0, 0.05)) * fit.returns_within(0.05, 99.95)
    assert expensive.delayed_cost(0.05) == pytest.approx(expected)
    assert expected <= expensive.cost(0.0, False)


def test_continuation_observes_next_structural_prefix_only():
    state = CleanJointV9State()
    assert state.observe_prefix("program", (b"a",)) == 0
    assert not state.global_continuation
    assert state.p_cont("program") == pytest.approx(0.85)
    state.prefixes["program"] = (b"a", b"ab")
    assert state.observe_prefix("program", (b"a", b"ac", b"acd")) == 1
    assert state.p_cont("program") == pytest.approx((2 * ((1.7 + 0.5) / 3) + 0.5) / 3)
    for _ in range(260):
        state.observe_prefix("program", ())
    assert len(state.global_continuation) == 256
    assert state.global_sum == 0
    assert state.p_cont("program") == 0.15


def test_calibration_is_attributable_and_recompute_telescopes():
    model = PhysicalSeconds(page_bytes=1_000_000)
    model.observe_step(0.2, False, 16384, 0, False, 0.01)
    model.observe_step(0.2, True, 16384, 0, True, 0.01)
    assert model.t_dec_step == 0.009
    assert model.s_pf == 10.0
    model.observe_step(0.019, True, 0, 1, False, 0.0)
    assert model.t_dec_step == pytest.approx(0.010)
    model.observe_step(0.210, True, 4096, 1, False, 0.010)
    assert model.s_pf == pytest.approx(11.0)
    model.observe_dma("h2d", 10_000_000, 0.2)
    model.observe_dma("d2h", 10_000_000, 0.0)
    assert model.bw_h2d == pytest.approx(27.5e9)
    assert model.bw_d2h == 25e9
    assert model.transfer(2, 16, "h2d") == pytest.approx(2e6 / 27.5e9)
    assert model.recompute(500, 15, 16) == pytest.approx(
        sum(model.recompute(depth, 1, 16) for depth in range(486, 501))
    )


def test_turnover_horizons_use_busy_time_and_structural_flux():
    model = Turnover()
    fit = Survival()
    assert model.horizons(1000, 3000, fit) == (10.0, 120.0)
    model.pending_context, model.pending_new = 2000, 4000
    model.observe(5.0, 500)
    hbm, active = model.horizons(1000, 3000, fit)
    assert 2.0 <= hbm < 10.0
    assert active == 30.0
    model.observe(60, 0)
    assert model.context == model.new == 0
    assert model.running == 0
    assert model.busy == 60


def test_full_prefill_is_conserved_across_chunk_sizes():
    model = PhysicalSeconds()
    full = service_seconds(8192, 4096, 4096, cost=model.prefill, beta_kv=1e-6)
    chunked = service_seconds(8192, 4096, 2048, cost=model.prefill, beta_kv=1e-6)
    assert chunked - full == pytest.approx(0.004 + 4096e-6)


def test_protection_conserves_intervals_on_mutated_tail_and_midpoint_removal():
    ledger = ProtectionWaste()
    hashes = tuple(range(500))
    ledger.protect(Holder("hbm", "tail", 499, 500, 1.0, hashes=hashes))
    ledger.arrive("tail")
    ledger.consume("tail", None, 3.0, hashes=(*hashes[:-1], "mutation"), hbm=499)
    result = ledger.accounting(3.0, 16)
    assert result["redeemed"] == 499 * 2 * 16
    assert result["diverged_lcp"] == 2 * 16
    assert result["total"] == 500 * 2 * 16
    assert not ledger._by_boundary

    ledger.protect(Holder("dram", "middle", 499, 500, 3.0, hashes=hashes))
    ledger.remove(400, "dram", 4.0)
    ledger.arrive("middle")
    ledger.remove(399, "dram", 5.0)
    ledger.consume("middle", None, 6.0, hashes=hashes, dram=399)
    result = ledger.accounting(6.0, 16)
    assert result["expired_before_return"] == 100 * 16
    assert result["shrunk_while_queued"] == 2 * 16
    assert result["redeemed"] == (499 * 2 + 399 * 3) * 16
    assert result["total"] == (500 * 2 + 100 + 2 + 399 * 3) * 16
