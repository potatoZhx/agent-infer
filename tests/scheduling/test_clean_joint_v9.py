# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

import pytest

from agentinfer.scheduling.clean_joint.v9 import (
    Closure,
    Holder,
    ProtectionWaste,
    Release,
    Survival,
    Victim,
    best_action,
    cover_loss,
    cover_options,
    release_calendar,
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


def test_conditional_km_and_continuous_lomax_tail_do_not_hard_expire():
    fit = Survival.fit([(1.0, "return"), (3.0, "return"), (5.0, "terminal"), (8.0, "censor")])
    assert fit.at(1.0) == pytest.approx(0.75)
    assert fit.returns_within(1.0, 2.0) == pytest.approx(1 / 3)
    assert fit.at(8.0000001) == pytest.approx(fit.at(8.0))
    assert 0 < fit.returns_within(828.54, 60) < fit.returns_within(828.54, 120) < 1
    ages = [0, 1, 3, 5, 8, 30, 100, 828.54]
    assert [fit.at(age) for age in ages] == sorted((fit.at(age) for age in ages), reverse=True)
    exhausted = Survival.fit([(5.0, "return")])
    assert 0 < exhausted.returns_within(5.0, 1) < 1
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
