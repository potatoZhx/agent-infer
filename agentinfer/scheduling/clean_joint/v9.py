# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Causal estimates and the seconds-valued CleanJoint V9 decision."""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter, deque
from dataclasses import dataclass, field
from itertools import groupby
from math import inf, log2
from statistics import median
from typing import ClassVar

from agentinfer.scheduling.clean_joint.core import quadratic_prefill_cost
from agentinfer.scheduling.clean_joint.v8 import CleanJointV8State, CleanJointV8Strategy
from agentinfer.scheduling.factors import StrategyFactors

PLAN_BUDGET_NS = 1_000_000
OVERTAKE_LIMIT = 8
TRANSFER_S_PER_TOKEN = 2e-6
TAIL_SHAPE = 1.2
COLD_CLIFF_MARGIN = 0.10


def stratum(turns, hit):
    return min(2, max(0, turns // 2)), min(2, int(3 * hit))


@dataclass(frozen=True, slots=True)
class Survival:
    times: tuple[float, ...] = ()
    values: tuple[float, ...] = ()
    cure: float = 0.0
    scale: float = 3.5

    @classmethod
    def fit(cls, spells):
        risk = len(spells)
        survival = 1.0
        times, values, returns = [], [], []
        terminal = 0
        for age, rows in groupby(sorted(spells), key=lambda row: row[0]):
            outcomes = [outcome for _, outcome in rows]
            events = outcomes.count("return")
            terminal += outcomes.count("terminal")
            survival *= 1 - events / risk
            risk -= len(outcomes)
            times.append(age)
            values.append(survival)
            returns.extend([age] * events)
        # The plateau is an upper bound under finite follow-up. Explicit
        # terminal observations inform the asymptote without setting it there.
        cure = min(0.9 * survival, terminal / max(1, len(spells)))
        return cls(tuple(times), tuple(values), cure, max(0.25, median(returns)) if returns else 3.5)

    def at(self, age, shape=TAIL_SHAPE):
        if not self.times:
            return (1 + max(0.0, age) / self.scale) ** -shape
        if age > self.times[-1]:
            # A KM curve that exhausts its risk set has a zero endpoint. A
            # survival contrast conditional on a live owner then uses the
            # limiting Lomax ratio, implemented in returns_within().
            return self.cure + (self.values[-1] - self.cure) * (1 + (age - self.times[-1]) / self.scale) ** -shape
        index = bisect_right(self.times, age) - 1
        return self.values[index] if index >= 0 else 1.0

    def returns_within(self, age, horizon, shape=TAIL_SHAPE):
        if horizon <= 0:
            return 0.0
        left = self.at(age, shape)
        if left:
            return max(0.0, 1 - self.at(age + horizon, shape) / left)
        tail_age = max(0.0, age - self.times[-1])
        return 1 - (1 + horizon / (self.scale + tail_age)) ** -shape


@dataclass(slots=True)
class Holder:
    tier: str
    owner: object
    boundary: bytes
    pages: int
    start: float
    returned: bool = False


class ProtectionWaste:
    reasons = ("expired_before_return", "shrunk_while_queued", "diverged_lcp", "never_returned_or_terminal")

    def __init__(self):
        self.open = {}
        self.expired = Counter()
        self.waste = Counter(dict.fromkeys(self.reasons, 0.0))

    def protect(self, holder):
        self.open.setdefault((holder.owner, holder.boundary, holder.tier), holder)

    def arrive(self, owner):
        self.waste["expired_before_return"] += self.expired.pop(owner, 0.0)
        for holder in self.open.values():
            if holder.owner == owner:
                holder.returned = True

    def _close(self, key, now, reason):
        holder = self.open.pop(key)
        cost = holder.pages * max(0.0, now - holder.start)
        if reason == "expired_before_return":
            self.expired[holder.owner] += cost
        elif reason:
            self.waste[reason] += cost

    def remove(self, boundary, tier, now):
        for key, holder in tuple(self.open.items()):
            if holder.boundary == boundary and holder.tier == tier:
                self._close(key, now, "shrunk_while_queued" if holder.returned else "expired_before_return")

    def consume(self, owner, covers, now):
        for key, holder in tuple(self.open.items()):
            if holder.owner == owner and holder.returned:
                reason = None if covers(holder.boundary, holder.tier) else "diverged_lcp"
                self._close(key, now, reason)

    def terminal(self, owner, now):
        reason = "never_returned_or_terminal"
        self.waste[reason] += self.expired.pop(owner, 0.0)
        for key in tuple(self.open):
            if key[0] == owner:
                self._close(key, now, reason)

    def snapshot(self, now, page_bytes):
        waste = self.waste.copy()
        waste["never_returned_or_terminal"] += sum(self.expired.values()) + sum(
            row.pages * max(0.0, now - row.start) for row in self.open.values()
        )
        return {reason: seconds * page_bytes for reason, seconds in waste.items()} if page_bytes else None


@dataclass(frozen=True, slots=True)
class Victim:
    """An effect on one physical slot, charged once per affected owner and tier."""

    slot: tuple[str, int]
    quotes: tuple[tuple[object, float, Survival, float, float, float], ...] = ()
    # Each quote is (owner, age, survival, realized hit, conditional loss, tier residence).

    def cost(self, event_s, residual):
        return sum(
            hit * loss * (1.0 if age < 0 else survival.returns_within(age, event_s if residual else residence))
            for _, age, survival, hit, loss, residence in self.quotes
        )


@dataclass(frozen=True, slots=True)
class Closure:
    # A native closed suffix, with prerequisites already inside the group.
    victims: tuple[Victim, ...]
    supply: frozenset[int]
    groups: tuple = field(init=False, compare=False, repr=False)
    slots: frozenset[tuple[str, int]] = field(init=False, compare=False, repr=False)
    first_slot: int = field(init=False, compare=False, repr=False)

    def __post_init__(self):
        groups = {}
        rates = {}
        for victim in self.victims:
            key = id(victim.quotes)
            groups[key] = groups.get(key, 0) + 1
            rates[key] = victim.quotes
        object.__setattr__(self, "groups", tuple((count, rates[key]) for key, count in groups.items()))
        object.__setattr__(self, "slots", frozenset(victim.slot for victim in self.victims))
        object.__setattr__(self, "first_slot", min(self.supply, default=-1))

    def cost(self, delay, residual):
        return sum(count * Victim(("", -1), rates).cost(delay, residual) for count, rates in self.groups)


def cover_options(closures, deficit, cost, *, disjoint=False, expired=lambda: False):
    """Density prefix and cheapest residual-completing unit at each prefix.

    Evaluate unions on physical slots. The standard disjoint-unit 2-approximation
    follows by testing the first density prefix and its residual completion.
    Keeping the earlier completions also handles a large first density item.
    """
    if deficit <= 0:
        return ((),)
    available = []
    for unit in closures:
        if expired():
            break
        if unit.supply:
            available.append((unit, cost(unit)))
    available.sort(key=lambda row: (row[1] / len(row[0].supply), row[1], row[0].first_slot))
    supply, selected, prefix, options = set(), set(), [], []
    covered = 0
    for unit, _ in available:
        if expired():
            break
        residual = deficit - covered
        if disjoint:
            completions = (row for row in available if id(row[0]) not in selected and len(row[0].supply) >= residual)
        else:
            completions = (row for row in available if len(row[0].supply - supply) >= residual)
        single = min(completions, key=lambda row: (row[1], -len(row[0].supply)), default=None)
        if single is not None:
            options.append((*prefix, single[0]))
        if disjoint:
            covered += len(unit.supply)
            selected.add(id(unit))
        else:
            supply.update(unit.supply)
            covered = len(supply)
        prefix.append(unit)
        if covered >= deficit:
            options.append(tuple(prefix))
            break
    return tuple(options)


def union_victims(cover):
    return {victim.slot: victim for unit in cover for victim in unit.victims}


def cover_loss(cover, residual, event_s, *, disjoint=False):
    later_ids = {id(unit) for unit in residual}
    # The engine enumerates independent leaf suffixes and projected pinned
    # pages. When physical independence is certified, the closure ID serves
    # as the exact intersection key without scanning large slot sets.
    if disjoint:
        return sum(unit.cost(event_s, id(unit) in later_ids) for unit in cover)
    if all(
        one.slots.isdisjoint(other.slots)
        for i, one in enumerate(cover)
        for other in (*cover[i + 1 :], *residual)
        if one is not other
    ) and len({id(unit) for unit in cover}) == len(cover):
        return sum(unit.cost(event_s, id(unit) in later_ids) for unit in cover)
    later = union_victims(residual)
    return sum(victim.cost(event_s, slot in later) for slot, victim in union_victims(cover).items())


@dataclass(frozen=True, slots=True)
class Release:
    delay: float
    children: frozenset[str] = frozenset()
    unused_reserve: int = 0
    garbage: frozenset[int] = frozenset()
    fresh: tuple[Closure, ...] = ()
    ack: bool = False


def release_calendar(events):
    """Build cumulative supply by retiring each child and physical credit once."""
    children, garbage, credited, fresh = set(), set(), set(), []
    unused = 0
    for delay, rows in groupby(sorted(events, key=lambda event: event.delay), key=lambda event: event.delay):
        ack = False
        for event in rows:
            garbage.update(event.garbage)
            if not event.children or not event.children <= children:
                children.update(event.children)
                unused += event.unused_reserve
                for unit in event.fresh:
                    if unit.supply.isdisjoint(credited):
                        fresh.append(unit)
                        credited.update(unit.supply)
            ack |= event.ack
        yield Release(delay, frozenset(children), unused, frozenset(garbage - credited), tuple(fresh), ack)


def service_seconds(prompt, cached, chunk, width):
    """Dense Stage A service estimate using only current tokens and batch width."""
    prefill = max(0.0, quadratic_prefill_cost(prompt) - quadratic_prefill_cost(cached))
    launches = (max(1, prompt - cached) + max(1, chunk) - 1) // max(1, chunk)
    return prefill * (1 + 0.025 * width) + 0.004 * launches


def decision_gain(delay, service_now, service_later, interference):
    return delay + service_later - service_now - interference


class Latency:
    def __init__(self):
        self.buckets = Counter()
        self.maximum = 0
        self.count = 0

    def observe(self, ns):
        self.buckets[int(log2(max(1, ns)) * 16)] += 1
        self.maximum = max(self.maximum, ns)
        self.count += 1

    def summary(self):
        result = dict.fromkeys(("p50", "p99", "max"), 0)
        result.update(max=self.maximum, count=self.count)
        for name, fraction in (("p50", 0.5), ("p99", 0.99)):
            rank = self.count * fraction
            for bucket, count in sorted(self.buckets.items()):
                rank -= count
                if rank <= 0:
                    result[name] = min(self.maximum, round(2 ** ((bucket + 1) / 16)))
                    break
        return result


@dataclass
class CleanJointV9State(CleanJointV8State):
    future_oracle_reads: ClassVar[int] = 0
    aging_threshold_s: ClassVar[None] = None
    observations: dict = field(default_factory=dict)
    fits: dict = field(default_factory=dict)
    hits: dict = field(default_factory=dict)
    open_gaps: dict = field(default_factory=dict)
    wasted: ProtectionWaste = field(default_factory=ProtectionWaste)

    def hold_time(self, program, turns):
        return 0.0

    def record_gap(self, ref, program, now, *, outcome):
        key = stratum(program.turns_observed + int(program.native_acting), self.hits.get(ref, 0.5))
        age = max(0.0, now - program.acting_since)
        self.open_gaps.pop(ref, None)
        for subgroup in (None, key):
            spells = self.observations.setdefault(subgroup, deque(maxlen=256))
            spells.append((age, outcome))
            exposure = [
                (max(0.0, now - start), "censor")
                for start, bucket in self.open_gaps.values()
                if subgroup is None or bucket == subgroup
            ]
            self.fits[subgroup] = Survival.fit([*spells, *exposure])

    def survival(self, ref, turns):
        key = stratum(turns, self.hits.get(ref, 0.5))
        if len(self.observations.get(key, ())) >= 8:
            return self.fits[key]
        return self.fits.get(None, Survival())


class CleanJointV9Strategy(CleanJointV8Strategy):
    """Reuse the native queue lifecycle with V9 gap observations and no hot hold."""

    def on_request_arrived(self, factors, event):
        state = factors.global_factors
        if (program := factors.for_program(event.program)) is not None and program.acting_since is not None:
            state.record_gap(event.program, program, event.occurred_at_monotonic_s, outcome="return")
            program.open_tool_gap = False
        state.wasted.arrive(event.program)
        super().on_request_arrived(factors, event)

    def on_program_released(self, factors, event):
        state = factors.global_factors
        if (program := factors.for_program(event.program)) is not None and program.acting_since is not None:
            state.record_gap(event.program, program, event.occurred_at_monotonic_s, outcome="terminal")
            program.open_tool_gap = False
        state.wasted.terminal(event.program, event.occurred_at_monotonic_s)
        state.hits.pop(event.program, None)
        super().on_program_released(factors, event)


def build_v9_strategy(config):
    from agentinfer.scheduling.clean_joint.v8 import CleanJointV8Components

    return CleanJointV8Components(CleanJointV9Strategy(config), StrategyFactors(CleanJointV9State()))


def best_residual(units, deficit, delay, *, disjoint=False, expired=lambda: False):
    return min(
        cover_options(units, deficit, lambda unit: unit.cost(delay, True), disjoint=disjoint, expired=expired),
        key=lambda cover: cover_loss(cover, cover, delay, disjoint=disjoint),
        default=None,
    )


def best_action(units, deficit, alternatives, *, disjoint=False, expired=lambda: False):
    """Maximize the worst contrast against the short funded calendar."""
    alternatives = tuple(alternatives)
    horizon = alternatives[0][0] if alternatives else inf

    def rank(cover):
        if alternatives:
            return min(
                gain - cover_loss(cover, residual, delay, disjoint=disjoint) for delay, gain, residual in alternatives
            )
        return -cover_loss(cover, (), horizon, disjoint=disjoint)

    def layout_cost(unit):
        if not alternatives:
            return unit.cost(horizon, False)
        return max(cover_loss((unit,), residual, delay, disjoint=disjoint) for delay, _, residual in alternatives)

    covers = cover_options(units, deficit, layout_cost, disjoint=disjoint, expired=expired)
    best = None
    for cover in covers:
        if best is not None and expired():
            break
        score = rank(cover)
        if best is None or score > best[0]:
            best = score, cover
    return best
