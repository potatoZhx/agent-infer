# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Causal GPU-second accounting for CleanJoint R6."""

from collections import Counter
from dataclasses import dataclass, field
from itertools import combinations
from math import inf, isfinite, log2
from typing import ClassVar

from agentinfer.scheduling.clean_joint.core import quadratic_prefill_cost
from agentinfer.scheduling.clean_joint.v8 import CleanJointV8Components, CleanJointV8State, CleanJointV8Strategy
from agentinfer.scheduling.factors import StrategyFactors


def batching_gain(first, longest, incoming, t0, x_now=0.0, x_delay=0.0):
    return (max(longest, first + incoming) - max(longest, incoming)) * t0 + x_delay - x_now


def deficits(need, free, unused_reserve, garbage=0):
    return max(0, need - free), max(0, need - free - unused_reserve - garbage)


def small_cover(units, deficit):
    """Exact loss for up to three disjoint, indivisible reclaim units."""
    return min(
        (
            sum(cost for _, cost in group)
            for n in range(4)
            for group in combinations(units, n)
            if sum(pages for pages, _ in group) >= deficit
        ),
        default=inf,
    )


def ema(old, new):
    return old + 0.1 * (new - old)


@dataclass(slots=True)
class Survival:
    scale: float = 3.5
    returned: float = 0.85

    def within(self, age, horizon):
        return self.returned * (1 - (1 + horizon / (self.scale + age)) ** -1.2)


@dataclass(slots=True)
class PhysicalSeconds:
    t0: float = 0.008
    cb: float = 0.001
    s_pf: float = 10.0
    bw_h2d: float = 25e9
    bw_d2h: float = 25e9
    page_bytes: int = 0
    width: float = 1.0
    step: float = 0.009
    variance: float = 0.5
    covariance: float = 0.0005
    context_flux: float = 0.0
    new_flux: float = 0.0
    context_pages: int = 0
    new_pages: int = 0

    def prefill(self, tokens):
        return self.s_pf * quadratic_prefill_cost(tokens)

    def transfer(self, pages, page_size, direction):
        bw = self.bw_h2d if direction == "h2d" else self.bw_d2h
        return pages * (self.page_bytes / bw if self.page_bytes else page_size * 2e-6)

    def observe_dma(self, direction, byte_count, cuda_ms):
        if byte_count and cuda_ms is not None and isfinite(cuda_ms) and cuda_ms > 0:
            attr = "bw_h2d" if direction == "h2d" else "bw_d2h"
            setattr(self, attr, ema(getattr(self, attr), min(200e9, max(2e9, 1000 * byte_count / cuda_ms))))

    def observe_step(self, dt, prefill, decode, marginal):
        if not prefill and decode:
            dw, dy = decode - self.width, min(dt, 0.25) - self.step
            self.width, self.step = ema(self.width, decode), ema(self.step, min(dt, 0.25))
            self.variance = 0.9 * self.variance + 0.09 * dw * dw
            self.covariance = 0.9 * self.covariance + 0.09 * dw * dy
            if self.variance >= 0.05:
                self.cb = min(0.05, max(0.0, self.covariance / self.variance))
            self.t0 = max(0.001, self.step - self.width * self.cb)
        elif prefill >= 1024 and marginal:
            model = self.t0 + decode * self.cb
            self.s_pf = ema(self.s_pf, min(100.0, max(1.0, (dt - model) / marginal)))
        # Workload flux uses completed contexts and logical prefix growth.
        decay = min(dt / 60, 1.0)
        self.context_flux = (1 - decay) * self.context_flux + self.context_pages / 60
        self.new_flux = (1 - decay) * self.new_flux + self.new_pages / 60
        self.context_pages = self.new_pages = 0

    def horizons(self, hbm, dram):
        return (
            max(2.0, hbm / (self.context_flux + hbm / 10)),
            max(30.0, (hbm + dram) / (self.new_flux + (hbm + dram) / 120)),
        )


class Latency:
    def __init__(self):
        self.buckets = Counter()
        self.maximum = self.count = 0

    def observe(self, ns):
        self.buckets[int(log2(max(1, ns)) * 16)] += 1
        self.maximum = max(self.maximum, ns)
        self.count += 1

    def summary(self):
        result = {"p50": 0, "p99": 0, "max": self.maximum, "count": self.count}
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
    prefixes: dict = field(default_factory=dict)
    continuation: dict = field(default_factory=dict)
    survival: Survival = field(default_factory=Survival)

    def hold_time(self, program, turns):
        return 0.0

    def p_cont(self, ref):
        return self.continuation.get(ref, 0.85)

    def observe_prefix(self, ref, hashes):
        previous = self.prefixes.get(ref, ())
        lo, hi = 0, min(len(previous), len(hashes))
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if previous[mid - 1] == hashes[mid - 1]:
                lo = mid
            else:
                hi = mid - 1
        if previous:
            self.continuation[ref] = max(0.15, ema(self.p_cont(ref), lo / len(previous)))
        return lo


class CleanJointV9Strategy(CleanJointV8Strategy):
    def on_request_arrived(self, factors, event):
        state = factors.global_factors
        program = factors.for_program(event.program)
        if program is not None and program.acting_since is not None:
            age = min(120.0, max(0.25, event.occurred_at_monotonic_s - program.acting_since))
            scale = state.survival.scale
            state.survival.scale = min(60.0, max(0.5, scale * (age / scale) ** 0.1))
            state.survival.returned = ema(state.survival.returned, 1.0)
        super().on_request_arrived(factors, event)

    def on_program_released(self, factors, event):
        state = factors.global_factors
        program = factors.for_program(event.program)
        if program is not None and program.acting_since is not None:
            state.survival.returned = ema(state.survival.returned, 0.0)
        state.prefixes.pop(event.program, None)
        state.continuation.pop(event.program, None)
        super().on_program_released(factors, event)


def build_v9_strategy(config):
    return CleanJointV8Components(CleanJointV9Strategy(config), StrategyFactors(CleanJointV9State()))
