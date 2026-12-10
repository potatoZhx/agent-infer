# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Causal GPU-second accounting for CleanJoint R6."""

from bisect import bisect_left
from collections import Counter
from dataclasses import dataclass, field
from itertools import accumulate
from math import isfinite, log2
from typing import ClassVar

from agentinfer.scheduling.clean_joint.core import quadratic_prefill_cost
from agentinfer.scheduling.clean_joint.v8 import CleanJointV8Components, CleanJointV8State, CleanJointV8Strategy
from agentinfer.scheduling.factors import StrategyFactors


def batching_gain(first, longest, incoming, t0):
    return (max(longest, first + incoming) - max(longest, incoming)) * t0


def ema(old, new):
    return old + 0.1 * (new - old)


@dataclass(slots=True)
class Survival:
    returned: float = 0.85

    def close(self, returned):
        self.returned = ema(self.returned, float(returned))


@dataclass(slots=True)
class PhysicalSeconds:
    t0: float = 0.008
    cb: float = 0.001
    s_pf: float = 10.0
    bw_h2d: float = 25e9
    bw_d2h: float = 25e9
    page_bytes: int = 0
    width: float = 2.0
    step: float = 0.009
    variance: float = 0.5
    covariance: float = 0.0005
    context_flux: float = 0.0
    new_flux: float = 0.0
    context_pages: int = 0
    new_pages: int = 0

    def admission_gain(self, remaining, first, decode_width):
        return min(remaining, first) * self.t0 / max(1, decode_width)

    def prefill(self, tokens):
        return self.s_pf * quadratic_prefill_cost(tokens)

    def transfer(self, pages, page_size, direction):
        bw = self.bw_h2d if direction == "h2d" else self.bw_d2h
        return pages * (self.page_bytes / bw if self.page_bytes else page_size * 2e-6)

    def hold_seconds(self, pages: int, page_size: int, p_cont: float) -> float:
        rt_dma = self.transfer(pages, page_size, "d2h") + self.transfer(pages, page_size, "h2d")
        b = max(2.0, self.width)
        gain_rate = self.t0 / (b * (b + 1.0) * (self.t0 + b * self.cb))
        return min(6.0, max(0.25, p_cont * rt_dma / max(0.05, gain_rate)))

    def observe_dma(self, direction, byte_count, cuda_ms):
        if byte_count and cuda_ms is not None and isfinite(cuda_ms) and cuda_ms > 0:
            attr = "bw_h2d" if direction == "h2d" else "bw_d2h"
            setattr(self, attr, ema(getattr(self, attr), min(200e9, max(2e9, 1000 * byte_count / cuda_ms))))

    def observe_step(self, dt, prefill, decode, marginal):
        if not prefill and decode:
            dw, dy = decode - self.width, min(dt, 0.25) - self.step
            self.width, self.step = ema(self.width, decode), self.step + 0.1 * dy
            self.variance = 0.9 * self.variance + 0.09 * dw * dw
            self.covariance = 0.9 * self.covariance + 0.09 * dw * dy
            if self.variance >= 0.05:
                self.cb = min(0.05, max(0.0, self.covariance / self.variance))
            self.t0 = max(0.001, self.step - self.width * self.cb)
        elif prefill >= 1024 and marginal:
            model = self.t0 + decode * self.cb
            self.s_pf = ema(self.s_pf, min(100.0, max(1.0, (dt - model) / marginal)))
        decay = min(dt / 60, 1.0)
        self.context_flux = (1 - decay) * self.context_flux + self.context_pages / 60
        self.new_flux = (1 - decay) * self.new_flux + self.new_pages / 60
        self.context_pages = self.new_pages = 0

    def horizons(self, hbm, dram):
        total = hbm + dram
        return max(4.0, hbm / (self.context_flux + hbm / 15)), max(30.0, total / (self.new_flux + total / 120))


class Latency:
    def __init__(self):
        self.buckets, self.maximum = Counter(), 0

    def observe(self, ns):
        self.buckets[int(log2(max(1, ns)) * 16)] += 1
        self.maximum = max(self.maximum, ns)

    def summary(self):
        buckets = sorted(self.buckets)
        counts = list(accumulate(self.buckets[b] for b in buckets))
        values = {"count": (total := counts[-1] if counts else 0), "max": self.maximum}
        for name, rank in (("p50", total * 0.5), ("p95", total * 0.95), ("p99", total * 0.99)):
            upper = 2 ** ((buckets[bisect_left(counts, rank)] + 1) / 16) if total else 0
            values[name] = min(self.maximum, round(upper))
        return values


@dataclass
class CleanJointV9State(CleanJointV8State):
    aging_threshold_s: ClassVar[None] = None
    physical: PhysicalSeconds | None = None
    page_size: int = 16
    prefixes: dict = field(default_factory=dict)
    restored: dict = field(default_factory=dict)
    survival: Survival = field(default_factory=Survival)

    def hold_time(self, program, turns):
        pages = max(1, program.last_tokens // self.page_size)
        cert = 0.5 if turns <= 1 else min(1.0, max(0.5, self.survival.returned))
        return (self.physical or PhysicalSeconds()).hold_seconds(pages, self.page_size, cert)

    def observe_prefix(self, ref, hashes):
        previous = self.prefixes.get(ref, ())
        return bisect_left(range(min(len(previous), len(hashes))), True, key=lambda i: previous[i] != hashes[i])


class CleanJointV9Strategy(CleanJointV8Strategy):
    def on_request_arrived(self, factors, event):
        state = factors.global_factors
        program = factors.for_program(event.program)
        if program is not None and program.acting_since is not None:
            state.survival.close(True)
        super().on_request_arrived(factors, event)

    def on_program_released(self, factors, event):
        state = factors.global_factors
        program = factors.for_program(event.program)
        if program is not None and program.acting_since is not None:
            state.survival.close(False)
        state.prefixes.pop(event.program, None)
        state.restored.pop(event.program, None)
        super().on_program_released(factors, event)


def build_v9_strategy(config):
    return CleanJointV8Components(CleanJointV9Strategy(config), StrategyFactors(CleanJointV9State()))
