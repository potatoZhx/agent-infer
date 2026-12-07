"""Causal, dependency-free request and recoverable-state planning.

An adapter supplies observations at event boundaries and commits returned
reservations before launching a forward or DMA. Times are in seconds and
capacity is measured in full-attention KV token equivalents.
"""
from dataclasses import dataclass, field
from math import inf


@dataclass(frozen=True, slots=True)
class Layout:
    name: str
    full_layers: int = 1
    layers: int = 1
    window: int = 0
    checkpoint_units: int = 0

    def units(self, end: int) -> int:
        if not end:
            return 0
        full = (end * self.full_layers + self.layers - 1) // self.layers
        window = (min(end, self.window) * (self.layers - self.full_layers)
                  + self.layers - 1) // self.layers
        return full + window + self.checkpoint_units

    def attention_pairs(self, start: int, end: int) -> float:
        def triangle(n):
            return n * (n + 1) / 2

        full = triangle(end) - triangle(start)
        if not self.window:
            return full * self.full_layers / self.layers

        def capped(n):
            return triangle(min(n, self.window)) + max(0, n - self.window) * self.window

        return (full * self.full_layers
                + (capped(end) - capped(start)) * (self.layers - self.full_layers)) / self.layers

    def upper(self, capacity: int, end: int) -> int:
        if not self.atomic and self.full_layers == self.layers:
            return min(capacity, end)
        if self.units(end) <= capacity:
            return end
        lo, hi = 0, end
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if self.units(mid) > capacity:
                hi = mid
            else:
                lo = mid
        return lo

    @property
    def atomic(self) -> bool:
        return bool(self.window or self.checkpoint_units)

    def usable(self, endpoint: int, shared: int) -> int:
        if not self.atomic:
            return min(endpoint, shared)
        return endpoint if endpoint <= shared else 0

    def read_units(self, start: int, end: int) -> int:
        if end <= start:
            return 0
        return self.units(end) if self.atomic else max(0, end - start)


FULL = Layout("full")
GEMMA = Layout("gemma3_swa", 1, 6, window=1024)
QWEN = Layout("qwen3_8_ssm", 1, 4, checkpoint_units=256)


@dataclass(frozen=True, slots=True)
class RecoverableState:
    key: str
    h: int = 0
    r: int = 0
    older: int = 0
    last_use: float = 0
    acting_since: float | None = None
    pinned: bool = False
    ready: bool = False

    def recovery(self, layout: Layout, shared: int) -> tuple[int, int]:
        h = layout.usable(self.h, shared)
        r = max(layout.usable(self.r, shared), layout.usable(self.older, shared))
        return h, max(h, r)


@dataclass(frozen=True, slots=True)
class Work:
    key: str
    arrival: float
    prompt: int
    reservation: int
    shared: int
    turns_observed: int
    slot_age: float
    observed_chain: int


@dataclass(frozen=True, slots=True)
class Victim:
    key: str
    end: int
    freed: int
    loss: float


@dataclass(frozen=True, slots=True)
class Reservation:
    work: Work
    victims: tuple[Victim, ...]


@dataclass(slots=True)
class EmpiricalHazard:
    """Exposure and observed returns in elapsed/scale bins with a rate prior."""
    cuts: tuple = (0, .125, .5, 1, 2, 4, 16, inf)
    exposure: list[float] = field(default_factory=lambda: [0.] * 7)
    returns: list[int] = field(default_factory=lambda: [0] * 7)
    scale: float = 2.0
    live: dict[str, tuple[float, float]] = field(default_factory=dict)
    completed: int = 0

    def begin(self, key: str, now: float) -> None:
        self.live[key] = (now, self.scale)

    def _bin(self, age: float, scale: float) -> int:
        return next(i for i, right in enumerate(self.cuts[1:]) if age / scale < right)

    def end(self, key: str, now: float, returned: bool) -> None:
        observation = self.live.pop(key, None)
        if observation is None:
            return
        start, scale = observation
        age = now - start
        for i, (left, right) in enumerate(zip(self.cuts, self.cuts[1:])):
            self.exposure[i] += max(0., min(age, right * scale) - left * scale)
        if returned:
            self.returns[self._bin(age, scale)] += 1
            self.completed += 1
            # Winsorized online scale. Only a return already observed updates it.
            bounded = max(.02, min(age, 8 * self.scale))
            self.scale += (bounded - self.scale) / min(40, self.completed + 4)

    def rate(self, age: float) -> float:
        i = self._bin(age, self.scale)
        return (self.returns[i] + 1) / (self.exposure[i] + self.scale * (1 + i))


@dataclass(slots=True)
class CleanJoint:
    layout: Layout
    beta: float
    alpha: float
    dma_seconds_per_unit: float
    hazard: EmpiricalHazard = field(default_factory=EmpiricalHazard)
    pressure_threshold: float = .85
    age_scale: float = 12.0

    def passthrough(self, occupied: int, demand: int, capacity: int) -> bool:
        return max(occupied, demand) < self.pressure_threshold * capacity

    def marginal(self, start: int, end: int) -> float:
        return self.beta * (end - start) + self.alpha * self.layout.attention_pairs(start, end)

    def tau_d2h(self, state: RecoverableState) -> float:
        transfer = self.layout.read_units(state.r, state.h) * self.dma_seconds_per_unit
        rent = self.hazard.rate(0) * self.marginal(min(state.r, state.h), state.h)
        return max(.05, transfer / max(rent, 1e-9))

    def _value(self, state: RecoverableState, now: float) -> float:
        if state.ready:
            return 4.0
        since = state.last_use if state.acting_since is None else state.acting_since
        rate = self.hazard.rate(now - since)
        return .025 + rate * self.hazard.scale

    def _hbm_cut(self, state: RecoverableState, target: int, value: float) -> Victim:
        end = self.layout.upper(max(0, self.layout.units(state.h) - target), state.h)
        if self.layout.atomic:
            end = 0
        else:
            end = end // 16 * 16
        backed = self.layout.usable(state.r, state.h)
        unbacked_units = self.layout.read_units(max(end, backed), max(state.h, backed))
        reload_units = self.layout.read_units(end, state.h)
        # Writeback-before-discard: unbacked pages incur immediate D2H barrier
        # (~1.14x H2D time), while already-backed pages incur 0 immediate stall
        # and only expected future H2D reload weighted by return hazard.
        writeback_stall = unbacked_units * (self.dma_seconds_per_unit * 1.14)
        loss = writeback_stall + value * (reload_units * self.dma_seconds_per_unit)
        return Victim(state.key, end, self.layout.units(state.h) - self.layout.units(end), loss)

    def hbm_victims(self, states, deficit: int, exclude: set[str], now: float):
        """Trim a contiguous suffix. Compare per-unit marginal frontier costs."""
        if deficit <= 0:
            return ()
        candidates = [s for s in states if s.h and not s.pinned and s.key not in exclude]
        if sum(self.layout.units(s.h) for s in candidates) < deficit:
            return None
        selected = {}
        values = {s.key: self._value(s, now) for s in candidates}
        while deficit > 0:
            # Full attention exposes a frontier in bounded quanta. The score
            # changes with endpoint because d/dx prefill = beta + alpha*x.
            quantum = max(4096, (deficit + 3) // 4)
            cut = min((self._hbm_cut(s, min(deficit, quantum), values[s.key]) for s in candidates),
                      key=lambda v: (v.loss / v.freed, v.key))
            previous = selected.get(cut.key)
            if previous is not None:
                selected[cut.key] = Victim(cut.key, cut.end, previous.freed + cut.freed,
                                           previous.loss + cut.loss)
            else:
                selected[cut.key] = cut
            deficit -= cut.freed
            state = next(s for s in candidates if s.key == cut.key)
            candidates.remove(state)
            if cut.end:
                candidates.append(RecoverableState(state.key, cut.end, state.r, state.older,
                                                    state.last_use, state.acting_since,
                                                    ready=state.ready))
        return tuple(selected.values())

    def dram_order(self, states, now: float):
        """Exact peers precede unique pages. Atomic recurrent anchors get a premium."""
        def rank(item):
            state, end = item
            peer = self.layout.usable(state.h, end) == end
            fallback = state.older if end == state.r else 0
            # The only recurrent anchor protects the complete preceding scan.
            # When a fallback survives, the latest anchor protects only its suffix.
            value = self._value(state, now) * self.marginal(fallback, end) / self.layout.units(end)
            return (not peer, value, state.key, end)

        return sorted(((s, end) for s in states if not s.pinned
                       for end in {s.r, s.older} if end), key=rank)

    def request_value(self, work: Work, state: RecoverableState, now: float,
                      victim_loss: float = 0.) -> float:
        h, r = state.recovery(self.layout, work.shared)
        cost = (.035 + self.marginal(r, work.prompt)
                + self.layout.read_units(h, r) * self.dma_seconds_per_unit)
        # Observed serial progress and slot age proxy unlocking a client slot.
        # Soft aging grows without exclusive ownership or estimated turns left.
        progress = (1 + .14 * min(work.observed_chain, 10)
                    + .18 * min(work.turns_observed / 20, 4)
                    + .12 * min(work.slot_age / 90, 5))
        age = (now - work.arrival) / self.age_scale
        return progress / (.25 + cost + victim_loss) + age + age * age

    def co_select(self, work, states, free: int, now: float, limit: int,
                  joint_kv: bool, external_victims=None):
        """Propose a batch and its mutually exclusive victims against a scratch ledger."""
        scratch = dict(states)
        remaining = list(work)
        reserved = set()
        batch = []
        choose_victims = self.hbm_victims if joint_kv else external_victims
        for _ in range(min(limit, len(remaining))):
            feasible = []
            # Shortlist on observed work before pricing state-displacement effects.
            ranked = sorted(remaining, key=lambda w: self.request_value(w, scratch[w.key], now),
                            reverse=True)
            for index, candidate in enumerate(ranked):
                if index >= 4 and feasible:
                    break
                state = scratch[candidate.key]
                if candidate.key in reserved or state.pinned:
                    continue
                need = candidate.reservation - self.layout.units(state.h)
                victims = choose_victims(scratch.values(), need - free,
                                         reserved | {candidate.key}, now)
                if victims is not None:
                    score = self.request_value(candidate, state, now,
                                               sum(v.loss for v in victims))
                    feasible.append((score, candidate, victims, need))
            if not feasible:
                break
            _, candidate, victims, need = max(feasible, key=lambda x: x[0])
            for v in victims:
                old = scratch[v.key]
                scratch[v.key] = RecoverableState(old.key, v.end, old.r, old.older,
                                                   old.last_use, old.acting_since,
                                                   old.pinned, old.ready)
            free += sum(v.freed for v in victims) - need
            assert free >= 0
            reserved.add(candidate.key)
            remaining.remove(candidate)
            batch.append(Reservation(candidate, victims))
        return batch
