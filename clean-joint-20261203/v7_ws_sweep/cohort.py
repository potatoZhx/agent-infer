"""Root scheduling sees only current readiness, placement, and finished turns."""
from collections import Counter
from dataclasses import dataclass


def root(program):
    return program.split(":", 1)[0]


@dataclass(frozen=True)
class Gate:
    name: str
    alpha: float | None = None
    beta: float | None = None
    min_cohort: int = 0
    victim: str = ""
    isolate: bool = False
    max_defer: int | None = None
    mpl: int | None = None


class Cohort:
    def __init__(self, gate, capacity):
        self.gate, self.capacity = gate, capacity
        self.active, self.first, self.deferred = set(), {}, {}
        self.turns = Counter()
        self.grace = {}
        self.events = []
        self.max_wait = 0.
        self.peak_ws = 0
        self.peak_mpl = 0
        self.enforce_mpl = gate.mpl is not None

    def finish(self, session, now):
        if session in self.active:
            self.active.remove(session)
            self.events.append((now, "finish", session))
        self.deferred.pop(session, None)
        self.grace.pop(session, None)

    def observe_ready(self, program, now):
        session = root(program)
        self.first.setdefault(session, now)
        if session not in self.active:
            self.deferred.setdefault(session, now)

    def select(self, now, ready, reasoning, footprints):
        cfg = self.gate
        working = sum(footprints[s] for s in self.active)
        self.peak_ws = max(self.peak_ws, working)
        ready_roots = {root(k) for k in ready}
        suspended = set()
        if cfg.beta is not None and working > cfg.beta * self.capacity:
            rank = sorted(self.active, key=lambda s: (-self.turns[s], self.first[s], s))
            protected = set(rank[:cfg.min_cohort]) | reasoning
            protected.update(s for s, turn in self.grace.items()
                             if s in ready_roots and turn == self.turns[s])
            key = {
                "progress": lambda s: self.turns[s],
                "kv_per_turn": lambda s: -footprints[s] / max(1, self.turns[s]),
                "lifo": lambda s: -self.first[s],
            }[cfg.victim]
            victims = sorted(self.active - protected, key=lambda s: (key(s), -self.first[s], s))
            for session in victims:
                if working <= cfg.alpha * self.capacity:
                    break
                if not footprints[session] and session not in ready_roots:
                    continue
                self.active.remove(session)
                self.deferred[session] = now
                self.grace.pop(session, None)
                suspended.add(session)
                self.events.append((now, "suspend", session, working, footprints[session]))
                working -= footprints[session]

        for session in sorted(ready_roots - self.active, key=lambda s: (self.deferred[s], s)):
            waiting = now - self.deferred[session]
            expired = cfg.max_defer is not None and waiting >= cfg.max_defer - 1e-8
            escape = len(reasoning & self.active) < 2 and not (self.active & ready_roots)
            if cfg.mpl is not None:
                admit = len(self.active) < cfg.mpl
            else:
                # C uses the idle exception for fit-only backfill once the cohort exists.
                admit = working <= cfg.alpha * self.capacity or (escape and not cfg.isolate) or expired
                if not self.active:
                    admit = True
            if session in suspended and not escape:
                continue
            if not admit:
                continue
            self.active.add(session)
            self.max_wait = max(self.max_wait, waiting)
            self.deferred.pop(session)
            if expired:
                self.grace[session] = self.turns[session]
            self.events.append((now, "deadline" if expired else "admit", session, working, waiting))
            working += footprints[session]
            self.peak_ws = max(self.peak_ws, working)
            self.peak_mpl = max(self.peak_mpl, len(self.active))
        return [k for k in ready if root(k) in self.active]

    def deadline(self, now, ready):
        if self.gate.max_defer is None:
            return None
        deadlines = [self.deferred[s] + self.gate.max_defer for s in {root(k) for k in ready}
                     if s in self.deferred and self.deferred[s] + self.gate.max_defer > now + 1e-8]
        return min(deadlines, default=None)
