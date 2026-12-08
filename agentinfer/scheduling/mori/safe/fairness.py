# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""Bound discretionary overtaking without displacing resident work."""

from dataclasses import dataclass


@dataclass(slots=True)
class _Waiter:
    since: float
    bypasses: int = 0
    dispatched: bool = False


class HybridAdmissionQueue:
    def __init__(self, quota: int):
        self.quota = quota
        self.waiters = {}
        self.bypass_holds = 0
        self._holding = None

    def enqueue(self, ref, now):
        self.waiters.setdefault(ref, _Waiter(now))

    def oldest(self, feasible):
        return min(
            (ref for ref in feasible if ref in self.waiters),
            key=lambda ref: self.waiters[ref].since,
            default=None,
        )

    def held(self, oldest, *, feasible=None):
        if self._holding is not None:
            if feasible is None or self._holding in feasible:
                return self._holding
            self._release_hold()
        if oldest is None or self.waiters[oldest].bypasses < self.quota:
            self._release_hold()
            return None
        self.bypass_holds += 1
        self._holding = oldest
        return oldest

    def _release_hold(self):
        self._holding = None

    @property
    def holding(self):
        return self._holding

    def holds_dispatched(self, ref):
        return ref == self._holding and self.waiters[ref].dispatched

    def blocks(self, ref):
        return self._holding is not None and self._holding != ref

    def admit(self, ref, oldest):
        if ref in self.waiters:
            self.waiters[ref].dispatched = True
        if self._holding is None and oldest is not None and ref != oldest and not self.waiters[oldest].dispatched:
            self.waiters[oldest].bypasses += 1

    def end_attempt(self, ref):
        """Release a canceled attempt's gate while retaining the Program's age."""
        if (waiter := self.waiters.get(ref)) is not None:
            waiter.dispatched = False
        if self._holding == ref:
            self._release_hold()

    def first_compute(self, ref):
        self.waiters.pop(ref, None)
        released = self._holding == ref
        if released:
            self._release_hold()
        return released
