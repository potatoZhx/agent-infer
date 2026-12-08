# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""Bound discretionary overtaking without displacing resident work."""

from dataclasses import dataclass

MAX_HOT_HOLD_BYPASSES = 16


@dataclass(frozen=True, slots=True)
class PlainWaiter:
    request_id: str


@dataclass(slots=True)
class _Waiter:
    since: float
    bypasses: int = 0
    hot_bypasses: int = 0
    dispatched: bool = False


class HybridAdmissionQueue:
    def __init__(self, quota: int):
        self.quota = quota
        self.waiters = {}
        self.bypass_holds = 0
        self.hot_hold_bypasses = 0
        self._holding = None
        self._plain_waiters = 0

    def enqueue(self, ref, now):
        if ref not in self.waiters:
            self.waiters[ref] = _Waiter(now)
            if isinstance(ref, PlainWaiter):
                self._plain_waiters += 1

    @property
    def has_plain_waiters(self) -> bool:
        return self._plain_waiters > 0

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
        waiter = self.waiters.get(oldest)
        if waiter is None or (waiter.bypasses < self.quota and waiter.hot_bypasses < MAX_HOT_HOLD_BYPASSES):
            self._release_hold()
            return None
        self.bypass_holds += 1
        self._holding = oldest
        self.hot_hold_bypasses = min(MAX_HOT_HOLD_BYPASSES, waiter.hot_bypasses)
        return oldest

    def _release_hold(self):
        self._holding = None
        self.hot_hold_bypasses = 0

    def release_hold(self, ref=None) -> bool:
        if self._holding is not None and (ref is None or self._holding == ref):
            self._release_hold()
            return True
        return False

    @property
    def holding(self):
        return self._holding

    def holds_dispatched(self, ref):
        return bool(ref == self._holding and ref in self.waiters and self.waiters[ref].dispatched)

    def blocks(self, ref):
        return self._holding is not None and self._holding != ref

    def allow_hot_bypass(self, *, holder_fits):
        if holder_fits or self.hot_hold_bypasses >= MAX_HOT_HOLD_BYPASSES:
            return False
        self.hot_hold_bypasses += 1
        return True

    def admit(self, ref, oldest, *, consumes_quota=True):
        starter = self.waiters.get(ref)
        if starter is not None:
            starter.dispatched = True
        if ref == self._holding:
            self.hot_hold_bypasses = 0
        if (
            self._holding is None
            and oldest is not None
            and ref != oldest
            and not self.waiters[oldest].dispatched
            and (starter is None or starter.since > self.waiters[oldest].since)
        ):
            if consumes_quota:
                self.waiters[oldest].bypasses += 1
            else:
                self.waiters[oldest].hot_bypasses += 1

    def end_attempt(self, ref):
        """Release a canceled attempt's gate while retaining the Program's age."""
        if (waiter := self.waiters.get(ref)) is not None:
            waiter.dispatched = False
        if self._holding == ref:
            self._release_hold()

    def first_compute(self, ref):
        if self.waiters.pop(ref, None) is not None and isinstance(ref, PlainWaiter):
            self._plain_waiters -= 1
        released = self._holding == ref
        if released:
            self._release_hold()
        return released
