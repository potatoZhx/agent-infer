# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""MORI budget derived from Program estimates and effective host capacities."""

from collections.abc import Iterator
from dataclasses import dataclass

from agentinfer.scheduling.domain import ProgramRef, ProgramStatus
from agentinfer.scheduling.mori.config import BUFFER_PER_PROGRAM, MoriHybridKVLayout
from agentinfer.scheduling.mori.factors import MoriFactors
from agentinfer.scheduling.mori.safe.reservations import protected_backfill_room
from agentinfer.scheduling.snapshot import SchedulingSnapshot

SHARED_PREFIX_ACTIVE_WINDOW_SECONDS = 300.0


@dataclass(frozen=True)
class MoriLedger:
    snapshot: SchedulingSnapshot
    factors: MoriFactors
    kv_layout: MoriHybridKVLayout | None = None

    @property
    def hbm_room(self) -> int | float:
        """Port ThunderAgent BackendState.remaining_capacity for the local rank."""
        capacity = self.snapshot.total_kv_tokens
        if capacity is None:
            return float("inf")
        state = self.factors.global_factors
        if self.kv_layout is not None:
            return (
                capacity
                - sum(self.required(ref) for ref in state.active)
                - self._transient_reserve(state.active)
                + self._shared_credit(self.snapshot.observed_at_monotonic_s)
            )
        active_tokens = sum(self.factors.for_program(ref).tokens for ref in state.active)
        return capacity - active_tokens - len(state.active) * BUFFER_PER_PROGRAM + state.shared_tokens

    @property
    def dram_room(self) -> int:
        """Port ThunderAgent BackendState.cpu_remaining_capacity."""
        capacity = self.snapshot.total_dram_kv_tokens
        if self.kv_layout is not None:
            return (
                capacity - sum(self.warm_dram_blocks(ref) for ref in self.factors.global_factors.warm)
                if capacity
                else 0
            )
        return capacity - sum(self.factors.global_factors.warm.values()) if capacity else 0

    @property
    def future_release(self) -> int:
        active = self.factors.global_factors.active
        if self.kv_layout is None or not self.kv_layout.swa_steady_blocks:
            return sum(self.factors.for_program(ref).future_credit or 0 for ref in active)
        # A mark may outlive the transition from admission to steady-state SWA.
        return sum(
            min(credit, self.required(ref)) for ref in active if (credit := self.factors.for_program(ref).future_credit)
        )

    def required(self, ref: ProgramRef) -> int:
        buffer = BUFFER_PER_PROGRAM if self.kv_layout is None else self.kv_layout.buffer_blocks
        return self.program_hbm_blocks(ref) + buffer

    def program_hbm_blocks(self, ref: ProgramRef) -> int:
        tokens = self.factors.for_program(ref).tokens
        if self.kv_layout is None:
            return tokens
        horizon = self.factors.for_program(ref).turn_horizon
        return self.kv_layout.hbm_working_set_blocks(max(tokens, horizon), steady_swa=True)

    def program_dram_blocks(self, ref: ProgramRef) -> int:
        program = self.factors.for_program(ref)
        if self.kv_layout is None:
            return program.tokens
        return self.kv_layout.dram_resident_blocks(program.retained_tokens)

    def warm_dram_blocks(self, ref: ProgramRef) -> int:
        tokens = self.factors.global_factors.warm[ref]
        return tokens if self.kv_layout is None else self.kv_layout.dram_resident_blocks(tokens)

    def _prefix_credit(self, group: str) -> int:
        if self.kv_layout is not None and group == "_empty_":
            return 0
        tokens = self.factors.global_factors.prefix_lengths.get(group, 0)
        return tokens if self.kv_layout is None else self.kv_layout.shared_prefix_blocks(tokens)

    def is_reasoning(self, ref: ProgramRef) -> bool:
        return self.snapshot.program(ref).status is ProgramStatus.REASONING

    def is_idle(self, ref: ProgramRef) -> bool:
        view = self.snapshot.program(ref)
        return view is not None and view.status is ProgramStatus.ACTING

    def _shared_group(self, ref: ProgramRef, now: float) -> str | None:
        program = self.factors.for_program(ref)
        if self.snapshot.program(ref).status is ProgramStatus.REASONING or (
            program.acting_since is not None and now - program.acting_since < SHARED_PREFIX_ACTIVE_WINDOW_SECONDS
        ):
            return program.prefix_group
        return None

    def _shared_groups(self, now: float) -> dict[str, int]:
        counts: dict[str, int] = {}
        for ref in self.factors.global_factors.active:
            group = self._shared_group(ref, now)
            if group is not None:
                counts[group] = counts.get(group, 0) + 1
        return counts

    def update_shared_prefix(self, now: float) -> None:
        """Port ThunderAgent shared_prefix_tokens using a Runtime clock sample."""
        self.factors.global_factors.shared_tokens = self._shared_credit(now)

    def _shared_credit(self, now: float) -> int:
        return sum((count - 1) * self._prefix_credit(group) for group, count in self._shared_groups(now).items())

    def _transient_reserve(self, programs) -> int:
        layout = self.kv_layout
        if layout is not None and any(self.is_reasoning(ref) for ref in programs):
            return layout.swa_transient_blocks
        return 0

    def release_prefixes(self, victims: tuple[ProgramRef, ...], now: float) -> Iterator[int]:
        """Account for shared prefix credits that disappear with victims."""
        groups = self._shared_groups(now)
        remaining = set(self.factors.global_factors.active)
        initial_reserve = self._transient_reserve(remaining)
        credit = 0
        for ref in victims:
            credit += self.required(ref)
            group = self._shared_group(ref, now)
            if group is not None:
                if groups[group] > 1:
                    credit -= self._prefix_credit(group)
                groups[group] -= 1
            remaining.discard(ref)
            yield credit + initial_reserve - self._transient_reserve(remaining)

    def safety_required(self, ref: ProgramRef) -> int:
        return max(self.required(ref), self.factors.global_factors.first_step_tokens.get(ref, 0))

    def admission_blocks(self, ref: ProgramRef, *, displaced: tuple[ProgramRef, ...] = ()) -> int:
        need = self.safety_required(ref)
        active = self.factors.global_factors.active.keys() - set(displaced)
        if self.kv_layout is None or ref in active:
            return need
        now = self.snapshot.observed_at_monotonic_s
        group = self._shared_group(ref, now)
        if group and any(self._shared_group(other, now) == group for other in active):
            need -= min(need, self._prefix_credit(group))
        return need + self._transient_reserve((ref,)) - self._transient_reserve(active)

    def backfill_room(self, holder: ProgramRef, *, room: int | float | None = None) -> int:
        state = self.factors.global_factors
        # Physical sharing of unfinished requests can make the net release
        # order-dependent. In that case use only present, unpledged room.
        releases = ()
        if self.kv_layout is not None or state.shared_tokens == 0:
            releases = tuple(
                self.required(ref) for ref in state.active if self.factors.for_program(ref).future_credit is not None
            )
        room = self.hbm_room if room is None else room
        if self.kv_layout is not None and room == float("inf"):
            return 0
        return protected_backfill_room(
            int(room),
            self.safety_required(holder),
            releases,
            usable_hbm_blocks=self.snapshot.total_kv_tokens if self.kv_layout is not None else None,
        )
