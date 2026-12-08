# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""MORI budget derived from Program estimates and effective host capacities."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace

from agentinfer.scheduling.domain import ProgramRef, ProgramStatus
from agentinfer.scheduling.mori.config import MoriHybridKVLayout
from agentinfer.scheduling.mori.factors import MoriFactors, MoriProgramFactors
from agentinfer.scheduling.mori.safe.reservations import protected_backfill_room
from agentinfer.scheduling.snapshot import SchedulingSnapshot

BUFFER_PER_PROGRAM = 100
SHARED_PREFIX_ACTIVE_WINDOW_SECONDS = 300.0


@dataclass
class MoriHybridProgramFactors(MoriProgramFactors):
    # Cache accounting uses observed materialization. Admission uses the live turn demand in tokens.
    materialized_tokens: int = 0
    native_teardown_pending: bool = False


@dataclass(frozen=True)
class MoriLedger:
    snapshot: SchedulingSnapshot
    factors: MoriFactors
    kv_layout: MoriHybridKVLayout | None = None
    physical_room: Callable[[dict], int] | None = None
    physical_need: Callable[[ProgramRef], int | None] | None = None

    def with_admission_transaction(self, transaction):
        return replace(self, physical_room=lambda _: transaction.room(), physical_need=transaction.need)

    @property
    def hbm_room(self) -> int | float:
        """Port ThunderAgent BackendState.remaining_capacity for the local rank."""
        if self.physical_room is not None:
            return self.physical_room(self.factors.global_factors.active)
        capacity = self.snapshot.total_kv_tokens
        if capacity is None:
            return float("inf")
        state = self.factors.global_factors
        if self.kv_layout is not None:
            return capacity - sum(self.required(ref) for ref in state.active)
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
        idle = self.is_idle(ref)
        if idle and self.physical_room is not None:
            return self.kv_layout.hbm_hit_bundle_blocks(tokens)
        steady = bool(self.kv_layout.swa_steady_blocks) and idle
        return self.kv_layout.hbm_working_set_blocks(tokens, steady_swa=steady)

    def program_dram_blocks(self, ref: ProgramRef) -> int:
        program = self.factors.for_program(ref)
        if self.kv_layout is None:
            return program.tokens
        tokens = program.materialized_tokens if isinstance(program, MoriHybridProgramFactors) else program.tokens
        return self.kv_layout.dram_resident_blocks(tokens)

    def warm_dram_blocks(self, ref: ProgramRef) -> int:
        tokens = self.factors.global_factors.warm[ref]
        return tokens if self.kv_layout is None else self.kv_layout.dram_resident_blocks(tokens)

    def _prefix_credit(self, group: str) -> int:
        return self.factors.global_factors.prefix_lengths.get(group, 0)

    def is_reasoning(self, ref: ProgramRef) -> bool:
        return self.snapshot.program(ref).status is ProgramStatus.REASONING

    def is_idle(self, ref: ProgramRef) -> bool:
        if self.kv_layout is None:
            return self.snapshot.program(ref).status is ProgramStatus.ACTING
        view = self.snapshot.program(ref)
        if view is None or view.status is not ProgramStatus.ACTING:
            return False
        program = self.factors.for_program(ref)
        return not isinstance(program, MoriHybridProgramFactors) or not program.native_teardown_pending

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
        state = self.factors.global_factors
        if self.kv_layout is not None:
            # Historical prefix groups cannot identify shared native blocks.
            state.shared_tokens = 0
            return
        counts = self._shared_groups(now)
        state.shared_tokens = sum((count - 1) * self._prefix_credit(group) for group, count in counts.items())

    def release_prefixes(self, victims: tuple[ProgramRef, ...], now: float) -> Iterator[int]:
        """Account for shared prefix credits that disappear with victims."""
        if self.kv_layout is not None:
            credit = 0
            for ref in victims:
                credit += self.required(ref)
                yield credit
            return
        groups = self._shared_groups(now)
        credit = 0
        for ref in victims:
            credit += self.required(ref)
            group = self._shared_group(ref, now)
            if group is not None:
                if groups[group] > 1:
                    credit -= self._prefix_credit(group)
                groups[group] -= 1
            yield credit

    def safety_required(self, ref: ProgramRef) -> int:
        return max(self.required(ref), self.factors.global_factors.first_step_tokens.get(ref, 0))

    def admission_blocks(self, ref: ProgramRef) -> int:
        need = self.physical_need(ref) if self.physical_need is not None else None
        return self.safety_required(ref) if need is None else need

    def holder_peer_room(self, holder: ProgramRef) -> int | float:
        # hbm_room already charges the active holder's working set.
        return self.hbm_room - (self.safety_required(holder) - self.required(holder))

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
