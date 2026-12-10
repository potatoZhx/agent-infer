# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""MORI budget derived from Program estimates and effective host capacities."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from functools import cached_property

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
            return capacity - self._commitment(state.active)
        active_tokens = sum(self.factors.for_program(ref).tokens for ref in state.active)
        return capacity - active_tokens - len(state.active) * BUFFER_PER_PROGRAM + state.shared_tokens

    @property
    def dram_room(self) -> int:
        """Port ThunderAgent BackendState.cpu_remaining_capacity."""
        capacity = self.snapshot.total_dram_kv_tokens
        if self.kv_layout is not None:
            return capacity - self.host_commitment(self.factors.global_factors.warm) if capacity else 0
        return capacity - sum(self.factors.global_factors.warm.values()) if capacity else 0

    @property
    def future_release(self) -> int:
        active = self.factors.global_factors.active
        if self.kv_layout is None:
            return sum(self.factors.for_program(ref).future_credit or 0 for ref in active)
        marked = {ref for ref in active if self.factors.for_program(ref).future_credit is not None}
        return self._commitment(active) - self._commitment(active.keys() - marked) if marked else 0

    def required(self, ref: ProgramRef) -> int:
        buffer = BUFFER_PER_PROGRAM
        if self.kv_layout is not None:
            buffer = 0 if self.is_idle(ref) else self.kv_layout.buffer_blocks
        return self.program_hbm_blocks(ref) + buffer

    def program_hbm_blocks(self, ref: ProgramRef) -> int:
        program = self.factors.for_program(ref)
        tokens = program.tokens
        if self.kv_layout is None:
            return tokens
        if self.is_idle(ref):
            full = self.kv_layout.forward_pages(tokens) * self.kv_layout.full_groups
            if (facts := self._sections(ref)) is not None:
                return full + facts[1]
            return full + self.kv_layout.dram_resident_blocks(tokens) - self.kv_layout.full_blocks_for_tokens(tokens)
        return self.kv_layout.hbm_working_set_blocks(self._horizon(ref), steady_swa=True)

    def _horizon(self, ref: ProgramRef) -> int:
        program = self.factors.for_program(ref)
        slack = max(512, self.kv_layout.block_size)
        return max(program.tokens, min(program.turn_horizon, program.tokens + slack))

    @cached_property
    def _section_cache(self) -> dict[ProgramRef, tuple[set[tuple[object, int]], int]]:
        return {}

    def _sections(self, ref: ProgramRef) -> tuple[set[tuple[object, int]], int] | None:
        provider = self.factors.global_factors.retained_sections
        if provider is None:
            return None
        if ref not in self._section_cache:
            self._section_cache[ref] = provider(ref)
        return self._section_cache[ref]

    def host_commitment(self, refs: Iterable[ProgramRef]) -> int:
        sections: set[tuple[object, int]] = set()
        unverified = 0
        for ref in refs:
            if (facts := self._sections(ref)) is not None:
                sections.update(facts[0])
            else:
                unverified += self.kv_layout.dram_resident_blocks(self.factors.for_program(ref).retained_tokens)
        return len(sections) + unverified

    def program_dram_blocks(self, ref: ProgramRef) -> int:
        program = self.factors.for_program(ref)
        if self.kv_layout is None:
            return program.tokens
        warm = self.factors.global_factors.warm
        return 0 if ref in warm else self.host_commitment((*warm, ref)) - self.host_commitment(warm)

    def warm_dram_blocks(self, ref: ProgramRef) -> int:
        tokens = self.factors.global_factors.warm[ref]
        if self.kv_layout is None:
            return tokens
        warm = self.factors.global_factors.warm
        return self.host_commitment(warm) - self.host_commitment(warm.keys() - {ref})

    def _prefix_credit(self, group: str) -> int:
        return self.factors.global_factors.prefix_lengths.get(group, 0)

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
        if self.kv_layout is not None:
            return self._physical_sharing(self.factors.global_factors.active)
        return sum((count - 1) * self._prefix_credit(group) for group, count in self._shared_groups(now).items())

    @cached_property
    def _attachment_cache(self) -> dict[ProgramRef, set[int]]:
        return {}

    def _physical_sharing(self, refs: Iterable[ProgramRef]) -> int:
        provider = self.factors.global_factors.full_attachments
        if provider is None:
            return 0
        unique: set[int] = set()
        total = 0
        for ref in refs:
            if ref not in self._attachment_cache:
                program = self.factors.for_program(ref)
                acting = self.is_idle(ref)
                pages = self.kv_layout.forward_pages(program.tokens if acting else self._horizon(ref) + 1)
                self._attachment_cache[ref] = provider(ref, program.native_requests, acting, pages)
            ids = self._attachment_cache[ref]
            total += len(ids)
            unique.update(ids)
        return total - len(unique)

    def _transient_reserve(self, programs: Iterable[ProgramRef]) -> int:
        layout = self.kv_layout
        if layout is None or not layout.swa_transient_blocks:
            return 0
        demand = [
            layout.forward_pages(tokens)
            for ref in programs
            for tokens in self.factors.for_program(ref).prefill_pending.values()
        ]
        bounds = layout.swa_steady_blocks or layout.swa_window_blocks
        cap = layout.swa_inflight_pages or layout.swa_transient_blocks
        return min(
            layout.swa_transient_blocks,
            sum(min(cap, sum(max(0, pages - steady) for pages in demand)) for steady in bounds),
        )

    def _commitment(self, refs) -> int:
        return sum(self.required(ref) for ref in refs) + self._transient_reserve(refs) - self._physical_sharing(refs)

    def release_prefixes(self, victims: tuple[ProgramRef, ...], now: float) -> Iterator[int]:
        """Account for shared prefix credits that disappear with victims."""
        if self.kv_layout is not None:
            remaining = set(self.factors.global_factors.active)
            initial = self._commitment(remaining)
            for ref in victims:
                remaining.discard(ref)
                yield initial - self._commitment(remaining)
            return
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
        with_candidate = active | {ref}
        return (
            need
            + self._transient_reserve(with_candidate)
            - self._transient_reserve(active)
            - (self._physical_sharing(with_candidate) - self._physical_sharing(active))
        )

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
