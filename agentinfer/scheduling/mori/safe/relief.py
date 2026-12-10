# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""Plan atomically applied Program placements under KV pressure."""

from collections.abc import Sequence

from agentinfer.scheduling.domain import ProgramRef
from agentinfer.scheduling.mori.ledger import MoriLedger
from agentinfer.scheduling.transitions import ProgramPlacement, TransitionController, TransitionKind, TransitionRequest


def displacement_plan(
    ledger: MoriLedger, victims: tuple[ProgramRef, ...], target: ProgramRef
) -> list[TransitionRequest]:
    """Find the host or inactive placement for each victim in order."""
    state = ledger.factors.global_factors
    now = ledger.snapshot.observed_at_monotonic_s
    dram = ledger.dram_room
    warm = sorted(
        (ref for ref in state.warm if ref != target),
        key=lambda ref: (ledger.is_reasoning(ref), -ledger.factors.for_program(ref).idleness(now)),
    )
    plan: list[TransitionRequest] = []
    index = 0
    retained = set(state.warm) - {target} if ledger.kv_layout is not None else None
    for victim in victims:
        if retained is not None:
            size = 0
            capacity = ledger.snapshot.total_dram_kv_tokens or 0
            room = capacity - ledger.host_commitment(retained | {victim})
        else:
            size = ledger.program_dram_blocks(victim)
            room = dram
        probe = index
        while room < size and probe < len(warm):
            candidate = warm[probe]
            # Preserve ready warm requests unless their own reclaim can
            # immediately be followed by a distinct safe admission.
            if ledger.is_reasoning(candidate):
                break
            probe += 1
            if retained is not None:
                room = capacity - ledger.host_commitment((retained - set(warm[index:probe])) | {victim})
            else:
                room += ledger.warm_dram_blocks(candidate)
        if room >= size:
            plan.extend(
                TransitionRequest(
                    TransitionKind.PAUSE, ref, "mori_safe_reclaim_warm", placement=ProgramPlacement.INACTIVE
                )
                for ref in warm[index:probe]
            )
            if retained is not None:
                retained.difference_update(warm[index:probe])
                retained.add(victim)
            index = probe
            dram = room - size
            placement = ProgramPlacement.ASYNC
        else:
            placement = ProgramPlacement.INACTIVE
        plan.append(TransitionRequest(TransitionKind.PAUSE, victim, "mori_safe_displace", placement=placement))
    return plan


def _acting_candidates(ledger: MoriLedger, force: bool) -> tuple[ProgramRef, ...]:
    now = ledger.snapshot.observed_at_monotonic_s
    room = ledger.dram_room
    candidates = []
    for ref in ledger.factors.global_factors.active:
        program = ledger.factors.for_program(ref)
        if not ledger.is_idle(ref) or (program.future_credit is not None and not force):
            continue
        elapsed = max(0.0, now - program.acting_since) if program.acting_since is not None else 0
        reasoning = program.reasoning_history[-1] if program.reasoning_history else 0
        ratio = elapsed / (elapsed + reasoning) if elapsed + reasoning > 0 else 0
        if force or (
            program.acting_since is not None
            and ratio >= 0.5
            and room >= 0
            and (ledger.kv_layout is not None or room < ledger.program_dram_blocks(ref))
        ):
            candidates.append((ref, ratio))
    return tuple(ref for ref, _ in sorted(candidates, key=lambda row: -row[1]))


def pressure_relief_plan(
    ledger: MoriLedger,
    ordered: Sequence[tuple[ProgramRef, str]],
    *,
    force: bool,
    holder: ProgramRef | None = None,
) -> list[TransitionRequest] | None:
    """Find the first eligible resume and the smallest prefix of victims it needs."""
    room = ledger.hbm_room
    now = ledger.snapshot.observed_at_monotonic_s
    candidates = _acting_candidates(ledger, force)
    budgets = []
    for credit in ledger.release_prefixes(candidates, now):
        projected = room + credit
        budgets.append(ledger.backfill_room(holder, room=projected) - 1 if holder is not None else projected)

    for ref, _ in ordered:
        if ref == holder:
            continue
        for end, budget in enumerate(budgets, 1):
            need = ledger.admission_blocks(ref, displaced=candidates[:end])
            if budget >= need:
                plan = displacement_plan(ledger, candidates[:end], ref)
                reason = "mori_safe_protected_backfill" if holder is not None else "mori_safe_pressure_resume"
                plan.append(
                    TransitionRequest(
                        TransitionKind.RESUME, ref, reason, ledger.snapshot.backend_id, ProgramPlacement.INTERACTIVE
                    )
                )
                return plan
    return None


def apply_placement_plan(
    ledger: MoriLedger, transitions: TransitionController, requests: Sequence[TransitionRequest]
) -> bool:
    if not transitions.apply_atomic(tuple(requests)):
        ledger.factors.global_factors.atomic_rejections += 1
        return False
    ledger.update_shared_prefix(ledger.snapshot.observed_at_monotonic_s)
    return True
