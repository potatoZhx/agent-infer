# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""ThunderAgent MORI Program rules for one embedded capacity domain."""

from collections.abc import Callable

from agentinfer.scheduling.admission_outcome import AdmissionDisposition, AdmissionOutcome
from agentinfer.scheduling.domain import ProgramRef, ProgramStatus
from agentinfer.scheduling.events import SchedulingEvent
from agentinfer.scheduling.mori.config import MoriConfig
from agentinfer.scheduling.mori.factors import MoriFactors, MoriGlobalFactors, MoriProgramFactors
from agentinfer.scheduling.mori.ledger import MoriHybridProgramFactors, MoriLedger
from agentinfer.scheduling.mori.safe.fairness import HybridAdmissionQueue, PlainWaiter
from agentinfer.scheduling.mori.safe.relief import (
    HYBRID_HOLDER_PEER,
    apply_placement_plan,
    displacement_plan,
    pressure_relief_plan,
)
from agentinfer.scheduling.mori.safe.reservations import age_holder
from agentinfer.scheduling.snapshot import SchedulingSnapshot
from agentinfer.scheduling.strategy import SchedulingStrategy
from agentinfer.scheduling.transitions import ProgramPlacement, TransitionController, TransitionKind, TransitionRequest


class MoriStrategy(SchedulingStrategy[MoriGlobalFactors, MoriProgramFactors]):
    """Place Programs using ThunderAgent arrival, usage, and periodic rules."""

    observes_request_arrivals = True
    host_driven_checks = True
    resolve_marked_pause = True

    def __init__(self, config: MoriConfig) -> None:
        self.config = config
        self.holder_needs_peer: Callable[[ProgramRef], bool] | None = None
        self.hybrid_admission = config.hybrid_admission if config.kv_layout is not None else None
        self.hybrid_cache = None
        self.fairness = HybridAdmissionQueue(config.hybrid_bypass_quota) if self.hybrid_admission == "fair" else None

    def ledger(self, snapshot, factors):
        physical = self.hybrid_cache if self.hybrid_admission in ("physical", "fair") else None
        return MoriLedger(
            snapshot,
            factors,
            self.config.kv_layout,
            physical_room=physical.admission_room if physical is not None else None,
            physical_need=(lambda ref: physical.admission_need(ref, factors.global_factors.active))
            if physical is not None
            else None,
        )

    def on_request_arrived(self, factors: MoriFactors, event: SchedulingEvent) -> None:
        """Port ThunderAgent update_program_before_request bookkeeping to an API arrival event."""
        ref = event.program
        program = factors.for_program(ref)
        if program is None:
            program_type = MoriHybridProgramFactors if self.config.kv_layout is not None else MoriProgramFactors
            program = program_type(prefix_group=str(event.field("prefix_group") or ""))
            factors.set_program_factors(ref, program)
        program.steps += 1
        context_chars = event.field("context_chars")
        program.context_chars = int(context_chars or 0)
        if self.config.kv_layout is not None:
            existing = program.tokens if event.previous_status is ProgramStatus.REASONING else 0
            program.tokens = max(existing, int(event.field("prompt_tokens")))
        elif context_chars is None:
            program.tokens = max(0, int(event.field("prompt_tokens")))
        else:
            program.tokens = int(program.context_chars / factors.global_factors.char_to_token_ratio)
        now = event.occurred_at_monotonic_s
        preparation_ns = event.field("frontend_preparation_ns")
        since = program.acting_since
        if program.steps == 1:
            # The first ADD of a reused name has no earlier boundary in this generation.
            since = None if ref.generation else 0.0
        if preparation_ns is None:
            # Hosts without ingress timing start the latest arrival's reasoning at dispatch.
            program.reasoning_since = None
        elif since is not None:
            ingress = now - int(preparation_ns) / 1e9
            if since <= ingress <= now:
                now = ingress
                program.reasoning_since = ingress
        program.start_reasoning(now)
        if self.fairness is not None:
            self.fairness.enqueue(ref, event.occurred_at_monotonic_s)
        state = factors.global_factors
        if self.config.relief_enabled and (
            ref not in state.active or (self.config.kv_layout is not None and ref == state.drain_holder)
        ):
            if ref not in state.active:
                state.queued_since.setdefault(ref, event.occurred_at_monotonic_s)
            previous = state.first_step_tokens.get(ref, 0)
            state.first_step_tokens[ref] = max(previous, event.field("mori_safe_first_step_tokens") or 0)

    def on_request_progress(self, factors: MoriFactors, event: SchedulingEvent) -> None:
        """Port ThunderAgent update_program_tokens_streaming to the shared event stream."""
        program = factors.for_program(event.program)
        if self.config.kv_layout is None and program is not None:
            program.tokens += int(event.field("delta"))

    def on_request_finished(self, factors: MoriFactors, event: SchedulingEvent) -> None:
        """Port ThunderAgent usage accounting, including its first cached sample per Program."""
        self._record_request_usage(factors, event)
        if self.config.relief_enabled and event.current_status is ProgramStatus.ACTING:
            self._clear_ready(factors.global_factors, event.program)
        if self.fairness is not None and event.current_status is ProgramStatus.ACTING:
            self.fairness.end_attempt(event.program)

    def _record_request_usage(self, factors: MoriFactors, event: SchedulingEvent) -> None:
        program = factors.for_program(event.program)
        if program is None:
            return
        if event.current_status is ProgramStatus.ACTING:
            program.finish_reasoning(event.occurred_at_monotonic_s)
        total = event.field("reported_total_tokens")
        if total is None:
            return
        if self.config.kv_layout is None:
            program.tokens = int(total)
        prompt = int(event.field("prompt_tokens"))
        state = factors.global_factors
        if self.config.kv_layout is None and prompt > 0 and program.context_chars > 0:
            sample = program.context_chars / prompt
            state.char_to_token_ratio = (
                0.2 * sample + 0.8 * state.char_to_token_ratio if state.ratio_initialized else sample
            )
            state.ratio_initialized = True
        if program.prefix_group and not program.sampled_prefix:
            program.sampled_prefix = True
            cached = int(event.field("cached_prefix_tokens"))
            if cached > state.prefix_lengths.get(program.prefix_group, 0):
                state.prefix_lengths[program.prefix_group] = cached

    def on_program_admitted(self, factors: MoriFactors, event: SchedulingEvent) -> None:
        """Mirror ThunderAgent _promote_to_running after the shared Runtime commits admission."""
        ref = event.program
        program = factors.for_program(ref)
        state = factors.global_factors
        if ref not in state.active:
            state.active[ref] = None
            state.warm.pop(ref, None)
            state.waiting.pop(ref, None)
        if program.reasoning_since is None:
            program.reasoning_since = event.occurred_at_monotonic_s
        if self.config.relief_enabled:
            if state.drain_holder == ref:
                state.holder_dispatched = True
            else:
                self._clear_ready(state, ref)

    on_program_resumed = on_program_admitted

    def on_program_paused(self, factors: MoriFactors, event: SchedulingEvent) -> None:
        """Mirror ThunderAgent warm and waiting queue changes on a committed transition."""
        ref = event.program
        program = factors.for_program(ref)
        state = factors.global_factors
        state.active.pop(ref, None)
        state.warm.pop(ref, None)
        state.waiting.pop(ref, None)
        program.future_credit = None
        if event.field("placement") == ProgramPlacement.ASYNC.value:
            state.warm[ref] = (
                program.materialized_tokens
                if self.config.kv_layout is not None and isinstance(program, MoriHybridProgramFactors)
                else program.tokens
            )
        else:
            state.waiting[ref] = None

    def on_program_released(self, factors: MoriFactors, event: SchedulingEvent) -> None:
        """Drop the MORI indexes when the shared Runtime releases a Program."""
        state = factors.global_factors
        state.active.pop(event.program, None)
        state.warm.pop(event.program, None)
        state.waiting.pop(event.program, None)
        factors.remove_program_factors(event.program)
        if self.fairness is not None:
            self.fairness.first_compute(event.program)
        if self.config.relief_enabled:
            self._clear_ready(state, event.program)

    def on_program_status_changed(self, factors: MoriFactors, event: SchedulingEvent) -> None:
        if self.config.relief_enabled and event.current_status is ProgramStatus.ACTING:
            self._clear_ready(factors.global_factors, event.program)
        if self.fairness is not None and event.current_status is ProgramStatus.ACTING:
            self.fairness.end_attempt(event.program)

    def native_first_step(self, factors: MoriFactors, ref: ProgramRef) -> None:
        if self.fairness is not None:
            self.fairness.first_compute(ref)
        state = factors.global_factors
        if state.drain_holder == ref and state.holder_dispatched:
            self._clear_ready(state, ref)

    @staticmethod
    def _clear_ready(state: MoriGlobalFactors, ref: ProgramRef) -> None:
        state.queued_since.pop(ref, None)
        state.first_step_tokens.pop(ref, None)
        if state.drain_holder == ref:
            state.drain_holder = None
            state.holder_dispatched = False

    def handle_admission(
        self,
        snapshot: SchedulingSnapshot,
        factors: MoriFactors,
        transitions: TransitionController,
        candidate: ProgramRef,
    ) -> AdmissionOutcome:
        """Port ThunderAgent arrival promotion and new-Program selection to one rank.

        The Runtime owns queue and admission state, so this hook requests typed
        transitions at the original decision points.
        """
        ledger = self.ledger(snapshot, factors)
        state = factors.global_factors
        if self.hybrid_admission is not None:
            core = self.hybrid_cache is not None and self.hybrid_cache.soft_bundles
            if candidate in state.active and self.fairness is not None and snapshot.total_kv_tokens is not None:
                hold = self.fairness.holding
                tagged_waiting = bool(
                    state.warm or state.waiting or (hold is not None and not isinstance(hold, PlainWaiter))
                )
                if tagged_waiting or self.fairness.has_plain_waiters or candidate in self.fairness.waiters:
                    transaction = self.hybrid_cache.transaction(state.active) if core and tagged_waiting else None
                    if transaction is not None:
                        ledger = ledger.with_admission_transaction(transaction)
                    ready = (ref for ref in (*state.warm, *state.waiting) if ledger.is_reasoning(ref))
                    feasible = self._feasible_waiters(ledger, ready)
                    oldest = self.fairness.oldest(feasible)
                    self.fairness.held(oldest, feasible=feasible)
                    hot = core and oldest is not None and self.hybrid_cache.arriving_hot_return(candidate)
                    self.fairness.admit(candidate, oldest, consumes_quota=not hot)
                    hold = self.fairness.held(oldest, feasible=feasible)
                    if (
                        transaction is not None
                        and hold is not None
                        and not isinstance(hold, PlainWaiter)
                        and hold not in state.active
                    ):
                        self.hybrid_cache.cheapest_parked_blocks = transaction.free_threshold(hold)
            if candidate not in state.active:
                outcome = self._queue(ledger, transitions, candidate)
                if snapshot.backend_healthy and snapshot.total_kv_tokens is not None:
                    self._admit_hybrid_ready(ledger, transitions)
                if candidate not in state.active:
                    return outcome
            return AdmissionOutcome(
                AdmissionDisposition.ADMITTED,
                "mori_active",
                self.hybrid_cache.arrival_need(candidate, ledger.required(candidate))
                if core
                else ledger.admission_blocks(candidate),
            )
        if (
            ledger.kv_layout is not None
            and self.config.relief_enabled
            and snapshot.total_kv_tokens is not None
            and snapshot.backend_healthy
            and state.drain_holder is None
        ):
            ledger.update_shared_prefix(snapshot.observed_at_monotonic_s)
            self._admit_hybrid_ready(ledger, transitions, extra=None if candidate in state.active else candidate)
        if (
            not self.config.relief_enabled
            or candidate in state.active
            or snapshot.total_kv_tokens is None
            or not snapshot.backend_healthy
        ):
            return self._admit_arrival(ledger, transitions, candidate)
        if holder := age_holder(ledger, self.config.aging_threshold_s):
            self._queue(ledger, transitions, candidate)
            self._drain(ledger, transitions, holder)
            outcome = AdmissionOutcome(AdmissionDisposition.QUEUED, "mori_queued", ledger.required(candidate))
        else:
            outcome = self._admit_arrival(ledger, transitions, candidate)
            if outcome.disposition is AdmissionDisposition.QUEUED:
                self._emergency(ledger, transitions)
        if candidate in state.active and outcome.disposition is AdmissionDisposition.QUEUED:
            return AdmissionOutcome(
                AdmissionDisposition.ADMITTED, "mori_safe_pressure_resume", ledger.required(candidate)
            )
        return outcome

    def _admit_arrival(
        self, ledger: MoriLedger, transitions: TransitionController, candidate: ProgramRef
    ) -> AdmissionOutcome:
        snapshot = ledger.snapshot
        factors = ledger.factors
        state = factors.global_factors
        program = factors.for_program(candidate)
        required = ledger.required(candidate)
        need = required if ledger.kv_layout is None else ledger.safety_required(candidate)
        if candidate in state.active:
            if program.reasoning_since is None:
                program.reasoning_since = snapshot.observed_at_monotonic_s
            return AdmissionOutcome(AdmissionDisposition.ADMITTED, "mori_active", required)
        if candidate in state.warm and snapshot.total_kv_tokens is not None and ledger.hbm_room >= need:
            self._resume(ledger, transitions, candidate, "mori_warm_arrival")
            return AdmissionOutcome(AdmissionDisposition.ADMITTED, "mori_warm_arrival", required)
        waiting_returner_fits = any(
            ref != candidate
            and ledger.is_reasoning(ref)
            and (ref in state.warm or factors.for_program(ref).steps > 1)
            and (ledger.required(ref) if ledger.kv_layout is None else ledger.safety_required(ref)) <= ledger.hbm_room
            for ref in (*state.warm, *state.waiting)
        )
        if (
            candidate not in state.warm
            and candidate not in state.waiting
            and snapshot.backend_healthy
            and snapshot.total_kv_tokens is not None
            and ledger.hbm_room >= need
            and not waiting_returner_fits
        ):
            self._apply(transitions, TransitionKind.ADMIT, candidate, "mori_new", snapshot.backend_id)
            return AdmissionOutcome(AdmissionDisposition.ADMITTED, "mori_new", required)
        return self._queue(ledger, transitions, candidate)

    def _queue(self, ledger, transitions, candidate):
        # Parked time ends ACTING, then the actual promotion starts REASONING.
        state = ledger.factors.global_factors
        program = ledger.factors.for_program(candidate)
        program.reasoning_since = None
        if candidate not in state.warm:
            state.waiting.setdefault(candidate, None)
        self._apply(transitions, TransitionKind.QUEUE, candidate, "mori_queued")
        return AdmissionOutcome(AdmissionDisposition.QUEUED, "mori_queued", ledger.required(candidate))

    def schedule_resume(self, snapshot, strategy_factors, transitions) -> None:
        """Resume runs inside the ordered MORI tick."""

    def repair_capacity(self, snapshot, strategy_factors, transitions) -> None:
        """Capacity repair runs inside the ordered MORI tick."""

    def handle_request_completion(self, snapshot, strategy_factors, transitions, completed) -> None:
        """Port ThunderAgent _clear_mark_and_pause and _place_off_gpu to Runtime transitions."""
        ledger = self.ledger(snapshot, strategy_factors)
        if self.hybrid_admission is not None:
            if snapshot.backend_healthy and snapshot.total_kv_tokens is not None:
                self._admit_hybrid_ready(ledger, transitions)
            return
        if not self.config.relief_enabled or snapshot.total_kv_tokens is None or not snapshot.backend_healthy:
            self._complete_marked(ledger, transitions, completed)
            return

        if ledger.kv_layout is not None:
            ledger.update_shared_prefix(snapshot.observed_at_monotonic_s)
        holder = age_holder(ledger, self.config.aging_threshold_s)
        program = strategy_factors.for_program(completed)
        if holder and program.future_credit is not None and ledger.is_idle(completed):
            if not apply_placement_plan(ledger, transitions, displacement_plan(ledger, (completed,), holder)):
                return
        else:
            self._complete_marked(ledger, transitions, completed)
        if holder:
            self._drain(ledger, transitions, holder)
        else:
            self._emergency(ledger, transitions)

    def _complete_marked(self, ledger: MoriLedger, transitions: TransitionController, completed: ProgramRef) -> None:
        program = ledger.factors.for_program(completed)
        if program.future_credit is None or not ledger.is_idle(completed):
            return
        self._apply(transitions, TransitionKind.CLEAR_PAUSE_MARK, completed, "mori_complete_mark")
        program.future_credit = None
        if ledger.dram_room >= ledger.program_dram_blocks(completed):
            self._pause(transitions, completed, ProgramPlacement.ASYNC, "mori_complete_warm")
        else:
            room = ledger.hbm_room
            freed = room + ledger.required(completed)
            if room < 0 or any(room < need <= freed for need in self._parked_demand(ledger)):
                self._pause(transitions, completed, ProgramPlacement.INACTIVE, "mori_complete_waiting")

    def handle_scheduled_check(self, snapshot, strategy_factors, transitions) -> None:
        """Port ThunderAgent _scheduled_check with one rank and local capacity observations."""
        if snapshot.total_kv_tokens is None:
            return
        ledger = self.ledger(snapshot, strategy_factors)
        if self.hybrid_admission is not None:
            if snapshot.backend_healthy:
                self._admit_hybrid_ready(ledger, transitions)
            return
        now = snapshot.observed_at_monotonic_s
        self._refresh_ledger(ledger, now)
        if not self.config.relief_enabled or not snapshot.backend_healthy:
            self._run_tick(ledger, transitions, now)
            return
        if ledger.kv_layout is not None and self._admit_hybrid_ready(ledger, transitions):
            return
        if holder := age_holder(ledger, self.config.aging_threshold_s):
            self._drain(ledger, transitions, holder)
            return
        ready = self._parked_order(ledger, now)
        self._run_tick(ledger, transitions, now)
        if ready and not any(ref in strategy_factors.global_factors.active for ref, _ in ready):
            # Legacy MORI retains its start-of-tick shared credit throughout
            # a tick. Revalidate after a legacy pause before a safety plan.
            ledger.update_shared_prefix(now)
            self._emergency(ledger, transitions, after_tick=True)

    def _refresh_ledger(self, ledger, now):
        ledger.update_shared_prefix(now)
        if ledger.kv_layout is not None:
            return
        strategy_factors = ledger.factors
        state = strategy_factors.global_factors
        for ref in (*state.warm, *state.waiting):
            program = strategy_factors.for_program(ref)
            if ledger.is_reasoning(ref) and program.reasoning_since is None and program.context_chars > 0:
                program.tokens = int(program.context_chars / state.char_to_token_ratio)

    def _run_tick(self, ledger, transitions, now):
        self._displace_idle(ledger, transitions, now)
        self._admit_parked(ledger, transitions, now)
        self._repair_hbm(ledger, transitions, now)
        self._repair_dram(ledger, transitions, now)

    def _displace_idle(self, ledger: MoriLedger, transitions: TransitionController, now: float) -> None:
        """Port ThunderAgent _step_idle_displacement, including its DRAM prerequisite and quota."""
        if self.hybrid_admission is not None:
            return
        demand = self._parked_demand(ledger)
        if not demand:
            return
        need = max(demand)
        candidates = []
        for ref in ledger.factors.global_factors.active:
            program = ledger.factors.for_program(ref)
            if not ledger.is_idle(ref) or program.acting_since is None or program.future_credit is not None:
                continue
            acting = max(0.0, now - program.acting_since)
            reasoning = program.reasoning_history[-1] if program.reasoning_history else 0.0
            score = acting / (acting + reasoning) if acting + reasoning > 0 else 0.0
            if score >= 0.5:
                candidates.append((ref, score))
        quota = max(1, len(candidates) // 2)
        for ref, _ in sorted(candidates, key=lambda candidate: -candidate[1]):
            if quota == 0 or ledger.hbm_room >= need:
                break
            if ledger.dram_room >= ledger.program_dram_blocks(ref):
                self._pause(transitions, ref, ProgramPlacement.ASYNC, "mori_idle_displacement")
                quota -= 1

    def _admit_parked(self, ledger: MoriLedger, transitions: TransitionController, now: float) -> None:
        """Port the two ordered ThunderAgent WARM and WAITING admission phases."""
        for ref, reason in self._parked_order(ledger, now):
            need = ledger.required(ref) if ledger.kv_layout is None else ledger.safety_required(ref)
            if ledger.hbm_room >= need:
                self._resume(ledger, transitions, ref, reason)

    def _feasible_waiters(self, ledger, ready):
        refs = list(ready)
        hold = self.fairness.holding
        if (
            hold is not None
            and not isinstance(hold, PlainWaiter)
            and ledger.snapshot.program(hold) is not None
            and ledger.is_reasoning(hold)
        ):
            refs.append(hold)
        capacity = ledger.snapshot.total_kv_tokens
        feasible = {ref for ref in refs if ledger.admission_blocks(ref) <= capacity}
        if self.fairness.has_plain_waiters and self.hybrid_cache is not None:
            feasible.update(self.hybrid_cache.plain_waiters(capacity))
        return feasible

    def _admit_hybrid_ready(self, ledger, transitions, *, extra=None) -> bool:
        """Admit a fitting prefix, retaining capacity when a waiter reaches its quota."""
        state = ledger.factors.global_factors
        if state.drain_holder is not None:
            return False
        transaction = None
        if (
            self.hybrid_cache is not None
            and self.hybrid_cache.soft_bundles
            and self.hybrid_admission in ("physical", "fair")
        ):
            self.hybrid_cache.wake_on_any_capacity = False
            if not state.waiting and not state.warm:
                if self.fairness is not None and isinstance(self.fairness.holding, PlainWaiter):
                    feasible = self._feasible_waiters(ledger, ())
                    self.fairness.held(self.fairness.oldest(feasible), feasible=feasible)
                self.hybrid_cache.cheapest_parked_blocks = None
                return False
            transaction = self.hybrid_cache.transaction(state.active)
            ledger = ledger.with_admission_transaction(transaction)
        ready = self._parked_order(ledger, ledger.snapshot.observed_at_monotonic_s)
        if extra is not None and all(ref != extra for ref, _ in ready):
            # The legacy P0 shortcut leaves its arriving candidate to handle_admission.
            if ledger.admission_blocks(extra) > ledger.hbm_room:
                return False
        fairness = self.fairness
        feasible = self._feasible_waiters(ledger, (ref for ref, _ in ready)) if fairness is not None else None
        oldest = fairness.oldest(feasible) if fairness is not None else None
        hold = fairness.held(oldest, feasible=feasible) if fairness is not None else None
        wake_for_peer = (
            transaction is not None and not self.hybrid_cache.scheduler.scheduler_config.enable_chunked_prefill
        )
        if hold is not None and (isinstance(hold, PlainWaiter) or hold in state.active):
            if transaction is not None:
                self.hybrid_cache.cheapest_parked_blocks = None
            if self.holder_needs_peer is not None and self.holder_needs_peer(hold):
                peers = (
                    (need, ref)
                    for ref, _ in ready
                    if ref not in state.active and (need := self.hybrid_cache.hold_peer_need(hold, ref)) is not None
                )
                selected = min(peers, key=lambda entry: entry[0], default=None)
                if selected is not None:
                    self._resume(ledger, transitions, selected[1], "mori_hybrid_hold_peer")
                    fairness.admit(selected[1], oldest)
                    return True
            if wake_for_peer and ready:
                self.hybrid_cache.wake_on_any_capacity = True
            return False

        def fits(ref):
            return transaction.fits(ref) if transaction is not None else ledger.admission_blocks(ref) <= ledger.hbm_room

        admitted = False
        for ref, reason in ready:
            if hold is not None:
                if hold in state.active or not fits(hold):
                    break
                else:
                    ref, reason = hold, "mori_hybrid_bounded_overtake"
            if not fits(ref):
                continue
            if ref not in state.active:
                self._resume(ledger, transitions, ref, reason)
                if transaction is not None:
                    transaction.grant(ref)
                admitted = True
                if fairness is not None:
                    hot = transaction is not None and self.hybrid_cache.arriving_hot_return(ref)
                    fairness.admit(ref, oldest, consumes_quota=not hot)
                    if hold is None:
                        hold = fairness.held(oldest, feasible=feasible)
                        if isinstance(hold, PlainWaiter):
                            if transaction is not None:
                                self.hybrid_cache.cheapest_parked_blocks = None
                            if wake_for_peer and any(r not in state.active for r, _ in ready):
                                self.hybrid_cache.wake_on_any_capacity = True
                            return admitted
                        continue
            if hold is not None:
                break
        if transaction is not None:
            if hold is not None:
                self.hybrid_cache.cheapest_parked_blocks = (
                    transaction.free_threshold(hold) if hold not in state.active else None
                )
                if hold in state.active and wake_for_peer and any(r not in state.active for r, _ in ready):
                    self.hybrid_cache.wake_on_any_capacity = True
            else:
                self.hybrid_cache.cheapest_parked_blocks = min(
                    (transaction.free_threshold(ref) for ref, _ in ready if ref not in state.active),
                    default=None,
                )
        return admitted

    def _parked_order(self, ledger, now):
        state = ledger.factors.global_factors
        warm = sorted(
            (ref for ref in state.warm if ledger.is_reasoning(ref)),
            key=lambda ref: ledger.factors.for_program(ref).idleness(now),
        )
        returning: list[ProgramRef] = []
        new: list[ProgramRef] = []
        for ref in state.waiting:
            if ledger.is_reasoning(ref):
                (new if ledger.factors.for_program(ref).steps <= 1 else returning).append(ref)
        returning.sort(key=lambda ref: ledger.factors.for_program(ref).idleness(now))
        returners = [(ref, "mori_admit_warm") for ref in warm] + [(ref, "mori_admit_waiting") for ref in returning]
        if self.hybrid_cache is not None:
            rank = self.hybrid_cache.admission_rank
            returners.sort(key=lambda entry: rank(entry[0]))
            new.sort(key=lambda ref: (*rank(ref), ledger.admission_blocks(ref)))
        else:
            new.sort(key=ledger.required)
        return returners + [(ref, "mori_admit_waiting") for ref in new]

    def _repair_hbm(self, ledger: MoriLedger, transitions: TransitionController, now: float) -> None:
        """Port ThunderAgent GPU overflow and victim selection with deferred HBM credit."""
        state = ledger.factors.global_factors
        while ledger.hbm_room + ledger.future_release < 0:
            candidates = [
                ref
                for ref in state.active
                if ledger.is_idle(ref)
                or (ledger.is_reasoning(ref) and ledger.factors.for_program(ref).future_credit is None)
            ]
            if not candidates:
                break
            ref = min(
                candidates,
                key=lambda ref: (ledger.is_reasoning(ref), -ledger.factors.for_program(ref).idleness(now)),
            )
            program = ledger.factors.for_program(ref)
            if ledger.is_reasoning(ref):
                self._apply(transitions, TransitionKind.MARK_FOR_PAUSE, ref, "mori_hbm_deferred")
                program.future_credit = program.tokens if ledger.kv_layout is None else ledger.required(ref)
                continue
            placement = (
                ProgramPlacement.ASYNC
                if ledger.dram_room >= ledger.program_dram_blocks(ref)
                else ProgramPlacement.INACTIVE
            )
            self._pause(transitions, ref, placement, "mori_hbm_overflow")

    def _repair_dram(self, ledger: MoriLedger, transitions: TransitionController, now: float) -> None:
        """Port ThunderAgent CPU overflow by updating the already parked Program's placement."""
        state = ledger.factors.global_factors
        while ledger.dram_room < 0 and state.warm:
            ref = min(
                state.warm,
                key=lambda ref: (ledger.is_reasoning(ref), -ledger.factors.for_program(ref).idleness(now)),
            )
            self._pause(transitions, ref, ProgramPlacement.INACTIVE, "mori_dram_overflow")

    def _parked_demand(self, ledger: MoriLedger) -> list[int]:
        state = ledger.factors.global_factors
        need = ledger.required if ledger.kv_layout is None else ledger.safety_required
        return [need(ref) for ref in (*state.warm, *state.waiting) if ledger.is_reasoning(ref)]

    def _emergency(self, ledger: MoriLedger, transitions: TransitionController, *, after_tick: bool = False) -> None:
        now = ledger.snapshot.observed_at_monotonic_s
        ready = self._parked_order(ledger, now)
        if not ready:
            return
        if ledger.kv_layout is not None and self._admit_hybrid_ready(ledger, transitions):
            return
        if self.hybrid_admission is not None:
            return
        empty = all(ledger.is_idle(ref) for ref in ledger.factors.global_factors.active)
        if any(ledger.required(ref) <= ledger.hbm_room for ref, _ in ready):
            if empty and after_tick:
                self._admit_parked(ledger, transitions, now)
            return
        plan = pressure_relief_plan(ledger, ready, force=empty)
        if plan is not None:
            apply_placement_plan(ledger, transitions, plan)

    def _drain(self, ledger: MoriLedger, transitions: TransitionController, holder: ProgramRef) -> None:
        state = ledger.factors.global_factors
        now = ledger.snapshot.observed_at_monotonic_s
        ordered = self._parked_order(ledger, now)
        if state.holder_dispatched:
            if ledger.kv_layout is not None:
                if ordered and self.holder_needs_peer is not None and self.holder_needs_peer(holder):
                    room = ledger.holder_peer_room(holder)
                    for ref, _ in ordered:
                        if ledger.safety_required(ref) <= room:
                            self._resume(ledger, transitions, ref, HYBRID_HOLDER_PEER)
                            return
                    plan = pressure_relief_plan(ledger, ordered, force=True, holder=holder)
                    if plan is not None:
                        apply_placement_plan(ledger, transitions, plan)
                return
            # The allocator owns the reservation until its first compute
            # commit. Other Programs can still use headroom charged after it.
            for ref, reason in ordered:
                if ledger.safety_required(ref) < ledger.hbm_room:
                    self._resume(ledger, transitions, ref, reason)
            return

        need = ledger.safety_required(holder)
        if need <= ledger.hbm_room:
            self._resume(ledger, transitions, holder, "mori_safe_drain_holder")
            return
        plan = pressure_relief_plan(ledger, [(holder, "")], force=True)
        if plan is not None:
            apply_placement_plan(ledger, transitions, plan)
            return
        for ref in state.active:
            if ledger.hbm_room + ledger.future_release >= need:
                break
            program = ledger.factors.for_program(ref)
            if ledger.is_reasoning(ref) and program.future_credit is None:
                result = transitions.apply(TransitionRequest(TransitionKind.MARK_FOR_PAUSE, ref, "mori_safe_drain"))
                if result.applied:
                    program.future_credit = ledger.required(ref)
        for ref, _ in ordered:
            if ref != holder and ledger.safety_required(ref) < ledger.backfill_room(holder):
                self._resume(ledger, transitions, ref, "mori_safe_protected_backfill")
        # Preserve the holder's release boundary when filling unpledged space.
        remaining = [(ref, reason) for ref, reason in ordered if ref not in state.active]
        plan = pressure_relief_plan(ledger, remaining, force=True, holder=holder)
        if plan is not None:
            apply_placement_plan(ledger, transitions, plan)

    def _resume(self, ledger, transitions, ref, reason) -> None:
        """Emit the local equivalent of a ThunderAgent INTERACTIVE mark."""
        self._apply(
            transitions, TransitionKind.RESUME, ref, reason, ledger.snapshot.backend_id, ProgramPlacement.INTERACTIVE
        )

    def _pause(self, transitions, ref, placement, reason) -> None:
        """Carry ThunderAgent ASYNC or INACTIVE placement on the shared pause transition."""
        self._apply(transitions, TransitionKind.PAUSE, ref, reason, placement=placement)

    @staticmethod
    def _apply(transitions, kind, ref, reason, backend_id=None, placement=None) -> None:
        result = transitions.apply(TransitionRequest(kind, ref, reason, backend_id, placement))
        if not result.applied:
            raise RuntimeError(f"MORI transition {kind.value} rejected for {ref}: {result.reason}")
