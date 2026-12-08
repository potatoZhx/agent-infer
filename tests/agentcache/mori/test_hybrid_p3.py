# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""P3-Core tests using vLLM's real scheduler, allocator and two-batch EngineCore."""

from collections import deque
from concurrent.futures import Future
from contextlib import nullcontext
from statistics import median
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from vllm.sampling_params import StructuredOutputsParams
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.engine.core import EngineCore
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import RequestStatus
from vllm.v1.simple_kv_offload.manager import TransferMeta
from vllm.v1.simple_kv_offload.metadata import SimpleCPUOffloadWorkerMetadata
from vllm.v1.structured_output.request import StructuredOutputRequest

from agentinfer.scheduling.domain import ProgramRef, ProgramStatus
from agentinfer.scheduling.mori.safe.fairness import MAX_HOT_HOLD_BYPASSES, PlainWaiter
from agentinfer.scheduling.transitions import ProgramPlacement
from tests.agentcache.mori.helpers import _request, key
from tests.agentcache.mori.test_hybrid_p0 import finish_transfer, program_child, seed_cpu
from tests.agentcache.mori.test_hybrid_p2 import apply_step, finish_turn, publish, run_to_completion, scheduler_for
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu", ci="ready")


class _BatchReplay:
    def __init__(self, scheduler, *, delay=4, stop=False):
        self.scheduler = scheduler
        self.delay = delay
        self.stop = stop
        self.iteration = 0
        self.acks = {}
        self.concurrent_decodes = 0
        self.overlapped_store = False
        self.core = SimpleNamespace(
            batch_queue=deque(),
            batch_queue_size=2,
            scheduler=scheduler,
            model_executor=SimpleNamespace(execute_model=self.execute),
            is_mm_encoder_only=False,
            is_pooling_model=True,
            _should_throttle_prefills=lambda: False,
            log_error_detail=lambda _: nullcontext(),
            capture_iteration_details=lambda _: nullcontext(),
            _process_aborts_queue=lambda: None,
            _attach_iteration_details=lambda *_: None,
        )

    def execute(self, step, *, non_block):
        assert non_block
        self.iteration += 1
        metadata = step.kv_connector_metadata
        if metadata.store_gpu_blocks:
            self.acks[metadata.store_event] = self.iteration + self.delay
        ready = {event: 1 for event, due in self.acks.items() if due <= self.iteration}
        loads = set(metadata.load_event_to_reqs.get(metadata.load_event, ()))
        for event in ready:
            del self.acks[event]
        decode = {
            req_id
            for req_id in step.num_scheduled_tokens
            if self.scheduler.requests[req_id].num_computed_tokens >= self.scheduler.requests[req_id].num_prompt_tokens
        }
        self.concurrent_decodes = max(self.concurrent_decodes, len(decode))
        self.overlapped_store |= bool(self.acks and step.num_scheduled_tokens)
        ids = list(step.num_scheduled_tokens)
        result = Future()
        result.set_result(
            ModelRunnerOutput(
                ids,
                {rid: i for i, rid in enumerate(ids)},
                [[7 if self.stop else 11] if rid in decode else [] for rid in ids],
                kv_connector_output=KVConnectorOutput(
                    finished_recving=loads,
                    kv_connector_worker_meta=SimpleCPUOffloadWorkerMetadata(ready),
                )
                if ready or loads
                else None,
            )
        )
        return result

    def step(self):
        EngineCore.step_with_batch_queue(self.core)


def _turn(index, pages, *, max_tokens=1, tail=1):
    name = f"turn-{index}"
    start = index * 10_000
    request = program_child(name, name, name, pages * 16 + tail, hashes=range(start, start + pages))
    request.max_tokens = max_tokens
    request._block_hasher = lambda req: [key(start + i) for i in range(len(req.block_hashes), req.num_tokens // 16)]
    request.sampling_params.stop_token_ids = [7]
    return request


def _assert_clean(scheduler):
    assert scheduler.hybrid_counters["allocation_failures"] == 0
    assert scheduler.hybrid_counters["preemptions"] == 0


def test_soft_bundle_eviction_class_and_quote_survive_reuse():
    scheduler = scheduler_for(gpu_blocks=25, p3_core=True)
    try:
        cache = scheduler.kv_cache_manager
        policy = scheduler.hybrid_occupancy
        pool = cache.block_pool
        request = _request("owner", (1, 2), 33)
        blocks = publish(pool, request, dict.fromkeys(range(6), range(2)), 16)
        scheduler.hybrid_tree.register_path(request.block_hashes)
        policy.publish(blocks.values())

        owner, warm = ProgramRef("owner", 0), ProgramRef("warm", 0)
        policy.set_placement(owner, ProgramPlacement.INTERACTIVE)
        policy.set_placement(warm, ProgramPlacement.ASYNC)
        policy.protect_bundle(owner, pool, [blocks[0, 0], blocks[0, 1], blocks[1, 0]])
        warm_req = _request("warm", (3,), 17)
        warm_block = publish(pool, warm_req, {0: [0]}, 16)[0, 0]
        policy.publish([warm_block])
        policy.protect_bundle(warm, pool, [warm_block])
        assert pool.get_num_free_blocks() == 24
        assert all(not pool.blocks[bid].ref_cnt for bid in policy.bundle(owner))
        assert "get_new_blocks" not in vars(scheduler.hybrid_offload.cpu_block_pool)
        assert "free_blocks" not in vars(scheduler.hybrid_offload.cpu_block_pool)
        assert policy.cache_class[blocks[1, 0].block_id] == 0

        borrowed = _request("borrowed", (1, 2), 33)
        budget = scheduler.hybrid_budget
        before = budget.request_reserve(borrowed, cache)
        evicted = pool.get_new_blocks(24)
        assert evicted[-3:] == [warm_block, blocks[0, 1], blocks[0, 0]]
        assert not policy.bundle(owner)
        pool.free_blocks(evicted)
        assert budget.request_reserve(borrowed, cache) == before
        scheduler.add_request(borrowed)
        replay = _BatchReplay(scheduler)
        for _ in range(20):
            replay.step()
            if borrowed.is_finished():
                break
        assert borrowed.is_finished()
        _assert_clean(scheduler)
    finally:
        scheduler.shutdown()


def test_gemma_global_envelope_delayed_acks_and_six_long_prompts():
    scheduler = scheduler_for(
        gpu_blocks=49_152, cpu_blocks=30_000, step_blocks=512, swa_window_blocks=64, model_blocks=8192, p3_core=True
    )
    try:
        requests = [_turn(i, 6999, tail=0) for i in range(6)]
        budget = scheduler.hybrid_budget
        quotes = [budget.continuation(r, scheduler.kv_cache_manager) for r in requests]
        assert budget.aggregate(quotes) == 6 * (7000 + 5 * 66) + 5 * (1024 + 6)
        assert budget.aggregate(quotes) < sum(budget.aggregate((q,)) for q in quotes)
        settled = budget.continuation(requests[0], scheduler.kv_cache_manager, computed=requests[0].num_prompt_tokens)
        assert settled.base == 7000 + 5 * 66 and not any(settled.swa_extra)
        for request in requests:
            scheduler.add_request(request)
        replay = _BatchReplay(scheduler, delay=13, stop=True)
        for _ in range(300):
            replay.step()
            if all(r.is_finished() for r in requests) and not replay.core.batch_queue:
                break
        assert all(r.status is RequestStatus.FINISHED_STOPPED for r in requests)
        assert replay.overlapped_store
        _assert_clean(scheduler)
    finally:
        scheduler.shutdown()


def test_gemma_cpu_schedule_update_and_arrival_budget(record_property):
    scheduler = scheduler_for(
        gpu_blocks=49_152, cpu_blocks=18_000, step_blocks=512, swa_window_blocks=64, model_blocks=8192, p3_core=True
    )
    try:
        active = [_turn(i, 4250, max_tokens=512) for i in range(6)]
        for request in active:
            scheduler.add_request(request)
        replay = _BatchReplay(scheduler, delay=4)
        for _ in range(220):
            replay.step()
            if replay.concurrent_decodes >= 6:
                break
        assert replay.concurrent_decodes == 6

        timings = {name: [] for name in ("schedule", "update_from_output", "add_request")}

        def measure(name, function):
            def measured(*args, **kwargs):
                start = perf_counter()
                try:
                    return function(*args, **kwargs)
                finally:
                    timings[name].append(1000 * (perf_counter() - start))

            return measured

        for name in timings:
            setattr(scheduler, name, measure(name, getattr(scheduler, name)))
        for i in range(65):
            if i < 16:
                incoming = _turn(6 + i, 4250, max_tokens=512)
                if i % 2:
                    incoming.block_hashes[:] = active[0].block_hashes[:4250]
                scheduler.add_request(incoming)
            replay.step()
        assert len(timings["add_request"]) == 16 and len(timings["schedule"]) >= 64
        for name, limit in (("schedule", 10), ("update_from_output", 3), ("add_request", 10)):
            observed = median(timings[name])
            record_property(f"{name}_median_ms", observed)
            assert observed < limit, (name, observed, limit)
        _assert_clean(scheduler)
    finally:
        scheduler.shutdown()


def test_hot_returns_do_not_consume_bypass_or_wait_for_undispatched_hold():
    scheduler = scheduler_for(gpu_blocks=100, step_blocks=2, quota=8, p3_core=True)
    try:
        finish_turn(scheduler, "hot0", "hot", 17, (1,))
        cache = scheduler.program_admission
        fairness = cache.runtime.strategy.fairness
        pool = scheduler.kv_cache_manager.block_pool
        pool.get_new_blocks(pool.get_num_free_blocks() - 20)
        waiter = program_child("waiting", "waiting", "waiting", 97, hashes=range(100, 106))
        scheduler.add_request(waiter)
        assert waiter.request_id not in scheduler.requests
        ref = waiter._mori_program_ref
        for i in range(7):
            fairness.admit(ProgramRef(f"cold-{i}", 0), ref)

        def return_hot(attempt):
            request = program_child(attempt, "hot", attempt, 17, hashes=(1,))
            scheduler.add_request(request)
            assert scheduler.requests[attempt] is request and request._mori_hot_return
            scheduler.finish_requests(attempt, RequestStatus.FINISHED_ABORTED)

        return_hot("hot1")
        assert fairness.waiters[ref].bypasses == 7
        assert fairness.waiters[ref].hot_bypasses == 1
        fairness.admit(ProgramRef("cold-7", 0), ref)
        assert fairness.held(ref) == ref and not fairness.holds_dispatched(ref)
        assert fairness.hot_hold_bypasses == 1
        return_hot("hot2")
        assert fairness.holding == ref and fairness.waiters[ref].bypasses == 8
        _assert_clean(scheduler)
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize(
    ("usable", "window", "prefix_pages", "running"), [(1100, 64, 96, 3), (1100, 64, 128, 2), (153, 2, 8, 3)]
)
def test_three_divergent_borrowers_credit_shared_sparse_slots_once(usable, window, prefix_pages, running):
    scheduler = scheduler_for(
        gpu_blocks=usable + 1, swa_window_blocks=window, model_blocks=256, lazy_offload=True, p3_core=True
    )
    try:
        manager = scheduler.kv_cache_manager
        pool = manager.block_pool
        cache = scheduler.program_admission.cache
        occupancy = scheduler.hybrid_occupancy
        prefix = _request("prefix", range(prefix_pages), prefix_pages * 16 + 1)
        publish(
            pool,
            prefix,
            {0: range(prefix_pages), **dict.fromkeys(range(1, 6), range(prefix_pages - window, prefix_pages))},
            16,
        )
        requests = [_turn(i + 1, prefix_pages, max_tokens=32) for i in range(3)]
        for i, request in enumerate(requests):
            request.block_hashes[:] = prefix.block_hashes
            request.prompt_token_ids[-1] = request._all_token_ids[-1] = i + 1
            request._block_hasher = lambda req, tail=9000 + i: [
                key(tail + j) for j in range(len(req.block_hashes), req.num_tokens // 16)
            ]
        for request in requests[:2]:
            scheduler.add_request(request)
        first = scheduler.schedule()
        assert first.num_scheduled_tokens == {r.request_id: 1 for r in requests[:2]}
        apply_step(scheduler, first)
        # Only the already-running rows can supply pinned Full-prefix credit.
        scheduler.add_request(requests[-1])
        second = scheduler.schedule()
        active = requests[:running]
        assert second.num_scheduled_tokens == {r.request_id: 1 for r in active}
        apply_step(scheduler, second)
        rows = [occupancy.child_groups(r.request_id) for r in active]
        shared = sum(len(set.intersection(*(row[g] for row in rows))) for g in range(1, 6))
        duplicate_credit = (running - 1) * shared
        assert shared > 0 and occupancy.shared_sparse_refs == duplicate_credit
        budget = scheduler.hybrid_budget
        quotes, _ = cache._core_quotes(resources_only=True)
        independent = [cache._core_quote(r) for r in active]
        assert budget.aggregate(quotes.values()) == budget.aggregate(independent) + duplicate_credit
        if running == 3:
            state = scheduler.program_admission.runtime.strategy_factors.global_factors
            assert cache.transaction(state.active).room() == (
                pool.get_num_free_blocks() - scheduler.d2h_runway() - budget.aggregate(quotes.values())
            )
        for claimant in active:
            others = cache._core_incumbents(claimant, resources_only=True)
            assert set(others) == set(active) - {claimant}
            assert budget.aggregate(others.values()) == (
                budget.aggregate(cache._core_quote(r) for r in others) + (running - 2) * shared
            )

        if running == 2:
            assert not cache.can_start(requests[-1])
            scheduler.finish_requests(active[0].request_id, RequestStatus.FINISHED_ABORTED)
            assert scheduler.schedule().num_scheduled_tokens[requests[-1].request_id] > 0
            _assert_clean(scheduler)
            return
        newcomer = _request("newcomer", (), 1)
        reserve = budget.aggregate(quotes.values())
        demand = max(budget.request_reserve(newcomer, manager), cache._native_input_quote(newcomer))
        threshold = reserve + demand + manager.watermark_blocks + scheduler.d2h_runway()
        free = pool.get_num_free_blocks()
        if free >= threshold:
            filler = pool.get_new_blocks(free - threshold + 1)
            assert not cache.can_start(newcomer)
            pool.free_blocks(filler)
        else:
            # Double-crediting the shared rows would have admitted this fourth child.
            assert threshold - duplicate_credit <= free
            assert not cache.can_start(newcomer)
            scheduler.finish_requests(active[0].request_id, RequestStatus.FINISHED_ABORTED)
        assert cache.can_start(newcomer)
        scheduler.finish_requests([request.request_id for request in active], RequestStatus.FINISHED_ABORTED)
        assert occupancy.shared_sparse_refs == 0
        _assert_clean(scheduler)
    finally:
        scheduler.shutdown()


def _register_copy(scheduler, source):
    """Register one actual native store fence for a deterministic ACK-only step."""
    offload = scheduler.hybrid_offload
    gpu = scheduler.kv_cache_manager.block_pool
    cpu = offload.cpu_block_pool.get_new_blocks(1)[0]
    gpu.touch([source])
    event = offload._store_event_counter
    offload._store_event_counter += 1
    transfer = TransferMeta([source.block_id], [cpu.block_id])
    offload._store_event_to_blocks[event] = transfer
    offload._track_store(transfer.gpu_block_ids, 1, cpu_ids=transfer.cpu_block_ids)
    return event


def _store_ack(scheduler, event):
    finish_transfer(
        scheduler, SchedulerOutput.make_empty(), kv_connector_worker_meta=SimpleCPUOffloadWorkerMetadata({event: 1})
    )


def _queue_hold(scheduler):
    held = program_child("held", "held", "held", 97, hashes=range(100, 106))
    scheduler.add_request(held)
    assert held.request_id not in scheduler.requests
    fairness = scheduler.program_admission.runtime.strategy.fairness
    ref = held._mori_program_ref
    for i in range(8):
        fairness.admit(ProgramRef(f"bypass-{i}", 0), ref)
    small = program_child("small", "small", "small", 1, hashes=())
    scheduler.add_request(small)
    assert fairness.holding == ref and not fairness.holds_dispatched(ref)
    return held, small


@pytest.mark.parametrize("runway_only", [False, True])
def test_held_waiter_wakes_on_effective_capacity_crossing(runway_only):
    scheduler = scheduler_for(gpu_blocks=61, step_blocks=4, quota=8, p3_core=True)
    try:
        pool = scheduler.kv_cache_manager.block_pool
        cache = scheduler.program_admission.cache
        if runway_only:
            active = _request("active", (1,), 17)
            scheduler.add_request(active)
            apply_step(scheduler, scheduler.schedule())
            rows = scheduler.hybrid_occupancy.child_groups(active.request_id)
            source = next(pool.blocks[bid] for bid in rows[1] if pool.blocks[bid].block_hash is not None)
        else:
            request = _request("source", (7,), 17)
            source = publish(pool, request, {0: (0,)}, 16)[0, 0]
        event = _register_copy(scheduler, source)
        assert scheduler.d2h_runway() == int(runway_only)
        filler = pool.get_new_blocks(pool.get_num_free_blocks() - 8)
        held, small = _queue_hold(scheduler)
        state = scheduler.program_admission.runtime.strategy_factors.global_factors
        tx = cache.transaction(state.active)
        threshold = tx.free_threshold(held._mori_program_ref)
        assert tx.free_threshold(small._mori_program_ref) < threshold == cache.cheapest_parked_blocks
        pool.free_blocks(filler[: threshold - 1 - scheduler._free_for_admission()])
        assert scheduler._free_for_admission() == threshold - 1
        raw = pool.get_num_free_blocks()

        _store_ack(scheduler, event)
        assert pool.get_num_free_blocks() == raw + int(not runway_only)
        assert scheduler.d2h_runway() == 0
        assert scheduler.requests[held.request_id] is held
        assert cache.fairness.holds_dispatched(held._mori_program_ref)
        assert scheduler.schedule().num_scheduled_tokens[held.request_id] > 0
        _assert_clean(scheduler)
    finally:
        scheduler.shutdown()


def test_sustained_hot_returns_yield_to_the_held_waiter():
    scheduler = scheduler_for(gpu_blocks=61, step_blocks=4, quota=8, p3_core=True)
    try:
        finish_turn(scheduler, "hot0", "hot", 17, (1,))
        pool = scheduler.kv_cache_manager.block_pool
        filler = pool.get_new_blocks(pool.get_num_free_blocks() - 20)
        held, _ = _queue_hold(scheduler)
        cache = scheduler.program_admission.cache
        fairness = cache.fairness
        # With ample room, the holder wins even before any hot bypass is used.
        pool.free_blocks(filler)
        state = scheduler.program_admission.runtime.strategy_factors.global_factors
        assert cache.transaction(state.active).fits(held._mori_program_ref)
        assert not fairness.allow_hot_bypass(holder_fits=True)
        assert fairness.hot_hold_bypasses == 0
        filler = pool.get_new_blocks(pool.get_num_free_blocks() - 20)

        for i in range(16):
            finish_turn(scheduler, f"hot-{i}", "hot", 17, (1,))
            assert fairness.hot_hold_bypasses == i + 1
            assert held.request_id not in scheduler.requests

        pending = program_child("hot-blocked", "hot", "hot-blocked", 17, hashes=(1,))
        scheduler.add_request(pending)
        assert pending.request_id not in scheduler.requests
        assert fairness.hot_hold_bypasses == 16

        source = publish(pool, _request("source", (999,), 17), {0: (0,)}, 16)[0, 0]
        event = _register_copy(scheduler, source)
        threshold = cache.cheapest_parked_blocks
        pool.free_blocks(filler[: threshold - 1 - scheduler._free_for_admission()])
        assert held.request_id not in scheduler.requests
        _store_ack(scheduler, event)
        assert scheduler.requests[held.request_id] is held
        assert pending.request_id not in scheduler.requests
        assert fairness.hot_hold_bypasses == 0
        assert scheduler.schedule().num_scheduled_tokens[held.request_id] > 0
        _assert_clean(scheduler)
    finally:
        scheduler.shutdown()


def test_d2h_issue_retires_displaced_host_aliases_before_ack():
    scheduler = scheduler_for(gpu_blocks=61, cpu_blocks=2, p3_core=True)
    try:
        cpu = scheduler.hybrid_offload.cpu_block_pool
        gpu = scheduler.kv_cache_manager.block_pool
        occupancy = scheduler.hybrid_occupancy
        tree = scheduler.hybrid_tree
        old = _request("old", (7,), 17)
        old_block = publish(cpu, old, {0: (0,)}, 16)[0, 0]
        old_node = tree.register_path(old.block_hashes)[0]
        occupancy.publish([old_block], host=True)
        assert old_node.host_groups[0][old_block.block_id] == ~old_block.block_id

        new = _request("new", (9,), 17)
        source = publish(gpu, new, {0: (0,)}, 16)[0, 0]
        scheduler.hybrid_offload.remember_store_sources((source,))
        step = scheduler.schedule()
        meta = step.kv_connector_metadata
        assert meta.store_cpu_blocks == [old_block.block_id]
        assert not old_node.host_groups and old_node.key not in tree.pages
        assert ~old_block.block_id not in occupancy.slots

        _store_ack(scheduler, meta.store_event)
        assert tree.pages[new.block_hashes[0]].host_groups[0][old_block.block_id] == ~old_block.block_id
    finally:
        scheduler.shutdown()


def test_p3_fence_observation_copies_bypass_holds():
    scheduler = scheduler_for(gpu_blocks=61, quota=8, p3_core=True)
    try:
        pool = scheduler.kv_cache_manager.block_pool
        pool.get_new_blocks(52)
        held, _ = _queue_hold(scheduler)
        fairness = scheduler.program_admission.cache.fairness
        assert fairness.holding == held._mori_program_ref and fairness.bypass_holds == 1
        scheduler._observe_fences()
        assert scheduler.hybrid_counters["bypass_holds"] == 1
    finally:
        scheduler.shutdown()


def test_finish_leases_full_rows_without_another_prefix_probe(monkeypatch):
    scheduler = scheduler_for(gpu_blocks=61, step_blocks=4, p3_core=True)
    try:
        request = program_child("finish", "owner", "finish", 33, hashes=(1, 2))
        request.sampling_params.stop_token_ids = [7]
        scheduler.add_request(request)
        output = scheduler.schedule()

        def fail_lookup(*args, **kwargs):
            pytest.fail("finishing a turn should use its native Full rows")

        monkeypatch.setattr(scheduler.kv_cache_manager.coordinator, "find_longest_cache_hit", fail_lookup)
        apply_step(scheduler, output, stop={request.request_id})
        assert request.status is RequestStatus.FINISHED_STOPPED
        policy = scheduler.hybrid_occupancy
        bundle = policy.bundle(request._mori_program_ref)
        assert len(bundle) == 2 and all(not policy.is_sparse(bid) for bid in bundle)
    finally:
        scheduler.shutdown()


def test_no_usage_completion_releases_dispatched_hold_before_h2d_ack():
    scheduler = scheduler_for("qwen", gpu_blocks=29, step_blocks=4, quota=8, p3_core=True)
    try:
        admission = scheduler.program_admission
        cache = admission.cache
        fairness = cache.fairness
        pool = scheduler.kv_cache_manager.block_pool
        size = scheduler.block_size
        held = program_child("held", "held", "held", 6 * size + 1, hashes=range(10, 16))
        seed_cpu(scheduler, held)
        source = publish(pool, _request("source", (100,), size + 1), {0: (0,)}, size)[0, 0]
        store_event = _register_copy(scheduler, source)
        filler = pool.get_new_blocks(pool.get_num_free_blocks() - 4)
        scheduler.add_request(held)
        ref = held._mori_program_ref
        assert held.request_id not in scheduler.requests
        for i in range(8):
            fairness.admit(ProgramRef(f"bypass-{i}", 0), ref)

        tagged = program_child("tagged", "tagged", "tagged", 1, hashes=())
        tagged.sampling_params.stop_token_ids = [7]
        scheduler.add_request(tagged)
        plain = _request("plain", (), 1)
        plain.sampling_params.stop_token_ids = [7]
        scheduler.add_request(plain)
        assert fairness.holding == ref and tagged.request_id not in scheduler.requests
        assert not scheduler.schedule().num_scheduled_tokens

        threshold = cache.cheapest_parked_blocks
        pool.free_blocks(filler[: threshold - 1 - scheduler._free_for_admission()])
        _store_ack(scheduler, store_event)
        assert fairness.holds_dispatched(ref)
        parked = scheduler.schedule()
        assert parked.kv_connector_metadata.load_gpu_blocks and not parked.num_scheduled_tokens
        assert held.status is RequestStatus.WAITING_FOR_REMOTE_KVS

        scheduler.finish_requests(held.request_id, RequestStatus.FINISHED_ABORTED)
        assert held.request_id in scheduler.requests
        assert scheduler.hybrid_offload.has_active_remote_lane(held.request_id)
        admission.finish(held.request_id, None, 0, 0)
        assert admission.runtime.registry.require(ref).status is ProgramStatus.ACTING
        assert fairness.holding is None and not fairness.waiters[ref].dispatched
        assert held.request_id in scheduler.requests
        assert scheduler.hybrid_offload.has_active_remote_lane(held.request_id)

        finish_transfer(scheduler, parked, finished_recving={held.request_id})
        assert held.request_id not in scheduler.requests
        replay = _BatchReplay(scheduler, stop=True)
        for _ in range(12):
            replay.step()
            if plain.is_finished() and tagged.is_finished():
                break
        assert plain.status is tagged.status is RequestStatus.FINISHED_STOPPED
        assert admission.runtime.registry.current_ref("held") == ref
        _assert_clean(scheduler)
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize("cold_bypasses", [0, 7])
def test_hot_returns_form_a_hold_without_using_cold_bypass_quota(cold_bypasses):
    _check_hot_renewals(cold_bypasses=cold_bypasses)


def test_unfitting_tagged_hot_return_parks_and_forms_a_hold():
    _check_hot_renewals(waiter_kind="hot")


def test_plain_waiter_forms_a_hold_and_runs_ahead_of_tagged_work():
    _check_hot_renewals(waiter_kind="plain")


def test_aborting_plain_hold_immediately_unblocks_parked_tagged_work():
    _check_hot_renewals(waiter_kind="plain", abort=True)


def _check_hot_renewals(*, cold_bypasses=0, waiter_kind="cold", abort=False):
    scheduler = scheduler_for(gpu_blocks=61, step_blocks=2, quota=8, lazy_offload=True, p3_core=True)
    try:
        # Keep this workload focused on competition for native rows.
        scheduler.hybrid_offload._target_free = 0
        admission = scheduler.program_admission
        cache = admission.cache
        fairness = cache.fairness
        hashes = {"a": (1,), "b": (2,)}
        for name, prefix in hashes.items():
            finish_turn(scheduler, f"warm-{name}", name, 17, prefix)
        if waiter_kind == "hot":
            finish_turn(scheduler, "warm-target", "cold", 17, hashes["a"])

        def add_hot(name, attempt):
            request = program_child(attempt, name, attempt, 17, hashes=hashes[name])
            request.max_tokens = 64
            request.sampling_params.stop_token_ids = [7]
            scheduler.add_request(request)
            return request

        current = add_hot("a", "hot-anchor")
        apply_step(scheduler, scheduler.schedule())
        if waiter_kind == "plain":
            cold = _request("cold", range(100, 123), 369)
            ref = PlainWaiter(cold.request_id)
        else:
            prefix = (1, *range(101, 123)) if waiter_kind == "hot" else range(100, 123)
            cold = program_child("cold", "cold", "cold", 369, hashes=prefix)
        cold.sampling_params.stop_token_ids = [7]
        scheduler.add_request(cold)
        state = admission.runtime.strategy_factors.global_factors
        if waiter_kind == "plain":
            assert cache.reserve_blocks(cold) == 59 and not (state.warm or state.waiting)
            assert scheduler.requests[cold.request_id] is cold and cold.status is RequestStatus.WAITING
        else:
            ref = cold._mori_program_ref
            assert cache.admission_need(ref, state.active) == (58 if waiter_kind == "hot" else 59)
            assert ref in state.warm or ref in state.waiting
            assert cold.request_id not in scheduler.requests and cold.request_id not in admission._unbound_turns
            if waiter_kind == "hot":
                assert cold._mori_hot_return
        waiter = fairness.waiters[ref]
        for i in range(cold_bypasses):
            name = f"cold-bypass-{i}"
            finish_turn(scheduler, name, name, 1, ())
        assert waiter.bypasses == cold_bypasses and waiter.hot_bypasses == 0

        for i in range(MAX_HOT_HOLD_BYPASSES):
            name = ("b", "a")[i % 2]
            incoming = add_hot(name, f"renew-{i}")
            assert incoming._mori_hot_return and scheduler.requests[incoming.request_id] is incoming
            assert waiter.bypasses == cold_bypasses and waiter.hot_bypasses == i + 1
            if i + 1 < MAX_HOT_HOLD_BYPASSES:
                assert fairness.holding is None
            step = scheduler.schedule()
            assert current.request_id in step.num_scheduled_tokens
            apply_step(scheduler, step, stop={current.request_id})
            assert current.status is RequestStatus.FINISHED_STOPPED
            admission.finish(current.request_id, 18, 17, 0)
            current = incoming
            assert cold.status is RequestStatus.WAITING
            if waiter_kind == "plain":
                assert not (state.warm or state.waiting)

        assert fairness.holding == ref and fairness.hot_hold_bypasses == MAX_HOT_HOLD_BYPASSES
        pending = add_hot("b", "hot-yields")
        assert pending._mori_hot_return and pending.request_id not in scheduler.requests
        assert pending.request_id not in admission._unbound_turns
        assert pending._mori_program_ref in state.warm or pending._mori_program_ref in state.waiting

        if waiter_kind != "plain":
            apply_step(scheduler, scheduler.schedule(), stop={current.request_id})
            assert current.status is RequestStatus.FINISHED_STOPPED
            admission.finish(current.request_id, 18, 17, 0)

        if abort:
            assert cold.num_computed_tokens == 0 and fairness.has_plain_waiters
            scheduler.finish_requests(cold.request_id, RequestStatus.FINISHED_ABORTED)
            assert pending.request_id in scheduler.requests
            remaining = (current, pending)
        else:
            with patch.object(
                scheduler, "_handle_blocked_waiting_request", wraps=scheduler._handle_blocked_waiting_request
            ) as waiting_check:
                first = scheduler.schedule()
            assert first.num_scheduled_tokens.get(cold.request_id, 0) > 0
            if waiter_kind == "plain":
                assert waiting_check.call_args_list[0].args == (cold,)
                assert current.request_id in scheduler.requests
                assert first.num_scheduled_tokens == {cold.request_id: 32}
                remaining = (cold, pending, current)
            else:
                remaining = (cold, pending, add_hot("a", "hot-continues"))
            apply_step(scheduler, first)

        assert fairness.holding is None and ref not in fairness.waiters and not fairness.has_plain_waiters
        reported = set()
        for _ in range(40):
            step = scheduler.schedule()
            stop = {
                request.request_id
                for request in remaining
                if request.request_id in step.num_scheduled_tokens
                and request.num_computed_tokens >= request.num_prompt_tokens
            }
            apply_step(scheduler, step, stop=stop)
            for request in remaining:
                if request.is_finished() and request.request_id not in reported:
                    admission.finish(request.request_id, request.num_tokens, request.num_prompt_tokens, 0)
                    reported.add(request.request_id)
            if all(r.is_finished() for r in remaining):
                break
        assert all(r.status is RequestStatus.FINISHED_STOPPED for r in remaining)
        _assert_clean(scheduler)
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize("older_plain", [False, True])
def test_native_plain_starts_count_against_an_older_waiter(older_plain):
    scheduler = scheduler_for(gpu_blocks=61, quota=8, p3_core=True)
    try:
        pool = scheduler.kv_cache_manager.block_pool
        pool.get_new_blocks(52)
        if older_plain:
            older = _request("older", range(100, 123), 369)
            ref = PlainWaiter(older.request_id)
        else:
            older = program_child("older", "older", "older", 369, hashes=range(100, 123))
            ref = ProgramRef("older", 0)
        scheduler.add_request(older)
        fairness = scheduler.program_admission.cache.fairness
        for i in range(8):
            newcomer = _request(f"native-{i}", (), 1)
            newcomer.sampling_params.stop_token_ids = [7]
            scheduler.add_request(newcomer)
            step = scheduler.schedule()
            assert step.num_scheduled_tokens == {newcomer.request_id: 1}
            apply_step(scheduler, step, stop={newcomer.request_id})
            assert fairness.waiters[ref].bypasses == i + 1
            assert older.status is RequestStatus.WAITING
        assert fairness.holding == ref
        assert fairness.has_plain_waiters is older_plain
        _assert_clean(scheduler)
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize("revalidate", ["schedule", "tick"])
def test_plain_hold_releases_when_its_prefix_credit_disappears(revalidate):
    scheduler = scheduler_for(gpu_blocks=61, step_blocks=2, lazy_offload=True, p3_core=True)
    try:
        admission = scheduler.program_admission
        cache = admission.cache
        fairness = cache.fairness
        pool = scheduler.kv_cache_manager.block_pool
        held = _request("hold", range(25), 401)
        prefix = publish(pool, held, dict.fromkeys(range(6), (0,)), 16)[0, 0]
        pool.touch([prefix])
        scheduler.add_request(held)
        ref = PlainWaiter(held.request_id)
        assert cache.reserve_blocks(held) == 60
        for i in range(8):
            fairness.admit(PlainWaiter(f"earlier-start-{i}"), ref)
        assert fairness.held(ref) == ref

        pool.free_blocks([prefix])
        assert cache.reserve_blocks(held) == 61
        peer = _request("peer", (), 1)
        peer.sampling_params.stop_token_ids = [7]
        scheduler.add_request(peer)
        state = admission.runtime.strategy_factors.global_factors
        assert not (state.warm or state.waiting)
        if revalidate == "tick":
            admission.tick()
            assert fairness.holding is None
        step = scheduler.schedule()
        assert step.num_scheduled_tokens == {peer.request_id: 1}
        assert fairness.holding is None and ref in fairness.waiters
        apply_step(scheduler, step, stop={peer.request_id})
        assert peer.status is RequestStatus.FINISHED_STOPPED
        _assert_clean(scheduler)
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize("delay_ack", [False, True])
def test_unchunked_plain_hold_gets_a_tagged_peer_in_a_full_pool(delay_ack):
    scheduler = scheduler_for(gpu_blocks=79, step_blocks=1, swa_window_blocks=16, p3_core=True)
    try:
        scheduler.scheduler_config.enable_chunked_prefill = False
        scheduler.scheduler_config.max_num_batched_tokens = 256
        scheduler.scheduler_config.long_prefill_token_threshold = 8
        scheduler.max_num_scheduled_tokens = 16
        admission = scheduler.program_admission
        cache = admission.cache
        fairness = cache.fairness
        held = _request("held", range(12), 193)
        held.sampling_params.stop_token_ids = [7]
        scheduler.add_request(held)
        ref = PlainWaiter(held.request_id)
        assert cache.reserve_blocks(held) == 78
        for i in range(8):
            fairness.admit(PlainWaiter(f"earlier-start-{i}"), ref)
        assert fairness.held(ref) == ref
        assert admission._holder_needs_peer(ref)
        assert not scheduler.schedule().num_scheduled_tokens
        if delay_ack:
            pool = scheduler.kv_cache_manager.block_pool
            source = publish(pool, _request("store", (100,), 17), {0: (0,)}, 16)[0, 0]
            event = _register_copy(scheduler, source)
            assert scheduler._free_for_admission() == 77

        peer = program_child("peer", "peer", "peer", 1, hashes=())
        peer.sampling_params.stop_token_ids = [7]
        with patch.object(cache, "dispatch_hold_peer", wraps=cache.dispatch_hold_peer) as dispatch:
            scheduler.add_request(peer)
            if delay_ack:
                assert set(scheduler.requests) == {"held"} and fairness.holding == ref
                assert cache.cheapest_parked_blocks is None and cache.wake_on_any_capacity
                assert not scheduler.schedule().num_scheduled_tokens
                _store_ack(scheduler, event)
                assert scheduler._free_for_admission() == 78
                assert not cache.wake_on_any_capacity
        dispatch.assert_called_once_with(ref, peer)
        assert set(scheduler.requests) == {"held", "peer"}
        assert cache.is_borrowing_peer(peer)
        step = scheduler.schedule()
        assert step.num_scheduled_tokens == {"held": 8, "peer": 1}
        assert fairness.holding is None
        apply_step(scheduler, step, stop={peer.request_id})
        assert peer.status is RequestStatus.FINISHED_STOPPED
        run_to_completion(scheduler, held)
    finally:
        scheduler.shutdown()


def _compile_grammar_async(request):
    future = Future()
    request.status = RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
    request.structured_output_request = StructuredOutputRequest(StructuredOutputsParams(choice=["ok"]), future)
    return future


@pytest.mark.parametrize(
    ("wait_for_grammar", "peer_max_tokens"),
    [(False, 1), (True, 1), (False, 192), (False, 208)],
    ids=["d2h-ack", "grammar-ready", "serial-peer", "infeasible-peer"],
)
def test_unchunked_tagged_holder_rechecks_parked_peer(wait_for_grammar, peer_max_tokens):
    scheduler = scheduler_for(gpu_blocks=79, step_blocks=1, swa_window_blocks=16, p3_core=True)
    try:
        scheduler.scheduler_config.enable_chunked_prefill = False
        scheduler.scheduler_config.max_num_batched_tokens = 256
        scheduler.scheduler_config.long_prefill_token_threshold = 8
        scheduler.max_num_scheduled_tokens = 16
        admission = scheduler.program_admission
        cache = admission.cache
        fairness = cache.fairness
        pool = scheduler.kv_cache_manager.block_pool
        source = publish(pool, _request("store", (100,), 17), {0: (0,)}, 16)[0, 0]
        event = _register_copy(scheduler, source)

        held = program_child("held", "held", "held", 193, hashes=range(12))
        held.sampling_params.stop_token_ids = [7]
        future = _compile_grammar_async(held) if wait_for_grammar else None
        scheduler.add_request(held)
        assert scheduler._free_for_admission() == 77 and cache.reserve_blocks(held) == 78
        ref = held._mori_program_ref
        for i in range(8):
            fairness.admit(ProgramRef(f"earlier-start-{i}", 0), ref)
        peer = program_child("peer", "peer", "peer", 1, hashes=())
        peer.max_tokens = peer.sampling_params.max_tokens = peer_max_tokens
        peer._block_hasher = lambda req: [key(200 + i) for i in range(len(req.block_hashes), req.num_tokens // 16)]
        peer.sampling_params.stop_token_ids = [7]
        scheduler.add_request(peer)
        peer_need = cache.reserve_blocks(peer)
        assert peer_need == {1: 6, 192: 78, 208: 84}[peer_max_tokens]
        assert fairness.holding == ref and not fairness.holds_dispatched(ref)
        assert not scheduler.requests and cache.cheapest_parked_blocks == 78

        _store_ack(scheduler, event)
        assert scheduler._free_for_admission() == 78
        assert fairness.holds_dispatched(ref) and scheduler.requests == {held.request_id: held}
        wake_on_capacity = cache.wake_on_any_capacity
        if future is not None:
            assert held.status is RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
            assert not scheduler.schedule().num_scheduled_tokens
            assert peer.request_id not in scheduler.requests and scheduler._free_for_admission() == 78
            future.set_result(object())
            assert scheduler._free_for_admission() == 78

        if peer_need > 78:
            with patch.object(admission, "tick", wraps=admission.tick) as tick:
                for _ in range(8):
                    assert not scheduler.schedule().num_scheduled_tokens
                    assert scheduler._free_for_admission() == 78
                tick.assert_called_once_with()
            assert fairness.holding == ref and scheduler.requests == {held.request_id: held}
            _assert_clean(scheduler)
            return

        step = scheduler.schedule()
        if peer_max_tokens == 192:
            assert step.num_scheduled_tokens == {held.request_id: 8}
            assert scheduler.requests[peer.request_id] is peer
            apply_step(scheduler, step)
            run_to_completion(scheduler, held)
            assert peer.num_computed_tokens == peer.num_output_tokens == 0
            replay = _BatchReplay(scheduler)
            for _ in range(peer_max_tokens + 20):
                replay.step()
                if peer.is_finished():
                    break
            assert peer.status is RequestStatus.FINISHED_LENGTH_CAPPED
            assert peer.num_output_tokens == 192
            _assert_clean(scheduler)
            return

        assert step.num_scheduled_tokens == {held.request_id: 8, peer.request_id: 1}
        assert wake_on_capacity and not cache.wake_on_any_capacity and fairness.holding is None
        apply_step(scheduler, step, stop={peer.request_id})
        assert peer.status is RequestStatus.FINISHED_STOPPED
        run_to_completion(scheduler, held)
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize("older_plain", [False, True])
@pytest.mark.parametrize("compiled_grammar", [False, True])
def test_native_plain_batch_stops_at_eight_overtakes(older_plain, compiled_grammar):
    scheduler = scheduler_for(gpu_blocks=61, quota=8, lazy_offload=True, p3_core=True)
    try:
        pool = scheduler.kv_cache_manager.block_pool
        filler = pool.get_new_blocks(16)
        if older_plain:
            older = _request("older", range(100, 123), 369)
            ref = PlainWaiter(older.request_id)
        else:
            older = program_child("older", "older", "older", 369, hashes=range(100, 123))
            ref = ProgramRef("older", 0)
        older.sampling_params.stop_token_ids = [7]
        scheduler.add_request(older)
        cache = scheduler.program_admission.cache
        fairness = cache.fairness
        assert cache.reserve_blocks(older) == 59
        waiter = fairness.waiters[ref]
        for i in range(7):
            younger = _request(f"prior-{i}", (), 1)
            younger.sampling_params.stop_token_ids = [7]
            scheduler.add_request(younger)
            step = scheduler.schedule()
            assert step.num_scheduled_tokens == {younger.request_id: 1}
            apply_step(scheduler, step, stop={younger.request_id})
        assert waiter.bypasses == 7 and fairness.holding is None

        batch = [_request(f"batch-{i}", (), 1) for i in range(6)]
        futures = []
        for request in batch:
            request.sampling_params.stop_token_ids = [7]
            if compiled_grammar:
                futures.append(_compile_grammar_async(request))
            scheduler.add_request(request)
        for future in futures:
            future.set_result(object())
        assert all(cache.plain_waiter_eligible(request) for request in batch)
        assert pool.get_num_free_blocks() >= 6 * cache.reserve_blocks(batch[0])
        step = scheduler.schedule()
        assert step.num_scheduled_tokens == {batch[0].request_id: 1}
        assert waiter.bypasses == 8 and fairness.holding == ref and fairness.bypass_holds == 1
        if not older_plain:
            assert cache.cheapest_parked_blocks == 59 + cache.reserve_blocks(batch[0])
        apply_step(scheduler, step, stop={batch[0].request_id})
        pool.free_blocks(filler)
        # The fixture frees its filler outside the native capacity events.
        scheduler.program_admission.tick()
        run_to_completion(scheduler, older, *batch[1:])
    finally:
        scheduler.shutdown()


def test_native_fifo_batch_records_no_overtakes():
    scheduler = scheduler_for(gpu_blocks=61, quota=8, p3_core=True)
    try:
        batch = [_request(f"fifo-{i}", (), 1) for i in range(9)]
        for request in batch:
            request.sampling_params.stop_token_ids = [7]
            scheduler.add_request(request)
        fairness = scheduler.program_admission.cache.fairness
        waiter = fairness.waiters[PlainWaiter(batch[-1].request_id)]
        step = scheduler.schedule()
        assert list(step.num_scheduled_tokens) == [request.request_id for request in batch[:8]]
        assert waiter.bypasses == 0 and fairness.bypass_holds == 0 and fairness.holding is None
        apply_step(scheduler, step, stop=step.num_scheduled_tokens)
        run_to_completion(scheduler, batch[-1])
    finally:
        scheduler.shutdown()


def test_compiling_plain_grammar_cannot_hold_and_defers_to_ready_peers():
    scheduler = scheduler_for(gpu_blocks=61, quota=8, p3_core=True)
    try:
        request = _request("compiling", (), 1)
        future = _compile_grammar_async(request)
        scheduler.add_request(request)
        cache = scheduler.program_admission.cache
        fairness = cache.fairness
        ref = PlainWaiter(request.request_id)
        for i in range(8):
            fairness.admit(PlainWaiter(f"earlier-start-{i}"), ref)
        assert not cache.plain_waiter_eligible(request) and ref not in set(cache.plain_waiters(60))
        for i in range(2):
            peer = _request(f"peer-{i}", (), 1)
            peer.sampling_params.stop_token_ids = [7]
            scheduler.add_request(peer)
            step = scheduler.schedule()
            assert step.num_scheduled_tokens == {peer.request_id: 1}
            assert fairness.bypass_holds == 0 and fairness.holding is None
            apply_step(scheduler, step, stop={peer.request_id})
            assert peer.status is RequestStatus.FINISHED_STOPPED

        future.set_exception(ValueError("grammar compilation failed"))
        assert not cache.plain_waiter_eligible(request) and ref not in set(cache.plain_waiters(60))
        step = scheduler.schedule()
        assert not step.num_scheduled_tokens
        apply_step(scheduler, step)
        assert request.status is RequestStatus.FINISHED_ERROR and fairness.holding is None
        assert fairness.bypass_holds == 0
        _assert_clean(scheduler)
    finally:
        scheduler.shutdown()


def test_grammar_ready_request_checks_capacity_before_native_allocation():
    scheduler = scheduler_for(gpu_blocks=61, p3_core=True)
    try:
        manager = scheduler.kv_cache_manager
        filler = manager.block_pool.get_new_blocks(12)
        assert manager.block_pool.get_num_free_blocks() == 48
        request = _request("grammar", range(23), 369)
        request.sampling_params.stop_token_ids = [7]
        future = _compile_grammar_async(request)
        scheduler.add_request(request)
        assert scheduler.program_admission.cache.reserve_blocks(request) == 59
        future.set_result(object())

        peer = _request("peer", (), 1)
        peer.sampling_params.stop_token_ids = [7]
        scheduler.add_request(peer)
        with (
            patch.object(scheduler, "hybrid_can_start", wraps=scheduler.hybrid_can_start) as can_start,
            patch.object(manager, "allocate_slots", wraps=manager.allocate_slots) as allocate,
        ):
            step = scheduler.schedule()
        assert request.status is RequestStatus.WAITING and request.num_computed_tokens == 0
        assert can_start.call_args_list[0].args == (request,)
        assert [call.args[0] for call in allocate.call_args_list] == [peer]
        assert step.num_scheduled_tokens == {peer.request_id: 1}
        apply_step(scheduler, step, stop={peer.request_id})
        assert peer.status is RequestStatus.FINISHED_STOPPED
        manager.block_pool.free_blocks(filler)
        run_to_completion(scheduler, request)
    finally:
        scheduler.shutdown()
