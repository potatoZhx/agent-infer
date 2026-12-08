# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""Exercise P2 against the native hybrid pools, coordinator and Runtime."""

import asyncio
from argparse import Namespace
from collections import Counter, deque
from concurrent.futures import Future
from contextlib import nullcontext
from copy import copy
from pathlib import Path
from subprocess import run
from types import SimpleNamespace

import pytest
from vllm.config import KVTransferConfig
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core import kv_cache_utils
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, make_block_hash_with_group_id
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.engine.core import EngineCore
from vllm.v1.engine.parallel_sampling import ParentRequest
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.simple_kv_offload.metadata import SimpleCPUOffloadWorkerMetadata

from agentinfer.agentcache.entrypoints.cli.serve_profile import AgentInferServeError
from agentinfer.agentcache.mori.engine.hybrid import MoriHybridAsyncScheduler
from agentinfer.agentcache.mori.engine.hybrid_kv.budget import HybridKVAdmissionBudget
from agentinfer.agentcache.mori.ipc import (
    ATTEMPT_ARG,
    CHILD_COUNT_ARG,
    CONTEXT_CHARS_ARG,
    PREFIX_ARG,
    PROGRAM_ARG,
)
from agentinfer.agentcache.mori.runtime.bridge import MoriHybridAsyncSchedulerBridge
from agentinfer.agentcache.mori.runtime.controller import InvalidMoriAdmission
from agentinfer.agentcache.mori.serving.admission_api import _bind_add, _ChatAdd, _current_chat
from agentinfer.agentcache.mori.serving.profile import configure_embedded
from agentinfer.scheduling.domain import ProgramRef, ProgramState
from agentinfer.scheduling.mori.config import MoriConfig
from agentinfer.scheduling.mori.safe.fairness import HybridAdmissionQueue
from tests.agentcache.mori.helpers import _request
from tests.agentcache.mori.test_hybrid_p0 import finish_transfer, native_configs, program_child, seed_cpu
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu", ci="ready")


def scheduler_for(kind="gemma", *, quota=8, lazy_offload=False, **options):
    config, kv = native_configs(kind, **options)
    config.additional_config["agentcache"]["mori"]["hybrid_bypass_quota"] = quota
    config.kv_transfer_config.kv_connector_extra_config["lazy_offload"] = lazy_offload
    return MoriHybridAsyncSchedulerBridge(
        config, kv, SimpleNamespace(accept_tokens=lambda *_: True), config.cache_config.block_size
    )


def apply_step(scheduler, step, *, stop=()):
    requests = list(step.num_scheduled_tokens)
    meta = step.kv_connector_metadata
    output = None
    if meta and meta.store_gpu_blocks:
        output = KVConnectorOutput(kv_connector_worker_meta=SimpleCPUOffloadWorkerMetadata({meta.store_event: 1}))
    scheduler.update_from_output(
        step,
        ModelRunnerOutput(
            requests,
            {req_id: i for i, req_id in enumerate(requests)},
            [[7] if req_id in stop else [] for req_id in requests],
            kv_connector_output=output,
        ),
    )


def publish(pool, request, groups, block_size):
    blocks = {}
    for group, indexes in groups.items():
        for i in indexes:
            block = pool.get_new_blocks(1)[0]
            pool._insert_block_hash(
                make_block_hash_with_group_id(request.block_hashes[i], group),
                block,
                num_tokens=(i + 1) * block_size,
            )
            pool.free_blocks([block])
            blocks[group, i] = block
    return blocks


def test_dense_baseline_untouched():
    root = Path(__file__).resolve().parents[3]
    protected = ["scheduler.py", "schedule_batch.py", "connector.py", "vllm_compat.py", "kv"]
    run(
        ["git", "diff", "--exit-code", "acf04ca7f3e060cf558c74ff23227b026c4c1593", "--"]
        + [f"agentinfer/agentcache/mori/engine/{name}" for name in protected],
        check=True,
        cwd=root,
    )


def test_profile_aging_is_disabled_and_quota_is_configurable():
    args = Namespace(
        additional_config={"agentcache": {"mori": {"hybrid_p0": True, "hybrid_bypass_quota": 2}}},
        kv_transfer_config=KVTransferConfig(kv_connector="SimpleCPUOffloadConnector", kv_role="kv_both"),
    )
    options = configure_embedded(args).agentcache_config["mori"]
    assert options["aging_threshold_s"] is None and options["hybrid_bypass_quota"] == 2
    args = Namespace(additional_config={"agentcache": {"mori": {"hybrid_p0": True, "aging_threshold_s": 60}}})
    with pytest.raises(AgentInferServeError, match="aging_threshold_s=None"):
        configure_embedded(args)


def test_occupancy_tracks_private_pages_shared_forks_and_fences():
    scheduler = scheduler_for()
    try:
        occupancy = scheduler.hybrid_occupancy
        pool = scheduler.kv_cache_manager.block_pool
        a, b = ProgramRef("a", 0), ProgramRef("b", 0)
        full, cow, dst = pool.get_new_blocks(3)
        assert occupancy.reconcile(pool) == 0
        assert full.block_hash is None
        occupancy.update_child("a", a, [[full, cow]], pool)
        pool.touch([full])
        occupancy.update_child("b", b, [[full]], pool)
        pool.touch([full])
        occupancy.update_child("a-sibling", a, [[full]], pool)
        assert occupancy.reconcile(pool) == 0
        assert occupancy.active_union_blocks["hbm"] == 2
        assert occupancy.exclusive_blocks["hbm"][a] == 1
        assert occupancy.shared_blocks(b) == occupancy.shared_blocks(a) == 1

        cow_key, dst_key = (occupancy.key_for(pool, block.block_id) for block in (cow, dst))
        occupancy.update_fences(Counter({dst_key: 1}), {cow_key})
        occupancy.forget_child("b")
        pool.free_blocks([full])
        assert occupancy.exclusive_blocks["hbm"][a] == 2
        occupancy.forget_child("a")
        occupancy.forget_child("a-sibling")
        pool.free_blocks([full, full])
        assert not occupancy.active_union_blocks["hbm"]
        assert occupancy.slots[dst_key].dma_pins == 1 and occupancy.slots[cow_key].cow_pending
        assert occupancy.reconcile(pool) == 0
        occupancy.update_fences({}, ())
        pool.free_blocks([cow, dst])
        assert occupancy.reclaimable_blocks["hbm"] == pool.get_num_free_blocks()
    finally:
        scheduler.shutdown()


def test_gemma_shadow_checks_full_before_scanning_64_page_window():
    scheduler = scheduler_for(gpu_blocks=900, swa_window_blocks=64, model_blocks=256)
    try:
        cache = scheduler.kv_cache_manager
        tree = scheduler.hybrid_tree
        request = _request("gemma", range(1, 101), 1601)
        blocks = publish(cache.block_pool, request, {0: range(100), **dict.fromkeys(range(1, 6), range(36, 100))}, 16)
        assert tree.compare_native(request, cache.coordinator).hbm == 1600
        assert all(not node.boundary for node in tree.pages.values())

        # An interior LRU victim leaves the deeper hash entries intact.
        cache.block_pool.evict_blocks({blocks[0, 83].block_id})
        cut = tree.compare_native(request, cache.coordinator)
        assert cut.full_hbm == 83 * 16 and cut.hbm == 0
        assert tree.shadow_cut_mismatches == 0
        assert scheduler.hybrid_budget.hit_bundle(100) == 100 + 5 * 64
    finally:
        scheduler.shutdown()


def test_native_swa_trim_retires_request_ownership():
    scheduler = scheduler_for(gpu_blocks=96, step_blocks=2)
    try:
        request = program_child("swa", "swa", "swa", 8 * 16 + 1, hashes=range(8))
        scheduler.add_request(request)
        occupancy = scheduler.hybrid_occupancy
        pool = scheduler.kv_cache_manager.block_pool
        first = scheduler.schedule()
        old = occupancy.child_groups("swa")[1].copy()
        assert len(old) == 2 and occupancy.reconcile(pool) == 0
        apply_step(scheduler, first)
        for _ in range(3):
            apply_step(scheduler, scheduler.schedule())
        current = occupancy.child_groups("swa")[1]
        assert old.isdisjoint(current)
        assert all(request._mori_program_ref not in occupancy.slots[key].owner_programs for key in old)
        assert occupancy.reconcile(pool) == 0
    finally:
        scheduler.shutdown()


def test_physical_budget_credits_one_shared_pinned_full_slot():
    scheduler = scheduler_for()
    try:
        cache = scheduler.kv_cache_manager
        request = _request("sibling", (1, 2), 33)
        slots = publish(cache.block_pool, request, dict.fromkeys(range(6), range(2)), 16)
        before = scheduler.hybrid_budget.request_reserve(request, cache)
        cache.block_pool.touch([slots[0, 0]])
        assert scheduler.hybrid_budget.request_reserve(request, cache) == before - 1
        cache.block_pool.free_blocks([slots[0, 0]])
        assert scheduler.hybrid_budget.request_reserve(request, cache) == before
    finally:
        scheduler.shutdown()


def test_qwen_shadow_protects_sibling_and_host_only_checkpoint():
    scheduler = scheduler_for("qwen")
    try:
        cache = scheduler.kv_cache_manager
        tree = scheduler.hybrid_tree
        size = scheduler.block_size
        request = _request("p", [1, 2, 3], 3 * size + 1)
        sibling = _request("sibling", [1, 2, 4], 3 * size + 1)
        full = publish(cache.block_pool, request, {0: range(3), 1: [0], 2: [0], 3: [0]}, size)
        publish(cache.block_pool, sibling, {0: [2]}, size)
        cpu = scheduler.hybrid_offload.cpu_block_pool
        host = publish(cpu, request, {1: [2], 2: [2], 3: [2]}, size)
        tree.register_path(sibling.block_hashes)
        cut = tree.compare_native(request, cache.coordinator)
        assert (cut.hbm, cut.mixed, cut.mixed_host_blocks, cut.divergent) == (size, 3 * size, 3, True)
        occupancy = scheduler.hybrid_occupancy
        for index in (1, 2):
            key = occupancy.key_for(cache.block_pool, full[0, index].block_id)
            assert not tree.nominate(tree.pages[request.block_hashes[index]], 0, key)
        host_key = occupancy.key_for(cpu, host[1, 2].block_id)
        assert not tree.nominate(tree.pages[request.block_hashes[2]], 1, host_key)
        tree.lookup(sibling.block_hashes, sibling.num_tokens - 1, nominate=True)
        assert tree.p0_garbage_nominations == 1
        assert tree.shadow_cut_mismatches == 0
    finally:
        scheduler.shutdown()


def test_shadow_split_tier_full_hit_rejects_a_missing_seam_page():
    scheduler = scheduler_for("qwen")
    try:
        size = scheduler.block_size
        gpu, cpu = scheduler.kv_cache_manager.block_pool, scheduler.hybrid_offload.cpu_block_pool
        tree = scheduler.hybrid_tree
        request = _request("seam", (1, 2, 3, 4), 4 * size + 1)
        publish(gpu, request, {0: [0, 1]}, size)
        publish(cpu, request, {0: [3], 1: [3], 2: [3], 3: [3]}, size)
        assert tree.lookup(request.block_hashes, request.num_tokens - 1).mixed == 0
        publish(cpu, request, {0: [2]}, size)
        cut = tree.lookup(request.block_hashes, request.num_tokens - 1)
        assert (cut.mixed, cut.full_hbm, cut.mixed_host_blocks) == (4 * size, 2 * size, 5)
    finally:
        scheduler.shutdown()


def test_budget_checks_both_native_order_inequalities():
    args = {"isl": 10, "step": 5, "watermark": 1, "isl_reserved": 2, "step_reserved": 3, "before": 13, "after": 9}
    assert HybridKVAdmissionBudget.admits(**args)
    assert not HybridKVAdmissionBudget.admits(**{**args, "before": 12, "after": 100})
    assert not HybridKVAdmissionBudget.admits(**{**args, "after": 8})


def test_gemma_cell_b_admission_replay_finishes_all_six():
    scheduler = scheduler_for(gpu_blocks=49_152, step_blocks=512, swa_window_blocks=64, model_blocks=8192)
    try:
        length = 111_984
        requests = {}
        for i in range(6):
            name = f"long-{i}"
            request = program_child(name, name, name, length, hashes=range(i * 7000, i * 7000 + 6999))
            request.sampling_params.stop_token_ids = [7]
            requests[name] = request
            scheduler.add_request(request)
        assert len(scheduler.requests) == 3
        completed = set()
        for _ in range(120):
            step = scheduler.schedule()
            stop = {
                req_id
                for req_id in step.num_scheduled_tokens
                if scheduler.requests[req_id].num_computed_tokens >= length
            }
            assert step.num_scheduled_tokens
            apply_step(scheduler, step, stop=stop)
            for req_id in stop:
                scheduler.program_admission.finish(req_id, length + 1, length, 0)
            completed.update(stop)
            if len(completed) == 6:
                break
        assert completed == requests.keys()
        assert scheduler.hybrid_counters["allocation_failures"] == scheduler.hybrid_counters["preemptions"] == 0
        assert scheduler.hybrid_occupancy.reconciliation_drift == 0
    finally:
        scheduler.shutdown()


def test_qwen_async_three_state_peak_and_reconciliation():
    scheduler = scheduler_for("qwen", step_blocks=10, gpu_blocks=64)
    try:
        size = scheduler.block_size
        request = program_child("qwen", "p", "turn", 30 * size + 1, hashes=range(30))
        request.sampling_params.stop_token_ids = [7]
        scheduler.add_request(request)
        assert scheduler.hybrid_budget.request_reserve(request, scheduler.kv_cache_manager) == 31 + 9
        assert scheduler.hybrid_budget.hit_bundle(30) == 30 + 3
        first = scheduler.schedule()
        second = scheduler.schedule()
        apply_step(scheduler, first)
        third = scheduler.schedule()
        groups = scheduler.kv_cache_manager.coordinator.get_blocks("qwen")
        for state in groups[1:]:
            assert [i for i, block in enumerate(state) if not block.is_null] == [9, 19, 29]
        assert scheduler.hybrid_occupancy.active_union_blocks["hbm"] == 39
        apply_step(scheduler, second)
        apply_step(scheduler, third)
        tail = scheduler.schedule()
        assert tail.num_scheduled_tokens == {"qwen": 1}
        apply_step(scheduler, tail, stop={"qwen"})
        assert scheduler.hybrid_counters["allocation_failures"] == scheduler.hybrid_counters["preemptions"] == 0
        assert scheduler.hybrid_occupancy.reconciliation_drift == 0
    finally:
        scheduler.shutdown()


def test_fairness_quota_survives_retry_until_positive_compute():
    oldest, other = ProgramRef("old", 0), ProgramRef("new", 0)
    queue = HybridAdmissionQueue(1)
    queue.enqueue(oldest, 1.0)
    queue.enqueue(other, 2.0)
    queue.admit(other, oldest)
    assert queue.held(oldest) == oldest
    queue.admit(oldest, oldest)
    queue.end_attempt(oldest)
    assert not queue.blocks(other)
    queue.enqueue(oldest, 3.0)
    assert queue.oldest([other, oldest]) == oldest and queue.held(oldest) == oldest
    assert queue.first_compute(oldest) and oldest not in queue.waiters


def test_bounded_overtaking_uses_natural_release_and_preserves_hot_program():
    scheduler = scheduler_for(gpu_blocks=31, step_blocks=4, quota=1)
    try:
        admission = scheduler.program_admission
        resident = program_child("resident", "hot", "r", 33, hashes=(1, 2))
        resident.sampling_params.stop_token_ids = [7]
        scheduler.add_request(resident)
        large = program_child("large", "large", "large", 33, hashes=(31, 32))
        scheduler.add_request(large)
        scheduler.add_request(program_child("small", "small", "small", 1))
        scheduler.add_request(program_child("later", "later", "later", 1))
        assert set(scheduler.requests) == {"resident", "small"}
        fairness = admission.runtime.strategy.fairness
        assert fairness.bypass_holds == 1
        for _ in range(3):
            admission.tick()
            assert "later" not in scheduler.requests
        first = scheduler.schedule()
        apply_step(scheduler, first, stop={"resident", "small"})
        admission.finish("r", 34, 33, 0)
        admission.finish("small", 2, 1, 0)
        for _ in range(4):
            if "large" in scheduler.requests:
                break
            assert "later" not in scheduler.requests
            apply_step(scheduler, scheduler.schedule())
        assert admission.runtime.registry.require(resident._mori_program_ref).state is ProgramState.ACTIVE
        assert "large" in scheduler.requests and "later" not in scheduler.requests
        next_step = scheduler.schedule()
        assert next_step.num_scheduled_tokens.get("large", 0) > 0
        assert admission.runtime.registry.current_ref("large") not in fairness.waiters
        assert scheduler.hybrid_counters["preemptions"] == 0
    finally:
        scheduler.shutdown()


def test_aborted_remote_restore_keeps_native_pins_until_ack():
    scheduler = scheduler_for(gpu_blocks=33)
    try:
        seed_cpu(scheduler, _request("seed", (1, 2), 33))
        request = program_child("remote", "remote", "r", 49, hashes=(1, 2, 3))
        scheduler.add_request(request)
        parked = scheduler.schedule()
        assert not parked.num_scheduled_tokens and request.status is RequestStatus.WAITING_FOR_REMOTE_KVS
        occupancy = scheduler.hybrid_occupancy
        assert sum(bool(slot.dma_pins) for slot in occupancy.slots.values()) > 0
        scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
        assert request.request_id in scheduler.requests
        assert request.request_id in scheduler.hybrid_offload.active_remote_lanes
        other = program_child("other", "other", "o", 49, hashes=(8, 9, 10))
        scheduler.add_request(other)
        assert "other" not in scheduler.requests
        finish_transfer(scheduler, parked, finished_recving={"remote"})
        assert "remote" not in scheduler.requests and "other" in scheduler.requests
        assert not scheduler.hybrid_offload.active_remote_lanes
        assert occupancy.reconciliation_drift == 0
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize(
    ("kind", "usable", "step_blocks", "pages", "tagged", "ack_delay"),
    [
        ("gemma", 66, 2, 30, True, 4),
        ("qwen", 40, 10, 30, True, 4),
        ("gemma", 66, 2, 30, False, 13),
    ],
)
def test_native_batch_queue_with_delayed_store_acks(kind, usable, step_blocks, pages, tagged, ack_delay):
    scheduler = scheduler_for(kind, gpu_blocks=usable + 1, step_blocks=step_blocks)
    try:
        length = pages * scheduler.block_size + 1
        request = (
            program_child("long", "p", "long", length, hashes=range(pages))
            if tagged
            else _request("long", range(pages), length)
        )
        request.sampling_params.stop_token_ids = [7]
        scheduler.add_request(request)
        outstanding = []
        progress = 0
        issued = 0
        overlapped_store = False

        def worker_output(step, *, non_block):
            nonlocal progress, issued, overlapped_store
            assert non_block
            issued += 1
            meta = step.kv_connector_metadata
            if meta.store_gpu_blocks:
                outstanding.append((issued + ack_delay, meta.store_event))
            ready = {event: 1 for due, event in outstanding if due <= issued}
            outstanding[:] = [(due, event) for due, event in outstanding if due > issued]
            requests = list(step.num_scheduled_tokens)
            progress += step.total_num_scheduled_tokens
            overlapped_store |= bool(outstanding and requests)
            output = ModelRunnerOutput(
                requests,
                {req: i for i, req in enumerate(requests)},
                [[7] if progress >= length else [] for _ in requests],
                kv_connector_output=KVConnectorOutput(kv_connector_worker_meta=SimpleCPUOffloadWorkerMetadata(ready))
                if ready
                else None,
            )
            result = Future()
            result.set_result(output)
            return result

        core = SimpleNamespace(
            batch_queue=deque(),
            batch_queue_size=2,
            scheduler=scheduler,
            model_executor=SimpleNamespace(execute_model=worker_output),
            is_mm_encoder_only=False,
            is_pooling_model=True,
            _should_throttle_prefills=lambda: False,
            log_error_detail=lambda _: nullcontext(),
            capture_iteration_details=lambda _: nullcontext(),
            _process_aborts_queue=lambda: None,
            _attach_iteration_details=lambda *_: None,
        )
        for _ in range(96):
            EngineCore.step_with_batch_queue(core)
            if request.is_finished() and not core.batch_queue and not scheduler.hybrid_offload.has_pending_stores():
                break
        assert request.status == RequestStatus.FINISHED_STOPPED
        assert progress == length and overlapped_store
        assert scheduler.hybrid_counters["d2h_capacity_deferrals"] > 0
        assert scheduler.hybrid_counters["allocation_failures"] == scheduler.hybrid_counters["preemptions"] == 0
        assert not any(
            scheduler.hybrid_occupancy.reconcile_slots(pool)
            for pool in (scheduler.kv_cache_manager.block_pool, scheduler.hybrid_offload.cpu_block_pool)
        )
        admission = scheduler.program_admission
        if tagged:
            admission.finish("long", length + 1, length, 0)
            assert admission.release("p")
        assert scheduler.reset_prefix_cache()
        replay = _request("replay", range(pages), length)
        scheduler.add_request(replay)
        parked = scheduler.schedule()
        assert not parked.num_scheduled_tokens and parked.kv_connector_metadata.load_gpu_blocks
        assert replay.num_computed_tokens == length - 1
        finish_transfer(scheduler, parked, finished_recving={"replay"})
        assert scheduler.schedule().num_scheduled_tokens == {"replay": 1}
        assert scheduler.hybrid_counters["allocation_failures"] == scheduler.hybrid_counters["preemptions"] == 0
    finally:
        scheduler.shutdown()


def test_queued_sampling_siblings_receive_individual_grants():
    scheduler = scheduler_for(gpu_blocks=25)
    try:
        incumbent = program_child("incumbent", "i", "i", 33, hashes=(1, 2))
        scheduler.add_request(incumbent)
        siblings = [program_child(f"child-{i}", "p", "turn", 33, hashes=(11, 12)) for i in range(2)]
        for request in siblings:
            request.sampling_params.extra_args[CHILD_COUNT_ARG] = 2
            scheduler.add_request(request)
        assert set(scheduler.requests) == {"incumbent"}
        scheduler.finish_requests("incumbent", RequestStatus.FINISHED_ABORTED)
        assert set(scheduler.requests) == {"child-0"}
        step = scheduler.schedule()
        assert step.num_scheduled_tokens.get("child-0", 0) > 0
        apply_step(scheduler, step)
        scheduler.finish_requests("child-0", RequestStatus.FINISHED_ABORTED)
        for _ in range(5):
            next_step = scheduler.schedule()
            if next_step.num_scheduled_tokens.get("child-1", 0) > 0:
                break
            apply_step(scheduler, next_step)
        assert next_step.num_scheduled_tokens.get("child-1", 0) > 0
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize("untagged_first", [True, False])
def test_tagged_and_untagged_do_not_reserve_against_each_other(untagged_first):
    scheduler = scheduler_for(gpu_blocks=19, step_blocks=4)
    try:
        tagged = program_child("tagged", "p", "turn", 33, hashes=(1, 2))
        plain = _request("plain", (11, 12), 33)
        for request in (plain, tagged) if untagged_first else (tagged, plain):
            scheduler.add_request(request)
        first = scheduler.schedule()
        assert first.num_scheduled_tokens == {"tagged": 33}
        apply_step(scheduler, first)
        scheduler.finish_requests("tagged", RequestStatus.FINISHED_ABORTED)
        for _ in range(5):
            next_step = scheduler.schedule()
            if next_step.num_scheduled_tokens:
                break
            apply_step(scheduler, next_step)
        assert next_step.num_scheduled_tokens == {"plain": 33}
        assert scheduler.hybrid_counters["allocation_failures"] == scheduler.hybrid_counters["preemptions"] == 0
    finally:
        scheduler.shutdown()


def test_connector_finish_trim_updates_per_group_ownership(monkeypatch):
    scheduler = scheduler_for(gpu_blocks=100, step_blocks=4)
    try:
        request = program_child("swa", "swa", "swa", 97, hashes=range(6))
        scheduler.add_request(request)
        for _ in range(2):
            apply_step(scheduler, scheduler.schedule())
        occupancy = scheduler.hybrid_occupancy
        cache = scheduler.kv_cache_manager
        before = tuple(len(group) for group in occupancy.child_groups("swa"))
        checked = []

        def check_finish(*args, **kwargs):
            rows = cache.coordinator.get_blocks("swa")
            assert occupancy.reconcile_child("swa", rows, cache.block_pool) == 0
            after = tuple(len(group) for group in occupancy.child_groups("swa"))
            assert after[0] == before[0] and after[1:] < before[1:]
            checked.append(after)
            return False, None

        monkeypatch.setattr(scheduler.connector, "request_finished_all_groups", check_finish)
        scheduler.finish_requests("swa", RequestStatus.FINISHED_ABORTED)
        assert checked
    finally:
        scheduler.shutdown()


def test_reuse_drops_old_owner_without_crediting_the_retired_slot():
    scheduler = scheduler_for(gpu_blocks=3)
    try:
        cache = scheduler.kv_cache_manager
        pool, occupancy = cache.block_pool, scheduler.hybrid_occupancy
        old, other = pool.get_new_blocks(2)
        occupancy.update_child("old", ProgramRef("old", 0), [[old]], pool)
        old_key = occupancy.key_for(pool, old.block_id)
        pool.free_blocks([old])
        assert pool.get_new_blocks(1)[0] is old
        occupancy.forget_child("old")
        assert old_key not in occupancy.slots
        assert occupancy.reclaimable_blocks["hbm"] == pool.get_num_free_blocks() == 0
        pool.free_blocks([old, other])
        assert occupancy.reclaimable_blocks["hbm"] == 2
    finally:
        scheduler.shutdown()


def test_remote_restore_keeps_exact_dram_group_ids():
    scheduler = scheduler_for()
    try:
        seed_cpu(scheduler, _request("seed", (1, 2), 33))
        request = program_child("child", "p", "turn", 33, hashes=(1, 2))
        scheduler.add_request(request)
        step = scheduler.schedule()
        assert not step.num_scheduled_tokens
        offload = scheduler.hybrid_offload
        occupancy = scheduler.hybrid_occupancy
        sources = offload._reqs_to_load["child"].transfer_meta.cpu_block_ids
        observed = set()
        for bid in sources:
            key = occupancy.key_for(offload.cpu_block_pool, bid)
            (group,) = occupancy.slots[key].group_ids
            observed.add(group)
        assert observed == set(range(6))
        transfer_groups = occupancy.child_groups(("h2d", "child"))
        assert len(transfer_groups) == 6
        assert all(
            keys and all(occupancy.slots[key].group_ids == {g} for key in keys)
            for g, keys in enumerate(transfer_groups)
        )
        finish_transfer(scheduler, step, finished_recving={"child"})
        assert occupancy.active_union_blocks["dram"] == 0
    finally:
        scheduler.shutdown()


def finish_turn(scheduler, name, program, length, hashes):
    request = program_child(name, program, name, length, hashes=hashes)
    request.sampling_params.stop_token_ids = [7]
    scheduler.add_request(request)
    apply_step(scheduler, scheduler.schedule(), stop={name})
    assert request.status == RequestStatus.FINISHED_STOPPED
    scheduler.program_admission.finish(name, length + 1, length, 0)
    while scheduler.hybrid_offload.has_pending_stores():
        apply_step(scheduler, scheduler.schedule())
    return request._mori_program_ref


def test_acting_bundle_stays_charged_after_store_ack():
    scheduler = scheduler_for(gpu_blocks=25, step_blocks=4)
    try:
        ref = finish_turn(scheduler, "hot", "hot", 33, (1, 2))
        runtime = scheduler.program_admission.runtime
        ledger = runtime.strategy.ledger(runtime._snapshot(), runtime.strategy_factors)
        occupancy = scheduler.hybrid_occupancy
        assert len(occupancy.bundle(ref)) == occupancy.active_union_blocks["hbm"] == 12
        assert ledger.hbm_room == 12
        scheduler.add_request(program_child("cold", "cold", "cold", 33, hashes=(11, 12)))
        assert "cold" not in scheduler.requests
        assert scheduler.program_admission.release("hot")
        assert "cold" in scheduler.requests
    finally:
        scheduler.shutdown()


def test_hot_return_can_use_slack_during_eight_bypass_hold():
    scheduler = scheduler_for(gpu_blocks=37, step_blocks=4, quota=8)
    try:
        hot = finish_turn(scheduler, "prior", "hot", 17, (1,))
        scheduler.add_request(program_child("incumbent", "incumbent", "incumbent", 33, hashes=(20, 21)))
        scheduler.add_request(program_child("large", "large", "large", 49, hashes=(30, 31, 32)))
        runtime = scheduler.program_admission.runtime
        large = runtime.registry.current_ref("large")
        fairness = runtime.strategy.fairness
        for i in range(8):
            fairness.admit(ProgramRef(f"younger{i}", 0), large)
        assert fairness.held(large) == large
        returning = program_child("return", "hot", "return", 33, hashes=(1, 2))
        returning._mori_program_ref = hot
        cache = scheduler.program_admission.cache
        assert cache.is_hot_return(hot, returning) and cache.reserve_blocks(returning) == 12
        scheduler.add_request(returning)
        assert scheduler.requests["return"] is returning
        assert runtime.registry.require(hot).state is ProgramState.ACTIVE and fairness.blocks(hot)
        assert "large" not in scheduler.requests
    finally:
        scheduler.shutdown()


def test_dispatched_hold_survives_overlapping_arrival_before_first_compute():
    scheduler = scheduler_for(gpu_blocks=31, step_blocks=4, quota=1)
    try:
        scheduler.add_request(program_child("incumbent", "i", "i", 33, hashes=(1, 2)))
        scheduler.add_request(program_child("held", "held", "held", 33, hashes=(11, 12)))
        scheduler.add_request(program_child("small", "small", "small", 1))
        scheduler.add_request(program_child("later", "later", "later", 1))
        scheduler.finish_requests(["incumbent", "small"], RequestStatus.FINISHED_ABORTED)
        runtime = scheduler.program_admission.runtime
        held = runtime.registry.current_ref("held")
        fairness = runtime.strategy.fairness
        assert fairness.holds_dispatched(held)
        scheduler.add_request(program_child("overlap", "held", "overlap", 1))
        assert fairness.holds_dispatched(held) and "later" not in scheduler.requests
        assert scheduler.schedule().num_scheduled_tokens.get("held", 0) > 0
        assert not fairness.holds_dispatched(held)
    finally:
        scheduler.shutdown()


def test_replica_nominations_keep_last_full_trunk_with_host_only_state():
    scheduler = scheduler_for("qwen")
    try:
        size = scheduler.block_size
        root = _request("root", (1, 2, 3), 3 * size + 1)
        sibling = _request("sibling", (1, 2, 4), 3 * size + 1)
        gpu = scheduler.kv_cache_manager.block_pool
        cpu = scheduler.hybrid_offload.cpu_block_pool
        tree, occupancy = scheduler.hybrid_tree, scheduler.hybrid_occupancy
        first = publish(gpu, root, {0: range(3)}, size)[0, 0]
        duplicate = gpu.get_new_blocks(1)[0]
        gpu._insert_block_hash(make_block_hash_with_group_id(root.block_hashes[0], 0), duplicate, size)
        gpu.free_blocks([duplicate])
        publish(gpu, sibling, {0: [2]}, size)
        publish(cpu, sibling, {1: [2], 2: [2], 3: [2]}, size)
        assert tree.lookup(sibling.block_hashes, sibling.num_tokens - 1).mixed == 2352
        tree.lookup(root.block_hashes, root.num_tokens - 1, nominate=True)
        trunk = {occupancy.key_for(gpu, block.block_id) for block in (first, duplicate)}
        (nominated,) = tree._nominated & trunk
        survivor = (trunk - {nominated}).pop()
        gpu.evict_blocks({survivor.block_id})
        assert not tree._nominated & trunk
        assert tree.lookup(sibling.block_hashes, sibling.num_tokens - 1).mixed == 2352
        assert not tree.nominate(tree.pages[root.block_hashes[0]], 0, nominated)
    finally:
        scheduler.shutdown()


def test_hybrid_layout_rejects_numeric_aging_and_empty_paths_are_pruned():
    scheduler = scheduler_for()
    try:
        with pytest.raises(ValueError, match="aging_threshold_s=None"):
            MoriConfig(policy="safe", kv_layout=scheduler.kv_layout, aging_threshold_s=0)
        assert MoriConfig(policy="safe", aging_threshold_s=0).aging_threshold_s == 0
        tree = scheduler.hybrid_tree
        request = _request("empty", (1, 2), 33)
        tree.lookup(request.block_hashes, request.num_tokens - 1)
        assert not tree.pages
        scheduler.add_request(request)
        assert len(tree.pages) == 2
        scheduler.finish_requests("empty", RequestStatus.FINISHED_ABORTED)
        assert not tree.pages
    finally:
        scheduler.shutdown()


def test_normal_completion_leaves_enough_capacity_for_waiting_sibling():
    scheduler = scheduler_for(gpu_blocks=25, step_blocks=4)
    try:
        first, second = (program_child(name, "p", "shared-turn", 33, hashes=(1, 2)) for name in ("first", "second"))
        for request in (first, second):
            request.sampling_params.extra_args[CHILD_COUNT_ARG] = 2
            request.sampling_params.stop_token_ids = [7]
            scheduler.add_request(request)
        assert set(scheduler.requests) == {"first"}
        apply_step(scheduler, scheduler.schedule(), stop={"first"})
        ref = first._mori_program_ref
        assert len(scheduler.hybrid_occupancy.bundle(ref)) == 12
        assert second._mori_program_ref == ref
        assert scheduler.program_admission.cache.reserve_blocks(second) == 6
        assert "second" in scheduler.requests
        step = scheduler.schedule()
        assert step.num_scheduled_tokens == {"second": 1}
        apply_step(scheduler, step, stop={"second"})
        assert second.status == RequestStatus.FINISHED_STOPPED
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize("untagged_first", [True, False])
def test_plain_turn_credits_tagged_resident_bundle_after_normal_completion(untagged_first):
    scheduler = scheduler_for(gpu_blocks=19, step_blocks=4)
    try:
        tagged = program_child("tagged", "p", "tagged", 32, hashes=(1, 2))
        plain = _request("plain", (1, 2), 33)
        for request in (plain, tagged) if untagged_first else (tagged, plain):
            request.sampling_params.stop_token_ids = [7]
            scheduler.add_request(request)
        step = scheduler.schedule()
        assert step.num_scheduled_tokens == {"tagged": 32}
        apply_step(scheduler, step, stop={"tagged"})
        occupancy = scheduler.hybrid_occupancy
        bundle = occupancy.bundle(tagged._mori_program_ref).copy()
        assert len(bundle) == 12
        cache = scheduler.program_admission.cache
        assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == 6
        assert cache._native_input_quote(plain) == 6
        assert cache.can_start(plain)
        step = scheduler.schedule()
        assert step.num_scheduled_tokens == {"plain": 1}
        apply_step(scheduler, step, stop={"plain"})
        assert plain.status == RequestStatus.FINISHED_STOPPED
        assert occupancy.bundle(tagged._mori_program_ref) == bundle
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize("ack_delay", [0, 4, 13])
def test_divergent_branches_cannot_double_claim_sparse_bundle(ack_delay):
    scheduler = scheduler_for(gpu_blocks=127, step_blocks=2)
    try:
        seed = program_child("seed", "seed", "seed", 17, hashes=(1,))
        seed.sampling_params.stop_token_ids = [7]
        scheduler.add_request(seed)
        apply_step(scheduler, scheduler.schedule(), stop={"seed"})
        scheduler.program_admission.finish("seed", 18, 17, 0)
        assert len(scheduler.hybrid_occupancy.bundle(seed._mori_program_ref)) == 6
        requests = [
            program_child(name, name, name, 481, hashes=(1, *range(start, start + 29)))
            for name, start in (("branch-1", 10), ("branch-2", 100))
        ]
        cache = scheduler.program_admission.cache
        assert cache.reserve_blocks(requests[0]) == 60
        for request in requests:
            request.sampling_params.stop_token_ids = [7]
            scheduler.add_request(request)
        assert cache.reserve_blocks(requests[1]) == 66
        assert set(scheduler.requests) == {"branch-1"}

        events = []
        for iteration in range(96):
            step = scheduler.schedule()
            meta = step.kv_connector_metadata
            if meta.store_gpu_blocks:
                events.append((iteration + ack_delay, meta.store_event))
            ack = {event: 1 for due, event in events if due <= iteration}
            events[:] = [(due, event) for due, event in events if due > iteration]
            scheduled = list(step.num_scheduled_tokens)
            done = {
                request.request_id
                for request in requests
                if request.request_id in scheduled and request.num_computed_tokens >= request.num_prompt_tokens
            }
            scheduler.update_from_output(
                step,
                ModelRunnerOutput(
                    scheduled,
                    {rid: i for i, rid in enumerate(scheduled)},
                    [[7] if rid in done else [] for rid in scheduled],
                    kv_connector_output=KVConnectorOutput(kv_connector_worker_meta=SimpleCPUOffloadWorkerMetadata(ack))
                    if ack
                    else None,
                ),
            )
            if all(request.is_finished() for request in requests):
                break
        assert all(request.status == RequestStatus.FINISHED_STOPPED for request in requests)
        assert scheduler.hybrid_counters["allocation_failures"] == scheduler.hybrid_counters["preemptions"] == 0
    finally:
        scheduler.shutdown()


def test_hold_allows_multiple_turns_for_two_resident_programs_before_grant():
    scheduler = scheduler_for(gpu_blocks=127, step_blocks=2, quota=1)
    try:
        finish_turn(scheduler, "a0", "a", 17, (1,))
        finish_turn(scheduler, "b0", "b", 17, (2,))
        # This bundle keeps the waiter short of room while a and b turn over.
        finish_turn(scheduler, "keeper0", "keeper", 32, (3, 4))
        admission = scheduler.program_admission
        runtime = admission.runtime
        held = program_child("held", "held", "held", 1345, hashes=range(100, 184))
        held.sampling_params.stop_token_ids = [7]
        scheduler.add_request(held)
        ref = runtime.registry.current_ref("held")
        fairness = runtime.strategy.fairness
        fairness.admit(ProgramRef("bypass", 0), ref)
        assert fairness.held(ref) == ref
        assert admission.cache.admission_need(ref) == 120
        assert admission.cache.admission_room(runtime.strategy_factors.global_factors.active) == 102
        for turn in (1, 2):
            for name, block_hash in (("a", 1), ("b", 2)):
                returned = program_child(f"{name}{turn}", name, f"{name}{turn}", 17, hashes=(block_hash,))
                returned.sampling_params.stop_token_ids = [7]
                scheduler.add_request(returned)
                assert admission.cache.reserve_blocks(returned) == 6
            assert "held" not in scheduler.requests
            step = scheduler.schedule()
            assert step.num_scheduled_tokens == {f"a{turn}": 1, f"b{turn}": 1}
            apply_step(scheduler, step, stop={f"a{turn}", f"b{turn}"})
            for name in ("a", "b"):
                admission.finish(f"{name}{turn}", 18, 17, 0)
            while scheduler.hybrid_offload.has_pending_stores():
                apply_step(scheduler, scheduler.schedule())
            assert fairness.holding == ref
        assert admission.release("a") and admission.release("b") and admission.release("keeper")
        assert scheduler.requests["held"] is held
        for _ in range(60):
            step = scheduler.schedule()
            stop = {"held"} if held.num_computed_tokens >= held.num_prompt_tokens else ()
            apply_step(scheduler, step, stop=stop)
            if held.is_finished():
                break
        assert held.status == RequestStatus.FINISHED_STOPPED
        assert fairness.holding is None
        assert scheduler.hybrid_counters["allocation_failures"] == scheduler.hybrid_counters["preemptions"] == 0
    finally:
        scheduler.shutdown()


def test_swa_publication_revalidates_adjacent_middle_page_nominations():
    scheduler = scheduler_for()
    try:
        tree = scheduler.hybrid_tree
        occupancy = scheduler.hybrid_occupancy
        pool = scheduler.kv_cache_manager.block_pool
        request = _request("window", (1, 2, 3, 4), 65)
        nodes = tree.register_path(request.block_hashes)
        publish(pool, request, {0: range(4)}, 16)
        middle = publish(pool, request, dict.fromkeys(range(1, 6), (2,)), 16)
        publish(pool, request, dict.fromkeys(range(1, 5), (3,)), 16)
        keys = {occupancy.key_for(pool, block.block_id) for block in middle.values()}
        for (group, _), block in middle.items():
            assert tree.nominate(nodes[2], group, occupancy.key_for(pool, block.block_id))
        assert keys <= tree._nominated
        publish(pool, request, {5: (3,)}, 16)
        assert not keys & tree._nominated
        assert tree.lookup(request.block_hashes, request.num_tokens - 1).mixed == 64
    finally:
        scheduler.shutdown()


def run_to_completion(scheduler, *requests, limit=96):
    for _ in range(limit):
        step = scheduler.schedule()
        stops = {
            request.request_id
            for request in requests
            if request.request_id in step.num_scheduled_tokens
            and request.num_computed_tokens >= request.num_prompt_tokens
        }
        apply_step(scheduler, step, stop=stops)
        if all(request.is_finished() for request in requests):
            break
    assert all(request.status == RequestStatus.FINISHED_STOPPED for request in requests)
    assert scheduler.hybrid_counters["allocation_failures"] == scheduler.hybrid_counters["preemptions"] == 0


@pytest.mark.parametrize(
    ("kind", "capacity", "release", "already_granted"),
    [
        ("gemma", 131, True, True),
        ("gemma", 131, False, True),
        ("qwen", 72, True, True),
        ("gemma", 131, True, False),
        ("qwen", 72, True, False),
    ],
)
def test_unstarted_shared_prefix_borrowers_never_reserve_against_each_other(kind, capacity, release, already_granted):
    scheduler = scheduler_for(kind, gpu_blocks=capacity + 1, step_blocks=2 if kind == "gemma" else 10)
    try:
        size = scheduler.block_size
        owner = program_child("owner", "owner", "owner", size + 1, hashes=(1,))
        owner.sampling_params.stop_token_ids = [7]
        scheduler.add_request(owner)
        run_to_completion(scheduler, owner)
        scheduler.program_admission.finish("owner", size + 2, size + 1, 0)
        while scheduler.hybrid_offload.has_pending_stores():
            apply_step(scheduler, scheduler.schedule())

        borrowers = [
            program_child(name, name, name, 30 * size + 1, hashes=(1, *range(start, start + 29)))
            for name, start in (("a", 10), ("b", 100))
        ]
        for borrower in borrowers:
            borrower.sampling_params.stop_token_ids = [7]
            if already_granted:
                borrower._mori_program_ref = ProgramRef(borrower.request_id, 0)
                # Exercise the native fence with both requests already queued.
                MoriHybridAsyncScheduler.add_request(scheduler, borrower)
            else:
                scheduler.add_request(borrower)
        if not already_granted:
            assert set(scheduler.requests) == {"a"}
        if release:
            assert scheduler.program_admission.release("owner")
        cache = scheduler.program_admission.cache
        assert all(cache.native_reserves(borrower) == 0 for borrower in borrowers)
        run_to_completion(scheduler, *borrowers)
        if not release:
            assert len(scheduler.hybrid_occupancy.bundle(owner._mori_program_ref)) == 6
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize("dispatched", [False, True])
def test_infeasible_hold_releases_when_full_prefix_pins_disappear(dispatched):
    scheduler = scheduler_for(gpu_blocks=115, step_blocks=2)
    try:
        owner = program_child("owner", "owner", "owner", 97, hashes=range(1, 7))
        scheduler.add_request(owner)
        for _ in range(4):
            apply_step(scheduler, scheduler.schedule())
        runtime = scheduler.program_admission.runtime
        held = program_child("held", "held", "held", 1345, hashes=range(1, 85))
        scheduler.add_request(held)
        ref = runtime.registry.current_ref("held")
        fairness = runtime.strategy.fairness
        cache = scheduler.program_admission.cache
        assert cache.admission_need(ref) == 114
        for i in range(8):
            fairness.admit(ProgramRef(f"bypass-{i}", 0), ref)
        assert fairness.held(ref) == ref
        if dispatched:
            fairness.admit(ref, ref)
        scheduler.finish_requests("owner", RequestStatus.FINISHED_ABORTED)
        assert scheduler.program_admission.release("owner")
        assert cache.admission_need(ref) == 120 and fairness.holding is None
        tagged = program_child("tagged", "tagged", "tagged", 1)
        plain = _request("plain", (), 1)
        for request in (tagged, plain):
            request.sampling_params.stop_token_ids = [7]
            scheduler.add_request(request)
        run_to_completion(scheduler, tagged, plain)
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize("usable", [78, 192])
def test_dispatched_unchunked_hold_admits_one_peer_for_its_first_quantum(usable):
    scheduler = scheduler_for(gpu_blocks=usable + 1, step_blocks=1, swa_window_blocks=16)
    try:
        scheduler.scheduler_config.enable_chunked_prefill = False
        scheduler.scheduler_config.long_prefill_token_threshold = 8
        held = program_child("held", "held", "held", 193, hashes=range(12))
        held.sampling_params.stop_token_ids = [7]
        scheduler.add_request(held)
        admission = scheduler.program_admission
        ref = held._mori_program_ref
        # The larger peer arrives early in the tight pool and stays queued.
        extra = program_child("extra", "extra", "extra", 16, hashes=(100,))
        extra.sampling_params.stop_token_ids = [7]
        if usable == 78:
            scheduler.add_request(extra)
        fairness = admission.runtime.strategy.fairness
        fairness.end_attempt(ref)
        for i in range(8):
            fairness.admit(ProgramRef(f"bypass-{i}", 0), ref)
        assert fairness.held(ref) == ref
        fairness.admit(ref, ref)
        assert admission._holder_needs_peer(ref)
        assert admission.cache.admission_room({ref: None}) == usable - 78

        peer = program_child("peer", "peer", "peer", 1)
        peer.sampling_params.stop_token_ids = [7]
        scheduler.add_request(peer)
        if usable != 78:
            scheduler.add_request(extra)
        assert set(scheduler.requests) == {"held", "peer"}
        step = scheduler.schedule()
        assert step.num_scheduled_tokens == {"held": 8, "peer": 1}
        assert fairness.holding is None
        apply_step(scheduler, step, stop={"peer"})
        assert peer.status == RequestStatus.FINISHED_STOPPED
        if usable == 78:
            run_to_completion(scheduler, held)
            # Releasing the idle holder opens room for the ungranted waiter.
            assert admission.release("held")
            run_to_completion(scheduler, extra)
        else:
            run_to_completion(scheduler, held, extra)
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize(("kind", "pages", "free", "quote"), [("gemma", 2, 6, 6), ("qwen", 9, 7, 4)])
def test_adopting_and_releasing_a_shared_bundle_preserves_the_other_owner(kind, pages, free, quote):
    scheduler = scheduler_for(kind, gpu_blocks=13 + free, step_blocks=4 if kind == "gemma" else 10)
    try:
        length = pages * scheduler.block_size + 1
        first, second = (program_child(name, name, name, length, hashes=range(pages)) for name in ("first", "second"))
        for request in (first, second):
            request.sampling_params.stop_token_ids = [7]
        scheduler.add_request(first)
        run_to_completion(scheduler, first)
        scheduler.program_admission.finish("first", length + 1, length, 0)
        occupancy = scheduler.hybrid_occupancy
        bundle = occupancy.bundle(first._mori_program_ref).copy()
        assert len(bundle) == 12
        pool = scheduler.kv_cache_manager.block_pool
        cache = scheduler.program_admission.cache
        assert occupancy.free_blocks(pool) == free
        assert cache._native_input_quote(second) == quote
        assert cache.reserve_blocks(second) <= free
        scheduler.add_request(second)
        step = scheduler.schedule()
        assert step.num_scheduled_tokens == {"second": 1}
        assert occupancy.bundle(first._mori_program_ref) == bundle
        apply_step(scheduler, step, stop={"second"})
        assert occupancy.bundle(second._mori_program_ref) == bundle
        assert scheduler.program_admission.release("second")
        assert occupancy.bundle(first._mori_program_ref) == bundle
        _, hits, _ = scheduler.kv_cache_manager.coordinator.find_longest_cache_hit(
            first.block_hashes, first.num_tokens - 1
        )
        assert hits == length - 1
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize("kind", ["gemma", "qwen"])
def test_lazy_offload_quiesces_after_terminal_request(kind):
    scheduler = scheduler_for(kind, step_blocks=4, lazy_offload=True)
    try:
        size = scheduler.block_size
        request = program_child("done", "done", "done", size + 1, hashes=(1,))
        request.sampling_params.stop_token_ids = [7]
        scheduler.add_request(request)
        run_to_completion(scheduler, request)
        scheduler.program_admission.finish("done", size + 2, size + 1, 0)
        assert not scheduler.hybrid_offload._deferred_store_sources
        # Deliver the native terminal notification once before polling an idle core.
        if scheduler.has_finished_requests():
            apply_step(scheduler, scheduler.schedule())
        assert not scheduler.hybrid_offload._deferred_store_sources
        assert not scheduler.hybrid_offload.has_pending_stores()
        core = SimpleNamespace(
            scheduler=scheduler,
            batch_queue=deque(),
            batch_queue_size=2,
            model_executor=SimpleNamespace(execute_model=lambda *a, **k: pytest.fail("idle GPU step")),
        )
        assert EngineCore.step_with_batch_queue(core) == (None, False)
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize("untagged_first", [False, True])
def test_mixed_traffic_reserves_both_requests_decode_lifetimes(untagged_first, monkeypatch):
    scheduler = scheduler_for(gpu_blocks=25, step_blocks=2)
    try:
        tagged = program_child("tagged", "tagged", "tagged", 1)
        tagged.max_tokens = tagged.sampling_params.max_tokens = 47
        plain = _request("plain", (), 1, max_tokens=47)
        requests = (plain, tagged) if untagged_first else (tagged, plain)
        monkeypatch.setattr(kv_cache_utils, "NONE_HASH", sha256("mixed-traffic"), raising=False)
        for request in requests:
            request._block_hasher = get_request_block_hasher(scheduler.block_size, sha256)
            scheduler.add_request(request)
        completed = []
        for _ in range(94):
            step = scheduler.schedule()
            assert len(step.num_scheduled_tokens) == 1
            rid = next(iter(step.num_scheduled_tokens))
            if completed:
                assert rid != completed[0]
            meta = step.kv_connector_metadata
            ack = (
                KVConnectorOutput(kv_connector_worker_meta=SimpleCPUOffloadWorkerMetadata({meta.store_event: 1}))
                if meta.store_gpu_blocks
                else None
            )
            scheduler.update_from_output(step, ModelRunnerOutput([rid], {rid: 0}, [[11]], kv_connector_output=ack))
            request = tagged if rid == "tagged" else plain
            if request.is_finished():
                assert request.num_output_tokens == 47
                completed.append(rid)
        assert set(completed) == {"tagged", "plain"}
        assert scheduler.hybrid_counters["allocation_failures"] == scheduler.hybrid_counters["preemptions"] == 0
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize("adopt", [False, True])
def test_full_leaf_nomination_clears_when_usable_or_adopted(adopt):
    scheduler = scheduler_for(swa_window_blocks=3)
    try:
        tree = scheduler.hybrid_tree
        occupancy = scheduler.hybrid_occupancy
        pool = scheduler.kv_cache_manager.block_pool
        request = _request("full-leaf", (1, 2, 3), 49)
        nodes = tree.register_path(request.block_hashes)
        tail = publish(pool, request, {0: range(3)}, 16)[0, 2]
        publish(pool, request, dict.fromkeys(range(1, 6), (0, 2)), 16)
        publish(pool, request, dict.fromkeys(range(1, 5), (1,)), 16)
        key = occupancy.key_for(pool, tail.block_id)
        assert tree.lookup(request.block_hashes, request.num_tokens - 1).mixed == 16
        assert tree.nominate(nodes[-1], 0, key)
        assert tree._nominated == {key}
        if adopt:
            pool.touch([tail])
            assert tail.ref_cnt > 0
        else:
            publish(pool, request, {5: (1,)}, 16)
            assert tree.lookup(request.block_hashes, request.num_tokens - 1).mixed == 48
        assert key not in tree._nominated
        if adopt:
            pool.free_blocks([tail])
    finally:
        scheduler.shutdown()


def sampling_child_inputs(*, program="p", attempt="chat"):
    core_request = EngineCoreRequest(
        request_id=attempt,
        prompt_token_ids=[0],
        mm_features=None,
        sampling_params=SamplingParams(
            n=2,
            max_tokens=47,
            stop_token_ids=[7],
            extra_args={
                PROGRAM_ARG: program,
                ATTEMPT_ARG: attempt,
                CHILD_COUNT_ARG: 2,
                CONTEXT_CHARS_ARG: 0,
                PREFIX_ARG: "sample",
            },
        ),
        pooling_params=None,
        arrival_time=0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
        external_req_id=attempt,
    )
    parent = ParentRequest(core_request)
    for index in range(parent.n):
        child = copy(core_request)
        child.request_id, child.sampling_params = parent.get_child_info(index)
        yield child


def sampling_siblings(scheduler, monkeypatch, *, program="p", attempt="chat"):
    monkeypatch.setattr(kv_cache_utils, "NONE_HASH", sha256("sampling-siblings"), raising=False)
    hasher = get_request_block_hasher(scheduler.block_size, sha256)
    for child in sampling_child_inputs(program=program, attempt=attempt):
        yield Request.from_engine_core_request(child, hasher)


def advance_sampling(scheduler, tick, stores, ack_delay, *, stop=()):
    step = scheduler.schedule()
    meta = step.kv_connector_metadata
    if meta.store_gpu_blocks:
        stores.append((tick + ack_delay, meta.store_event))
    ready = {event: 1 for due, event in stores if due <= tick}
    stores[:] = [(due, event) for due, event in stores if due > tick]
    scheduled = list(step.num_scheduled_tokens)
    scheduler.update_from_output(
        step,
        ModelRunnerOutput(
            scheduled,
            {rid: pos for pos, rid in enumerate(scheduled)},
            [[7 if rid in stop else 11 + int(rid.startswith("1_"))] for rid in scheduled],
            kv_connector_output=KVConnectorOutput(kv_connector_worker_meta=SimpleCPUOffloadWorkerMetadata(ready))
            if ready
            else None,
        ),
    )


@pytest.mark.parametrize("usable", [24, 29])
@pytest.mark.parametrize("ack_delay", [0, 4])
def test_finished_bundle_leaves_room_for_runtime_queued_sampling_sibling(usable, ack_delay, monkeypatch):
    scheduler = scheduler_for(gpu_blocks=usable + 1, step_blocks=2)
    try:
        first, second = sampling_siblings(scheduler, monkeypatch)
        scheduler.add_request(first)
        scheduler.add_request(second)
        assert set(scheduler.requests) == {first.request_id}
        assert set(scheduler.program_admission._attempts["chat"].waiting) == {second.request_id}
        stores = []
        for tick in range(110):
            advance_sampling(scheduler, tick, stores, ack_delay)
            if second.is_finished():
                break

        assert scheduler.hybrid_counters["d2h_batches"] > 0
        assert [first.num_output_tokens, second.num_output_tokens] == [47, 47]
        assert first.status is second.status is RequestStatus.FINISHED_LENGTH_CAPPED
        assert scheduler.hybrid_counters["allocation_failures"] == scheduler.hybrid_counters["preemptions"] == 0
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize("usable", [24, 29])
@pytest.mark.parametrize("ack_delay", [0, 4])
@pytest.mark.parametrize("early_stop", [False, True])
def test_finished_bundle_leaves_room_for_late_declared_sampling_sibling(usable, ack_delay, early_stop, monkeypatch):
    scheduler = scheduler_for(gpu_blocks=usable + 1, step_blocks=2)
    try:
        first, second = sampling_siblings(scheduler, monkeypatch)
        scheduler.add_request(first)
        group = scheduler.program_admission._attempts["chat"]
        stores = []
        first_tokens = 1 if early_stop else 47
        first_status = RequestStatus.FINISHED_STOPPED if early_stop else RequestStatus.FINISHED_LENGTH_CAPPED
        stop = {first.request_id} if early_stop else ()
        for tick in range(first_tokens):
            advance_sampling(scheduler, tick, stores, ack_delay, stop=stop)
        assert first.status is first_status
        assert first.num_output_tokens == first_tokens
        assert len(group.seen) == 1 and not group.waiting
        assert not scheduler.hybrid_occupancy.bundle(group.program)
        if not early_stop:
            assert first.block_hashes
            assert not group.sibling_template.block_hashes

        # Submit before step 2 or 48, after the first child's terminal output.
        scheduler.add_request(second)
        for tick in range(first_tokens, 110):
            advance_sampling(scheduler, tick, stores, ack_delay)
            if second.is_finished():
                break
        assert second.status is RequestStatus.FINISHED_LENGTH_CAPPED
        assert second.num_output_tokens == 47
        assert len(group.seen) == group.child_count
        assert len(scheduler.hybrid_occupancy.bundle(group.program)) == 12
        assert scheduler.hybrid_counters["d2h_batches"] > 0
        assert scheduler.hybrid_counters["allocation_failures"] == scheduler.hybrid_counters["preemptions"] == 0
    finally:
        scheduler.shutdown()


def test_finished_program_bundle_leaves_room_for_another_programs_declared_sibling(monkeypatch):
    scheduler = scheduler_for(gpu_blocks=30, step_blocks=2)
    try:
        first, second = sampling_siblings(scheduler, monkeypatch, program="b", attempt="b-chat")
        scheduler.add_request(first)
        stores = []
        advance_sampling(scheduler, 0, stores, 4, stop={first.request_id})
        assert first.status is RequestStatus.FINISHED_STOPPED
        assert first.num_output_tokens == 1

        other = program_child("a", "a", "a", 1)
        other.max_tokens = other.sampling_params.max_tokens = 47
        other._block_hasher = get_request_block_hasher(scheduler.block_size, sha256)
        scheduler.add_request(other)
        for tick in range(1, 48):
            advance_sampling(scheduler, tick, stores, 4)
        assert other.status is RequestStatus.FINISHED_LENGTH_CAPPED
        assert other.num_output_tokens == 47
        assert other.block_hashes
        assert not scheduler.hybrid_occupancy.bundle(other._mori_program_ref)

        scheduler.add_request(second)
        for tick in range(48, 110):
            advance_sampling(scheduler, tick, stores, 4)
            if second.is_finished():
                break
        assert second.status is RequestStatus.FINISHED_LENGTH_CAPPED
        assert second.num_output_tokens == 47
        assert scheduler.hybrid_counters["allocation_failures"] == scheduler.hybrid_counters["preemptions"] == 0
    finally:
        scheduler.shutdown()


def test_full_leaf_nomination_clears_when_interior_full_hole_is_repaired():
    scheduler = scheduler_for(swa_window_blocks=3)
    try:
        tree = scheduler.hybrid_tree
        occupancy = scheduler.hybrid_occupancy
        pool = scheduler.kv_cache_manager.block_pool
        request = _request("full-hole", (1, 2, 3), 49)
        nodes = tree.register_path(request.block_hashes)
        blocks = publish(pool, request, dict.fromkeys(range(6), range(3)), 16)
        tail = blocks[0, 2]
        key = occupancy.key_for(pool, tail.block_id)
        pool.evict_blocks({blocks[0, 1].block_id})
        assert tree.lookup(request.block_hashes, request.num_tokens - 1).mixed == 16
        assert tree.nominate(nodes[-1], 0, key)

        publish(pool, request, {0: (1,)}, 16)
        assert tree.lookup(request.block_hashes, request.num_tokens - 1).mixed == 48
        assert tail.ref_cnt == 0 and key not in tree._nominated
    finally:
        scheduler.shutdown()


def test_full_hole_repair_revalidates_ancestor_swa_nominations():
    scheduler = scheduler_for()
    try:
        tree = scheduler.hybrid_tree
        cache = scheduler.kv_cache_manager
        pool = cache.block_pool
        occupancy = scheduler.hybrid_occupancy
        request = _request("swa-hole", (1, 2, 3, 4), 65)
        publish(pool, request, {0: range(3)}, 16)
        window = publish(pool, request, dict.fromkeys(range(1, 6), (2, 3)), 16)
        ancestor = [window[group, 2] for group in range(1, 6)]
        keys = {occupancy.key_for(pool, block.block_id) for block in ancestor}

        assert tree.compare_native(request, cache.coordinator).hbm == 0
        assert tree._nominated == keys
        publish(pool, request, {0: (3,)}, 16)
        assert tree.compare_native(request, cache.coordinator).hbm == 64
        assert tree.shadow_cut_mismatches == 0
        assert all(block.ref_cnt == 0 for block in ancestor)
        assert not tree._nominated and not tree._node_nominations and not tree._nominations_by_scope
    finally:
        scheduler.shutdown()


def test_full_hole_repair_keeps_full_leaf_nominated_when_swa_window_is_incomplete():
    scheduler = scheduler_for(swa_window_blocks=3)
    try:
        tree = scheduler.hybrid_tree
        cache = scheduler.kv_cache_manager
        pool = cache.block_pool
        occupancy = scheduler.hybrid_occupancy
        request = _request("incomplete-window", (1, 2, 3), 49)
        nodes = tree.register_path(request.block_hashes)
        tail = publish(pool, request, {0: (0, 2)}, 16)[0, 2]
        publish(pool, request, dict.fromkeys(range(1, 6), (0,)), 16)
        key = occupancy.key_for(pool, tail.block_id)
        assert tree.compare_native(request, cache.coordinator).hbm == 16
        assert tree.nominate(nodes[-1], 0, key)
        nominations = tree.p0_garbage_nominations

        publish(pool, request, {0: (1,)}, 16)
        assert key in tree._nominated
        assert tree.compare_native(request, cache.coordinator).hbm == 16
        assert tree.shadow_cut_mismatches == 0
        assert tree._nominated == {key}
        assert tree.p0_garbage_nominations == nominations
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize("release_while_running", [False, True])
def test_chat_add_rejects_late_child_after_program_generation_release(release_while_running, monkeypatch):
    scheduler = scheduler_for(gpu_blocks=30, step_blocks=4)
    monkeypatch.setattr(kv_cache_utils, "NONE_HASH", sha256("released-sampling"), raising=False)
    hasher = get_request_block_hasher(scheduler.block_size, sha256)
    submitted = {}

    async def native_add(payload):
        request = Request.from_engine_core_request(payload, hasher)
        submitted[request.request_id] = request
        scheduler.add_request(request)

    core = SimpleNamespace(add_request_async=native_add)
    _bind_add(core)

    async def add(payload, chat):
        token = _current_chat.set(chat)
        try:
            await core.add_request_async(payload)
        finally:
            _current_chat.reset(token)

    async def run_chat():
        admission = scheduler.program_admission
        first, late = sampling_child_inputs(program="B", attempt="original")
        original_chat = _ChatAdd("B", 0, "sample", 2)
        await add(first, original_chat)
        group = admission._attempts[original_chat.attempt]
        assert group.program == ProgramRef("B", 0)
        request = submitted[first.request_id]
        stores = []
        for tick in range(47):
            advance_sampling(scheduler, tick, stores, 0)
            if tick == 0 and release_while_running:
                assert request.status is RequestStatus.RUNNING
                assert admission.release("B")
                assert group.native_live == {first.request_id}
                assert scheduler.requests[first.request_id] is request

        assert request.status is RequestStatus.FINISHED_LENGTH_CAPPED
        assert request.num_output_tokens == 47 and not group.native_live
        if not release_while_running:
            assert admission.release("B")
        assert admission.runtime.registry.get(group.program) is None
        assert not group.cancelled

        keeper = finish_turn(scheduler, "keeper", "keeper", 32, (101, 102))
        bundle = scheduler.hybrid_occupancy.bundle(keeper).copy()
        assert len(bundle) == 12
        new = copy(first)
        new.request_id = "new-child"
        new.sampling_params = SamplingParams(max_tokens=1)
        await add(new, _ChatAdd("B", 0, "sample", 1))
        assert submitted[new.request_id]._mori_program_ref == ProgramRef("B", 1)
        assert set(scheduler.requests) == {new.request_id}

        with pytest.raises(InvalidMoriAdmission, match="MORI Program generation was released before child admission"):
            await add(late, original_chat)
        assert not hasattr(submitted[late.request_id], "_mori_program_ref")
        assert group.seen == {first.request_id}
        assert not group.waiting and not group.native_live
        assert late.request_id not in admission._native_attempts
        assert set(scheduler.requests) == {new.request_id}

        advance_sampling(scheduler, 47, stores, 0)
        assert submitted[new.request_id].status is RequestStatus.FINISHED_LENGTH_CAPPED
        assert scheduler.hybrid_occupancy.bundle(keeper) == bundle
        assert scheduler.hybrid_counters["allocation_failures"] == scheduler.hybrid_counters["preemptions"] == 0

    try:
        asyncio.run(run_chat())
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize("pin", ["refcount", "dma", "owner"])
def test_descendant_pin_immediately_revalidates_ancestor_swa_nominations(pin):
    scheduler = scheduler_for()
    try:
        tree = scheduler.hybrid_tree
        pool = scheduler.kv_cache_manager.block_pool
        occupancy = scheduler.hybrid_occupancy
        request = _request("swa-pin", (1, 2, 3, 4), 65)
        tail = publish(pool, request, {0: range(4)}, 16)[0, 3]
        window = publish(pool, request, dict.fromkeys(range(1, 6), (2,)), 16)
        keys = {occupancy.key_for(pool, block.block_id) for block in window.values()}

        assert tree.lookup(request.block_hashes, request.num_tokens - 1, nominate=True).mixed == 0
        tail_key = occupancy.key_for(pool, tail.block_id)
        assert tree._nominated == keys | {tail_key}
        if pin == "refcount":
            pool.touch([tail])
            assert tail.ref_cnt == 1
        elif pin == "dma":
            occupancy.update_fences({tail_key: 1}, ())
            assert tail.ref_cnt == 0 and occupancy.slots[tail_key].dma_pins == 1
        else:
            owner = ProgramRef("adopter", 0)
            occupancy.update_child("adopting-child", owner, ([tail],), pool)
            assert tail.ref_cnt == 0 and occupancy.slots[tail_key].owner_programs == {owner}

        assert all(block.ref_cnt == 0 for block in window.values())
        assert not tree._nominated and not tree._node_nominations and not tree._nominations_by_scope
        if pin == "refcount":
            pool.free_blocks([tail])
        elif pin == "dma":
            occupancy.update_fences({}, ())
        else:
            occupancy.forget_child("adopting-child")
    finally:
        scheduler.shutdown()


def test_second_alias_immediately_discards_original_nomination():
    scheduler = scheduler_for()
    try:
        tree = scheduler.hybrid_tree
        pool = scheduler.kv_cache_manager.block_pool
        occupancy = scheduler.hybrid_occupancy
        request = _request("orphan", (1,), 17)
        (node,) = tree.register_path(request.block_hashes)
        block = publish(pool, request, {0: (0,)}, 16)[0, 0]
        key = occupancy.key_for(pool, block.block_id)
        assert tree.nominate(node, 0, key)

        alias = _request("alias", (2,), 17)
        tree.register_path(alias.block_hashes)
        pool._insert_block_hash(make_block_hash_with_group_id(alias.block_hashes[0], 0), block, 16)
        assert len(occupancy.slots[key].aliases) == 2 and block.ref_cnt == 0
        assert not tree._nominated and not tree._node_nominations and not tree._nominations_by_scope
    finally:
        scheduler.shutdown()


def test_cancelled_sampling_attempt_rejects_late_child_without_recording_it(monkeypatch):
    scheduler = scheduler_for(gpu_blocks=30)
    try:
        first, late = sampling_siblings(scheduler, monkeypatch)
        scheduler.add_request(first)
        admission = scheduler.program_admission
        group = admission._attempts["chat"]
        admission.cancel("chat")
        assert group.cancelled and group.native_live == {first.request_id}

        with pytest.raises(InvalidMoriAdmission, match="MORI sampling group was cancelled before admission"):
            scheduler.add_request(late)
        assert group.seen == {first.request_id}
        assert not hasattr(late, "_mori_program_ref")
        assert not group.waiting and set(scheduler.requests) == {first.request_id}
    finally:
        scheduler.shutdown()
