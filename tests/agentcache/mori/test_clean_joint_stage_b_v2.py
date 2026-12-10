# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

from collections import deque
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator
from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheTensor,
    MambaSpec,
    SlidingWindowSpec,
)
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import RequestStatus

from agentinfer.agentcache.mori.bridge import MoriSyncSchedulerBridge
from agentinfer.agentcache.mori.connector import HybridWorkerMetadata, MoriCPUOffloadConnector, validate_dma_layout
from agentinfer.agentcache.mori.kv_cache_manager import MoriKVCacheManager
from agentinfer.agentcache.mori.vllm_compat import mori_block_pool_constructor
from tests.agentcache.mori.helpers import _request
from tests.agentcache.mori.test_clean_joint_v8_engine import make_owner
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu")


def hybrid_engine(kind, *, capacity=4096, host_pages=1024, max_len=131072, allowance=128 << 20):
    page = 16 if kind == "gemma" else 784
    slot_bytes = (1 if kind == "gemma" else 48) << 20
    full = {"block_size": page, "num_kv_heads": 1, "head_size": 64, "dtype": torch.float16}
    spec = FullAttentionSpec(**full)
    if kind == "gemma":
        sparse = [SlidingWindowSpec(**full, sliding_window=1024)] * 5
    else:
        sparse = [MambaSpec(block_size=page, shapes=((32,),), dtypes=(torch.float16,), mamba_cache_mode="align")] * 3
    groups = [KVCacheGroupSpec([f"layer{i}"], group) for i, group in enumerate([spec, *sparse])]
    config = KVCacheConfig(
        capacity + 1,
        [KVCacheTensor(slot_bytes * (capacity + 1), g.layer_names, slot_bytes, slot_bytes) for g in groups],
        groups,
    )
    settings = SimpleNamespace(
        additional_config={},
        cache_config=SimpleNamespace(enable_prefix_caching=True, block_size=page),
        kv_events_config=None,
        kv_transfer_config=SimpleNamespace(
            is_kv_consumer=True,
            kv_connector_extra_config={
                "cpu_bytes_to_use": slot_bytes * (host_pages + 1),
                "mori_writeback_bytes": allowance,
            },
        ),
        max_in_flight_tokens=max_len,
        model_config=SimpleNamespace(max_model_len=max_len),
        parallel_config=SimpleNamespace(world_size=1, decode_context_parallel_size=1, pipeline_parallel_size=1),
        speculative_config=None,
    )
    with mori_block_pool_constructor():
        manager = MoriKVCacheManager(config, max_model_len=max_len, scheduler_block_size=page, hash_block_size=16)
    connector = MoriCPUOffloadConnector(settings, KVConnectorRole.SCHEDULER, config)
    connector.bind_kv_cache_manager(manager)
    manager.bind_hiradix(
        settings,
        config,
        connector,
        page_size=page,
        dense=False,
        use_v2_model_runner=True,
        share_issued_loads=False,
        release_replaced=lambda *_: None,
    )
    assert isinstance(manager.coordinator, HybridKVCacheCoordinator)
    assert connector.slot_bytes == slot_bytes
    return manager, connector


def hybrid_request(name, tokens, *, offset=1, output=64):
    return _request(name, range(offset, offset + tokens // 16), tokens, max_tokens=output)


def finish_checkpoint(manager, request, *, early_check=False):
    page = manager.hiradix.page_size
    end = (request.num_prompt_tokens - 1) // page * page
    assert manager.allocate_slots(request, end) is not None
    request.num_computed_tokens = end
    if early_check:
        manager.confirm_hiradix(request, end - 1)
        assert not manager.hiradix.hybrid.checkpoints
    manager.confirm_hiradix(request, end)
    return end


def announce(controller):
    return controller.build_connector_meta(SimpleNamespace(preempted_req_ids=set()))


def ack(controller, ticket, *, failed=False):
    controller.update_connector_output(
        KVConnectorOutput(kv_connector_worker_meta=HybridWorkerMetadata({ticket: 1}, {ticket} if failed else set()))
    )


def test_dense_policy_size_and_v8_checksum():
    root = Path(__file__).resolve().parents[3]
    paths = ["agentinfer/scheduling/clean_joint/v9.py", "agentinfer/agentcache/mori/clean_joint_v9.py"]
    counts = [len((root / path).read_bytes().splitlines()) for path in paths]
    assert counts[0] <= 150 and counts[1] <= 350 and sum(counts) <= 500
    v8 = root / "agentinfer/scheduling/clean_joint/v8.py"
    assert sha256(v8.read_bytes()).hexdigest() == "85b4fa117abdce945cb7b4310d4f91b468c6c34c30081b449174c88af42749b3"


@pytest.mark.parametrize(("kind", "prompt", "full", "sparse"), [("gemma", 1296, 80, 320), ("qwen", 1584, 2, 3)])
def test_grouped_hits_match_native(kind, prompt, full, sparse):
    manager, connector = hybrid_engine(kind)
    request = hybrid_request("source", prompt)
    endpoint = finish_checkpoint(manager, request, early_check=True)
    waiter = hybrid_request("waiter", prompt)
    index = manager.hiradix.hybrid
    prefix = index.lookup(waiter)
    assert prefix.L == prefix.T == endpoint
    tables = index.tables(prefix)
    oracle, tokens, _ = manager.coordinator.find_longest_cache_hit(waiter.block_hashes, prompt - 1)
    assert tokens == endpoint
    assert tables == oracle
    assert len(tables[0]) == full
    assert sum(not b.is_null for group in tables[1:] for b in group) == sparse
    for group in tables[1:]:
        assert group[0] is manager.block_pool.null_block
    if kind == "gemma":
        assert all(all(b.is_null for b in group[:16]) for group in tables[1:])
        assert index.managers[1].get_num_skipped_tokens(endpoint + 14) // 16 == 16
        assert index.managers[1].get_num_skipped_tokens(endpoint + 15) // 16 == 17
    else:
        assert manager.block_pool.hash_block_size == 16 and manager.hiradix.page_size == 784
        assert connector.scheduler_manager.register_finished_partial_tail(request) is False
        assert manager.block_pool.num_gpu_blocks - manager.block_pool.get_num_free_blocks() - 1 == full + sparse


def test_qwen_split_inside_physical_block_and_merge():
    manager, _ = hybrid_engine("qwen")
    request = hybrid_request("a", 1584)
    finish_checkpoint(manager, request)
    tree = manager.hiradix.hybrid
    original = tree.lookup(request)
    assert len(original.path) == 1
    fork = [*request.block_hashes[:60], *hybrid_request("b", 640, offset=1000).block_hashes]
    tree.insert(fork, 98)
    assert len(tree.root.children) == 1
    (edge,) = tree.root.children.values()
    assert edge.end == 60 and len(edge.children) == 2
    assert tree.probe(request.block_hashes, 1583).L == 1568
    assert tree.probe(fork, 1583).L == 0
    tree._trim(edge.children[fork[60]])
    assert len(tree.probe(request.block_hashes, 1583).path) == 1


@pytest.mark.parametrize(("kind", "prompt", "sizes"), [("gemma", 1296, (128, 128, 128, 16)), ("qwen", 800, (2, 1))])
@pytest.mark.parametrize("failed", [False, True])
def test_ticketed_writeback_atomic_and_duplicate_ack(kind, prompt, sizes, failed):
    manager, connector = hybrid_engine(kind)
    controller = connector.scheduler_manager
    request = hybrid_request("source", prompt)
    pool = controller.cpu_block_pool
    if kind == "qwen":
        (copy,) = pool.get_new_blocks(1)
        pool._insert_block_hash(make_block_hash_with_group_id(request.block_hashes[48], 0), copy, 784)
        pool.free_blocks([copy])
    finish_checkpoint(manager, request)
    initial = pool.get_num_free_blocks()
    jobs = list(controller._hybrid_writes)
    assert len(jobs) == 1
    job = jobs[0]
    assert len(job.source) == sum(sizes)
    tickets = [announce(controller) for _ in sizes]
    assert tuple(len(t.store_gpu_blocks) for t in tickets) == sizes
    assert tickets[0].store_gpu_blocks == [b.block_id for b in job.source[: sizes[0]]]
    assert not announce(controller).store_gpu_blocks
    for ticket in reversed(tickets[1:]):
        ack(controller, ticket.store_event)
        ack(controller, ticket.store_event)
        assert pool.get_num_free_blocks() == initial
        assert all(block.block_hash is None for block in job.destination)
    ack(controller, tickets[0].store_event, failed=failed)
    ack(controller, tickets[0].store_event)
    assert pool.get_num_free_blocks() == initial + len(job.destination) + len(job.retained)
    assert not controller.hybrid_pending()
    assert all((block.block_hash is None) == failed for block in job.destination)
    assert all(block.ref_cnt == 0 for block in job.destination)


def test_qwen_mixed_restore_retains_full_and_handles_failed_receive():
    manager, connector = hybrid_engine("qwen")
    controller = connector.scheduler_manager
    source = hybrid_request("source", 1584)
    finish_checkpoint(manager, source)
    while controller._hybrid_writes:
        ack(controller, announce(controller).store_event)
    local_tables = manager.get_blocks(source.request_id).blocks
    original = [b.block_id for b in local_tables[0]]
    manager.free(source)
    manager.block_pool.evict_blocks({group[-1].block_id for group in local_tables[1:]})
    hybrid = manager.hiradix.hybrid
    waiter = hybrid_request("waiter", 1584)
    hit = hybrid.lookup(waiter)
    assert (hit.L, hit.T) == (0, 1568)
    assert manager.get_computed_blocks(waiter)[1] == 0
    assert connector.get_num_new_matched_tokens(waiter, 0) == (1568, True)
    assert manager.allocate_slots(waiter, 0, num_external_computed_tokens=1568) is not None
    assert manager.get_block_ids("waiter")[0] == original
    metadata = announce(controller)
    assert len(metadata.load_gpu_blocks) == 3
    waiter.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    waiter.num_computed_tokens = 1568
    output = KVConnectorOutput(finished_recving={"waiter"}, failed_recving={"waiter"})
    owner = make_owner(MoriSyncSchedulerBridge, 16, version="v9")
    owner.kv_cache_manager, owner.connector = manager, connector
    owner.requests = {"waiter": waiter}
    owner.recompute_kv_load_failures = True
    owner.needs_kv_cache_zeroing = False
    owner.prefix_replay_tokens = 0
    assert not owner._handle_failed_recving(output.failed_recving)
    owner._update_from_kv_xfer_finished(output)
    owner._update_waiting_for_remote_kv(waiter)
    assert waiter.num_computed_tokens == 0
    assert manager.get_block_ids("waiter") == ([], [], [], [])
    assert connector.get_num_new_matched_tokens(waiter, 0) == (0, False)


def test_unbacked_sparse_drop_reaps_full_closure():
    manager, _ = hybrid_engine("qwen", host_pages=1)
    source = hybrid_request("source", 1584)
    finish_checkpoint(manager, source)
    tables = manager.get_blocks(source.request_id).blocks
    manager.free(source)
    pool = manager.block_pool
    pool.evict_blocks({tables[1][-1].block_id})
    assert all(b.block_hash is None for group in tables for b in group if not b.is_null)
    tree = manager.hiradix.hybrid
    assert not tree.checkpoints and not tree.root.children


def configure_owner(manager, connector, *, budget=8192, version="v9"):
    owner = make_owner(MoriSyncSchedulerBridge, 32, version=version)
    owner.kv_cache_manager = manager
    owner.kv_cache_config = manager.kv_cache_config
    owner.block_size, owner.hash_block_size = manager.hiradix.page_size, manager.block_pool.hash_block_size
    owner.max_model_len, owner.max_num_scheduled_tokens, owner.max_prefill_tokens = (
        manager.max_model_len,
        budget,
        budget,
    )
    owner.scheduler_config.max_num_batched_tokens = budget
    owner.scheduler_config.long_prefill_token_threshold = 0
    owner.cache_config = SimpleNamespace(block_size=owner.block_size)
    owner.dense_kv = False
    owner.connector = connector
    owner.need_mamba_block_aligned_split = manager.hiradix.hybrid.mamba
    owner.mamba_partial_cache_hit = owner.mamba_has_prefill_checkpoint_blocks = owner.mamba_shared_prefix_checkpoint = (
        False
    )
    owner.use_eagle_block_drop = False
    owner.needs_kv_cache_zeroing = False
    owner._overlap = False
    owner._enqueue_waiting_request = owner.waiting.add_request
    owner._inflight_prefill_reserved_blocks = lambda: 0
    owner.recompute_kv_load_failures = True
    owner.prefix_replay_tokens = 0
    owner.use_pp = False
    owner.use_v2_model_runner = True
    owner.model_uses_mrope = False
    owner.reset_preempted_req_ids = set()
    owner.encoder_cache_manager = SimpleNamespace(
        get_freed_mm_hashes=lambda: [], get_manager_metadata=lambda: None, free=lambda _: None
    )
    manager.hiradix.placement.current_ref = owner.program_admission.runtime.registry.current_ref
    manager.hiradix.bind_v8(owner.program_admission.v8_factors, owner.program_admission.config)
    return owner


def test_decode_advances_while_d2h_ticket_is_pending():
    manager, connector = hybrid_engine("qwen")
    owner = configure_owner(manager, connector)
    source = hybrid_request("source", 1584)
    finish_checkpoint(manager, source)
    ticket = announce(connector.scheduler_manager)
    request = hybrid_request("run", 17)
    request.append_output_token_ids([1])
    manager.allocate_slots(request, 17)
    request.num_computed_tokens = 17
    request.status = RequestStatus.RUNNING
    owner.running.append(request)
    owner.requests["run"] = request
    assert owner.schedule().num_scheduled_tokens == {"run": 1}
    assert ticket.store_event in connector.scheduler_manager._hybrid_tickets


def test_dma_layout_checks_each_region_and_stream():
    load = SimpleNamespace(
        num_layers=2, bpb=np.array([16, 32]), src_bases=np.array([1, 2]), dst_bases=np.array([3, 4]), stream_handle=5
    )
    store = SimpleNamespace(
        num_layers=2, bpb=np.array([16, 32]), src_bases=load.dst_bases, dst_bases=load.src_bases, stream_handle=6
    )
    streams = SimpleNamespace(cuda_stream=5), SimpleNamespace(cuda_stream=6)
    assert validate_dma_layout(load, store, *streams) == 48
    store.bpb = np.array([32, 16])
    with pytest.raises(ValueError, match="layouts disagree"):
        validate_dma_layout(load, store, *streams)


def test_hybrid_49k_lookup_and_decode_microbenchmark():
    manager, connector = hybrid_engine("gemma", capacity=49000, host_pages=1)
    owner = configure_owner(manager, connector)
    request = hybrid_request("source", 7364 * 16 + 1)
    finish_checkpoint(manager, request)
    index = manager.hiradix.hybrid
    waiters = [hybrid_request(f"w{i}", request.num_tokens) for i in range(10)]
    assert len(index.lookup(waiters[0]).path) == 1
    lookup_us = []
    for _ in range(50):
        for waiter in waiters:
            started = perf_counter_ns()
            assert index.probe(waiter.block_hashes, waiter.num_tokens - 1).L == 7364 * 16
            lookup_us.append((perf_counter_ns() - started) / 1000)
    # Keep the executable prefix idle and reserve space for other live KV.
    manager.remove_skipped_blocks(request.request_id, request.num_computed_tokens)
    manager.block_pool.get_new_blocks(40000)
    manager.free(request)
    manager.watermark_blocks = 2048
    for waiter in waiters:
        owner.waiting.add_request(waiter)
    runner = hybrid_request("decode", 17, output=512)
    manager.allocate_slots(runner, 17)
    runner.num_computed_tokens = 17
    runner.status = RequestStatus.RUNNING
    owner.running.append(runner)
    owner.requests[runner.request_id] = runner
    decode_us = []
    for _ in range(60):
        runner.append_output_token_ids([1])
        started = perf_counter_ns()
        assert owner.schedule().num_scheduled_tokens == {"decode": 1}
        decode_us.append((perf_counter_ns() - started) / 1000)
        runner.num_in_flight_tokens = 0
    print(
        f"Gemma 49k / 10 waiters: lookup median {median(lookup_us):.2f} us, decode schedule median {median(decode_us):.2f} us"
    )
    assert median(lookup_us) < 50
    assert median(decode_us) < 500
    assert len(owner.waiting) == 10


def test_breakout_guards_hold_cell_b_width():
    manager, connector = hybrid_engine("qwen", capacity=60)
    owner = configure_owner(manager, connector)
    policy = manager.hiradix.v8.v9
    policy.start_step(0, 0)
    policy.physical.page_bytes = 48 << 20
    gain = 0.001

    def credit(slack=0, host=10, hit=800, age=10):
        return policy.breakout_credit(gain, slack, host, 3, hit, 1600, age)

    assert credit(slack=-1) == credit(host=2) == credit(hit=799) == credit(age=1) == gain
    assert credit() > gain
    policy.breakout_used = True
    assert credit() == gain
    owner._overlap = True
    assert owner._hybrid_slots(hybrid_request("geometry", 1569), 1569) == 3 + 9
    controller = connector.scheduler_manager
    for i in range(10):
        offset = 1000 * (i + 1)
        source = hybrid_request(f"seed-{i}", 1570, offset=offset)
        finish_checkpoint(manager, source)
        while controller._hybrid_writes:
            ack(controller, announce(controller).store_event)
        original = {
            b.block_id for table in manager.get_blocks(source.request_id).blocks for b in table if not b.is_null
        }
        manager.free(source)
        manager.block_pool.evict_blocks(original)
        request = hybrid_request(f"cell-b-{i}", 1570, offset=offset, output=1)
        assert manager.hiradix.hybrid.lookup(request).T == 1568
        owner.requests[request.request_id] = request
        owner.waiting.add_request(request)
    parked = owner.schedule()
    loading = parked.kv_connector_metadata.load_event_to_reqs[parked.kv_connector_metadata.load_event]
    assert 4 <= len(loading) <= 6
    owner._update_from_kv_xfer_finished(KVConnectorOutput(finished_recving=set(loading)))
    assert len(owner.schedule().num_scheduled_tokens) == len(loading)
    assert 4 <= len(owner.running) <= 6
    for request in owner.running:
        request.num_in_flight_tokens = 0
        request.append_output_token_ids([1])
    assert 4 <= len(owner.schedule().num_scheduled_tokens) <= 6
    assert 4 <= len(owner.running) <= 6


def test_worker_queries_events_and_reports_request_failures():
    connector = MoriCPUOffloadConnector.__new__(MoriCPUOffloadConnector)
    connector.hybrid = True
    connector.worker_handler = SimpleNamespace(_pending_load_event_indices={3}, _pending_store_event_indices={4})
    connector._hybrid_load_requests = {3: {"a", "b"}}
    connector._hybrid_store_submitted = {4}
    connector._hybrid_store_done, connector._hybrid_store_failed = {}, set()
    connector._hybrid_worker_rank = 0
    connector._hybrid_dma_samples = {}
    done = SimpleNamespace(ready=False)
    done.query = lambda: done.ready
    connector._load_results = deque([(3, None)])
    connector._store_results = deque([(4, done)])
    results = connector.get_transfer_results(set())
    assert results.failed_recving == results.finished_recving == {"a", "b"}
    assert connector.build_connector_worker_meta() is None
    done.ready = True
    assert not connector.get_transfer_results(set()).finished_recving
    assert connector.build_connector_worker_meta().workers_by_store == {4: {0}}
    assert connector.build_connector_worker_meta() is None


def test_duplicate_worker_ack_cannot_complete_ticket():
    manager, connector = hybrid_engine("qwen", allowance=256 << 20)
    finish_checkpoint(manager, hybrid_request("source", 800))
    controller = connector.scheduler_manager
    controller._expected_worker_count = 2
    transfer = announce(controller)
    assert len(transfer.store_gpu_blocks) == 4
    ticket = transfer.store_event

    def result(rank):
        return KVConnectorOutput(kv_connector_worker_meta=HybridWorkerMetadata({ticket: 1}, set(), {ticket: {rank}}))

    controller.update_connector_output(result(0))
    controller.update_connector_output(result(0))
    assert controller.hybrid_pending()
    controller.update_connector_output(result(1))
    assert not controller.hybrid_pending()


def test_qwen_two_checkpoints_share_one_256_mib_allowance():
    manager, connector = hybrid_engine("qwen", allowance=256 << 20)
    controller = connector.scheduler_manager
    for i in range(2):
        finish_checkpoint(manager, hybrid_request(f"source-{i}", 800, offset=1000 * i + 1))
    first, second = announce(controller), announce(controller)
    assert (len(first.store_gpu_blocks), len(second.store_gpu_blocks)) == (5, 3)
    assert not announce(controller).store_gpu_blocks
    ack(controller, first.store_event)
    assert controller.hybrid_pending()
    ack(controller, second.store_event)
    assert not controller.hybrid_pending()


def test_optimistic_gemma_frontier_does_not_publish_before_processed_crossing():
    manager, _ = hybrid_engine("gemma")
    request = hybrid_request("source", 1296)
    assert manager.allocate_slots(request, 1296) is not None
    request.status = RequestStatus.RUNNING
    request.num_computed_tokens = 1296
    request.num_in_flight_tokens = 17
    manager.cache_blocks(request, 1296)
    waiter = hybrid_request("waiter", 1296)
    index = manager.hiradix.hybrid
    assert index.lookup(waiter).L == 0
    request.num_in_flight_tokens = 16
    manager.cache_blocks(request, 1296)
    assert index.lookup(waiter).L == 1280


def test_native_qwen_split_applies_at_waiting_and_running_entry():
    manager, connector = hybrid_engine("qwen")
    owner = configure_owner(manager, connector, budget=1000)
    request = hybrid_request("split", 2500)
    owner.requests[request.request_id] = request
    owner.waiting.add_request(request)
    assert owner.schedule().num_scheduled_tokens == {"split": 784}
    request.num_in_flight_tokens = 0
    manager.confirm_hiradix(request, 784)
    assert owner.schedule().num_scheduled_tokens == {"split": 784}


def test_hot_slots_cache_and_idle_gpu_fallback():
    manager, connector = hybrid_engine("gemma", capacity=300, host_pages=128)
    owner = configure_owner(manager, connector, budget=4096)
    owner.running.clear()
    owner.waiting.clear()
    tree = manager.hiradix
    hybrid = tree.hybrid
    index = tree.v8
    first = hybrid_request("first", 480)
    finish_checkpoint(manager, first)
    manager.free(first)
    program = next(iter(hybrid.checkpoints)).program
    index.changed(
        program,
        SimpleNamespace(acting_since=index.now, native_acting=True, hold_s=10.0, turns_observed=2),
    )

    hot_a = hybrid.hot_slots(index)
    hot_b = hybrid.hot_slots(index)
    assert hot_a is hot_b and hot_a
    assert hybrid.hot_ready_count(index, hot_a) == len(hot_a)

    # Even if hot checkpoints exceed GPU slack once idle, an idle GPU must admit 1 waiter.
    pool = manager.block_pool
    pinned = pool.get_new_blocks(160)
    try:
        second = hybrid_request("cold-waiter", 320, offset=5000, output=1)
        owner.requests[second.request_id] = second
        owner.waiting.add_request(second)
        step = owner.schedule()
        assert second.request_id in step.num_scheduled_tokens
    finally:
        pool.free_blocks(pinned)
