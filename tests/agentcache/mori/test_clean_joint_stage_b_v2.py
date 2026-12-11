# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

from collections import deque
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import median
from time import monotonic, perf_counter_ns
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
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

from agentinfer.agentcache.mori.block_pool import MoriBlockPool
from agentinfer.agentcache.mori.bridge import MoriSyncSchedulerBridge
from agentinfer.agentcache.mori.connector import HybridWorkerMetadata, MoriCPUOffloadConnector, validate_dma_layout
from agentinfer.agentcache.mori.hiradix import HybridPrefix
from agentinfer.agentcache.mori.kv_cache_manager import MoriKVCacheManager
from agentinfer.agentcache.mori.program_cache import HiRadixProgramCache
from agentinfer.agentcache.mori.schedule_batch import ScheduleBatch
from agentinfer.agentcache.mori.scheduler import PrefillBatch
from agentinfer.agentcache.mori.vllm_compat import _require_kv_layout, mori_block_pool_constructor
from agentinfer.scheduling.clean_joint.v8 import DrainWitness
from agentinfer.scheduling.domain import ProgramRef
from tests.agentcache.mori.helpers import _request
from tests.agentcache.mori.test_clean_joint_v8_engine import make_owner
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu")


def hybrid_engine(
    kind, *, capacity=4096, host_pages=1024, max_len=131072, allowance=128 << 20, window=64, retention_interval=None
):
    page = 16 if kind == "gemma" else 784
    slot_bytes = (1 if kind == "gemma" else 48) << 20
    full = {"block_size": page, "num_kv_heads": 1, "head_size": 64, "dtype": torch.float16}
    spec = FullAttentionSpec(**full)
    if kind == "gemma":
        windows = (window,) * 5 if isinstance(window, int) else window
        sparse = [SlidingWindowSpec(**full, sliding_window=16 * size) for size in windows]
    else:
        sparse = [MambaSpec(block_size=page, shapes=((32,),), dtypes=(torch.float16,), mamba_cache_mode="align")] * 3
    groups = [KVCacheGroupSpec([f"layer{i}"], group) for i, group in enumerate([spec, *sparse])]
    config = KVCacheConfig(
        capacity + 1,
        [KVCacheTensor(slot_bytes * (capacity + 1), g.layer_names, slot_bytes, slot_bytes) for g in groups],
        groups,
        prefix_cache_retention_interval=0 if kind == "gemma" else retention_interval,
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


@pytest.mark.parametrize(("kind", "prompt", "sizes"), [("gemma", 1296, (128, 128, 128, 96)), ("qwen", 800, (2, 1))])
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
    manager.free(request)
    assert all(block.ref_cnt == 1 for block in job.source)
    for ticket in reversed(tickets[1:]):
        ack(controller, ticket.store_event)
        ack(controller, ticket.store_event)
        assert all(manager.block_pool.blocks[bid].ref_cnt == 0 for bid in ticket.store_gpu_blocks)
        assert all(block.ref_cnt == 1 for block in job.source[: sizes[0]])
        if kind == "qwen" and not failed:
            manager.block_pool.evict_blocks(set(ticket.store_gpu_blocks))
        assert pool.get_num_free_blocks() == initial
        assert all(block.block_hash is None for block in job.destination)
    ack(controller, tickets[0].store_event, failed=failed)
    ack(controller, tickets[0].store_event)
    assert controller._ack_hybrid_writeback(tickets[0].store_event) == ((), ())
    assert all(block.ref_cnt == 0 for block in job.source)
    assert pool.get_num_free_blocks() == initial + len(job.destination) + len(getattr(job, "retained", ()))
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


def test_qwen_retention_zero_skips_unhashed_intermediate_chunk():
    manager, connector = hybrid_engine("qwen", retention_interval=0)
    controller = connector.scheduler_manager
    hybrid, pool = manager.hiradix.hybrid, manager.block_pool
    source = hybrid_request("source", 2000)
    waiter = hybrid_request("waiter", 2000)

    assert manager.allocate_slots(source, 784) is not None
    source.num_computed_tokens = 784
    manager.confirm_hiradix(source, 784)
    tables = manager.get_blocks(source.request_id).blocks
    assert all(not tables[g][0].is_null and tables[g][0].block_hash is None for g in hybrid.sparse_groups)
    offer = manager.hybrid_offer(waiter)
    assert (offer.prefix.L, offer.local, offer.total) == (0, 0, 0)
    assert not hybrid.checkpoints and not hybrid.confirmed
    assert not hybrid.restore_mismatches and not controller._hybrid_writes

    assert manager.allocate_slots(source, 784) is not None
    source.num_computed_tokens = 1568
    manager.confirm_hiradix(source, 1568)
    tables = manager.get_blocks(source.request_id).blocks
    (checkpoint,) = hybrid.checkpoints
    assert checkpoint.units * hybrid.hash_size == hybrid.confirmed[source.request_id] == 1568
    key = source.block_hashes[1568 // hybrid.hash_size - 1]
    assert all(pool.get_exact_cached_block(key, g, 1568) is group[1] for g, group in enumerate(tables))
    (job,) = controller._hybrid_writes
    assert job.checkpoint is checkpoint
    offer = manager.hybrid_offer(waiter)
    assert (offer.prefix.L, offer.local, offer.total) == (1568, 1568, 1568)
    assert not hybrid.restore_mismatches


def test_qwen_retention_zero_exact_prompt_hits_hbm_and_restores_from_host():
    manager, connector = hybrid_engine("qwen", retention_interval=0)
    controller = connector.scheduler_manager
    hybrid, pool = manager.hiradix.hybrid, manager.block_pool
    endpoint = 1568
    source = hybrid_request("source", endpoint)
    assert manager.allocate_slots(source, endpoint) is not None
    source.num_computed_tokens = endpoint
    manager.confirm_hiradix(source, endpoint)

    tables = manager.get_blocks(source.request_id).blocks
    assert all(
        pool.get_exact_cached_block(source.block_hashes[-1], g, endpoint) is group[1] for g, group in enumerate(tables)
    )
    (checkpoint,) = hybrid.checkpoints
    assert checkpoint.units * hybrid.hash_size == hybrid.confirmed[source.request_id] == endpoint
    (job,) = controller._hybrid_writes
    assert job.checkpoint is checkpoint

    waiter = hybrid_request("waiter", 2000)
    offer = manager.hybrid_offer(waiter)
    assert (offer.prefix.L, offer.local, offer.total) == (endpoint, endpoint, endpoint)
    assert not hybrid.restore_mismatches

    drain_writes(controller)
    manager.free(source)
    pool.evict_blocks({b.block_id for group in tables for b in group if not b.is_null})
    offer = manager.hybrid_offer(waiter)
    assert (offer.prefix.L, offer.local, offer.total) == (0, 0, endpoint)
    assert not hybrid.restore_mismatches
    assert manager.allocate_slots(waiter, 0, hybrid_offer=offer, num_external_computed_tokens=endpoint) is not None
    metadata = announce(controller)
    assert len(metadata.load_gpu_blocks) == len(metadata.load_cpu_blocks) == 5
    controller.update_connector_output(KVConnectorOutput(finished_recving={waiter.request_id}))
    waiter.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    waiter.num_computed_tokens = endpoint
    manager.cache_blocks(waiter, endpoint)

    offer = manager.hybrid_offer(waiter)
    assert (offer.prefix.L, offer.local, offer.total) == (endpoint, endpoint, endpoint)
    assert not hybrid.restore_mismatches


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
    owner.requires_kv_delivery = connector.requires_kv_delivery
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

    def sample_decode():
        decode_us = []
        for _ in range(60):
            runner.append_output_token_ids([1])
            started = perf_counter_ns()
            assert owner.schedule().num_scheduled_tokens == {"decode": 1}
            decode_us.append((perf_counter_ns() - started) / 1000)
            runner.num_in_flight_tokens = 0
        return median(decode_us)

    decode_p50 = sample_decode()
    print(
        f"Gemma 49k / 10 waiters: lookup median {median(lookup_us):.2f} us, decode schedule median {decode_p50:.2f} us"
    )
    assert median(lookup_us) <= 100
    assert decode_p50 <= 300
    assert len(owner.waiting) == 10
    owner.waiting.clear()
    pure_decode_p50 = sample_decode()
    print(f"Gemma 49k / pure decode: schedule median {pure_decode_p50:.2f} us")
    assert pure_decode_p50 <= 300


def test_hybrid_60k_waiters_decode_across_swa_boundaries(monkeypatch):
    manager, connector = hybrid_engine("gemma", capacity=49000, host_pages=1)
    owner = configure_owner(manager, connector)
    hybrid, pool = manager.hiradix.hybrid, manager.block_pool
    waiters = []
    for i in range(8):
        offset = 1 + 10000 * i
        source = hybrid_request(f"history-{i}", 60001, offset=offset)
        # Seed the full-attention chain and retained SWA tail of each history.
        pages = 60000 // 16
        entries = []
        for g in range(len(hybrid.managers)):
            first = pages - hybrid.bands.get(g, pages)
            blocks = [pool.null_block] * first + pool.get_new_blocks(pages - first)
            pool.cache_full_blocks(source, blocks, first, pages, 16, g)
            entries.extend((g, pos, blocks[pos]) for pos in range(first, pages))
        hybrid.publish_swa(source.block_hashes, 60000, iter(sorted(entries, key=lambda entry: entry[1])))
        pool.free_blocks(block for _, _, block in entries)
        waiter = hybrid_request(f"waiter-{i}", source.num_tokens, offset=offset)
        waiters.append(waiter)
        enqueue_hybrid_waiter(owner, waiter)

    for i in range(4):
        runner = hybrid_request(f"decode-{i}", 1601, offset=100000 + 1000 * i, output=512)
        start_hybrid_resident(owner, runner, runner.num_prompt_tokens)
        manager.cache_blocks(runner, runner.num_computed_tokens)
        manager.remove_skipped_blocks(runner.request_id, runner.num_computed_tokens)
    # Leave decode room while the full waiting prefill commitment cannot fit.
    manager.watermark_blocks = pool.get_num_free_blocks() - 2000
    assert all(hybrid.lookup(waiter).L == 60000 for waiter in waiters)

    native = KVCacheManager.get_computed_blocks
    native_calls = []

    def observe_native(self, request):
        native_calls.append(request.request_id)
        return native(self, request)

    monkeypatch.setattr(KVCacheManager, "get_computed_blocks", observe_native)
    expected = {r.request_id: 1 for r in owner.running}

    def step():
        for request in owner.running:
            append_swa_tokens(request, 1)
        started = perf_counter_ns()
        output = owner.schedule()
        elapsed = (perf_counter_ns() - started) / 1000
        assert output.num_scheduled_tokens == expected
        for request in owner.running:
            request.num_in_flight_tokens = 0
            manager.cache_blocks(request, request.num_computed_tokens)
        return elapsed

    revision, pins = hybrid.revision, hybrid.pin_epoch
    decode_us = [step()]
    miss = hybrid.admission_miss
    assert miss is not None
    for _ in range(31):
        decode_us.append(step())
        assert hybrid.admission_miss is miss
    assert (hybrid.revision, hybrid.pin_epoch) == (revision, pins)
    assert all(r.num_computed_tokens == r.num_prompt_tokens + 32 for r in owner.running)
    assert all(hybrid.confirmed[r.request_id] == 1600 for r in owner.running)
    hybrid.topology_epoch += 1
    ranking_us = step()
    print(
        f"Gemma 60K / 8 waiters: 32-step decode median {median(decode_us):.2f} us, "
        f"post-bump ranking {ranking_us:.2f} us, rejected native lookups {len(native_calls)}"
    )
    assert not native_calls
    assert list(owner.waiting) == waiters
    assert median(decode_us) <= 200
    assert ranking_us <= 3000

    manager.watermark_blocks = 0
    owner.max_num_active_reqs = 5
    hybrid.admission_miss = None
    assert owner.schedule().num_scheduled_tokens.get(waiters[0].request_id) == 1
    assert native_calls == [waiters[0].request_id]


@pytest.mark.parametrize("mixed", [False, True], ids=["native-local", "mixed-invalidated"])
def test_lazy_hybrid_offer_rechecks_slack_after_native_discrepancy(monkeypatch, mixed):
    manager, connector = hybrid_engine("qwen", capacity=32)
    owner = configure_owner(manager, connector)
    hybrid, pool = manager.hiradix.hybrid, manager.block_pool
    source = hybrid_request("source", 800)
    finish_checkpoint(manager, source)
    groups = manager.get_blocks(source.request_id).blocks
    drain_writes(connector.scheduler_manager)
    runner = hybrid_request("decode", 17, offset=5000, output=1)
    start_hybrid_resident(owner, runner, 17)
    runner.append_output_token_ids([1])
    waiter = hybrid_request("waiter", source.num_tokens, output=1)
    enqueue_hybrid_waiter(owner, waiter)
    if mixed:
        manager.free(source)
        pool.evict_blocks({g[-1].block_id for g in groups[1:]})
        pool.touch(groups[0])
        monkeypatch.setattr(manager, "_valid_mixed_tables", lambda *_: False)
    prefix = hybrid.lookup(waiter)
    assert (prefix.L, prefix.T) == ((0, 784) if mixed else (784, 784))
    assert hybrid.can_restore(waiter, prefix) == mixed
    calls = []
    native = KVCacheManager.get_computed_blocks

    def validate(self, request):
        calls.append(request.request_id)
        if mixed:
            return native(self, request)
        return self.empty_kv_cache_blocks, 0, 0

    monkeypatch.setattr(KVCacheManager, "get_computed_blocks", validate)
    free = 4 if mixed else 1
    pool.get_new_blocks(pool.get_num_free_blocks() - free)
    assert owner.schedule().num_scheduled_tokens == {runner.request_id: 1}
    assert calls == [waiter.request_id]
    assert waiter in owner.waiting
    assert not any(manager.get_blocks(waiter.request_id).blocks)
    offer = manager.hybrid_offer(waiter)
    assert (offer.local, offer.total, offer.mixed) == (0, 0, None)
    assert calls == [waiter.request_id]


def test_breakout_guards_hold_cell_b_width():
    capacity = 160
    manager, connector = hybrid_engine("qwen", capacity=capacity)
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
    assert len(loading) == 4
    assert controller.hybrid_inflight_loads() == (4, 20)
    assert 5 * 5 <= capacity // 6  # The fifth restore fits the slot budget.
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
    assert index.lookup(waiter).L == 1264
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


def test_hot_slots_cache_and_idle_gpu_fallback(monkeypatch):
    manager, connector = hybrid_engine("gemma", capacity=300, host_pages=128)
    owner = configure_owner(manager, connector, budget=4096)
    owner.running.clear()
    owner.waiting.clear()
    tree = manager.hiradix
    hybrid = tree.hybrid
    index = tree.v8
    first = hybrid_request("first", 401)
    program = bind_program(tree, first, "acting")
    finish_checkpoint(manager, first)
    pool = manager.block_pool
    pinned = pool.get_new_blocks(120)
    manager.free(first)
    index.changed(
        program,
        SimpleNamespace(acting_since=monotonic(), native_acting=True, hold_s=10.0, turns_observed=2),
    )

    hot_a = hybrid.hot_slots(index)
    hot_b = hybrid.hot_slots(index)
    assert hot_a is hot_b and hot_a
    assert hybrid.hot_ready_count(index, hot_a) == len(hot_a)

    # Even if hot checkpoints exceed GPU slack once idle, an idle GPU must admit 1 waiter.
    get_new_blocks = pool.get_new_blocks
    allocation_protection = []

    def observe_allocation(count):
        if count:
            allocation_protection.append(pool.hybrid_protected)
        return get_new_blocks(count)

    monkeypatch.setattr(pool, "get_new_blocks", observe_allocation)
    try:
        second = hybrid_request("cold-waiter", 320, offset=5000, output=1)
        owner.requests[second.request_id] = second
        owner.waiting.add_request(second)
        step = owner.schedule()
        assert second.request_id in step.num_scheduled_tokens
        assert allocation_protection and all(not protected for protected in allocation_protection)
        assert not pool.hybrid_protected
        assert not hot_a <= hybrid.slots[0].keys()
    finally:
        pool.free_blocks(pinned)


def bind_program(tree, request, name):
    ref = ProgramRef(name, 1)
    previous = tree.placement.current_ref
    tree.placement.current_ref = lambda program: ref if program == name else previous(program) if previous else None
    assert tree.placement.register(ref) == ref
    request._mori_program_ref = ref
    return ref


def drain_writes(controller):
    while controller._hybrid_writes:
        ack(controller, announce(controller).store_event)


def enqueue_hybrid_waiter(owner, request):
    owner.requests[request.request_id] = request
    owner.waiting.add_request(request)


def start_hybrid_resident(owner, request, computed):
    assert owner.kv_cache_manager.allocate_slots(request, computed) is not None
    request.num_computed_tokens = computed
    request.is_prefill_chunk = computed < request.num_prompt_tokens
    request.status = RequestStatus.RUNNING
    owner.requests[request.request_id] = request
    owner.running.append(request)


def park_qwen_restore(owner, prompt=1570):
    manager, tree = owner.kv_cache_manager, owner.tree_cache
    source = hybrid_request("restore-source", 1570, offset=5000)
    finish_checkpoint(manager, source)
    drain_writes(tree.cache_controller)
    blocks = {b.block_id for group in manager.get_blocks(source.request_id).blocks for b in group if not b.is_null}
    manager.free(source)
    manager.block_pool.evict_blocks(blocks)
    request = hybrid_request("holding", prompt, offset=5000, output=1)
    del owner._enqueue_waiting_request  # Exercise the native holding queue.
    enqueue_hybrid_waiter(owner, request)
    step = owner.schedule()
    assert not step.num_scheduled_tokens
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert request in owner.kv_holding_waiting and request in owner._inflight_prefills
    assert request.request_id in tree.cache_controller._reqs_to_load
    return request


def seed_qwen_waiters(owner, count, *, prefix_pages=2):
    manager = owner.kv_cache_manager
    waiters = []
    for i in range(count):
        offset = 10_000 + i * 1000
        source = hybrid_request(f"seed-{i}", prefix_pages * 784 + 2, offset=offset)
        finish_checkpoint(manager, source)
        drain_writes(owner.tree_cache.cache_controller)
        manager.free(source)
        request = hybrid_request(f"warm-{i}", source.num_tokens, offset=offset, output=1)
        enqueue_hybrid_waiter(owner, request)
        waiters.append(request)
    return waiters


def seed_qwen_acting(owner, pages):
    manager, tree = owner.kv_cache_manager, owner.tree_cache
    source = hybrid_request("acting-source", pages * 784 + 1, output=1)
    ref = bind_program(tree, source, "acting")
    finish_checkpoint(manager, source)
    drain_writes(tree.cache_controller)
    manager.free(source)
    tree.v8.changed(ref, SimpleNamespace(acting_since=monotonic(), native_acting=True, hold_s=10.0, turns_observed=2))
    return tree.hybrid.acting_hot_slots(tree.v8)


@pytest.mark.parametrize("chunked", [False, True])
def test_hybrid_resident_retries_without_acting_heat(monkeypatch, chunked):
    manager, connector = hybrid_engine("qwen", capacity=28)
    owner = configure_owner(manager, connector, budget=784)
    runner = hybrid_request("resident", 1570 if chunked else 784, offset=3000, output=2)
    start_hybrid_resident(owner, runner, 784)
    if not chunked:
        runner.append_output_token_ids([1])
    hot = seed_qwen_acting(owner, 11)
    hybrid = owner.tree_cache.hybrid
    manager.block_pool.get_new_blocks(hybrid.free_uncached(0))
    assert hybrid.free_uncached(0) == 0
    assert hot and hybrid.hot_ready_count(owner.tree_cache.v8, hot) == manager.block_pool.get_num_free_blocks()
    protections = []
    allocate = manager.allocate_slots

    def observe_allocate(*args, **kwargs):
        protections.append(manager.block_pool.hybrid_protected)
        return allocate(*args, **kwargs)

    monkeypatch.setattr(manager, "allocate_slots", observe_allocate)
    assert owner.schedule().num_scheduled_tokens == {runner.request_id: 784 if chunked else 1}
    assert protections == [hot, frozenset()]


def test_hybrid_preempts_lowest_progress_decode_at_full_hbm():
    # Each computed page occupies one full-attention and five SWA blocks.
    pages = (11, 8, 10, 8, 8, 8, 8, 8, 8, 8)
    manager, connector = hybrid_engine("gemma", capacity=6 * sum(pages), host_pages=1)
    owner = configure_owner(manager, connector)
    pool = manager.block_pool
    for i, count in enumerate(pages):
        computed = count * 16
        outputs = 1 if i in (1, 2) else 2
        runner = hybrid_request(f"decode-{i}", computed - outputs + 1, offset=1000 * (i + 1), output=outputs)
        runner.append_output_token_ids([1] * outputs)
        start_hybrid_resident(owner, runner, computed)
    victim = owner.running[2]
    survivors = [r for r in owner.running if r is not victim]
    manager.cache_blocks(victim, victim.num_computed_tokens)
    leases = manager._swa_leases[victim.request_id]
    assert sum(map(len, leases.values())) == 5 * pages[2]
    assert all(block.ref_cnt == 2 for lease in leases.values() for _, block in lease)
    assert pool.get_num_free_blocks() == 0
    waiter = hybrid_request("waiter", 1, output=1)
    enqueue_hybrid_waiter(owner, waiter)

    output = owner.schedule()

    assert output.preempted_req_ids == {victim.request_id}
    assert victim.status == RequestStatus.PREEMPTED and victim in owner.waiting
    assert victim not in owner.running and victim.request_id not in manager._swa_leases
    assert not any(manager.get_blocks(victim.request_id).blocks)
    assert output.num_scheduled_tokens == {r.request_id: 1 for r in survivors}
    assert waiter.status == RequestStatus.WAITING and waiter in owner.waiting
    assert pool.get_num_free_blocks() == 6 * (pages[2] - len(survivors))

    assert owner.schedule().num_scheduled_tokens == {waiter.request_id: 1}
    for runner in (*survivors, waiter):
        runner.num_in_flight_tokens = 0
    owner.finish_requests([r.request_id for r in (*survivors, waiter)], RequestStatus.FINISHED_ABORTED)
    assert pool.get_num_free_blocks() == pool.num_gpu_blocks - 1

    resumed = owner.schedule()
    assert resumed.num_scheduled_tokens[victim.request_id] > 0
    assert [r.req_id for r in resumed.scheduled_new_reqs] == [victim.request_id]
    assert victim.status == RequestStatus.RUNNING and victim in owner.running and victim not in owner.waiting
    assert not resumed.preempted_req_ids and victim.num_preemptions == 1


def test_hybrid_resident_oom_waits_for_async_reuse_fence():
    manager, connector = hybrid_engine("gemma", capacity=18, host_pages=1)
    owner = configure_owner(manager, connector)
    decode = hybrid_request("decode", 16, offset=1000)
    decode.append_output_token_ids([1])
    older_chunk = hybrid_request("older-chunk", 32, offset=2000)
    victim = hybrid_request("newest-chunk", 32, offset=3000)
    for runner, computed in ((decode, 16), (older_chunk, 1), (victim, 16)):
        start_hybrid_resident(owner, runner, computed)
    owner.defer_block_free = True
    owner.sched_step_seq = victim.last_sched_seq = 1
    owner.processed_step_seq = 0
    victim.num_in_flight_tokens = 1
    assert manager.block_pool.get_num_free_blocks() == 0

    blocked = owner.schedule()

    assert not blocked.preempted_req_ids and not blocked.num_scheduled_tokens
    assert victim.status == RequestStatus.RUNNING and victim in owner.running and victim not in owner.waiting
    assert victim.last_sched_seq == 1 and not owner.deferred_frees

    owner.processed_step_seq = 1
    victim.num_in_flight_tokens = 0
    resumed = owner.schedule()

    assert resumed.preempted_req_ids == {victim.request_id}
    assert victim.status == RequestStatus.PREEMPTED and victim in owner.waiting
    assert resumed.num_scheduled_tokens == {decode.request_id: 1}
    assert older_chunk in owner.running and not owner.deferred_frees


def test_hybrid_decode_oom_preempts_newest_chunked_peer_first():
    manager, connector = hybrid_engine("gemma", capacity=30, host_pages=1)
    owner = configure_owner(manager, connector)
    decodes = [hybrid_request(f"decode-{i}", 16, offset=1000 * (i + 1)) for i in range(2)]
    for request in decodes:
        request.append_output_token_ids([1])
        start_hybrid_resident(owner, request, 16)
    older_chunk = hybrid_request("older-chunk", 48, offset=3000)
    newest_chunk = hybrid_request("newest-chunk", 48, offset=4000)
    start_hybrid_resident(owner, older_chunk, 1)
    start_hybrid_resident(owner, newest_chunk, 32)
    assert manager.block_pool.get_num_free_blocks() == 0

    output = owner.schedule()

    assert output.preempted_req_ids == {newest_chunk.request_id}
    assert newest_chunk.status == RequestStatus.PREEMPTED and newest_chunk in owner.waiting
    assert output.num_scheduled_tokens == {r.request_id: 1 for r in decodes}
    assert owner.running == [*decodes, older_chunk]


def test_cell_b_02_running_chunk_and_holding_progress_under_waiter_pressure():
    manager, connector = hybrid_engine("qwen", capacity=102)
    owner = configure_owner(manager, connector, budget=900)
    holding = park_qwen_restore(owner)
    chunk = hybrid_request("chunk", 2360, offset=3000, output=1)
    start_hybrid_resident(owner, chunk, 784)
    waiters = seed_qwen_waiters(owner, 18)
    first = waiters[-1]
    first.arrival_time = min(r.arrival_time for r in waiters) - 1
    hybrid = owner.tree_cache.hybrid
    assert len(hybrid.hot_slots(owner.tree_cache.v8, waiters)) > 0.85 * 102
    assert owner.get_request_counts() == (1, 19)
    manager.watermark_blocks = 6
    owner._update_from_kv_xfer_finished(KVConnectorOutput(finished_recving={holding.request_id}))

    tokens = owner.schedule().num_scheduled_tokens
    assert list(tokens)[:3] == [chunk.request_id, holding.request_id, first.request_id]
    assert tokens[chunk.request_id] == 784
    assert tokens[holding.request_id] == tokens[first.request_id] == 2
    assert holding.status == RequestStatus.RUNNING
    assert holding not in owner.kv_holding_waiting


def test_highest_ranked_waiters_admit_when_waiter_prefixes_fill_hbm():
    manager, connector = hybrid_engine("qwen", capacity=82)
    owner = configure_owner(manager, connector)
    waiters = seed_qwen_waiters(owner, 15)
    first, second = waiters[-2:]
    first.arrival_time, second.arrival_time = 0, 1
    runner = hybrid_request("resident", 17, offset=3000, output=1)
    start_hybrid_resident(owner, runner, 17)
    hybrid = owner.tree_cache.hybrid
    assert manager.usage < 0.2
    assert len(hybrid.hot_slots(owner.tree_cache.v8, waiters)) > 0.9 * 82
    manager.watermark_blocks = 8

    tokens = owner.schedule().num_scheduled_tokens
    assert list(tokens)[:2] == [first.request_id, second.request_id]
    assert tokens[first.request_id] == tokens[second.request_id] == 2


def test_skipped_hbm_waiter_protected_from_cold_waiter_until_idle():
    manager, connector = hybrid_engine("qwen", capacity=28)
    owner = configure_owner(manager, connector, budget=20 * 784)
    (warm,) = seed_qwen_waiters(owner, 1, prefix_pages=3)
    # The HBM hit remains, but this continuation would exceed the pool.
    extended = hybrid_request("extended", 24 * 784, offset=10_000, output=1)
    owner.waiting.remove_request(warm)
    enqueue_hybrid_waiter(owner, extended)
    cold = hybrid_request("cold", 20 * 784, offset=50_000, output=1)
    enqueue_hybrid_waiter(owner, cold)
    runner = hybrid_request("resident", 17, offset=3000, output=1)
    start_hybrid_resident(owner, runner, 17)
    assert manager.hybrid_offer(extended).local == 2352

    assert not owner.schedule().num_scheduled_tokens
    assert owner.tree_cache.v8.drain is None
    assert manager.hybrid_offer(extended).local == 2352
    assert owner.tree_cache.hybrid.admission_miss is not None

    owner.running.remove(runner)
    manager.free(runner)
    assert list(owner.schedule().num_scheduled_tokens) == [cold.request_id]
    assert manager.hybrid_offer(extended).local < 2352
    assert owner.tree_cache.hybrid.admission_miss is None


def test_idle_retries_with_a_parked_holding_request_and_acting_heat(monkeypatch):
    manager, connector = hybrid_engine("qwen", capacity=80, host_pages=128)
    owner = configure_owner(manager, connector)
    holding = park_qwen_restore(owner, prompt=4705)
    tree, pool = owner.tree_cache, manager.block_pool
    assert len(seed_qwen_acting(owner, 37)) == 40
    pool.get_new_blocks(tree.hybrid.free_uncached(0))
    assert not owner.running
    assert owner.schedule().num_scheduled_tokens == {}
    assert tree.hybrid.admission_miss is None
    owner._update_from_kv_xfer_finished(KVConnectorOutput(finished_recving={holding.request_id}))
    assert not tree.cache_controller._reqs_to_load
    assert holding in owner._inflight_prefills and holding in owner.kv_holding_waiting

    allocations = []
    get_new_blocks = pool.get_new_blocks

    def observe_allocation(count):
        if count:
            allocations.append(pool.hybrid_protected)
        return get_new_blocks(count)

    monkeypatch.setattr(pool, "get_new_blocks", observe_allocation)
    assert owner.schedule().num_scheduled_tokens == {holding.request_id: 3136}
    assert allocations and all(not protected for protected in allocations)
    assert holding.status == RequestStatus.RUNNING


def test_idle_fallback_can_use_the_watermark_reserve():
    manager, connector = hybrid_engine("qwen", capacity=6)
    owner = configure_owner(manager, connector)
    request = hybrid_request("waiter", 1570, output=1)
    enqueue_hybrid_waiter(owner, request)
    manager.watermark_blocks = 1

    assert owner.schedule().num_scheduled_tokens == {request.request_id: 1568}
    assert owner.tree_cache.hybrid.admission_miss is None


def identities(tables):
    return tuple(tuple((b.is_null, b.block_hash, b.block_hash_num_tokens) for b in group) for group in tables)


def append_swa_tokens(request, count):
    request.append_output_token_ids([1] * count)
    hashes = hybrid_request("hashes", request.num_tokens).block_hashes
    request.block_hashes.extend(hashes[len(request.block_hashes) :])


def process_swa(manager, request, endpoint):
    current = request.num_computed_tokens
    assert manager.allocate_slots(request, endpoint - current) is not None
    request.num_computed_tokens = endpoint
    manager.cache_blocks(request, endpoint)


def test_swa_decode_batches_stale_leases_and_preserves_finish_band(monkeypatch):
    manager, connector = hybrid_engine("gemma", host_pages=2048)
    controller, pool = connector.scheduler_manager, manager.block_pool
    hybrid, stride = manager.hiradix.hybrid, manager.hiradix.page_size
    prompt = 128 * stride
    source = hybrid_request("decode", prompt + 1, output=1024)
    source.status = RequestStatus.RUNNING
    process_swa(manager, source, 72 * stride)
    process_swa(manager, source, prompt + 1)
    drain_writes(controller)
    leases = manager._swa_leases[source.request_id]
    original = {g: tuple(lease) for g, lease in leases.items()}
    topology = hybrid.topology_epoch

    endpoint = prompt + 17 * stride
    append_swa_tokens(source, endpoint - source.num_tokens)
    process_swa(manager, source, prompt + 15 * stride)
    assert {g: tuple(lease) for g, lease in leases.items()} == original

    assert manager.allocate_slots(source, endpoint - source.num_computed_tokens) is not None
    source.num_computed_tokens = endpoint
    end = endpoint // stride
    floors = {g: end - band for g, band in hybrid.bands.items()}
    stale = [tuple(block for i, block in lease if i < floors[g]) for g, lease in original.items()]
    assert all(len(batch) == 17 and all(block.ref_cnt == 1 for block in batch) for batch in stale)
    freed = []
    free_blocks = pool.free_blocks

    def observe_free(blocks):
        batch = tuple(blocks)
        freed.append(batch)
        free_blocks(batch)

    with monkeypatch.context() as patch:
        patch.setattr(pool, "free_blocks", observe_free)
        manager.cache_blocks(source, endpoint)

    assert freed == stale
    assert all(block.ref_cnt == 0 for batch in stale for block in batch)
    assert hybrid.confirmed[source.request_id] == prompt and hybrid.topology_epoch == topology
    for g, lease in leases.items():
        assert tuple(lease) == tuple((i, block) for i, block in original[g] if i >= floors[g])
        assert all(block.ref_cnt > 0 for _, block in lease)

    finish_positions = set()
    queue_writeback = controller.queue_swa_writeback

    def observe_finish(request, boundary, entries):
        entries = tuple(entries)
        assert boundary == endpoint
        finish_positions.update((g, i) for g, i, _ in entries if g in hybrid.sparse_groups)
        queue_writeback(request, boundary, entries)

    monkeypatch.setattr(controller, "queue_swa_writeback", observe_finish)
    source.status = RequestStatus.FINISHED_LENGTH_CAPPED
    manager.free(source)
    assert finish_positions == {(g, i) for g, floor in floors.items() for i in range(floor, end)}
    drain_writes(controller)
    assert pool.get_num_free_blocks() == pool.num_gpu_blocks - 1


def test_retention_zero_caches_all_33_gemma_divergences():
    end = 152
    manager, connector = hybrid_engine("gemma")
    assert manager.coordinator.retention_interval == 0
    source = hybrid_request("source", end * 16 + 1)
    tree = manager.hiradix.hybrid
    for u in (48, 109, end):
        process_swa(manager, source, u * 16)
        assert tree.confirmed[source.request_id] == u * 16
        assert all(m.num_cached_block[source.request_id] == u for m in tree.managers)
    waiter = hybrid_request("waiter", source.num_tokens, offset=5000)
    alternate = waiter.block_hashes.copy()
    table = manager.get_blocks(source.request_id).blocks
    manager.remove_skipped_blocks(source.request_id, end * 16 + 15)
    assert all(table[g][end - 65].is_null for g in tree.sparse_groups)
    for u in range(end - 32, end + 1):
        waiter.block_hashes[:] = source.block_hashes[:u] + alternate[u:]
        hit = tree.probe(waiter.block_hashes, waiter.num_tokens - 1)
        expected, tokens, _ = manager.coordinator.find_longest_cache_hit(waiter.block_hashes, waiter.num_tokens - 1)
        assert hit.L == hit.T == tokens == u * 16
        assert identities(tree.tables(hit)) == identities(expected)
    drain_writes(connector.scheduler_manager)
    manager.free(source)
    victims = {bid for bid, refs in tree.slots[0].items() if any(g in tree.sparse_groups for _, g, _ in refs)}
    manager.block_pool.evict_blocks(victims)
    for u in range(end - 32, end + 1):
        keys = source.block_hashes[:u] + alternate[u:]
        hit = tree.probe(keys, waiter.num_tokens - 1)
        assert (hit.L, hit.T) == (0, u * 16)
        assert all(sum(not b.is_null for b in group) == 64 for group in tree.tables(hit, mixed=True)[1:])


@pytest.mark.parametrize("window", [1, 7, 18, 64])
def test_randomized_swa_edge_and_tier_parity(window):
    rng = Random(2048 + window)
    manager, _ = hybrid_engine("gemma", host_pages=4096, window=window)
    tree = manager.hiradix.hybrid
    gpu, host = manager.block_pool, manager.hiradix.host.pool
    union = MoriBlockPool(4096, enable_caching=True, hash_block_size=16)
    keys = hybrid_request("left", 176 * 16).block_hashes
    fork = keys[:79] + hybrid_request("right", 97 * 16, offset=5000).block_hashes
    groups = list(tree.sparse_groups)
    published = {}
    for branch, first in ((keys, 0), (fork, 79)):
        entries = ([], [])
        for i in range(first, len(branch)):
            for g in range(len(tree.managers)):
                # Keep a run across the split, plus mixed-only runs and randomly placed holes.
                stable = i < 24 or 45 <= i < 131
                d = g == 0 or stable and i < 110 or rng.random() > 0.19
                h = (g == 0 or stable or rng.random() > 0.07) and (not d or rng.random() > 0.42)
                if not (d or h):
                    continue
                key, depth = tree.block_key(branch, g, i)
                for tier, (pool, present) in enumerate(((gpu, d), (host, h), (union, True))):
                    if present:
                        (block,) = pool.get_new_blocks(1)
                        pool._insert_block_hash(key, block, depth)
                        published[pool, key] = block
                        if tier < 2:
                            entries[tier].append((g, i, block))
        for tier, bindings in enumerate(entries):
            tree.publish_swa(branch, len(branch) * 16, bindings, tier=tier)
    assert len(tree.probe(keys, 16 * len(keys)).path) == 2

    def check(branch, cap):
        prefix = tree.probe(branch, cap * 16 + 7)
        for mixed, pool, actual in ((False, gpu, prefix.L), (True, union, prefix.T)):
            full = []
            for digest in branch[:cap]:
                found = pool.get_cached_block(digest, [0])
                if found is None:
                    break
                full.append(found[0])
            expected, tokens = SlidingWindowManager.find_longest_cache_hit(
                branch, len(full) * 16, groups, pool, tree.managers[1].kv_cache_spec, False, 16
            )
            assert actual == tokens
            assert identities(tree.tables(prefix, mixed=mixed)) == identities((full[: tokens // 16], *expected))

    caps = {0, 1, window - 1, window, 79, 110, 131, 176, 200}
    caps.update(rng.randrange(176) for _ in range(30))
    for branch in (keys, fork):
        for cap in caps:
            check(branch, cap)

    for i, g in ((105, 0), (62, 1), (68, 3), (145, 5)):
        key, _ = tree.block_key(keys, g, i)
        for pool in (gpu, host, union):
            if (block := published.get((pool, key))) is not None:
                pool.evict_blocks({block.block_id})
    for cap in caps:
        check(keys, cap)
        check(fork, cap)

    # Removing the fork's final live slot merges its sibling back into the root edge.
    for pool in (gpu, host):
        ids = {
            block.block_id
            for i in range(79, len(fork))
            for g in range(len(tree.managers))
            if (block := published.get((pool, tree.block_key(fork, g, i)[0]))) is not None
        }
        pool.evict_blocks(ids)
    assert len(tree.probe(keys, 16 * len(keys)).path) == 1
    for cap in caps:
        check(keys, cap)


def test_replica_fallback_and_pin_epoch_preserve_swa_tables(monkeypatch):
    manager, _ = hybrid_engine("gemma", host_pages=1)
    source = hybrid_request("source", 1601)
    finish_checkpoint(manager, source)
    tree, pool = manager.hiradix.hybrid, manager.block_pool
    waiter = hybrid_request("waiter", source.num_tokens)
    old = tree.lookup(waiter)
    previous = tree.tables(old)
    pos = 75
    for g in (0, 1):
        block = previous[g][pos]
        (replica,) = pool.get_new_blocks(1)
        pool._insert_block_hash(block.block_hash, replica, block.block_hash_num_tokens)
        tree.publish_swa(source.block_hashes, old.L, [(g, pos, replica)])
        assert tree.tables(tree.lookup(waiter))[g][pos] is block
    get_cached_block = pool.get_cached_block

    def prefer_second(digest, groups):
        blocks = get_cached_block(digest, groups)
        if blocks and digest == source.block_hashes[pos] and 1 in groups:
            blocks[groups.index(1)] = replica
        return blocks

    with monkeypatch.context() as patch:
        patch.setattr(pool, "get_cached_block", prefer_second)
        assert manager.get_computed_blocks(waiter)[0].blocks[1][pos] is replica
        assert waiter.request_id not in tree.restore_mismatches

    fork = [*source.block_hashes[:80], *hybrid_request("fork", 320, offset=2000).block_hashes]
    edge = tree.insert(fork, len(fork))[-1]
    assert tree.slots[0][previous[1][pos].block_id] == {(edge.parent, 1, pos)}
    tree._trim(edge)
    manager.free(source)
    hit = tree.lookup(waiter)
    revision, pins = tree.revision, tree.pin_epoch
    can_pin = tree.tables(hit)[1][pos]
    pool.touch([can_pin])
    pool.free_blocks([can_pin])
    assert tree.pin_epoch == pins + 2 and tree.revision == revision and tree.lookup(waiter) is hit
    pool.evict_blocks({previous[0][pos].block_id, previous[1][pos].block_id})
    after = tree.lookup(waiter)
    assert after.L == hit.L
    tables = tree.tables(after)
    assert identities(tables) == identities(manager.get_computed_blocks(waiter)[0].blocks)
    assert waiter.request_id not in tree.restore_mismatches
    assert tables[1][pos] is not previous[1][pos]
    assert tables[1][pos + 1] is previous[1][pos + 1]


@pytest.mark.parametrize(("extra_blocks", "acked_prompt"), [(17, False), (17, True), (112, False)])
def test_swa_writeback_milestones_dedup_and_partial_tail(extra_blocks, acked_prompt):
    manager, connector = hybrid_engine("gemma", host_pages=2048)
    controller, pool = connector.scheduler_manager, manager.block_pool
    tree = manager.hiradix.hybrid
    u = 128
    prompt = u * 16
    source = hybrid_request("source", prompt + 1, output=4096)
    process_swa(manager, source, 72 * 16)
    process_swa(manager, source, prompt)
    (first,) = controller._hybrid_writes
    assert first.endpoint == prompt
    assert len(first.positions) == u + 5 * 96
    assert min(i for g, i, _, _ in first.positions if g != 0) == u - 96
    first_ticket = announce(controller)
    if acked_prompt:
        ack(controller, first_ticket.store_event)
        drain_writes(controller)
    else:
        assert first.destination[0].block_hash is None

    append_swa_tokens(source, 14)
    process_swa(manager, source, prompt + 14)
    manager.remove_skipped_blocks(source.request_id, prompt + 14)
    tables = manager.get_blocks(source.request_id).blocks
    assert not tables[1][u - 64].is_null
    process_swa(manager, source, prompt + 15)
    manager.remove_skipped_blocks(source.request_id, prompt + 15)
    assert tables[1][u - 64].is_null
    assert tree.confirmed[source.request_id] == prompt
    assert tables[0][u].block_hash is None
    assert controller.register_finished_partial_tail(source) is False

    total = u + extra_blocks
    mid = u + extra_blocks // 2
    append_swa_tokens(source, extra_blocks * 16)
    process_swa(manager, source, mid * 16)
    manager.remove_skipped_blocks(source.request_id, mid * 16 + 15)
    # Force reuse of all free HBM, including hashes that were not covered by a rolling lease.
    scratch = pool.get_new_blocks(pool.get_num_free_blocks())
    pool.free_blocks(scratch)
    process_swa(manager, source, total * 16 + 15)
    manager.remove_skipped_blocks(source.request_id, total * 16 + 15)
    source.status = RequestStatus.FINISHED_STOPPED
    manager.free(source)
    last = controller._hybrid_writes[-1]
    assert last.endpoint == total * 16
    expected = {(0, i) for i in range(u, total)}
    expected.update((g, i) for g in tree.sparse_groups for i in range(max(u, total - 96), total))
    assert {(g, i) for g, i, _, _ in last.positions} == expected
    assert not {key for _, _, key, _ in last.positions}.intersection(key for _, _, key, _ in first.positions)
    assert source.request_id not in manager._swa_leases
    if not acked_prompt:
        ack(controller, first_ticket.store_event)
    drain_writes(controller)
    assert controller.hybrid_d2h_blocks == len(first.positions) + len(last.positions)
    assert not controller._hybrid_pending_keys
    assert all(block.ref_cnt == 0 for block in (*first.source, *last.source))
    assert all(tokens % 16 == 0 and tokens <= total * 16 for _, _, _, tokens in last.positions)
    assert pool.get_num_free_blocks() == pool.num_gpu_blocks - 1


@pytest.mark.parametrize("windows", [64, (32, 64, 64, 64, 64)], ids=["uniform", "shorter-group"])
def test_ultralong_decode_caches_every_swa_block_and_finish_divergence(windows):
    manager, connector = hybrid_engine("gemma", host_pages=4096, window=windows)
    controller, pool = connector.scheduler_manager, manager.block_pool
    hybrid = manager.hiradix.hybrid
    stride = manager.hiradix.page_size
    prompt = 128 * stride
    source = hybrid_request("decode", prompt + 1, output=1280)
    source.status = RequestStatus.RUNNING
    process_swa(manager, source, 72 * stride)
    process_swa(manager, source, prompt + 1)
    manager.remove_skipped_blocks(source.request_id, source.num_computed_tokens)
    drain_writes(controller)
    revision, pins = hybrid.revision, hybrid.pin_epoch
    checkpoint = prompt + 64 * stride
    end = prompt + 1280

    def assert_published(first, stop):
        for g in range(len(hybrid.managers)):
            for i in range(first // stride, stop // stride):
                key, tokens = hybrid.block_key(source.block_hashes, g, i)
                block = pool.get_exact_cached_block(source.block_hashes[i], g, tokens)
                assert block is not None and block.block_hash == key
                assert any(group == g and pos == i for _, group, pos in hybrid.slots[0][block.block_id])

    for endpoint in range(prompt + 2, end + 2):
        append_swa_tokens(source, 1)
        assert manager.allocate_slots(source, 1) is not None
        source.num_computed_tokens = endpoint
        if endpoint == end + 1:
            source.status = RequestStatus.FINISHED_LENGTH_CAPPED
        manager.cache_blocks(source, endpoint)
        if endpoint in (checkpoint - 1, checkpoint, end + 1):
            tables = manager.get_blocks(source.request_id).blocks
            for g, lease in manager._swa_leases[source.request_id].items():
                table = tables[g]
                expected = sum(i >= len(table) or table[i].is_null for i, _ in lease)
                assert manager.swa_detached_blocks(source.request_id, g, table) == expected
        if endpoint == checkpoint - 1:
            assert hybrid.confirmed[source.request_id] == prompt
            assert hybrid.revision == revision and hybrid.pin_epoch > pins
        elif endpoint == checkpoint:
            assert hybrid.confirmed[source.request_id] == checkpoint
            assert_published(prompt, checkpoint)
            assert not controller._hybrid_writes

    assert source.num_output_tokens == 1280
    assert hybrid.confirmed[source.request_id] == end
    assert all(table[-1].block_hash is None for table in manager.get_blocks(source.request_id).blocks)
    assert_published(prompt, end)
    revision = hybrid.revision
    manager.free(source)
    assert hybrid.revision == revision
    (finish,) = controller._hybrid_writes
    assert finish.endpoint == end
    assert {i for g, i, _, _ in finish.positions if g == 0} == set(range(prompt // stride, end // stride))
    for g in hybrid.sparse_groups:
        first = max(prompt // stride, end // stride - hybrid.bands[g])
        assert {i for group, i, _, _ in finish.positions if group == g} == set(range(first, end // stride))

    for endpoint in range(end - 32 * stride, end + 1, stride):
        waiter = hybrid_request(f"divergence-{endpoint}", endpoint + 1)
        prefix = hybrid.lookup(waiter)
        native, tokens, _ = manager.coordinator.find_longest_cache_hit(waiter.block_hashes, endpoint)
        assert tokens == prefix.L == prefix.T == endpoint
        assert identities(hybrid.tables(prefix)) == identities(native)
        for g, group in enumerate(hybrid.tables(prefix)):
            for i, block in enumerate(group):
                if not block.is_null:
                    assert (block.block_hash, block.block_hash_num_tokens) == hybrid.block_key(
                        source.block_hashes, g, i
                    )


def test_waiting_protects_local_and_mixed_hbm_slots():
    manager, connector = hybrid_engine("gemma")
    owner = configure_owner(manager, connector)
    tree, pool = manager.hiradix.hybrid, manager.block_pool
    source = hybrid_request("source", 1601)
    endpoint = finish_checkpoint(manager, source)
    drain_writes(connector.scheduler_manager)
    dropped = manager.get_blocks(source.request_id).blocks[1][40]
    manager.free(source)
    pool.evict_blocks({dropped.block_id})
    waiter = hybrid_request("waiter", source.num_tokens)
    prefix = tree.lookup(waiter)
    assert 0 < prefix.L < prefix.T == endpoint
    assert not tree.hot_slots(owner.tree_cache.v8)
    expected = {
        b.block_id
        for mixed in (False, True)
        for group in tree.tables(prefix, mixed=mixed)
        for b in group
        if not b.is_null and b.pool is pool
    }
    protected = tree.hot_slots(owner.tree_cache.v8, [waiter])
    assert protected == expected
    assert tree.hot_ready_count(owner.tree_cache.v8, protected) == len(expected)
    for group in tree.tables(prefix, mixed=True):
        for block in group:
            if block.block_id in protected and block.pool is pool:
                assert block.ref_cnt == 0
    assert not tree.hot_slots(owner.tree_cache.v8)
    offer = manager.hybrid_offer(waiter)
    assert (
        manager.allocate_slots(
            waiter,
            0,
            hybrid_offer=offer,
            num_new_computed_tokens=offer.local,
            num_external_computed_tokens=offer.total - offer.local,
        )
        is not None
    )
    controller = connector.scheduler_manager
    metadata = announce(controller)
    assert len(metadata.load_gpu_blocks) == len(metadata.load_cpu_blocks) == 1
    dest = pool.blocks[metadata.load_gpu_blocks[0]]
    assert manager.get_blocks(waiter.request_id).blocks[1][40] is dest and dest.block_hash is None
    controller.update_connector_output(KVConnectorOutput(finished_recving={waiter.request_id}))
    waiter.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    waiter.num_computed_tokens = offer.total
    manager.cache_blocks(waiter, offer.total)
    assert dest.block_hash is not None and tree.lookup(waiter).L == endpoint
    manager.free(waiter)


def test_waiter_hot_and_waiting_tips_reuse_and_retire(monkeypatch):
    manager, connector = hybrid_engine("gemma", host_pages=1)
    owner = configure_owner(manager, connector)
    tree = owner.tree_cache
    hybrid = tree.hybrid
    source = hybrid_request("source", 1601)
    finish_checkpoint(manager, source)
    waiter = hybrid_request("waiter", source.num_tokens)
    program = bind_program(tree, waiter, "waiter")
    prefix = hybrid.lookup(waiter)
    hot = hybrid.waiter_hot(waiter, prefix)
    assert hot == hybrid.waiter_hot(waiter, manager.hybrid_offer(waiter))
    sync = [(waiter, prefix, False)]
    hybrid.sync_waiting_tips(sync)
    (tip,) = hybrid.waiting_tips

    def unexpected(*args, **kwargs):
        pytest.fail("unchanged waiting state was rebuilt")

    with monkeypatch.context() as patch:
        for method in ("tables", "_add_tip", "_remove_tip"):
            patch.setattr(hybrid, method, unexpected)
        assert hybrid.waiter_hot(waiter, prefix) is hot
        hybrid.sync_waiting_tips(sync)
        assert hybrid.waiting_tips == [tip]

    hybrid.sync_waiting_tips(())
    hybrid.forget_program(program)
    assert not hybrid._waiter_hot
    assert hybrid.waiter_hot(waiter, prefix) == hot
    manager.free(waiter)
    assert not hybrid._waiter_hot
    hybrid.waiter_hot(waiter, hybrid.lookup(waiter))
    hybrid.reset_tier(1)
    assert not hybrid._waiter_hot


def test_split_full_quote_and_swa_owner_retirement():
    manager, connector = hybrid_engine("gemma", host_pages=1)
    owner = configure_owner(manager, connector)
    hybrid, index = manager.hiradix.hybrid, owner.tree_cache.v8
    source = hybrid_request("source", 160 * 16 + 1)
    ref = bind_program(owner.tree_cache, source, "split-quote")
    finish_checkpoint(manager, source)
    full, *swa = manager.get_blocks(source.request_id).blocks
    manager.free(source)
    fork = source.block_hashes[:100] + hybrid_request("fork", 20 * 16, offset=5000).block_hashes
    leaf = hybrid.insert(fork, len(fork))[-1]
    assert hybrid.tips[ref] in leaf.parent.owners
    assert not leaf.parent.sparse_checkpoints
    (physical_owner,) = HiRadixProgramCache(owner.tree_cache).snapshot()["owners"]
    assert physical_owner["hbm_pages"] == len(full) + 5 * 96

    def quote(blocks, *, repins=frozenset()):
        ids = {b.block_id for b in blocks}
        return hybrid.eviction_quote(len(ids), hybrid.ready[0] - ids, index.v9, repins)

    assert quote([full[10]]) > 0
    assert quote([swa[0][63]]) == 0.0
    assert quote([swa[0][64]]) > 0
    cliff = quote([swa[0][120]])
    assert cliff > 0 and quote([group[120] for group in swa]) == cliff
    assert quote([full[10]], repins={full[10].block_id}) == float("inf")
    hybrid._trim(leaf)
    assert quote([full[10]]) > 0
    index.retire(ref)
    assert quote([full[10], swa[0][120]]) == 0.0


def test_waiting_order_prioritizes_drain_holding_hbm_host_then_cold():
    manager, connector = hybrid_engine("gemma")
    owner = configure_owner(manager, connector)
    index = owner.tree_cache.v8
    by_name = {}
    for name, local, total, turns, arrival in (
        ("later", 16, 16, 3, 9),
        ("drain", 0, 0, 0, 10),
        ("deep", 32, 32, 0, 8),
        ("mature", 16, 16, 6, 7),
        ("earlier", 16, 16, 3, 1),
        ("host-deep", 0, 64, 0, 8),
        ("host-short", 0, 16, 99, 2),
        ("cold", 0, 0, 100, 0),
        ("parked", 0, 0, 0, 11),
        ("restored", 0, 0, 0, 12),
    ):
        request = hybrid_request(name, 81)
        request.arrival_time = arrival
        request._mori_program_ref = ref = ProgramRef(name, 1)
        index.factors.set_program_factors(ref, SimpleNamespace(turns_observed=turns))
        if name == "drain":
            owner.requests[name] = request
            index.drain = DrainWitness(name, frozenset())
        if name == "restored":
            request.num_computed_tokens = 16
        prefix = HybridPrefix(local, total, local) if name != "restored" else None
        holding = (request,) if name == "parked" else ()
        by_name[name] = owner._hybrid_waiting_key(request, prefix, index, holding=holding)
    assert sorted(by_name, key=by_name.__getitem__) == [
        "drain",
        "restored",
        "parked",
        "deep",
        "mature",
        "earlier",
        "later",
        "host-deep",
        "host-short",
        "cold",
    ]


@pytest.mark.parametrize("fault", ["touch", "allocate", "attach", "mismatch"])
def test_hybrid_restore_rolls_back_from_first_lease(monkeypatch, fault):
    manager, connector = hybrid_engine("qwen")
    controller = connector.scheduler_manager
    source = hybrid_request("source", 1584)
    finish_checkpoint(manager, source)
    drain_writes(controller)
    groups = manager.get_blocks(source.request_id).blocks
    manager.free(source)
    gpu, host = manager.block_pool, controller.cpu_block_pool
    gpu.evict_blocks({g[-1].block_id for g in groups[1:]})
    waiter = hybrid_request("waiter", source.num_tokens)
    offer = manager.hybrid_offer(waiter)
    assert (offer.local, offer.total) == (0, 1568)
    refs = [tuple(b.ref_cnt for b in pool.blocks) for pool in (gpu, host)]
    free = gpu.get_num_free_blocks(), host.get_num_free_blocks()

    def reject(call, *args, **kwargs):
        call(*args, **kwargs)
        raise RuntimeError("injected restore failure")

    delta = offer.total - offer.local
    if fault == "touch":
        touch = host.touch
        monkeypatch.setattr(host, "touch", lambda blocks: reject(touch, blocks[:1]))
    elif fault == "allocate":

        def fail(_):
            raise RuntimeError("injected restore failure")

        monkeypatch.setattr(gpu, "get_new_blocks", fail)
    elif fault == "attach":
        allocate = manager.coordinator.allocate_new_blocks
        monkeypatch.setattr(manager.coordinator, "allocate_new_blocks", lambda *a, **kw: reject(allocate, *a, **kw))
    else:
        delta -= 16
    if fault == "mismatch":
        assert manager.allocate_slots(waiter, 0, hybrid_offer=offer, num_external_computed_tokens=delta) is None
    else:
        with pytest.raises(RuntimeError, match="injected restore failure"):
            manager.allocate_slots(waiter, 0, hybrid_offer=offer, num_external_computed_tokens=delta)
    assert manager.get_block_ids(waiter.request_id) == ([], [], [], [])
    assert waiter.request_id not in controller._reqs_to_load
    assert (gpu.get_num_free_blocks(), host.get_num_free_blocks()) == free
    assert [tuple(b.ref_cnt for b in pool.blocks) for pool in (gpu, host)] == refs


def test_reset_abandoned_load_and_writeback_release_dma_leases():
    manager, connector = hybrid_engine("qwen")
    controller = connector.scheduler_manager
    source = hybrid_request("source", 1584)
    finish_checkpoint(manager, source)
    drain_writes(controller)
    sparse = [group[-1] for group in manager.get_blocks(source.request_id).blocks[1:]]
    manager.free(source)
    manager.block_pool.evict_blocks({b.block_id for b in sparse})
    waiter = hybrid_request("waiter", source.num_tokens)
    assert manager.allocate_slots(waiter, 0, num_external_computed_tokens=1568) is not None
    finish_checkpoint(manager, hybrid_request("still-storing", 800, offset=2000))
    metadata = announce(controller)
    load_targets = [manager.block_pool.blocks[i] for i in metadata.load_gpu_blocks]
    load_sources = [controller.cpu_block_pool.blocks[i] for i in metadata.load_cpu_blocks]
    store_targets = [controller.cpu_block_pool.blocks[i] for i in metadata.store_cpu_blocks]
    assert load_targets and load_sources and store_targets
    assert not controller.reset()
    assert waiter.request_id in controller._abandoned_reqs_to_load
    manager.free(waiter)
    assert all(b.ref_cnt == 1 for b in (*load_targets, *load_sources, *store_targets))
    output = KVConnectorOutput(finished_recving={waiter.request_id})
    controller.update_connector_output(output)
    assert not output.finished_recving and not controller._abandoned_reqs_to_load
    assert all(b.ref_cnt == 0 for b in (*load_targets, *load_sources))
    ack(controller, metadata.store_event)
    assert not controller.hybrid_pending()
    assert all(b.ref_cnt == 0 and b.block_hash is None for b in store_targets)
    assert controller.reset()


def test_qwen_v9_counts_physical_pages_from_16_token_hashes():
    manager, connector = hybrid_engine("qwen")
    owner = configure_owner(manager, connector)
    policy = owner.tree_cache.v8.v9
    prior = hybrid_request("prior", 794)
    ref = bind_program(owner.tree_cache, prior, "qwen")
    policy.note_arrival(prior)
    prior.append_output_token_ids([1] * 774)
    hashes = hybrid_request("qwen-hashes", 1568).block_hashes
    prior.block_hashes.extend(hashes[len(prior.block_hashes) :])
    policy.note_completion(ref, prior)
    assert policy.state.prefixes[ref] == (prior.block_hashes[48], prior.block_hashes[97])
    assert policy.physical.new_pages == policy.physical.context_pages == 2
    following = hybrid_request("next", 2353)
    following._mori_program_ref = ref
    policy.note_arrival(following)
    assert policy.physical.new_pages == policy.physical.context_pages == 3


def test_bind_rejects_mixed_swa_mamba_layout():
    gemma, _ = hybrid_engine("gemma")
    qwen, _ = hybrid_engine("qwen")
    config = SimpleNamespace(
        kv_cache_groups=[*gemma.kv_cache_config.kv_cache_groups, qwen.kv_cache_config.kv_cache_groups[1]]
    )
    with pytest.raises(ValueError, match="homogeneous sparse KV groups"):
        _require_kv_layout(SimpleNamespace(), config)


def test_aged_cold_gets_one_opportunity_ahead_of_hbm():
    manager, connector = hybrid_engine("qwen", capacity=40)
    owner = configure_owner(manager, connector)
    (warm,) = seed_qwen_waiters(owner, 1, prefix_pages=1)
    index = owner.tree_cache.v8
    now = monotonic()
    cold = [hybrid_request(f"cold-{i}", 17, offset=2000 + i * 100, output=1) for i in range(2)]
    for i, request in enumerate(cold):
        request.arrival_time = now - (i + 1)
        enqueue_hybrid_waiter(owner, request)
        index.factors.global_factors.enqueue(request.request_id, now - index.config.swap_wait_s - i - 1, None)
    assert list(owner.schedule().num_scheduled_tokens) == [cold[1].request_id, warm.request_id, cold[0].request_id]
    assert index.drain is None


@pytest.mark.parametrize("release_program", [True, False], ids=["program-release", "idle"])
def test_cold_active_set_deduplicates_and_keeps_hbm_continuations_moving(release_program):
    manager, connector = hybrid_engine("qwen", capacity=32, host_pages=32)
    owner = configure_owner(manager, connector)
    tree = owner.tree_cache
    hybrid, index = tree.hybrid, tree.v8
    source = hybrid_request("live-program", 21 * 784 + 2, output=1)
    ref = bind_program(tree, source, "live")
    finish_checkpoint(manager, source)
    drain_writes(tree.cache_controller)
    tip = hybrid.tips[ref]
    assert all(len(list(hybrid.owned_blocks(tip, tier))) == 24 for tier in (0, 1))
    assert hybrid.active_set_slots([source, source]) == 24
    manager.free(source)
    assert hybrid.active_set_slots([], exclude_program=ref) == 0

    runner = hybrid_request("resident", 17, offset=6000, output=2 * 784)
    start_hybrid_resident(owner, runner, 17)
    (warm,) = seed_qwen_waiters(owner, 1, prefix_pages=1)
    cold = hybrid_request("cold", 17, offset=7000, output=1)
    enqueue_hybrid_waiter(owner, cold)
    index.factors.global_factors.enqueue(cold.request_id, monotonic() - index.config.swap_wait_s - 1, None)
    _, outstanding, *_ = owner._hybrid_budget(index.v9)
    assert outstanding == 2
    assert hybrid.active_set_slots([runner]) + outstanding == 30
    assert list(owner.schedule().num_scheduled_tokens) == [warm.request_id]
    assert cold in owner.waiting and index.drain is None

    owner.running.remove(warm)
    owner._inflight_prefills.discard(warm)
    manager.free(warm)
    assert not owner.schedule().num_scheduled_tokens
    assert hybrid.admission_miss is not None
    if release_program:
        # Placement can release a program without changing radix topology or pins.
        revision = hybrid.revision, hybrid.pin_epoch
        tree.placement.release(ref)
        assert (hybrid.revision, hybrid.pin_epoch) == revision
    else:
        owner.running.remove(runner)
        manager.free(runner)
        assert tree.placement.has_program(ref)
    assert list(owner.schedule().num_scheduled_tokens) == [cold.request_id]


def test_downgraded_dram_offer_rechecks_cold_active_set(monkeypatch):
    manager, connector = hybrid_engine("qwen", capacity=32, host_pages=32)
    owner = configure_owner(manager, connector)
    tree = owner.tree_cache
    history = hybrid_request("history", 20 * 784 + 2)
    ref = bind_program(tree, history, "history")
    finish_checkpoint(manager, history)
    drain_writes(tree.cache_controller)
    manager.free(history)
    source = hybrid_request("source", 5 * 784 + 2, offset=10000)
    finish_checkpoint(manager, source)
    drain_writes(tree.cache_controller)
    blocks = {b.block_id for group in manager.get_blocks(source.request_id).blocks for b in group if not b.is_null}
    manager.free(source)
    manager.block_pool.evict_blocks(blocks)
    waiter = hybrid_request("downgraded", source.num_tokens, offset=10000, output=1)
    runner = hybrid_request("resident", 17, offset=20000, output=1)
    start_hybrid_resident(owner, runner, 17)
    enqueue_hybrid_waiter(owner, waiter)
    prefix = tree.hybrid.lookup(waiter)
    assert (prefix.L, prefix.T) == (0, 5 * 784)

    monkeypatch.setattr(manager, "_valid_mixed_tables", lambda *_: False)
    assert not owner.schedule().num_scheduled_tokens
    assert waiter.request_id in tree.hybrid.restore_mismatches
    assert not tree.cache_controller.hybrid_inflight_loads()[0]
    assert not any(manager.get_blocks(waiter.request_id).blocks)
    assert tree.v8.drain is None
    tree.placement.release(ref)
    assert waiter.request_id in owner.schedule().num_scheduled_tokens


def test_aged_physically_blocked_waiter_arms_drain_and_removed_child_retires_it():
    manager, connector = hybrid_engine("qwen", capacity=28)
    owner = configure_owner(manager, connector)
    (warm,) = seed_qwen_waiters(owner, 1, prefix_pages=1)
    owner.waiting.remove_request(warm)
    head = hybrid_request("head", 24 * 784, offset=10000, output=1)
    enqueue_hybrid_waiter(owner, head)
    resident = hybrid_request("resident", 17, offset=3000, output=1)
    start_hybrid_resident(owner, resident, 17)
    index = owner.tree_cache.v8
    index.factors.global_factors.enqueue(head.request_id, monotonic() - index.config.swap_wait_s - 1, None)
    assert index.drain is None
    assert not owner.schedule().num_scheduled_tokens
    assert index.drain == DrainWitness(head.request_id, frozenset({resident.request_id}))
    owner.waiting.remove_request(head)
    cold = hybrid_request("next", 17, offset=4000, output=1)
    enqueue_hybrid_waiter(owner, cold)
    assert list(owner.schedule().num_scheduled_tokens) == [cold.request_id]
    assert index.drain is None


@pytest.mark.parametrize("free_slots", [9, 5])
def test_drain_reserves_actual_head_need_and_bounds_hbm_bypass(monkeypatch, free_slots):
    manager, connector = hybrid_engine("qwen", capacity=40, host_pages=1)
    owner = configure_owner(manager, connector)
    tree, pool = owner.tree_cache, manager.block_pool
    source = hybrid_request("pinned-head-prefix", 4 * 784 + 2)
    finish_checkpoint(manager, source)
    head = hybrid_request("head", 8 * 784 + 2, output=1)
    enqueue_hybrid_waiter(owner, head)
    head.status = RequestStatus.WAITING_FOR_REMOTE_KVS
    assert (prefix := tree.hybrid.lookup(head)).L == 4 * 784
    assert len(tree.hybrid.waiter_hot(head, prefix)) == 7
    assert owner._hybrid_slots(head, head.num_tokens + 1) == 12
    assert not (tree.hybrid.waiter_hot(head, prefix) & tree.hybrid.ready[0])

    runner = hybrid_request("resident", 17, offset=3000, output=1)
    start_hybrid_resident(owner, runner, 17)
    tree.v8.drain = DrainWitness(head.request_id, frozenset({runner.request_id}))
    cold = hybrid_request("cold", 17, offset=6000, output=1)
    enqueue_hybrid_waiter(owner, cold)
    warm = []
    for i in range(3):
        request = hybrid_request(f"short-hbm-{i}", 4 * 784 + 2, output=1)
        enqueue_hybrid_waiter(owner, request)
        warm.append(request)
    pool.get_new_blocks(pool.get_num_free_blocks() - free_slots)
    admitted = []

    def admit(_queue, request, _limit, *, hybrid_offer):
        admitted.append(request)
        return 1

    selected = ScheduleBatch(owner, False)
    monkeypatch.setattr(selected, "_admit", admit)
    owner._hybrid_prefills(selected, PrefillBatch(), [], owner.waiting, (), tree.v8.v9)
    # The head needs 12 - 7 = 5 slots. With five free slots, even the
    # one-slot continuations need to use the bypass.
    if free_slots == 9:
        assert admitted == [*warm, cold]
    else:
        assert admitted == warm[:2]


def test_mamba_quote_prices_sparse_cliffs_and_unbacked_full_holes_across_splits(monkeypatch):
    manager, connector = hybrid_engine("qwen", host_pages=8)
    owner = configure_owner(manager, connector)
    tree = owner.tree_cache
    hybrid, controller = tree.hybrid, tree.cache_controller
    page = tree.page_size
    controller.writeback_bytes = 0
    checkpoints = {}
    for pages in (1, 2, 4):
        source = hybrid_request(f"source-{pages}", pages * page + 2)
        if pages == 4:
            bind_program(tree, source, "quote-owner")
        finish_checkpoint(manager, source)
        prefix = hybrid.lookup(source)
        checkpoints[pages] = prefix.local
        manager.free(source)
    end = checkpoints[4]
    full = hybrid.tables(hybrid.lookup(source))[0]
    short_sparse = next(iter(checkpoints[2].sparse_deps.values()))[0]
    long_sparse = next(iter(end.sparse_deps.values()))[0]
    policy = tree.v8.v9
    monkeypatch.setattr(type(policy.physical), "prefill", lambda _, tokens: (tokens / page) ** 2)

    def quote(*blocks):
        victims = {b.block_id for b in blocks}
        assert victims <= hybrid.ready[0]
        return hybrid.eviction_quote(len(victims), hybrid.ready[0] - victims, policy)

    def check_quotes():
        assert quote(long_sparse) == 16 - 4
        assert quote(short_sparse, long_sparse) == 16 - 1
        assert quote(full[2]) == 16 - 4
        assert quote(full[1]) == 16 - 1
        assert quote(short_sparse, full[2]) == 16 - 1
        assert quote(full[0]) == 16

    check_quotes()
    # Split after checkpoint 2, inside the third Full block, without adding a
    # checkpoint at the split position.
    split = 2 * hybrid.stride + 10
    hashes = source.block_hashes[:split] + hybrid_request("fork", 5 * 16, offset=7000).block_hashes
    hybrid.insert(hashes, len(hashes))
    assert end.edge.start == split
    check_quotes()

    host = tree.host.pool
    (copy,) = host.get_new_blocks(1)
    hybrid._bind(end.edge, 0, 2, copy, 1)
    assert quote(full[2]) == pytest.approx(policy.physical.transfer(1, page, "h2d"))
    assert quote(long_sparse) == 16 - 4


def test_hot_eviction_quote_matches_native_allocation(monkeypatch):
    manager, connector = hybrid_engine("qwen", capacity=24, host_pages=1)
    owner = configure_owner(manager, connector, budget=784)
    tree, pool = owner.tree_cache, manager.block_pool
    hybrid, index = tree.hybrid, tree.v8
    hot = seed_qwen_acting(owner, 5)
    warm_source = hybrid_request("warm-source", 786, offset=6000)
    finish_checkpoint(manager, warm_source)
    waiter = hybrid_request("returner", 4 * 784 + 2, offset=6000, output=1)
    enqueue_hybrid_waiter(owner, waiter)
    cold = hybrid_request("cold", 17, offset=8000, output=1)
    enqueue_hybrid_waiter(owner, cold)
    index.factors.global_factors.enqueue(cold.request_id, monotonic() - index.config.swap_wait_s - 1, None)
    runner = hybrid_request("resident", 17, offset=7000, output=1)
    start_hybrid_resident(owner, runner, 17)
    pool.get_new_blocks(hybrid.free_uncached(0))
    assert pool.get_num_free_blocks() == len(hot) == 8
    assert manager.hybrid_offer(waiter).local == 784
    policy = index.v9
    monkeypatch.setattr(type(policy.physical), "admission_gain", lambda *_: float("inf"))
    assert hybrid.eviction_quote_plan(4, hot, policy) == (float("inf"), frozenset())
    non_hot = {max(hot)}
    assert hybrid.eviction_quote_plan(1, hot - non_hot, policy, allow_hot=True)[1] == frozenset()
    quote, victims = hybrid.eviction_quote_plan(4, hot, policy, allow_hot=True)
    assert quote > 0 and len(victims) == 4
    allocations = []
    allocate = pool.get_new_blocks

    def observe(count):
        if count:
            assert pool.hybrid_protected == hot - victims
        blocks = allocate(count)
        allocations.extend(b.block_id for b in blocks)
        return blocks

    monkeypatch.setattr(pool, "get_new_blocks", observe)
    assert owner.schedule().num_scheduled_tokens == {waiter.request_id: 784}
    assert set(allocations) == victims
    assert index.drain is None and cold in owner.waiting


def test_breakout_counts_evictable_host_blocks(monkeypatch):
    manager, connector = hybrid_engine("qwen", capacity=36, host_pages=4)
    owner = configure_owner(manager, connector)
    tree, pool = owner.tree_cache, manager.block_pool
    hybrid, controller = tree.hybrid, tree.cache_controller
    source = hybrid_request("backed", 786)
    finish_checkpoint(manager, source)
    drain_writes(controller)
    blocks = {b.block_id for group in manager.get_blocks(source.request_id).blocks for b in group if not b.is_null}
    manager.free(source)
    pool.evict_blocks(blocks)
    assert hybrid.free_uncached(1) == 0
    assert tree.host.pool.get_num_free_blocks() == 4

    controller.writeback_bytes = 0
    victim = hybrid_request("unowned", 786, offset=3000)
    finish_checkpoint(manager, victim)
    manager.free(victim)
    runner = hybrid_request("resident", 17, offset=7000, output=1)
    start_hybrid_resident(owner, runner, 17)
    pool.get_new_blocks(hybrid.free_uncached(0) - 4)
    waiter = hybrid_request("restore", 786, output=1)
    enqueue_hybrid_waiter(owner, waiter)
    policy = tree.v8.v9
    policy.state.enqueue(waiter.request_id, monotonic() - 60, None)
    monkeypatch.setattr(type(policy.physical), "admission_gain", lambda *_: 0.0)
    assert not owner.schedule().num_scheduled_tokens
    assert waiter.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert controller.hybrid_inflight_loads() == (1, 4)
    assert policy.breakout_used


def test_abandoned_hybrid_load_counts_toward_slot_cap_until_worker_ack():
    manager, connector = hybrid_engine("qwen", capacity=36)
    owner = configure_owner(manager, connector)
    tree, pool = owner.tree_cache, manager.block_pool
    controller = tree.cache_controller
    waiters = []
    for pages, offset in ((7, 1000), (1, 3000)):
        source = hybrid_request(f"source-{pages}", pages * 784 + 2, offset=offset)
        finish_checkpoint(manager, source)
        drain_writes(controller)
        blocks = {b.block_id for group in manager.get_blocks(source.request_id).blocks for b in group if not b.is_null}
        manager.free(source)
        pool.evict_blocks(blocks)
        waiter = hybrid_request(f"restore-{pages}", source.num_tokens, offset=offset, output=1)
        enqueue_hybrid_waiter(owner, waiter)
        waiters.append(waiter)
    first, second = waiters
    first.arrival_time = second.arrival_time - 1
    runner = hybrid_request("resident", 17, offset=7000, output=1)
    start_hybrid_resident(owner, runner, 17)
    tree.v8.v9.state.enqueue(second.request_id, monotonic() - tree.v8.config.swap_wait_s - 1, None)

    owner.schedule()
    assert controller.hybrid_inflight_loads() == (1, 10)
    assert first.status == RequestStatus.WAITING_FOR_REMOTE_KVS and second.status == RequestStatus.WAITING
    assert not controller.reset()
    assert first.request_id in controller._abandoned_reqs_to_load and not controller._reqs_to_load
    assert controller.hybrid_inflight_loads() == (1, 10)
    owner.waiting.remove_request(first)
    owner._inflight_prefills.remove(first)
    manager.free(first)
    owner.schedule()
    assert second.status == RequestStatus.WAITING
    assert tree.v8.drain is None and tree.hybrid.admission_miss is not None
    controller.update_connector_output(KVConnectorOutput(finished_recving={first.request_id}))
    assert controller.hybrid_inflight_loads() == (0, 0)
    owner.schedule()
    assert second.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert controller.hybrid_inflight_loads() == (1, 4)


@pytest.mark.parametrize("cancel", ["failed", "reset"])
def test_writeback_cancel_releases_unsent_tail_but_keeps_pending_chunks(cancel):
    manager, connector = hybrid_engine("qwen")
    controller = connector.scheduler_manager
    source = hybrid_request("source", 4 * 784 + 2)
    finish_checkpoint(manager, source)
    (job,) = controller._hybrid_writes
    first, second = announce(controller), announce(controller)
    manager.free(source)
    assert job.cursor == 4 < len(job.source)
    assert all(b.ref_cnt == 1 for b in job.source)
    if cancel == "reset":
        assert not controller.reset() and not controller.reset()
        assert all(b.ref_cnt == 1 for b in job.source[:2])
        ack(controller, first.store_event)
    else:
        ack(controller, first.store_event, failed=True)
    assert not controller._hybrid_writes and job.cursor == len(job.source)
    assert [b.ref_cnt for b in job.source] == [0, 0, 1, 1, 0, 0, 0]
    assert job.checkpoint.storing and all(b.ref_cnt == 1 for b in job.destination)
    ack(controller, second.store_event)
    assert all(b.ref_cnt == 0 for b in (*job.source, *job.destination))
    assert not job.checkpoint.storing and not controller.hybrid_pending()


@pytest.mark.parametrize("fault", ["allocate", "partial-touch"])
def test_checkpoint_writeback_rollback_and_retry(monkeypatch, fault):
    manager, connector = hybrid_engine("qwen", host_pages=4)
    controller = connector.scheduler_manager
    hybrid, gpu, host = controller.hybrid, manager.block_pool, controller.cpu_block_pool
    source = hybrid_request("source", 786)
    (retained,) = host.get_new_blocks(1)
    key, tokens = hybrid.block_key(source.block_hashes, 0, 0)
    host._insert_block_hash(key, retained, tokens)
    host.free_blocks([retained])
    pinned = host.get_new_blocks(1)
    # Keep the existing copy pinned while exhausting one other host slot.
    host.touch([retained])
    finish_checkpoint(manager, source)
    host.free_blocks([retained])
    (cp,) = hybrid.checkpoints
    assert not cp.storing and not controller.hybrid_pending()
    assert hybrid.lookup(source).L == 784
    host.free_blocks(pinned)
    table_refs = [tuple(b.ref_cnt for b in pool.blocks) for pool in (gpu, host)]
    free = gpu.get_num_free_blocks(), host.get_num_free_blocks()

    def fail(_):
        raise KeyboardInterrupt("writeback fault")

    with monkeypatch.context() as patch:
        if fault == "allocate":
            patch.setattr(host, "get_new_blocks", fail)
        else:
            touch = gpu.touch

            def partial_touch(blocks):
                touch(blocks[:1])
                fail(blocks)

            patch.setattr(gpu, "touch", partial_touch)
        with pytest.raises(KeyboardInterrupt, match="writeback fault"):
            manager.confirm_hiradix(source, 784)
    assert not cp.storing and not controller.hybrid_pending()
    assert (gpu.get_num_free_blocks(), host.get_num_free_blocks()) == free
    assert [tuple(b.ref_cnt for b in pool.blocks) for pool in (gpu, host)] == table_refs
    manager.confirm_hiradix(source, 784)
    assert cp.storing
    drain_writes(controller)
    assert not hybrid.restore_mismatches
    assert all(pair[1] is not None for pair in cp.sparse_deps.values())


def test_acting_heat_keeps_recent_whole_tips_under_ready_budget():
    manager, connector = hybrid_engine("qwen", capacity=18, host_pages=1)
    owner = configure_owner(manager, connector)
    tree, pool = owner.tree_cache, manager.block_pool
    hybrid, index = tree.hybrid, tree.v8
    tips = []
    now = monotonic()
    for i in range(2):
        source = hybrid_request(f"source-{i}", 3 * 784 + 2, offset=10000 + i * 3000)
        ref = bind_program(tree, source, f"program-{i}")
        finish_checkpoint(manager, source)
        manager.free(source)
        program = SimpleNamespace(acting_since=now + i, native_acting=True, hold_s=10.0, turns_observed=2)
        index.factors.set_program_factors(ref, program)
        index.changed(ref, program)
        tips.append((ref, list(hybrid.owned_blocks(hybrid.tips[ref], 0))))
    (_, older), (new_ref, newer) = tips
    newest = frozenset(b.block_id for b in newer)
    hot = hybrid.acting_hot_slots(index)
    assert hot == newest and hybrid.acting_hot_slots(index) is hot
    pool.touch(older[:3])
    assert hybrid.acting_hot_slots(index) == {b.block_id for b in (*older, *newer)}
    assert hybrid.hot_ready_count(index, hybrid.acting_hot_slots(index)) == 9
    pool.free_blocks(older[:3])
    assert hybrid.acting_hot_slots(index) == newest
    tree.placement.release(new_ref)
    assert hybrid.acting_hot_slots(index) == {b.block_id for b in older}
