# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

import gc
from collections import deque
from gc import collect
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
from agentinfer.agentcache.mori.clean_joint_v9 import NativeV9
from agentinfer.agentcache.mori.connector import HybridWorkerMetadata, MoriCPUOffloadConnector, validate_dma_layout
from agentinfer.agentcache.mori.hiradix import (
    HybridCheckpoint,
    HybridEvictionPlan,
    HybridPrefix,
    HybridTip,
    _HybridEvictionSearch,
)
from agentinfer.agentcache.mori.kv_cache_manager import MoriKVCacheManager
from agentinfer.agentcache.mori.offload import SWAWriteback
from agentinfer.agentcache.mori.program_cache import HiRadixProgramCache
from agentinfer.agentcache.mori.programs import request_program
from agentinfer.agentcache.mori.schedule_batch import ScheduleBatch
from agentinfer.agentcache.mori.scheduler import PrefillBatch, prefill_output_reserve
from agentinfer.agentcache.mori.vllm_compat import _require_kv_layout, mori_block_pool_constructor
from agentinfer.scheduling.clean_joint.core import EmpiricalHazard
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


def test_astra_gate_5_occupied_60k_waiters_decode_across_swa_boundaries(monkeypatch):
    manager, connector = hybrid_engine("gemma", capacity=62000, host_pages=8)
    owner = configure_owner(manager, connector)
    hybrid, pool = manager.hiradix.hybrid, manager.block_pool
    waiters = []
    for i in range(8):
        offset = 1 + 10000 * i
        source = hybrid_request(f"history-{i}", 16001, offset=offset)
        # Seed the full-attention chain and retained SWA tail of each history.
        pages = 16000 // 16
        entries = []
        for g in range(len(hybrid.managers)):
            first = pages - hybrid.bands.get(g, pages)
            blocks = [pool.null_block] * first + pool.get_new_blocks(pages - first)
            pool.cache_full_blocks(source, blocks, first, pages, 16, g)
            entries.extend((g, pos, blocks[pos]) for pos in range(first, pages))
        hybrid.publish_swa(source.block_hashes, 16000, iter(sorted(entries, key=lambda entry: entry[1])))
        pool.free_blocks(block for _, _, block in entries)
        waiter = hybrid_request(f"waiter-{i}", source.num_tokens, offset=offset)
        waiters.append(waiter)
        enqueue_hybrid_waiter(owner, waiter)

    for i in range(4):
        runner = hybrid_request(f"decode-{i}", 1601, offset=100000 + 1000 * i, output=512)
        start_hybrid_resident(owner, runner, runner.num_prompt_tokens)
        manager.cache_blocks(runner, runner.num_computed_tokens)
        manager.remove_skipped_blocks(runner.request_id, runner.num_computed_tokens)
    # Occupy the remaining slots with independently hashed Full histories.
    # Alternating pinned/cache-resident positions make the free queue fragmented.
    occupied = sum(not b.is_null and (b.ref_cnt or b.block_hash is not None) > 0 for b in pool.blocks)
    pages = 60_000 - occupied
    for i, first in enumerate(range(0, pages, 7000)):
        n = min(7000, pages - first)
        filler = hybrid_request(f"fragment-{i}", n * 16 + 1, offset=500_000 + 10_000 * i)
        physical = pool.get_new_blocks(n)
        pool.cache_full_blocks(filler, physical, 0, n, 16, 0)
        hybrid.publish_swa(filler.block_hashes, n * 16, ((0, j, b) for j, b in enumerate(physical)))
        pool.free_blocks(physical[::2])
    host = hybrid.indexes[1].pool
    backing = [
        next(iter(seed_hybrid_swa(hybrid, waiter, 16000, 1, from_pos=999, only_full=True).values()))
        for waiter in waiters[:4]
    ]
    assert sum(not b.is_null and bool(b.ref_cnt or b.block_hash is not None) for b in pool.blocks) == 60_000
    forbid_hybrid_scans(monkeypatch, pool, host)
    # Leave decode room while the full waiting prefill commitment cannot fit.
    manager.watermark_blocks = pool.get_num_free_blocks() - 120
    assert all(hybrid.lookup(waiter).L == 16000 for waiter in waiters)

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
    rankings = []
    for block in backing:
        host.evict_blocks({block.block_id})
        rankings.append(step())
    ranking_us = median(rankings)
    print(
        f"Gemma 60K / 8 waiters: 32-step decode median {median(decode_us):.2f} us, "
        f"backing-loss ranking median {ranking_us:.2f} us, max {max(rankings):.2f} us, "
        f"rejected native lookups {len(native_calls)}"
    )
    assert not native_calls
    assert list(owner.waiting) == waiters
    assert median(decode_us) <= 200
    assert max(rankings) <= 2000

    index = hybrid.indexes[0]
    hybrid.sync_waiting_tips((r, hybrid.lookup(r), False) for r in waiters)
    protected = frozenset(index.unused)
    quote_us = []
    for _ in range(12):
        started = perf_counter_ns()
        plan = hybrid.plan_eviction(0, 3, protected=protected)
        quote_us.append((perf_counter_ns() - started) / 1000)
        assert plan is not None and len(plan.bundles) == 3
    print(f"Gemma 60K / fragmented reclaim: three-victim plan median {median(quote_us):.2f} us")
    assert median(quote_us) <= 2000
    hybrid.sync_waiting_tips(())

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
    assert len(loading) == 10
    assert sum(len(state.transfer_meta.gpu_block_ids) for state in controller._reqs_to_load.values()) == 50
    owner._update_from_kv_xfer_finished(KVConnectorOutput(finished_recving=set(loading)))
    assert len(owner.schedule().num_scheduled_tokens) == len(loading)
    assert len(owner.running) == len(loading)
    for request in owner.running:
        request.num_in_flight_tokens = 0
        request.append_output_token_ids([1])
    assert len(owner.schedule().num_scheduled_tokens) == len(loading)
    assert len(owner.running) == len(loading)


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


def seed_qwen_acting(owner, pages, *, backed=True):
    manager, tree = owner.kv_cache_manager, owner.tree_cache
    source = hybrid_request("acting-source", pages * 784 + 1, output=1)
    ref = bind_program(tree, source, "acting")
    finish_checkpoint(manager, source)
    if backed:
        drain_writes(tree.cache_controller)
    source.status = RequestStatus.FINISHED_STOPPED
    manager.free(source)
    tree.v8.changed(ref, SimpleNamespace(acting_since=monotonic(), native_acting=True, hold_s=10.0, turns_observed=2))
    return tree.hybrid.acting_hot_slots(tree.v8)


@pytest.mark.parametrize("chunked", [False, True])
def test_hybrid_resident_retries_without_acting_heat(monkeypatch, chunked):
    manager, connector = hybrid_engine("qwen", capacity=28, host_pages=0)
    owner = configure_owner(manager, connector, budget=784)
    runner = hybrid_request("resident", 1570 if chunked else 784, offset=3000, output=2)
    start_hybrid_resident(owner, runner, 784)
    if not chunked:
        runner.append_output_token_ids([1])
    hot = seed_qwen_acting(owner, 11, backed=False)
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

    assert owner.schedule().preempted_req_ids == set()
    for runner in survivors:
        runner.num_in_flight_tokens = 0
    owner.finish_requests([r.request_id for r in survivors], RequestStatus.FINISHED_ABORTED)
    assert pool.get_num_free_blocks() == pool.num_gpu_blocks - 1

    resumed = owner.schedule()
    assert resumed.num_scheduled_tokens[victim.request_id] > 0
    assert victim.request_id in {r.req_id for r in resumed.scheduled_new_reqs}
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
    assert list(tokens)[:2] == [chunk.request_id, holding.request_id]
    assert tokens[chunk.request_id] == 784
    assert tokens[holding.request_id] == 2
    assert any(tokens.get(waiter.request_id) == 2 for waiter in waiters)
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
    assert next(iter(tokens)) == first.request_id
    assert tokens[first.request_id] == 2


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

    full_index = hybrid.indexes[0]
    full_index.pool.get_new_blocks(len(full_index.unused))
    ids = {swa[0][63].block_id}
    assert hybrid.eviction_quote(1, hybrid.ready[0] - ids, index.v9) == 0.0
    ids = {full[10].block_id}
    assert hybrid.eviction_quote(1, hybrid.ready[0] - ids, index.v9) == float("inf")
    tip = hybrid.tips[ref]
    edge = tip.edge
    removed = {(edge, 1): 1 << (120 - edge.start)}
    joint = dict.fromkeys(((edge, g) for g in hybrid.windows), 1 << (120 - edge.start))
    cliff = hybrid._swa_cliff(edge, tip.units, removed, index.v9.physical.prefill)
    assert cliff > 0 and hybrid._swa_cliff(edge, tip.units, joint, index.v9.physical.prefill) == cliff
    hybrid._trim(leaf)
    assert hybrid.tips[ref].units == 160
    index.retire(ref)
    assert ref not in hybrid.tips


def test_waiting_order_prioritizes_drain_holding_hbm_then_turns():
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
        "cold",
        "host-short",
        "host-deep",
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


def test_aged_cold_does_not_change_hbm_rank():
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
    assert list(owner.schedule().num_scheduled_tokens) == [warm.request_id, cold[1].request_id, cold[0].request_id]
    assert index.drain is None


def test_downgraded_dram_offer_can_prefill_with_free_capacity(monkeypatch):
    manager, connector = hybrid_engine("qwen", capacity=32, host_pages=32)
    owner = configure_owner(manager, connector)
    tree = owner.tree_cache
    history = hybrid_request("history", 20 * 784 + 2)
    bind_program(tree, history, "history")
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
    assert waiter.request_id in owner.schedule().num_scheduled_tokens
    assert waiter.request_id in tree.hybrid.restore_mismatches
    assert not tree.cache_controller._reqs_to_load
    assert tree.v8.drain is None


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
    owner.tree_cache.forget_v8_child(head.request_id)
    cold = hybrid_request("next", 17, offset=4000, output=1)
    enqueue_hybrid_waiter(owner, cold)
    assert list(owner.schedule().num_scheduled_tokens) == [cold.request_id]
    assert index.drain is None


@pytest.mark.parametrize("free_slots", [9, 5])
def test_drain_reserves_head_commitment_without_bypass(monkeypatch, free_slots):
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
    assert not admitted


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
        finish_checkpoint(manager, source)
        prefix = hybrid.lookup(source)
        checkpoints[pages] = prefix.local
        manager.free(source)
    end = checkpoints[4]
    policy = tree.v8.v9
    monkeypatch.setattr(type(policy.physical), "prefill", lambda _, tokens: (tokens / page) ** 2)

    def check_cliffs():
        def cut(*, full_pos=None, cp=None):
            removed_full, dropped = {}, {}
            if full_pos is not None:
                edge = next(
                    edge
                    for edge in hybrid._ancestors(end.edge)
                    if edge.start <= full_pos * hybrid.stride < edge.end or edge.start // hybrid.stride == full_pos
                )
                removed_full[edge] = 1 << (full_pos - edge.start // hybrid.stride)
            if cp is not None:
                dropped[cp.edge] = 1 << (cp.units - cp.edge.start - 1)
            return hybrid._mamba_cliff(end.edge, end.units, removed_full, dropped, policy.physical.prefill)

        assert cut(cp=end) == 16 - 4
        assert cut(full_pos=2) == 16 - 4
        assert cut(full_pos=1) == 16 - 1
        assert cut(full_pos=0) == 16

    check_cliffs()
    split = 2 * hybrid.stride + 10
    hashes = source.block_hashes[:split] + hybrid_request("fork", 5 * 16, offset=7000).block_hashes
    hybrid.insert(hashes, len(hashes))
    assert end.edge.start == split
    check_cliffs()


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
    assert len(controller.hybrid_load_ids(waiter.request_id)) == 4
    assert policy.breakout_used


def test_abandoned_hybrid_load_keeps_physical_leases_until_worker_ack():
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

    owner.max_num_active_reqs = 2
    owner.schedule()
    first_ids = controller.hybrid_load_ids(first.request_id)
    assert len(first_ids) == 10
    assert first.status == RequestStatus.WAITING_FOR_REMOTE_KVS and second.status == RequestStatus.WAITING
    assert not controller.reset()
    assert first.request_id in controller._abandoned_reqs_to_load and not controller._reqs_to_load
    owner.waiting.remove_request(first)
    owner._inflight_prefills.remove(first)
    manager.free(first)
    assert all(pool.blocks[bid].ref_cnt == 1 for bid in first_ids)
    controller.update_connector_output(KVConnectorOutput(finished_recving={first.request_id}))
    assert all(pool.blocks[bid].ref_cnt == 0 for bid in first_ids)
    owner.schedule()
    assert second.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert len(controller.hybrid_load_ids(second.request_id)) == 4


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


def test_acting_heat_keeps_all_ready_tips_and_tracks_pins():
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
        source.status = RequestStatus.FINISHED_STOPPED
        manager.free(source)
        program = SimpleNamespace(acting_since=now + i, native_acting=True, hold_s=10.0, turns_observed=2)
        index.factors.set_program_factors(ref, program)
        index.changed(ref, program)
        tips.append((ref, list(hybrid.owned_blocks(hybrid.tips[ref], 0))))
    (_, older), (new_ref, newer) = tips
    hot = hybrid.acting_hot_slots(index)
    assert hot == {b.block_id for b in (*older, *newer)} and hybrid.acting_hot_slots(index) is hot
    pool.touch(older[:3])
    assert hybrid.acting_hot_slots(index) == {b.block_id for b in (*older, *newer)}
    assert hybrid.hot_ready_count(index, hybrid.acting_hot_slots(index)) == 9
    pool.free_blocks(older[:3])
    assert hybrid.acting_hot_slots(index) is hot
    assert hybrid.hot_ready_count(index, hot) == 12
    tree.placement.release(new_ref)
    assert hybrid.acting_hot_slots(index) == {b.block_id for b in older}


class ScanForbidden:
    def __init__(self, queue):
        self.queue = queue

    def __getattr__(self, name):
        if name in {"fake_free_list_head", "fake_free_list_tail", "get_all_free_blocks", "popleft", "popleft_n"}:
            pytest.fail(f"Hybrid allocation entered physical free queue traversal: {name}")
        return getattr(self.queue, name)


def forbid_hybrid_scans(monkeypatch, *pools):
    class Blocks(list):
        def __iter__(self):
            pytest.fail("Hybrid planning scanned the physical block array")

    for pool in pools:
        monkeypatch.setattr(pool, "free_block_queue", ScanForbidden(pool.free_block_queue))
        monkeypatch.setattr(pool, "blocks", Blocks(pool.blocks))


def assert_hybrid_accounting(index):
    pool = index.pool
    free = {b.block_id for b in pool.free_block_queue.get_all_free_blocks()}
    members = [set(index.unused), index.ready, set(index.unindexed_hashed), set(index.watched)]
    assert set.union(*members) == free
    assert sum(map(len, members)) == len(free) == pool.get_num_free_blocks()
    assert pool.null_block.block_id not in free
    for bid in free:
        block = pool.blocks[bid]
        assert block.ref_cnt == 0 and block.prev_free_block is not None and block.next_free_block is not None
        if bid in pool._reuse_watchers:
            assert bid in index.watched
        elif bid in index.tree.slots[index.tier]:
            assert bid in index.ready and index.bound_generations[bid] == index.generations[bid]
        elif block.block_hash is not None:
            assert bid in index.unindexed_hashed
        else:
            assert bid in index.unused


@pytest.mark.parametrize("seed", [61, 281, 903])
def test_astra_gate_1_vllm_pool_transitions(monkeypatch, seed):
    manager, _ = hybrid_engine("gemma", capacity=36, host_pages=28)
    hybrid = manager.hiradix.hybrid
    rng = Random(seed)
    watched = {}
    callbacks = []
    request = hybrid_request("hashes", 16 * 25 + 1)
    edge = hybrid.insert(request.block_hashes, len(request.block_hashes))[-1]
    # Keep an anchored Full position on both tiers. Randomized sparse changes
    # can exercise duplicate replicas without changing the compressed edge.
    for index in hybrid.indexes:
        pool = index.pool
        (block,) = pool.get_new_blocks(1)
        key, tokens = hybrid.block_key(request.block_hashes, 0, 0)
        pool._insert_block_hash(key, block, tokens)
        hybrid._bind(edge, 0, 0, block, index.tier)
        pool.touch([pool.null_block])
        pool.free_blocks([pool.null_block])
        assert pool.null_block.ref_cnt == 0

        (scratch,) = pool.get_new_blocks(1)
        key, tokens = hybrid.block_key(request.block_hashes, 1, 0)
        pool._insert_block_hash(key, scratch, tokens)
        assert pool._maybe_evict_cached_block(scratch)
        assert scratch.ref_cnt == 1 and pool.is_block_writable(scratch)
        pool.free_blocks([scratch])

    def on_reuse(block):
        key = block.pool.hybrid_tier_index.tier, block.block_id
        original_hash, generation = watched.pop(key)
        assert block.block_hash == original_hash
        assert block.pool.hybrid_tier_index.generations[block.block_id] == generation
        callbacks.append(key)

    for _ in range(550):
        tier = rng.randrange(2)
        index = hybrid.indexes[tier]
        pool = index.pool
        candidates = pool.blocks[2:]
        active = [b for b in candidates if b.ref_cnt]
        block = rng.choice(candidates)
        other = hybrid.indexes[1 - tier].pool
        action = rng.randrange(8)
        generations = index.generations.copy()
        if action == 0 and pool.get_num_free_blocks():
            plan = hybrid.plan_eviction(tier, 1)
            if plan is not None:
                hybrid.prepare(plan)
                (allocated,) = pool.get_new_blocks(1)
                assert allocated.block_id == plan.allocation[0]
                assert index.generations[allocated.block_id] > generations[allocated.block_id]
        elif action == 1 and block.ref_cnt < 4:
            pool.touch([block])
        elif action == 2 and active:
            other.free_blocks([rng.choice(active)])
        elif action == 3 and block.ref_cnt and (tier, block.block_id) not in watched:
            watched[tier, block.block_id] = block.block_hash, generations[block.block_id]
            pool.unpin_blocks([block], on_reuse)
        elif action in (4, 5) and block.block_hash is None and block.block_id not in pool._reuse_watchers:
            pos = rng.randrange(1, 7)
            key, tokens = hybrid.block_key(request.block_hashes, 1, pos)
            pool._insert_block_hash(key, block, tokens)
            if action == 4:
                alias, _ = hybrid.block_key(request.block_hashes, 2, pos)
                pool._insert_block_hash(alias, block, tokens)
                hybrid._bind(edge, 1, pos, block, tier)
        elif action == 6 and block.block_id not in pool._reuse_watchers:
            pool.evict_blocks({block.block_id})
        elif action == 7 and block.block_hash is not None and block.block_id not in index.invalid:
            unused = next(iter(index.unused), None)
            if unused is not None:
                dest = pool.blocks[unused]
                key = block.block_hash
                pool.move_block_hashes(block, dest)
                assert dest.block_hash == key and block.block_hash is None
                assert index.generations[block.block_id] > generations[block.block_id]
        for current in hybrid.indexes:
            assert_hybrid_accounting(current)

    for index in hybrid.indexes:
        pool = index.pool
        pool.free_blocks(b for block in pool.blocks[1:] for b in [block] * block.ref_cnt)
        with monkeypatch.context() as patch:
            forbid_hybrid_scans(patch, pool)
            assert pool.reset_prefix_cache()
        assert len(index.unused) == len(pool.blocks) - 1
        assert_hybrid_accounting(index)
    assert callbacks and not watched


def seed_hybrid_swa(hybrid, request, endpoint, tier, *, from_pos=0, only_full=False):
    index = hybrid.indexes[tier]
    pool, size = index.pool, hybrid.tree.page_size
    groups = (hybrid.full_group,) if only_full else range(len(hybrid.managers))
    entries = []
    for pos in range(from_pos, endpoint // size):
        for group in groups:
            (block,) = pool.get_new_blocks(1)
            key, tokens = hybrid.block_key(request.block_hashes, group, pos)
            pool._insert_block_hash(key, block, tokens)
            entries.append((group, pos, block))
    hybrid.publish_swa(request.block_hashes, endpoint, entries, tier=tier, program=request_program(request))
    pool.free_blocks(block for _, _, block in entries)
    return {(g, pos): block for g, pos, block in entries}


@pytest.mark.parametrize("tier", [0, 1], ids=["hbm", "dram"])
def test_astra_gate_2_shadow_fork_quote_and_stale_plan(monkeypatch, tier):
    manager, connector = hybrid_engine("gemma", capacity=80, host_pages=80, window=3)
    owner = configure_owner(manager, connector)
    hybrid = manager.hiradix.hybrid
    size = hybrid.tree.page_size
    left = hybrid_request("left", 7 * size + 1)
    right = hybrid_request("right", 7 * size + 1, offset=3000)
    right.block_hashes[:3] = left.block_hashes[:3]
    both = [hybrid.indexes[t].pool for t in (0, 1)]
    index = hybrid.indexes[tier]
    pool = index.pool
    primary = seed_hybrid_swa(hybrid, left, 7 * size, tier, only_full=True)
    branch = seed_hybrid_swa(hybrid, right, 7 * size, tier, from_pos=3, only_full=True)
    seed_hybrid_swa(hybrid, left, 7 * size, 1 - tier, only_full=True)
    seed_hybrid_swa(hybrid, right, 4 * size, 1 - tier, from_pos=3, only_full=True)
    hybrid.sync_waiting_tips(
        (
            (left, HybridPrefix(7 * size, 7 * size, 7 * size, hybrid.insert(left.block_hashes, 7)), False),
            (right, HybridPrefix(7 * size, 7 * size, 7 * size, hybrid.insert(right.block_hashes, 7)), False),
        )
    )
    (root_edge,) = hybrid.root.children.values()
    assert len(root_edge.children) == 2
    pool.get_new_blocks(len(index.unused))
    forbid_hybrid_scans(monkeypatch, *both)
    policy = owner.tree_cache.v8.v9
    horizons = []
    hit = hybrid._hit_probability

    def observe(tip, active_policy, horizon):
        horizons.append(horizon)
        return hit(tip, active_policy, horizon)

    monkeypatch.setattr(hybrid, "_hit_probability", observe)
    plan = hybrid.plan_eviction(tier, 5, policy=policy)
    assert {policy.h_hbm, policy.h_as} <= set(horizons)
    primary_ids = tuple(primary[0, pos].block_id for pos in (6, 5, 4, 3))
    branch_ids = tuple(branch[0, pos].block_id for pos in (6, 5, 4))
    assert plan.allocation == (*primary_ids, branch_ids[0])
    assert hybrid.eviction_quote(5, frozenset(), policy, tier=tier) == plan.price > 0

    hybrid.prepare(plan)
    pin = primary[0, 6]
    pool.touch([pin])
    before = hybrid.revision, tuple(block.block_hash for block in (pin, primary[0, 5]))
    with pytest.raises(ValueError, match="stale"):
        pool.get_new_blocks(1)
    assert (hybrid.revision, (pin.block_hash, primary[0, 5].block_hash)) == before
    pool.free_blocks([pin])
    with pytest.raises(ValueError, match="stale"):
        hybrid.prepare(plan)
    plan = hybrid.plan_eviction(tier, 5, policy=policy)
    hybrid.prepare(plan)
    actual = pool.get_new_blocks(2) + pool.get_new_blocks(3)
    assert tuple(block.block_id for block in actual) == plan.allocation
    assert all(block.block_hash is None for block in actual)
    assert all(primary[0, pos].block_id in hybrid.slots[tier] for pos in range(3))
    if tier:
        assert plan.allocation == (*primary_ids, branch_ids[0])
    else:
        assert all(branch[0, pos].block_id in hybrid.slots[tier] for pos in (3, 4, 5))
    implicit = hybrid.plan_eviction(tier, 1, policy=policy)
    assert tuple(block.block_id for block in pool.get_new_blocks(1)) == implicit.allocation


@pytest.mark.parametrize("tier", [0, 1], ids=["hbm", "dram"])
def test_astra_gate_2_indivisible_sparse_bundle_prices_surplus(monkeypatch, tier):
    manager, connector = hybrid_engine("qwen", capacity=20, host_pages=20)
    owner = configure_owner(manager, connector)
    hybrid, controller = owner.tree_cache.hybrid, connector.scheduler_manager
    source = hybrid_request("source", 4 * 784 + 2)
    finish_checkpoint(manager, source)
    drain_writes(controller)
    manager.free(source)
    index = hybrid.indexes[tier]
    other = hybrid.indexes[1 - tier]
    other.pool.evict_blocks(set(hybrid.slots[1 - tier]))
    pool = index.pool
    pool.get_new_blocks(len(index.unused))
    split = 2 * hybrid.stride + 5
    fork = source.block_hashes[:split] + hybrid_request("fork", 5 * 16, offset=8000).block_hashes
    hybrid.insert(fork, len(fork))
    prefix = hybrid.lookup(source)
    assert len(prefix.path) == 2
    hybrid.sync_waiting_tips(((source, prefix, tier == 1),))
    if tier == 1:
        assert prefix.L == 0 and prefix.T == 4 * 784
    else:
        assert prefix.L == prefix.T == 4 * 784
    forbid_hybrid_scans(monkeypatch, pool, other.pool)
    policy = owner.tree_cache.v8.v9
    monkeypatch.setattr(type(policy.physical), "prefill", lambda _, tokens: float(tokens))
    monkeypatch.setattr(type(policy.physical), "transfer", lambda *_: 1.0)
    plan = hybrid.plan_eviction(tier, 1, policy=policy)
    assert len(plan.bundles) == 1 and len(plan.bundles[0].ids) == 7
    assert plan.price == 4 * 784 - int(tier == 1)
    assert hybrid.eviction_quote(1, frozenset(), policy, tier=tier) == plan.price
    hybrid.prepare(plan)
    assert tuple(block.block_id for block in pool.get_new_blocks(1)) == plan.allocation
    assert len(index.unused) == 6 and not hybrid.checkpoints


def test_astra_gate_3_middle_hole_preserves_pins_and_watched_identity():
    manager, connector = hybrid_engine("qwen", capacity=28, host_pages=1, retention_interval=0)
    hybrid, pool = manager.hiradix.hybrid, manager.block_pool
    connector.scheduler_manager.writeback_bytes = 0
    source = hybrid_request("source", 4 * 784 + 2)
    finish_checkpoint(manager, source)
    (cp,) = hybrid.checkpoints
    groups = manager.get_blocks(source.request_id).blocks
    middle, old_tail = groups[0][1], groups[0][3]
    dma = groups[1][-1]
    watched = groups[2][-1]
    (new_tail,) = pool.get_new_blocks(1)
    pool.move_block_hashes(old_tail, new_tail)
    assert cp in hybrid.checkpoints and old_tail.block_hash is None
    assert hybrid.tables(hybrid.lookup(source))[0][3] is new_tail
    hashes = {b.block_id: b.block_hash for b in (new_tail, dma, watched)}
    callback = []
    pool.touch([dma, watched])
    pool.unpin_blocks([watched], lambda block: callback.append(block.block_hash))
    manager.free(source)
    pool.evict_blocks({middle.block_id})
    assert cp.orphaned and cp not in hybrid.checkpoints and hybrid.lookup(source).T == 0
    assert new_tail.ref_cnt == dma.ref_cnt == 1 and watched.ref_cnt == 0
    for block, group, pos in ((new_tail, 0, 3), (dma, 1, 3), (watched, 2, 3)):
        assert block.block_hash == hashes[block.block_id]
        digest = source.block_hashes[(pos + 1) * hybrid.stride - 1]
        assert pool.get_cached_block(digest, [group]) is None
        assert pool.get_exact_cached_block(digest, group, (pos + 1) * 784) is None
        assert pool.cached_block_hash_to_block.get_one_block(block.block_hash) is None
    assert not callback
    pool.free_blocks([new_tail, dma])
    assert new_tail.block_hash is dma.block_hash is None
    index = hybrid.indexes[0]
    plan = hybrid.plan_eviction(0, 1, protected=frozenset(index.unused) | index.ready)
    assert plan.allocation == (watched.block_id,)
    hybrid.prepare(plan)
    assert pool.get_new_blocks(1) == [watched]
    assert callback == [hashes[watched.block_id]] and watched.block_hash is None
    assert_hybrid_accounting(index)


def test_astra_gate_3_swa_tombstone_leaves_both_full_branches_intact():
    manager, _ = hybrid_engine("gemma", capacity=160, host_pages=1, window=3)
    hybrid = manager.hiradix.hybrid
    left, right = hybrid_request("left", 145), hybrid_request("right", 145, offset=1000)
    right.block_hashes[:4] = left.block_hashes[:4]
    left_slots = seed_hybrid_swa(hybrid, left, 144, 0)
    right_slots = seed_hybrid_swa(hybrid, right, 144, 0, from_pos=4)
    pool = hybrid.indexes[0].pool
    left_tail = left_slots[1, 8]
    pool.evict_blocks({left_tail.block_id})
    assert hybrid.lookup(left).L == 128 and hybrid.lookup(right).L == 144
    assert all(block.block_hash is not None for (g, _), block in (left_slots | right_slots).items() if g == 0)
    pool.evict_blocks({left_slots[0, 5].block_id})
    assert hybrid.lookup(left).L == 80 and hybrid.lookup(right).L == 144
    assert all(left_slots[0, i].block_hash is None for i in (5, 6, 7, 8))
    assert all(right_slots[0, i].block_hash is not None for i in (5, 6, 7, 8))


@pytest.mark.parametrize("failed", [False, True], ids=["publish", "final-failure"])
def test_astra_gate_4_acknowledged_full_source_can_reuse_before_writeback_finishes(failed):
    manager, connector = hybrid_engine("qwen", capacity=30, host_pages=20, allowance=48 << 20)
    hybrid, controller = manager.hiradix.hybrid, connector.scheduler_manager
    source = hybrid_request("source", 4 * 784 + 2)
    finish_checkpoint(manager, source)
    (job,) = controller._hybrid_writes
    cp = job.checkpoint
    manager.free(source)
    tickets = [announce(controller) for _ in job.source]
    # D2H visits sparse dependencies first. Acknowledging a Full source
    # while the final ticket is still outstanding must keep the checkpoint.
    for ticket in tickets[:-1]:
        ack(controller, ticket.store_event)
    middle_id = tickets[4].store_gpu_blocks[0]
    manager.block_pool.evict_blocks({middle_id})
    assert cp in hybrid.checkpoints and cp.storing and not cp.orphaned
    assert hybrid.lookup(source).T == 0 and hybrid.pending_writeback
    ack(controller, tickets[-1].store_event, failed=failed)
    ack(controller, tickets[-1].store_event)
    assert not hybrid.pending_writeback and not cp.storing
    assert (cp in hybrid.checkpoints) is not failed
    assert hybrid.lookup(source).T == (0 if failed else 4 * 784)
    assert all((b.block_hash is None) == failed and b.ref_cnt == 0 for b in job.destination)


def qwen_growth_turn(manager, ref, name, pages, *, ancestor=None, shared=None, offset=1, status=None):
    request = hybrid_request(name, pages * 784 + 2, offset=offset)
    request._mori_program_ref = ref
    if ancestor is not None:
        keys = ancestor.block_hashes if shared is None else ancestor.block_hashes[: shared * 49]
        request.block_hashes[: len(keys)] = keys
    finish_checkpoint(manager, request)
    cp = manager.hiradix.hybrid.lookup(request).local
    if status is not None:
        request.status = status
        manager.free(request)
    return request, cp


def test_astra_gate_4_branch_local_last_two_forks_abort_and_preemption():
    manager, connector = hybrid_engine("qwen", capacity=110, host_pages=1, retention_interval=0)
    hybrid = manager.hiradix.hybrid
    connector.scheduler_manager.writeback_bytes = 0
    ref = manager.hiradix.placement.register("session")
    normal = RequestStatus.FINISHED_STOPPED
    root, root_cp = qwen_growth_turn(manager, ref, "turn-1", 1, status=normal)
    left, left_cp = qwen_growth_turn(manager, ref, "left-2", 2, ancestor=root, status=normal)
    right, right_cp = qwen_growth_turn(manager, ref, "right-2", 2, ancestor=root, offset=8000, status=normal)
    assert {"fork", "turn_prompt", "turn_end"} <= root_cp.roles
    assert left_cp.owners == right_cp.owners == {ref}
    left_sparse = [pair[0] for pair in left_cp.sparse_deps.values()]
    tail, third = qwen_growth_turn(manager, ref, "left-3", 3, ancestor=left, status=normal)
    newest, fourth = qwen_growth_turn(manager, ref, "left-4", 4, ancestor=tail, status=normal)
    assert root_cp in hybrid.checkpoints and root_cp.roles == {"fork", "turn_prompt", "turn_end"}
    assert left_cp.orphaned and not left_cp.owners
    assert third in hybrid.checkpoints and fourth in hybrid.checkpoints and right_cp in hybrid.checkpoints
    assert all(block.block_id in hybrid.indexes[0].unused for block in left_sparse)
    assert hybrid.lookup(newest).L == 4 * 784 and hybrid.lookup(right).L == 2 * 784
    assert root_cp.generation < left_cp.generation < right_cp.generation < third.generation < fourth.generation

    before = tuple(hybrid._turns[ref])
    for outcome in (RequestStatus.FINISHED_ABORTED, RequestStatus.PREEMPTED):
        attempt, temporary = qwen_growth_turn(manager, ref, f"cancel-{outcome}", 5, ancestor=newest)
        assert temporary.owners == {ref} and temporary.roles == {"turn_prompt"}
        attempt.status = outcome
        manager.free(attempt)
        assert temporary.orphaned and not temporary.owners
        assert tuple(hybrid._turns[ref]) == before
    assert_hybrid_accounting(hybrid.indexes[0])


@pytest.mark.parametrize("case", ["off-grid-without-cut", "off-grid-after-cut", "aligned-finish"])
def test_astra_gate_4_only_certified_decode_state_becomes_turn_end(case):
    manager, connector = hybrid_engine("qwen", host_pages=1, retention_interval=0)
    hybrid, pool = manager.hiradix.hybrid, manager.block_pool
    connector.scheduler_manager.writeback_bytes = 0
    request = hybrid_request("dialogue", 786, output=2200)
    ref = bind_program(manager.hiradix, request, "dialogue")
    finish_checkpoint(manager, request)
    prompt = hybrid.lookup(request).local
    request.status = RequestStatus.RUNNING

    def advance(endpoint):
        request.append_output_token_ids([1] * (endpoint - request.num_tokens))
        keys = hybrid_request("decode-keys", endpoint, offset=5000).block_hashes
        request.block_hashes.extend(keys[len(request.block_hashes) :])
        assert manager.allocate_slots(request, endpoint - request.num_computed_tokens) is not None
        request.num_computed_tokens = endpoint
        manager.confirm_hiradix(request, endpoint)

    aligned = 2 * 784
    advance(aligned + 7 if case == "off-grid-without-cut" else aligned)
    assert {cp.covered_tokens for cp in hybrid.checkpoints} == {784}
    if case == "off-grid-after-cut":
        # Simulate the exact native identity of an already completed and
        # materialized aligned boundary, then advance the running state.
        for g in hybrid.sparse_groups:
            block = manager.get_blocks(request.request_id).blocks[g][1]
            key, tokens = hybrid.block_key(request.block_hashes, g, 1)
            pool._insert_block_hash(key, block, tokens)
        manager.confirm_hiradix(request, aligned)
        assert {cp.covered_tokens for cp in hybrid.checkpoints} == {784, aligned}
        advance(aligned + 7)
    request.status = RequestStatus.FINISHED_STOPPED
    manager.free(request)
    (end,) = [cp for cp in hybrid.checkpoints if "turn_end" in cp.roles]
    expected = 784 if case == "off-grid-without-cut" else aligned
    assert end.covered_tokens == expected and end.owners == {ref}
    assert (end is prompt) == (expected == 784)
    assert all(pair[0].block_hash_num_tokens == expected for pair in end.sparse_deps.values())


def test_astra_gate_4_lost_dram_repair_only_copies_missing_dependency():
    manager, connector = hybrid_engine("qwen", capacity=30, host_pages=9, retention_interval=0)
    controller, hybrid = connector.scheduler_manager, manager.hiradix.hybrid
    ref = manager.hiradix.placement.register("repair")
    request, cp = qwen_growth_turn(manager, ref, "base", 3, status=RequestStatus.FINISHED_STOPPED)
    drain_writes(controller)
    assert not cp.dirty_host
    host = hybrid.indexes[1].pool
    host_copies = {pos: hybrid.copies(1, binding)[0] for binding in hybrid.full_bindings(cp) for pos in [binding[2]]}
    old_generation = cp.backup_generation
    victim = host_copies[1]
    # Leave no unused destination; repair must reclaim the resulting slot
    # without evicting the already-backed dependencies of this checkpoint.
    filler = host.get_new_blocks(len(hybrid.indexes[1].unused))
    (fresh,) = host.get_new_blocks(1)
    assert fresh is victim or cp.dirty_host
    host.free_blocks([fresh])
    if not cp.dirty_host:
        host.evict_blocks({victim.block_id})
    assert cp.dirty_host and cp.backup_generation > old_generation
    hybrid.retry_backups(request, controller)
    (repair,) = controller._hybrid_writes
    assert repair.checkpoint is cp and len(repair.source) == 1
    assert len(repair.retained) == 5 and all(block.ref_cnt for block in repair.retained)
    drain_writes(controller)
    assert cp.generation == repair.guard[1] and not cp.dirty_host
    assert all(hybrid.copies(1, binding) for binding in hybrid.full_bindings(cp))
    host.free_blocks(filler)
    assert_hybrid_accounting(hybrid.indexes[1])


def test_astra_gate_2_redundant_mamba_copy_keeps_every_live_binding(monkeypatch):
    manager, connector = hybrid_engine("qwen", capacity=20, host_pages=1)
    controller, hybrid = connector.scheduler_manager, manager.hiradix.hybrid
    controller.writeback_bytes = 0
    source = hybrid_request("source", 786)
    finish_checkpoint(manager, source)
    (cp,) = hybrid.checkpoints
    pool, index = manager.block_pool, hybrid.indexes[0]
    original = cp.sparse_deps[1, 0][0]
    (duplicate,) = pool.get_new_blocks(1)
    key, tokens = original.block_hash, original.block_hash_num_tokens
    pool._insert_block_hash(key, duplicate, tokens)
    hybrid._sparse(cp, (1, 0), duplicate, 0)
    pool.free_blocks([duplicate])
    pool.get_new_blocks(len(index.unused))
    forbid_hybrid_scans(monkeypatch, pool)
    assert original.ref_cnt == 1
    plan = hybrid.plan_eviction(0, 1)
    assert plan.price == 0 and plan.allocation == (duplicate.block_id,)
    hybrid.prepare(plan)
    assert pool.get_new_blocks(1) == [duplicate]
    assert cp in hybrid.checkpoints and cp.sparse_deps[1, 0][0] is original
    assert hybrid.lookup(source).L == 784


def test_astra_gate_4_late_success_does_not_publish_retired_checkpoint():
    manager, connector = hybrid_engine("qwen", capacity=24, host_pages=10, allowance=48 << 20)
    hybrid, controller = manager.hiradix.hybrid, connector.scheduler_manager
    source = hybrid_request("old", 786)
    finish_checkpoint(manager, source)
    (old_job,) = controller._hybrid_writes
    tickets = [announce(controller) for _ in old_job.source]
    manager.free(source)
    hybrid._drop_checkpoint(old_job.checkpoint, reap=False)
    assert old_job.checkpoint.orphaned
    controller.writeback_bytes = 0
    replacement = hybrid_request("new", 786)
    finish_checkpoint(manager, replacement)
    (new,) = hybrid.checkpoints
    assert new.generation > old_job.checkpoint.generation
    assert new.covered_tokens == old_job.checkpoint.covered_tokens
    for ticket in tickets:
        ack(controller, ticket.store_event)
    assert not hybrid.pending_writeback and hybrid.checkpoints == {new}
    assert all(b.ref_cnt == 0 and b.block_hash is None for b in old_job.destination)
    assert all(pair[1] is None for pair in new.sparse_deps.values())


def gate_6_seed(hybrid, request, tier, entries, *, checkpoint=None, free=True):
    pool = hybrid.indexes[tier].pool
    entries = list(entries)
    blocks = pool.get_new_blocks(len(entries))
    bound = dict(zip(entries, blocks, strict=True))
    for (group, pos), block in bound.items():
        key, tokens = hybrid.block_key(request.block_hashes, group, pos)
        pool._insert_block_hash(key, block, tokens)
    if checkpoint is None:
        end = len(request.block_hashes) * hybrid.hash_size
        hybrid.publish_swa(request.block_hashes, end, ((g, p, b) for (g, p), b in bound.items()), tier=tier)
    else:
        tables = [[None] * checkpoint for _ in hybrid.managers]
        for (group, pos), block in bound.items():
            tables[group][pos] = block
        hybrid.publish(request, checkpoint * hybrid.tree.page_size, tables, tier=tier)
    if free:
        pool.free_blocks(blocks)
    return bound


def gate_6_tip(hybrid, request, units=None):
    units = len(request.block_hashes) if units is None else units
    edge = next(edge for edge in hybrid.insert(request.block_hashes, len(request.block_hashes)) if edge.end >= units)
    hybrid._add_tip(HybridTip(edge, units, request.request_id, waiting=True))


def swa_band_entries(hybrid, pages):
    return [
        (g, pos)
        for pos in range(pages)
        for g in range(len(hybrid.managers))
        if pos >= pages - hybrid.bands.get(g, pages)
    ]


def test_astra_gate_6_closure_sweeps_host_suffix_once_and_memoizes_pin(monkeypatch):
    manager, _ = hybrid_engine("gemma", capacity=205, host_pages=6000)
    hybrid = manager.hiradix.hybrid
    hot, host = (index.pool for index in hybrid.indexes)
    source = hybrid_request("host-left", 3001 * 16 + 1)
    sibling = hybrid_request("host-right", 3001 * 16 + 1, offset=4000)
    sibling.block_hashes[0] = source.block_hashes[0]
    seed = gate_6_seed(hybrid, source, 0, [(0, 0)])[0, 0]
    left = gate_6_seed(hybrid, source, 1, ((0, pos) for pos in range(1, 3001)))
    right = gate_6_seed(hybrid, sibling, 1, ((0, pos) for pos in range(1, 3001)))
    branch = hybrid_request("other-leaf", 204 * 16 + 1, offset=9000)
    gate_6_seed(hybrid, branch, 0, ((0, pos) for pos in range(204)))
    assert not hybrid.indexes[0].unused

    search = _HybridEvictionSearch(hybrid, 0, frozenset(), frozenset(), None)
    collect()
    started = perf_counter_ns()
    lost, dropped = search.closure(seed)
    closure_ms = (perf_counter_ns() - started) / 1e6
    assert len(lost) == 6001 and not dropped
    assert {bid for side, _, bid in lost if side == 1} == {b.block_id for b in (*left.values(), *right.values())}
    first_host = right[0, 1]
    host.touch([first_host])
    search = _HybridEvictionSearch(hybrid, 0, frozenset(), frozenset(), None)
    started = perf_counter_ns()
    assert search.closure(seed) is None
    pinned_ms = (perf_counter_ns() - started) / 1e6
    assert search._blocked_blocks == {seed.block_id}
    with monkeypatch.context() as patch:
        patch.setattr(search, "copies", lambda *_: pytest.fail("memoized closure visited a binding"))
        assert search.closure(seed) is None

    calls = []
    closure = _HybridEvictionSearch.closure

    def observe(active, block):
        if block is seed:
            started = perf_counter_ns()
            result = closure(active, block)
            calls.append((active, (perf_counter_ns() - started) / 1e6))
            return result
        return closure(active, block)

    monkeypatch.setattr(_HybridEvictionSearch, "closure", observe)
    plan = hybrid.plan_eviction(0, 200)
    assert plan is not None and len(plan.allocation) == 200 and seed.block_id not in plan.allocation
    assert len(calls) == 1 and calls[0][0]._blocked_blocks == {seed.block_id}
    assert first_host.ref_cnt == 1 and seed.ref_cnt == 0 and hot is plan.pool
    print(
        f"Gate 6 closure: 6,000 Host blocks {closure_ms:.3f} ms, pinned {pinned_ms:.3f} ms, quote pin {calls[0][1]:.3f} ms"
    )
    assert closure_ms < 50
    assert max(pinned_ms, calls[0][1]) < 2


@pytest.mark.parametrize("kind", ["gemma", "qwen"])
def test_astra_gate_6_interior_checkpoint_or_tombstone(kind):
    manager, connector = hybrid_engine(kind, capacity=30, host_pages=1, window=3)
    policy = configure_owner(manager, connector).tree_cache.v8.v9
    hybrid, pool = manager.hiradix.hybrid, manager.block_pool
    size = hybrid.tree.page_size
    source = hybrid_request("lagged", 5 * size + 1)
    if hybrid.mamba:
        early = gate_6_seed(hybrid, source, 0, [(0, 0), (0, 1), (1, 1), (2, 1), (3, 1)], checkpoint=2)
        late = gate_6_seed(
            hybrid, source, 0, [(0, 2), (0, 3), (0, 4), (1, 4), (2, 4), (3, 4)], checkpoint=5, free=False
        )
        pool.touch([early[0, 0], early[0, 1]])
        eligible = {b.block_id for (group, _), b in early.items() if group}
        full = [b for (group, _), b in (early | late).items() if not group]
        assert len(hybrid.checkpoints) == 2
    else:
        bound = gate_6_seed(hybrid, source, 0, ((g, p) for p in range(5) for g in range(6)), free=False)
        interior = bound[1, 2]
        pool.free_blocks([interior])
        eligible = {interior.block_id}
        full = [b for (group, _), b in bound.items() if not group]
        gate_6_tip(hybrid, source, units=3)
    index = hybrid.indexes[0]
    pool.get_new_blocks(len(index.unused))
    assert index.ready == eligible and not index.frontier
    search = _HybridEvictionSearch(hybrid, 0, frozenset(), frozenset(), policy)
    assert not list(search.expired_swa())
    plan = hybrid.plan_eviction(0, 1, protected=frozenset(), policy=policy)
    assert plan is not None and plan.allocation[0] in eligible
    assert plan.bundles[0].local == eligible and not plan.bundles[0].remote
    pinned = [block for block in pool.blocks if not block.is_null and block.block_hash is not None and block.ref_cnt]
    before = [(block.block_hash, block.ref_cnt) for block in pinned]
    hybrid.prepare(plan)
    assert pool.get_new_blocks(1)[0].block_id == plan.allocation[0]
    assert all(block in pinned for block in full)
    assert [(block.block_hash, block.ref_cnt) for block in pinned] == before


@pytest.mark.parametrize("backed", [True, False], ids=["backed", "unbacked"])
def test_astra_gate_6_gemma_49k_eviction_budget(backed):
    manager, connector = hybrid_engine("gemma", capacity=49_000, host_pages=8000, window=3)
    hybrid, pool = manager.hiradix.hybrid, manager.block_pool
    policy = configure_owner(manager, connector).tree_cache.v8.v9
    pages = 921
    for i in range(8):
        request = hybrid_request(f"bulk-{i}", pages * 16 + 1, offset=1 + 1000 * i)
        gate_6_seed(hybrid, request, 0, ((0, pos) for pos in range(pages)))
        host_entries = [(group, pos) for pos in range(pages - 4, pages) for group in hybrid.windows]
        if backed:
            host_entries.extend((0, pos) for pos in range(pages))
            host_entries.sort(key=lambda item: item[1])
        gate_6_seed(hybrid, request, 1, host_entries)
        gate_6_tip(hybrid, request)
    index = hybrid.indexes[0]
    pool.get_new_blocks(len(index.unused))
    assert not index.unused and len(index.ready) == 7368

    def timed(count, **kwargs):
        started = perf_counter_ns()
        result = hybrid.plan_eviction(0, count, policy=policy, **kwargs)
        return result, (perf_counter_ns() - started) / 1e6

    collect()
    plan, bulk_ms = timed(3500)
    assert plan is not None and len(plan.allocation) == len(plan.bundles) == 3500 and plan.price > 0
    decode = [timed(1) for _ in range(61)]
    assert all(quote is not None and len(quote.bundles) == 1 for quote, _ in decode)
    decode_ms = median(elapsed for _, elapsed in decode)
    credit = decode[0][0].price
    assert credit > 0
    rejected, reject_ms = timed(3500, max_price=credit)
    assert rejected is None
    manager.hybrid_admission_quote = policy, credit
    assert not manager._prepare_hybrid(3500) and index.prepared is None
    print(
        f"Gate 6 Gemma 49K {'backed' if backed else 'unbacked'}: "
        f"bulk {bulk_ms:.3f} ms, decode median {decode_ms:.3f} ms, rejected quote {reject_ms:.3f} ms"
    )
    assert bulk_ms < (50 if backed else 200)
    assert decode_ms < 1
    assert reject_ms < 5


class BruteHybridEvictionSearch(_HybridEvictionSearch):
    """Rescan candidates and recompute closures and prices after each victim."""

    def closure(self, block):
        tree, tier = self.tree, self.tier
        bid = block.block_id
        pending = [ref for ref in tree.slots[tier].get(bid, ()) if (tier, ref, bid) not in self.removed_copies]
        lost = {(tier, binding, bid) for binding in pending}
        visited, dropped = set(), set()

        def lose(binding):
            for side in (tier, 1 - tier):
                for replica in self.copies(side, binding):
                    key = side, binding, replica.block_id
                    if key not in lost:
                        lost.add(key)
                        pending.append(binding)

        def drop(cp):
            dropped.add(cp)
            for group, pos in cp.sparse_deps:
                lose((cp, group, pos))

        while pending:
            binding = pending.pop()
            if binding in visited or any(not self.bind_loss(side, binding, lost) for side in (0, 1)):
                continue
            visited.add(binding)
            owner, group, pos = binding
            if isinstance(owner, HybridCheckpoint):
                if not owner.storing and owner not in self.dropped and owner not in dropped:
                    drop(owner)
                    for ref in tree._exclusive_trunk(owner, self.dropped | dropped):
                        lose(ref)
            elif group == tree.full_group and binding not in tree.pending_writeback:
                stack = [owner]
                while stack:
                    edge = stack.pop()
                    stack.extend(edge.children.values())
                    for cp in edge.sparse_checkpoints.values():
                        if cp.units > pos * tree.stride and cp not in self.dropped:
                            drop(cp)
                    for group in (tree.full_group, *tree.windows):
                        mask = edge.present[0].get(group, 0) | edge.present[1].get(group, 0)
                        for at in range(pos, mask.bit_length()):
                            if mask & (1 << at):
                                lose((edge, group, at))
        for side, _, bid in lost | {(tier, None, block.block_id)}:
            pool = tree.indexes[side].pool
            if pool.blocks[bid].ref_cnt or bid in (self.protected if side == tier else pool.hybrid_protected):
                return None
        return lost, dropped

    def price_change(self, changes, cliff_cache=None):
        tree, policy = self.tree, self.policy
        if policy is None:
            return 0.0
        full, swa, sparse, owners, backed = changes
        transfer = policy.physical.transfer(1, tree.tree.page_size, "h2d")
        prefill = policy.physical.prefill
        price = max((tree._hit_probability(tip, policy, policy.h_hbm) for tip in backed), default=0.0)
        full_after = self.full_holes | {key: self.full_holes.get(key, 0) | mask for key, mask in full.items()}
        if tree.mamba:
            after = self.sparse_holes | {key: self.sparse_holes.get(key, 0) | mask for key, mask in sparse.items()}
            before = self.full_holes, self.sparse_holes
            losses = (
                (tip, tree._mamba_cliff(tip.edge, tip.units, full_after, after, prefill, before=before))
                for tip in owners
            )
        else:
            after = self.swa_holes | {key: self.swa_holes.get(key, 0) | mask for key, mask in swa.items()}
            losses = []
            for tip in owners:
                intact = tree._swa_executable(tip.edge, tip.units, self.full_holes, self.swa_holes)
                cut = tree._swa_executable(tip.edge, tip.units, full_after, after)
                lost = (intact & ~cut & (-1 << tree._swa_price_floor(tip.units))).bit_length()
                previous = (cut & ((1 << lost) - 1)).bit_length()
                losses.append((tip, prefill(lost * tree.tree.page_size) - prefill(previous * tree.tree.page_size)))
        cliff = max(
            (
                tree._hit_probability(tip, policy, policy.h_as) * max(0.0, loss - (transfer if self.tier else 0.0))
                for tip, loss in losses
            ),
            default=0.0,
        )
        return price * (1.0 if self.tier else transfer) + cliff

    def _placement_priority(self, refs):
        backed = all(self.copies(1 - self.tier, binding) for binding in refs)
        live = [
            tip
            for binding in refs
            for tip in self._binding_tips(binding, *self._binding_owner(binding))
            if self.tree.tree.placement.has_program(tip.program) or (tip.waiting and self.tree.joint is None)
        ]
        if not live:
            return 1, int(backed == self.tier), backed
        if not backed:
            return 4, 0, False
        if self.tier == 1 and self.tree.joint is not None and any(tip.waiting for tip in live):
            return 4, 0, True
        pinned = self.tier == 1 and all(any(block.ref_cnt for block in self.copies(0, ref)) for ref in refs)
        return 3, int(self.tier == 1 and not pinned), True

    def rank(self, block, priority=None, dead_sub=0, *, cliff_cache=None):
        tier = self.tier
        bid = block.block_id
        refs = self._bindings(bid)
        if priority is None:
            priority, dead_sub, _ = self._placement_priority(refs)
        result = self.closure(block)
        if result is None:
            return None
        lost, dropped = result
        collateral = {
            other
            for side, _, other in lost
            if side == tier
            and other != bid
            and other in self.index.ready
            and all((tier, ref, other) in lost for ref in self._bindings(other))
        }
        ids = (bid, *sorted(collateral))
        changes = self.changes(lost)
        joint = self.tree.joint if tier == 1 else None
        priced = (*changes[:4], set()) if joint is not None else changes
        price = self.price_change(priced) if priority >= 3 else 0.0
        host_backed = tier == 1 and priority == 3
        access, depth = min(
            (
                (-edge.accessed if host_backed and joint is None else edge.accessed, -depth)
                for edge, depth in map(self._binding_owner, refs)
            ),
            default=(self.tree.root.accessed, 0),
        )
        if joint is not None and host_backed:
            sub, price = dead_sub, 0.0
            heat = (
                self.tree._hit_probability(tip, joint, joint.h_as)
                for ref in refs
                for tip in self._binding_tips(ref, *self._binding_owner(ref))
                if self.tree.tree.placement.has_program(tip.program)
            )
            price_key = max(heat, default=0.0) / len(ids) if sub else 0.0
        elif host_backed:
            sub, price_key = dead_sub, -price / len(ids) if dead_sub else 0.0
        else:
            if joint is not None and priority == 4 and all(self.copies(0, ref) for ref in refs):
                price = len(ids) * joint.physical.p3_transfer(1) / (1 - joint.q_restore)
            sub, price_key = dead_sub if priority == 1 else 0, price / len(ids)
        return (priority, sub, price_key, access, depth, bid), price, ids, lost, dropped, changes

    def _rank_backed(self, block, binding):
        priority, sub, backed = self._placement_priority((binding,))
        assert backed
        return self.rank(block, priority, sub)

    def _batch_run(self, *args):
        pass

    def _batch_unbacked_zero_tail(self, *args, **kwargs):
        pass

    def _batch_unbacked_live_tail(self, *args, **kwargs):
        pass

    def _expired_victim(self, *, live):
        tree, tier = self.tree, self.tier
        ready_masks = sorted(
            self.index.ready_masks.items(),
            key=lambda item: (item[0][0].accessed, item[0][0].start, item[0][1], item[0][0].keys[0]),
        )
        for (edge, group), ready in ready_masks:
            if group not in tree.windows or self._edge_has_live_owner(edge) != live:
                continue
            band = tree.bands[group]
            ends = [tip.units // tree.stride for tip in edge.owners] or [edge.end // tree.stride]
            for pos in range(ready.bit_length()):
                if not ready & (1 << pos) or any(end - band <= pos < end for end in ends):
                    continue
                binding = edge, group, pos
                first = next((block for block in self.copies(tier, binding) if self.available(block)), None)
                if first is not None and tree.slots[tier][first.block_id] == {binding}:
                    if (row := self.rank(first, 2 if live else 0)) is not None:
                        return row
        return None

    def choose(self):
        tree, tier = self.tree, self.tier
        if tree.mamba:
            for edge in self.frontier:
                for block in self._unowned_tail(edge):
                    if (row := self.rank(block, 0)) is not None:
                        return row
        self._redundant = iter(self.index.redundant)
        for block in self.redundant():
            if (row := self.rank(block, 0)) is not None:
                return row
        if (row := self._expired_victim(live=False)) is not None:
            return row
        if self.max_priority is not None and self.max_priority < 1:
            return None
        rows = [
            row
            for edge in self.frontier
            for binding in self.trailing(edge)
            for block in self.copies(tier, binding)
            if self.available(block)
            and (row := self.rank(block)) is not None
            and (self.max_priority is None or row[0][0] <= self.max_priority)
        ]
        best = min(rows, key=lambda row: row[0], default=None)
        if best is not None and best[0][0] == 1:
            return best
        if self.max_priority is None or self.max_priority >= 2:
            if (row := self._expired_victim(live=True)) is not None:
                return row
        if best is not None:
            return best
        if self.max_priority is not None and self.max_priority < 5:
            return None
        if not self.protected:
            rows = []
            for bid in sorted(self.index.ready):
                block = self.index.pool.blocks[bid]
                if self.available(block) and any(
                    isinstance(owner, HybridCheckpoint) or group in tree.windows
                    for owner, group, _ in self._bindings(bid)
                ):
                    if (row := self.rank(block)) is not None:
                        rows.append(row)
            if rows:
                best = min(rows, key=lambda row: row[0])
                return ((5, *best[0][1:]), *best[1:])
        for bid in self.index.watched:
            block = self.index.pool.blocks[bid]
            if self.available(block, watched=True) and (row := self.rank(block, 5)) is not None:
                return row
        return None


def test_astra_gate_6_mamba_fork_last_checkpoint_reclaims_shared_trunk():
    manager, connector = hybrid_engine("qwen", capacity=24, host_pages=1)
    hybrid, pool = manager.hiradix.hybrid, manager.block_pool
    policy = configure_owner(manager, connector).tree_cache.v8.v9
    size = hybrid.tree.page_size
    left = hybrid_request("left", 5 * size + 1)
    right = hybrid_request("right", 5 * size + 1, offset=1000)
    right.block_hashes[: 2 * hybrid.stride] = left.block_hashes[: 2 * hybrid.stride]
    sparse = [(group, 4) for group in hybrid.sparse_groups]
    first = gate_6_seed(hybrid, left, 0, [(0, pos) for pos in range(5)] + sparse, checkpoint=5)
    gate_6_seed(hybrid, right, 0, [(0, pos) for pos in range(2, 5)] + sparse, checkpoint=5)
    for request in (left, right):
        gate_6_tip(hybrid, request)
    pool.get_new_blocks(len(hybrid.indexes[0].unused))
    oracle = BruteHybridEvictionSearch(hybrid, 0, frozenset(), frozenset(), policy)
    assert oracle.run(7)
    plan = hybrid.plan_eviction(0, 7, policy=policy)
    assert plan is not None and plan.bundles == tuple(oracle.bundles)
    assert len(plan.bundles) == 2
    assert {first[0, pos].block_id for pos in range(2)} <= plan.bundles[-1].local


@pytest.mark.parametrize("kind", ["gemma", "qwen"])
def test_astra_gate_6_randomized_eviction_oracle(kind):
    check_randomized_eviction(kind, range(18))


def check_randomized_eviction(kind, seeds, *, extended=False, quotes=False):
    pages = 18 if extended else 9
    capacity = 480 if extended else 216
    for seed in seeds:
        rng = Random(seed)
        manager, connector = hybrid_engine(kind, capacity=capacity, host_pages=capacity, window=(2, 3, 2, 5, 3))
        hybrid = manager.hiradix.hybrid
        policy = configure_owner(manager, connector).tree_cache.v8.v9
        size, stride = hybrid.tree.page_size, hybrid.stride
        requests = [hybrid_request(f"fork-{i}", pages * size + 1, offset=1 + 1000 * i) for i in range(4)]
        for i, request in enumerate(requests):
            shared = (3 if i < 3 else 6) * stride
            if i:
                request.block_hashes[:shared] = requests[0].block_hashes[:shared]
            hybrid.insert(request.block_hashes, pages * stride)
        for i, request in enumerate(requests):
            start = 0 if not i else (3 if i < 3 else 6)
            for tier in (0, 1):
                if hybrid.mamba:
                    stops = (3, 6, pages) if not i else (6, pages) if start == 3 else (pages,)
                    for first, stop in zip((start, *stops[:-1]), stops, strict=True):
                        if tier == 0 or rng.random() < 0.75:
                            entries = [(0, pos) for pos in range(first, stop) if tier == 0 or rng.random() < 0.8]
                            entries.extend((g, stop - 1) for g in hybrid.sparse_groups)
                            gate_6_seed(hybrid, request, tier, entries, checkpoint=stop)
                else:
                    entries = [
                        (g, pos)
                        for pos in range(start, pages)
                        for g in range(len(hybrid.managers))
                        if (tier == 0 or rng.random() < 0.75)
                        and (not extended or i != 2 or seed % 2 or g == hybrid.full_group)
                    ]
                    gate_6_seed(hybrid, request, tier, entries)
            if extended:
                path = hybrid.insert(request.block_hashes, pages * stride)
                path[-1].accessed = rng.randrange(3)
                if i in (1, 2):
                    # A stale tip still protects its band, even after placement forgets it.
                    ref = request.request_id if i == 1 else bind_program(hybrid.tree, request, request.request_id)
                    hybrid._add_tip(HybridTip(path[-1], pages * stride, ref))
                elif i == 0:
                    gate_6_tip(hybrid, request, units=rng.choice([8, pages - 1, pages]) * stride)
            elif i != 1:
                gate_6_tip(hybrid, request, units=rng.choice([6, 8, pages]) * stride)
        for index in hybrid.indexes:
            tier, pool = index.tier, index.pool
            for bid in rng.sample(sorted(index.ready), 4):
                (binding,) = hybrid.slots[tier][bid]
                owner, group, pos = binding
                source = pool.blocks[bid]
                (duplicate,) = pool.get_new_blocks(1)
                pool._insert_block_hash(source.block_hash, duplicate, source.block_hash_num_tokens)
                if isinstance(owner, HybridCheckpoint):
                    hybrid._sparse(owner, (group, pos), duplicate, tier)
                else:
                    hybrid._bind(owner, group, pos, duplicate, tier)
                pool.free_blocks([duplicate])
            pool.get_new_blocks(len(index.unused))
        cases = ((0, 0, None), (2, 0, None), (0, 1, None), (1, 1, 0.0), (0, 0, 1e-8), (2, 1, 1.0))
        for trial in range(2 * len(cases)):
            tier = trial % 2
            protected_count, repin_count, credit = cases[trial // 2]
            index, remote = hybrid.indexes[tier], hybrid.indexes[1 - tier]
            local_ids, remote_ids = sorted(index.ready), sorted(remote.ready)
            pinned = [remote.pool.blocks[bid] for bid in rng.sample(remote_ids, trial % 3)]
            remote.pool.touch(pinned)
            remote.pool.hybrid_protected = frozenset(rng.sample(sorted(remote.ready), trial % 4))
            protected = frozenset(rng.sample(local_ids, protected_count))
            repins = frozenset(rng.sample(local_ids, repin_count))
            count = rng.randrange(1, len(local_ids) + 1)
            reference = BruteHybridEvictionSearch(hybrid, tier, protected, repins, policy)
            expected = reference.run(count, credit)
            context = kind, seed, trial, count, credit
            optimized = _HybridEvictionSearch(hybrid, tier, protected, repins, policy)
            assert optimized.run(count, credit) == expected, context
            assert (optimized.selected, optimized.bundles) == (reference.selected, reference.bundles), context
            if extended:
                assert optimized.price == reference.price, context
            else:
                assert optimized.price == pytest.approx(reference.price, abs=1e-12, rel=0), context
            actual = hybrid.plan_eviction(
                tier, count, protected=protected, repins=repins, policy=policy, max_price=credit
            )
            assert (actual is not None) == expected, context
            if actual is not None:
                assert (actual.allocation, actual.bundles) == (tuple(reference.selected), tuple(reference.bundles)), (
                    context
                )
                assert actual.price == pytest.approx(reference.price, abs=1e-12, rel=0), context
            if quotes:
                quote = hybrid.plan_eviction(
                    tier, count, protected=protected, repins=repins, policy=policy, max_price=credit, quote_only=True
                )
                assert (quote is not None) == expected, context
                if quote is not None:
                    assert quote.price == pytest.approx(actual.price, abs=1e-12, rel=0), context
                    assert quote.allocation == quote.bundles == quote.generations == (), context
            remote.pool.free_blocks(pinned)


def test_astra_gate_7_interior_guard_and_heap(monkeypatch):
    pages = 3500
    manager, connector = hybrid_engine("gemma", capacity=6000, host_pages=1024)
    policy = configure_owner(manager, connector).tree_cache.v8.v9
    hybrid, pool = manager.hiradix.hybrid, manager.block_pool
    request = hybrid_request("interior-swa", pages * 16 + 1)
    interior = [(g, pos) for pos in range(pages - 96, pages - 1) for g in hybrid.windows]
    tails = [(g, pages - 1) for g in range(6)]
    bound = gate_6_seed(hybrid, request, 0, [(0, pos) for pos in range(pages - 1)] + interior + tails)
    gate_6_seed(hybrid, request, 1, interior)
    gate_6_tip(hybrid, request)
    index = hybrid.indexes[0]
    pool.get_new_blocks(len(index.unused))
    assert len(index.frontier) == 1
    hot = frozenset(bound[entry].block_id for entry in tails)
    before = {bound[entry].block_id: bound[entry].block_hash for entry in interior}

    with monkeypatch.context() as patch:
        patch.setattr(_HybridEvictionSearch, "_interior_victim", lambda _: pytest.fail("protected interior search"))
        started = perf_counter_ns()
        assert hybrid.plan_eviction(0, 1, protected=hot, policy=policy) is None
        guard_ms = (perf_counter_ns() - started) / 1e6
    assert all(pool.blocks[bid].block_hash == key and bid in index.ready for bid, key in before.items())

    pool.touch([bound[entry] for entry in tails])
    assert not index.frontier
    started = perf_counter_ns()
    plan = hybrid.plan_eviction(0, 100, protected=frozenset(), policy=policy)
    heap_ms = (perf_counter_ns() - started) / 1e6
    assert plan is not None and len(plan.bundles) == 100 and set(plan.allocation) <= before.keys()
    assert not any(bundle.remote for bundle in plan.bundles)
    print(f"Gate 7 interior: protected guard {guard_ms:.3f} ms, pinned-tail heap {heap_ms:.3f} ms")
    assert guard_ms < 1
    assert heap_ms < 20
    hybrid.prepare(plan)
    reused = pool.get_new_blocks(100)
    assert tuple(block.block_id for block in reused) == plan.allocation
    assert all(block.block_hash is None and block.ref_cnt == 1 for block in reused)
    assert all(bound[entry].ref_cnt == 1 for entry in tails)


def test_astra_gate_7_swa_visible_identity_keeps_alias_and_length_checks(monkeypatch):
    manager, _ = hybrid_engine("gemma", capacity=8)
    hybrid, pool = manager.hiradix.hybrid, manager.block_pool
    request = hybrid_request("identities", 33)
    group = 1
    first, second = request.block_hashes
    first_key, first_tokens = hybrid.block_key(request.block_hashes, group, 0)
    second_key, second_tokens = hybrid.block_key(request.block_hashes, group, 1)
    (alias,) = pool.get_new_blocks(1)
    pool._insert_block_hash(second_key, alias, second_tokens)
    pool._insert_block_hash(first_key, alias, first_tokens)
    hybrid.publish_swa(request.block_hashes, 32, [(group, 0, alias)])
    assert pool.get_cached_block(first, [group]) == [alias]
    assert pool.get_cached_block(second, [group]) is None
    assert pool.get_exact_cached_block(first, group, first_tokens) is None

    (exact,) = pool.get_new_blocks(1)
    pool._insert_block_hash(second_key, exact, second_tokens)
    hybrid.publish_swa(request.block_hashes, 32, [(group, 1, exact)])
    monkeypatch.setattr(
        "agentinfer.agentcache.mori.hiradix.make_block_hash_with_group_id",
        lambda *_: pytest.fail("single SWA identity rebuilt its hash"),
    )
    assert hybrid.visible_identity(0, exact, second_key)
    assert pool.get_exact_cached_block(second, group, first_tokens) is None


def run_chunked(manager, request):
    request.status = RequestStatus.RUNNING
    for stop in range(8192, request.num_prompt_tokens, 8192):
        process_swa(manager, request, stop)
    process_swa(manager, request, request.num_prompt_tokens)
    manager.remove_skipped_blocks(request.request_id, request.num_computed_tokens)


def test_astra_gate_7_cell_b_chunked_lifecycle():
    manager, connector = hybrid_engine("gemma", capacity=65536, host_pages=106093)
    controller = connector.scheduler_manager
    assert len(manager.hiradix.hybrid.managers) == 6
    requests = [hybrid_request(f"cell-b-{i}", 56000, offset=1 + i * 10000) for i in range(3)]
    elapsed = []
    thresholds = gc.get_threshold()
    collect()
    # Exclude full-heap collections while keeping young-generation collections active.
    gc.set_threshold(*thresholds[:2], 10**9)
    try:
        for request in requests:
            started = perf_counter_ns()
            run_chunked(manager, request)
            request.status = RequestStatus.FINISHED_LENGTH_CAPPED
            manager.finish_hybrid(request)
            manager.free(request)
            drain_writes(controller)
            elapsed.append((perf_counter_ns() - started) / 1e6)
            assert not controller._hybrid_jobs
            assert manager.hiradix.hybrid.probe(request.block_hashes, request.num_prompt_tokens).T == 56000
    finally:
        gc.set_threshold(*thresholds)
    total = sum(elapsed)
    print(f"Gate 7 Cell B lifecycle: total {total:.3f} ms, requests " + ", ".join(f"{ms:.3f} ms" for ms in elapsed))
    assert total < 1000
    assert max(elapsed) < 330


def test_astra_gate_7_cell_b_full_scheduler(monkeypatch):
    manager, connector = hybrid_engine("gemma", capacity=49152, host_pages=106093)
    owner = configure_owner(manager, connector, budget=21)
    tree, controller = owner.tree_cache, connector.scheduler_manager
    hybrid, pool = tree.hybrid, manager.block_pool
    index, host = hybrid.indexes
    assert (pool.num_gpu_blocks - 1, host.pool.num_gpu_blocks - 1) == (49152, 106093)
    policy = tree.v8.v9
    assert isinstance(policy, NativeV9)

    prompt = 56000
    for i in range(5):
        runner = hybrid_request(f"runner-{i}", prompt, offset=100001 + i * 10000, output=128)
        run_chunked(manager, runner)
        owner.running.append(runner)
        owner.requests[runner.request_id] = runner
        if i < 4:
            drain_writes(controller)
    ticket = announce(controller).store_event
    assert any(isinstance(job, SWAWriteback) for job, _ in controller._hybrid_tickets[ticket][0])
    pool.evict_blocks(index.ready.copy())

    warm_blocks = set()
    warm, warm_lengths = [], []
    acting = []
    for i in range(8):
        offset = 1 + i * 10000
        warm_pages = 3000 if i == 0 else 192
        source = hybrid_request(f"warm-source-{i}", warm_pages * 16, offset=offset)
        ref = bind_program(tree, source, source.request_id)
        bound = gate_6_seed(hybrid, source, 0, swa_band_entries(hybrid, warm_pages))
        warm_blocks.update(block.block_id for block in bound.values())
        hybrid.claim(ref, hybrid.lookup(source).path[-1], warm_pages)
        acting.append(ref)
        warm.append(hybrid_request(f"warm-{i}", prompt, offset=offset))
        warm_lengths.append(warm_pages * 16)

    # The pinned tail prevents reclaiming this Full path even though its interior
    # contributes enough free slots for the scheduler's capacity check.
    hit = hybrid.waiter_hot(warm[0], hybrid.lookup(warm[0]))
    decode_pages = len(owner.running) * len(hybrid.managers)
    reclaim_pages = owner._hybrid_outstanding(warm[0]) - len(hit) + decode_pages
    blocked_pages = len(index.unused) - reclaim_pages
    blocked = hybrid_request("pinned-tail", blocked_pages * 16, offset=200001)
    held = gate_6_seed(hybrid, blocked, 0, ((0, pos) for pos in range(blocked_pages)), free=False)
    pool.free_blocks(list(held.values())[:-1])
    filler = hybrid_request("admission-reclaim", reclaim_pages * 16, offset=300001)
    reclaimable = gate_6_seed(hybrid, filler, 0, ((0, pos) for pos in range(reclaim_pages)))
    pool.get_new_blocks(len(index.unused))

    cold = [hybrid_request(f"cold-{i}", prompt, offset=400001 + i * 10000) for i in range(5)]
    for request in (*warm, *cold):
        enqueue_hybrid_waiter(owner, request)
    assert [hybrid.lookup(request).L for request in warm] == warm_lengths
    assert all(hybrid.lookup(request).T == 0 for request in cold)
    assert not index.unused and len(owner.running) == 5 and len(owner.waiting) == 13

    runners = tuple(owner.running)
    decode = {r.request_id: 1 for r in runners}
    for runner in runners:
        append_swa_tokens(runner, 1)
    collect()
    for ref in acting:
        tree.v8.changed(
            ref, SimpleNamespace(acting_since=monotonic(), native_acting=True, hold_s=100.0, turns_observed=2)
        )
    assert hybrid.acting_hot_slots(tree.v8) == frozenset(warm_blocks)
    started = perf_counter_ns()
    admitted = owner.schedule()
    admission_ms = (perf_counter_ns() - started) / 1e6
    assert decode.items() <= admitted.num_scheduled_tokens.items()
    child = warm[0]
    assert set(admitted.num_scheduled_tokens) == {*decode, child.request_id}
    assert child in owner.running

    owner.running.remove(child)
    owner._inflight_prefills.discard(child)
    manager.free(child)
    replacement = hybrid_request("warm-replacement", prompt, offset=10001)
    enqueue_hybrid_waiter(owner, replacement)
    remaining = [block for block in reclaimable.values() if block.block_id in index.ready]
    pool.touch(remaining)
    pool.get_new_blocks(len(index.unused))
    assert not index.unused and len(owner.running) == 5 and len(owner.waiting) == 13
    assert ticket in controller._hybrid_tickets
    assert hybrid.acting_hot_slots(tree.v8) == frozenset(warm_blocks)

    attempts = []
    plan_eviction = hybrid.plan_eviction

    def observe(tier, count, **kwargs):
        plan = plan_eviction(tier, count, **kwargs)
        if tier == 0 and kwargs.get("policy") is policy:
            assert kwargs["protected"] >= warm_blocks
            attempts.append(plan)
        return plan

    monkeypatch.setattr(hybrid, "plan_eviction", observe)

    def decode_step():
        for runner in runners:
            runner.num_in_flight_tokens = 0
            append_swa_tokens(runner, 1)
        started = perf_counter_ns()
        output = owner.schedule()
        return output, (perf_counter_ns() - started) / 1e6

    output, _ = decode_step()
    assert output.num_scheduled_tokens == decode and hybrid.admission_miss is not None
    assert attempts and all(plan is None for plan in attempts)
    elapsed = []
    for _ in range(3):
        previous, frontier_epoch = hybrid.pin_epoch, hybrid.frontier_expand_epoch
        probe = held[0, 0]
        pool.touch([probe])
        pool.free_blocks([probe])
        assert hybrid.pin_epoch > previous
        assert hybrid.frontier_expand_epoch == frontier_epoch
        previous = len(attempts)
        output, ms = decode_step()
        elapsed.append(ms)
        assert output.num_scheduled_tokens == decode and len(owner.waiting) == 13
        assert len(attempts) == previous
        assert ticket in controller._hybrid_tickets
    previous, frontier_epoch = len(attempts), hybrid.frontier_expand_epoch
    pool.free_blocks([held[0, blocked_pages - 1]])
    assert hybrid.frontier_expand_epoch > frontier_epoch
    output, _ = decode_step()
    assert decode.items() <= output.num_scheduled_tokens.items()
    assert len(attempts) > previous
    print(
        f"Gate 7 Cell B scheduler: admission {admission_ms:.3f} ms, decode-only "
        + ", ".join(f"{ms:.3f} ms" for ms in elapsed)
        + f" ({len(attempts)} protected quotes)"
    )
    assert admission_ms < 200
    assert max(elapsed) < 1


@pytest.mark.parametrize("restored", [False, True], ids=["local-prefill", "host-restore"])
def test_astra_gate_8_prompt_tip_survives_long_swa_decode(restored):
    manager, connector = hybrid_engine("gemma", host_pages=4096)
    owner = configure_owner(manager, connector)
    tree, controller = owner.tree_cache, connector.scheduler_manager
    hybrid, gpu = tree.hybrid, manager.block_pool
    stride = tree.page_size
    pages, output = 256, 1797
    prompt = pages * stride
    endpoint = (prompt + output) // stride * stride
    assert endpoint == 368 * stride
    source = hybrid_request("turn-1", prompt, output=output)
    entries = swa_band_entries(hybrid, pages)
    bands = {(g, pos) for g, pos in entries if g in hybrid.windows}
    if restored:
        gate_6_seed(hybrid, source, 1, entries)
        # A restore attaches the live window. Keep the earlier GPU divergence margin from the prior prefill.
        margin = [(g, pos) for g, pos in entries if g in hybrid.windows and pos < pages - hybrid.windows[g]]
        gate_6_seed(hybrid, source, 0, margin)
        append_swa_tokens(source, 1)
    ref = bind_program(tree, source, "agent")
    if restored:
        assert manager.allocate_slots(source, 0, num_external_computed_tokens=prompt) is not None
        source.num_computed_tokens = prompt
        source.status = RequestStatus.WAITING_FOR_REMOTE_KVS
        announce(controller)
        owner.requests[source.request_id] = source
        owner._update_from_kv_xfer_finished(KVConnectorOutput(finished_recving={source.request_id}))
        owner._update_waiting_for_remote_kv(source)
    else:
        source.status = RequestStatus.RUNNING
        process_swa(manager, source, prompt - stride)
        assert ref not in hybrid.prompt_tips
        process_swa(manager, source, prompt)
    source.status = RequestStatus.RUNNING
    prompt_tip = hybrid.prompt_tips[ref]
    assert prompt_tip.units == pages
    assert manager._swa_milestones[source.request_id] & 4
    drain_writes(controller)

    append_swa_tokens(source, output - source.num_output_tokens)
    for stop in range(prompt + 256, source.num_tokens, 256):
        process_swa(manager, source, stop)
    process_swa(manager, source, source.num_tokens)
    source.status = RequestStatus.FINISHED_LENGTH_CAPPED
    manager.finish_hybrid(source)
    manager.free(source)
    drain_writes(controller)
    assert hybrid.prompt_tips[ref] is prompt_tip and prompt_tip.units == pages
    assert hybrid.tips[ref].units == endpoint // stride

    def band_slots(tier):
        return {
            block.block_id
            for binding in ((prompt_tip.edge, group, pos) for group, pos in bands)
            for block in hybrid.copies(tier, binding)
        }

    def expired_slots(tier):
        search = _HybridEvictionSearch(hybrid, tier, frozenset(), frozenset(), None)
        return {block.block_id for block in search.expired_swa()}

    tree.v8.changed(ref, SimpleNamespace(acting_since=monotonic(), native_acting=True, hold_s=100.0, turns_observed=2))
    protected = tuple(band_slots(tier) for tier in (0, 1))
    assert all(len(slots) == len(bands) for slots in protected)
    assert protected[0] <= hybrid.acting_hot_slots(tree.v8)
    timings = []
    for tier, index in enumerate(hybrid.indexes):
        scratch = index.pool.get_new_blocks(hybrid.free_uncached(tier))
        assert protected[tier].isdisjoint(expired_slots(tier))
        started = perf_counter_ns()
        plan = hybrid.plan_eviction(tier, 200)
        timings.append((perf_counter_ns() - started) / 1e6)
        assert plan is not None and protected[tier].isdisjoint(plan.allocation)
        assert all(protected[tier].isdisjoint(bundle.local) for bundle in plan.bundles)
        index.pool.free_blocks(scratch)

    turn = hybrid_request("turn-2", prompt + 128 * stride, offset=10000)
    turn.block_hashes[:pages] = source.block_hashes[:pages]
    turn._mori_program_ref = ref
    assert (offer := manager.hybrid_offer(turn)).local == offer.total == prompt
    group, pos = next(iter(hybrid.windows)), pages - 1
    (device,) = hybrid.copies(0, (prompt_tip.edge, group, pos))
    gpu.evict_blocks({device.block_id})
    assert (offer := manager.hybrid_offer(turn)).local < offer.total == prompt
    assert offer.mixed[group][pos].pool is tree.host.pool

    if restored:
        hybrid.forget_program(ref)
        assert ref not in hybrid.prompt_tips and ref not in hybrid.tips
    else:
        turn.status = RequestStatus.RUNNING
        process_swa(manager, turn, prompt)
        assert hybrid.prompt_tips[ref] is prompt_tip
        process_swa(manager, turn, turn.num_prompt_tokens)
        assert hybrid.prompt_tips[ref].units == turn.num_prompt_tokens // stride
        manager.free(turn)
        drain_writes(controller)
    assert prompt_tip not in prompt_tip.edge.owners
    for tier in (0, 1):
        expired = {binding[1:] for bid in expired_slots(tier) for binding in hybrid.slots[tier][bid]}
        assert bands - {(group, pos)} <= expired
    print(
        f"Gate 8a {'restored' if restored else 'local'}: GPU quote {timings[0]:.3f} ms, Host quote {timings[1]:.3f} ms"
    )


def test_astra_gate_8_rejects_warm_waiters_before_native_lookup(monkeypatch):
    manager, connector = hybrid_engine("gemma", capacity=49152, host_pages=106093)
    owner = configure_owner(manager, connector)
    tree, controller = owner.tree_cache, connector.scheduler_manager
    hybrid, pool = tree.hybrid, manager.block_pool
    index, host = hybrid.indexes
    assert (pool.num_gpu_blocks - 1, host.pool.num_gpu_blocks - 1) == (49152, 106093)
    policy = tree.v8.v9
    assert isinstance(policy, NativeV9)

    pages, output = 3500, 1
    policy.physical.page_bytes = connector.slot_bytes
    for i in range(8):
        runner = hybrid_request(f"runner-{i}", pages * 16, offset=100001 + i * 10000, output=128)
        run_chunked(manager, runner)
        # Start mid-decode with a partially filled block attached.
        append_swa_tokens(runner, 1)
        process_swa(manager, runner, runner.num_tokens)
        owner.running.append(runner)
        owner.requests[runner.request_id] = runner
        drain_writes(controller)
    pool.evict_blocks(index.ready.copy())
    entries = swa_band_entries(hybrid, pages)
    waiters = []
    for i in range(9):
        waiter = hybrid_request(f"warm-{i}", pages * 16 + 1, offset=1 + i * 10000, output=output)
        gate_6_seed(hybrid, waiter, 1, entries)
        assert hybrid.lookup(waiter).T == pages * 16
        enqueue_hybrid_waiter(owner, waiter)
        waiters.append(waiter)

    history = hybrid_request("priced-history", 8000 * 16, offset=200001)
    for tier in (0, 1):
        gate_6_seed(hybrid, history, tier, ((0, pos) for pos in range(8000)))
    gate_6_tip(hybrid, history)
    changes = [
        gate_6_seed(hybrid, hybrid_request(f"tick-{i}", 16, offset=300001 + i), 0, [(0, 0)])[0, 0] for i in range(3)
    ]
    pool.get_new_blocks(len(index.unused))
    native_calls, rejected_quotes, elapsed = [], [], []
    native = KVCacheManager.get_computed_blocks
    plan_eviction = hybrid.plan_eviction

    def observe_native(self, request):
        native_calls.append(request.request_id)
        return native(self, request)

    def observe_quote(tier, count, **kwargs):
        plan = plan_eviction(tier, count, **kwargs)
        if tier == 0 and kwargs.get("max_price") is not None:
            assert count == demand
            assert plan is None
            rejected_quotes.append(count)
        return plan

    monkeypatch.setattr(KVCacheManager, "get_computed_blocks", observe_native)
    monkeypatch.setattr(hybrid, "plan_eviction", observe_quote)
    expected = {r.request_id: 1 for r in owner.running}
    demand = owner._hybrid_outstanding(waiters[0])
    credit = policy.physical.admission_gain(output, policy.remaining(owner.running[0]), len(expected))
    assert hybrid.plan_eviction(0, demand, policy=policy).price > credit
    collect()
    for block in changes:
        revision = hybrid.revision
        pool.evict_blocks({block.block_id})
        pool.get_new_blocks(1)
        assert hybrid.revision > revision
        assert not hybrid.free_uncached(0)
        for runner in owner.running:
            runner.num_in_flight_tokens = 0
            append_swa_tokens(runner, 1)
        started = perf_counter_ns()
        step = owner.schedule()
        elapsed.append((perf_counter_ns() - started) / 1e6)
        assert step.num_scheduled_tokens == expected and list(owner.waiting) == waiters
    print(
        "Gate 8b warm decode: "
        + ", ".join(f"{ms:.3f} ms" for ms in elapsed)
        + f" ({len(rejected_quotes)} rejected quotes, {len(native_calls)} native lookups)"
    )
    assert not native_calls
    assert 1 <= len(rejected_quotes) <= len(changes) * len(waiters)
    assert max(elapsed) < 5


def test_astra_gate_8_rejects_cold_prefill_at_full_sequence_price(monkeypatch):
    budget = 8192
    manager, connector = hybrid_engine("gemma", capacity=16000, host_pages=6000)
    owner = configure_owner(manager, connector, budget=budget)
    hybrid = owner.tree_cache.hybrid
    policy = owner.tree_cache.v8.v9
    runner = hybrid_request("runner", 17, offset=10001, output=9)
    start_hybrid_resident(owner, runner, runner.num_prompt_tokens)
    append_swa_tokens(runner, 1)
    waiter = hybrid_request("cold", 56000, offset=20001, output=8)
    enqueue_hybrid_waiter(owner, waiter)
    assert hybrid.lookup(waiter).T == 0
    history = hybrid_request("priced-history", 5000 * 16, offset=30001)
    for tier in (0, 1):
        gate_6_seed(hybrid, history, tier, ((0, pos) for pos in range(5000)))
    gate_6_tip(hybrid, history)
    pool = manager.block_pool
    pool.get_new_blocks(hybrid.free_uncached(0) - 1200)

    demand = owner._hybrid_outstanding(waiter)
    credit = policy.physical.admission_gain(policy.remaining(waiter), policy.remaining(runner), 1)
    chunk = manager.coordinator.get_num_blocks_to_allocate(
        request_id=waiter.request_id,
        num_tokens=budget - 1,
        new_computed_blocks=manager.empty_kv_cache_blocks.blocks,
        num_encoder_tokens=0,
        total_computed_tokens=0,
        num_local_computed_tokens=0,
        num_tokens_main_model=budget - 1,
        prefill_end=waiter.num_prompt_tokens,
    )
    unused = hybrid.free_uncached(0)
    assert 0 < unused < chunk < demand
    chunk_plan = hybrid.plan_eviction(0, chunk, policy=policy)
    undercounted = hybrid.plan_eviction(0, demand - unused, policy=policy)
    full = hybrid.plan_eviction(0, demand, policy=policy)
    assert chunk_plan.price < credit and undercounted.price < credit <= full.price

    monkeypatch.setattr(manager, "hybrid_offer", lambda _: pytest.fail("rejected waiter reached native validation"))
    started = perf_counter_ns()
    step = owner.schedule()
    elapsed = (perf_counter_ns() - started) / 1e6
    assert step.num_scheduled_tokens == {runner.request_id: 1}
    assert list(owner.waiting) == [waiter]
    print(f"Gate 8b cold decode: {elapsed:.3f} ms")


def test_astra_gate_8_unbacked_single_tip_dead_swa_cliff(monkeypatch):
    pages = 6000
    manager, connector = hybrid_engine("gemma", capacity=1, host_pages=pages)
    policy = configure_owner(manager, connector).tree_cache.v8.v9
    hybrid = manager.hiradix.hybrid
    request = hybrid_request("unbacked", pages * 16)
    bound = gate_6_seed(hybrid, request, 1, ((0, pos) for pos in range(pages)))
    gate_6_tip(hybrid, request)
    (edge,) = hybrid.root.children.values()
    (tip,) = edge.owners
    assert not hybrid.free_uncached(1) and not hybrid.ready[0]
    assert hybrid._swa_executable(edge, tip.units, {}, {}) == 0
    monkeypatch.setattr(hybrid, "_swa_cliff", lambda *a, **kw: pytest.fail("rated a dead SWA cliff"))
    assert hybrid.plan_eviction(1, 1, policy=policy).allocation == (bound[0, pages - 1].block_id,)
    collect()
    started = perf_counter_ns()
    plan = hybrid.plan_eviction(1, 3500, policy=policy)
    elapsed = (perf_counter_ns() - started) / 1e6
    expected = tuple(bound[0, pos].block_id for pos in range(pages - 1, pages - 3501, -1))
    assert plan is not None and plan.allocation == expected and plan.price == 0.0
    print(f"Gate 8c unbacked dead cliff: {elapsed:.3f} ms")
    assert elapsed < 60
    hybrid.prepare(plan)
    host = plan.pool
    assert tuple(block.block_id for block in host.get_new_blocks(3500)) == expected


@pytest.mark.parametrize("kind", ["gemma", "qwen"])
def test_clean_joint_stage_b_gate_9a_randomized_parity(kind):
    check_randomized_eviction(kind, range(12), extended=True)


def test_clean_joint_stage_b_gate_9b_host_anti_inversion_and_swa_retained(monkeypatch):
    manager, connector = hybrid_engine("gemma", capacity=32, host_pages=32, window=2)
    hybrid = configure_owner(manager, connector).tree_cache.hybrid
    host = hybrid.indexes[1]
    paths = [hybrid_request(f"host-{i}", 4 * 16 + 1, offset=1 + i * 100) for i in range(6)]
    slots = []
    for i, request in enumerate(paths):
        tail = 3 if i in (2, 4, 5) else 0
        entries = [(0, tail)]
        if i == 2:
            entries.append((1, 0))
        slots.append(gate_6_seed(hybrid, request, 1, entries))
        if i in (1, 2, 4, 5):
            gate_6_seed(hybrid, request, 0, [(0, tail)], free=i != 2)
        if i >= 2:
            gate_6_tip(hybrid, request)
        hybrid.insert(request.block_hashes, 4)[-1].accessed = i
    host.pool.get_new_blocks(len(host.unused))
    plan = hybrid.plan_eviction(1, 7)
    expected = [
        slots[0][0, 0],
        slots[1][0, 0],
        slots[2][1, 0],
        slots[2][0, 3],
        slots[5][0, 3],
        slots[4][0, 3],
        slots[3][0, 0],
    ]
    assert plan.allocation == tuple(block.block_id for block in expected)
    for cap, count in ((1, 2), (2, 3), (3, 6)):
        capped = hybrid.plan_eviction(1, count, max_priority=cap)
        assert capped.allocation == tuple(block.block_id for block in expected[:count])
        assert hybrid.plan_eviction(1, count + 1, max_priority=cap) is None

    manager, connector = hybrid_engine("qwen", capacity=24, host_pages=24)
    hybrid = configure_owner(manager, connector).tree_cache.hybrid
    active = hybrid_request("active-mamba", 2 * 784 + 1)
    dead = hybrid_request("dead-mamba", 2 * 784 + 1, offset=1000)
    entries = [(0, 0), (0, 1), *((g, 1) for g in hybrid.sparse_groups)]
    gate_6_seed(hybrid, active, 0, entries, checkpoint=2)
    active_host = gate_6_seed(hybrid, active, 1, entries, checkpoint=2)
    (active_checkpoint,) = hybrid.checkpoints
    ref = bind_program(hybrid.tree, active, active.request_id)
    hybrid._add_tip(HybridTip(active_checkpoint.edge, active_checkpoint.units, ref))
    dead_host = gate_6_seed(hybrid, dead, 1, entries, checkpoint=2)
    host = hybrid.indexes[1]
    host.pool.get_new_blocks(len(host.unused))
    plan = hybrid.plan_eviction(1, 1)
    assert plan.allocation[0] in {block.block_id for block in dead_host.values()}
    hybrid.prepare(plan)
    host.pool.get_new_blocks(1)
    assert not active_checkpoint.dirty_host and not active_checkpoint.orphaned
    assert all(host.valid_binding(block.block_id) for block in active_host.values())

    for outcome in ("success", "invalidated", "reset", "in-flight reset", "rejected"):
        check_swa_writeback_retention(monkeypatch, outcome)


def check_swa_writeback_retention(monkeypatch, outcome):
    manager, connector = hybrid_engine("gemma", capacity=8, host_pages=3, window=2)
    hybrid, controller = manager.hiradix.hybrid, connector.scheduler_manager
    request = hybrid_request("extend", 2 * 16 + 1)
    gpu_blocks = gate_6_seed(hybrid, request, 0, [(0, 0), (0, 1)])
    retained = gate_6_seed(hybrid, request, 1, [(0, 0)])[0, 0]
    other = hybrid_request("host-victim", 2 * 16 + 1, offset=1000)
    gate_6_seed(hybrid, other, 1, [(0, 0), (0, 1)])
    host = hybrid.indexes[1]
    assert not host.unused and retained.ref_cnt == gpu_blocks[0, 1].ref_cnt == 0
    plan_eviction, observed = hybrid.plan_eviction, []

    def quote(tier, count, **kwargs):
        assert tier == 1 and count == 1
        assert kwargs["max_priority"] == 3
        assert retained.ref_cnt == gpu_blocks[0, 1].ref_cnt == 1
        plan = plan_eviction(tier, count, **kwargs)
        assert plan is not None and all(retained.block_id not in bundle.local for bundle in plan.bundles)
        observed.append(plan)
        return None if outcome == "rejected" else plan

    with monkeypatch.context() as patch:
        patch.setattr(hybrid, "plan_eviction", quote)
        controller.queue_swa_writeback(request, 2 * 16, [(g, p, b) for (g, p), b in gpu_blocks.items()])
    assert len(observed) == 1
    if outcome == "rejected":
        assert not controller.hybrid_pending() and host.valid_binding(retained.block_id)
    else:
        (job,) = controller._hybrid_writes
        assert job.retained == [retained] and retained.ref_cnt == 1
        if outcome == "reset":
            assert controller.reset()
        elif outcome == "in-flight reset":
            ticket = announce(controller).store_event
            assert not controller.reset() and retained.ref_cnt == 1
            ack(controller, ticket)
        else:
            if outcome == "invalidated":
                host.pool.evict_blocks({retained.block_id})
                assert retained.block_id in host.invalid
            drain_writes(controller)
        assert job.failed == (outcome != "success")
        assert (job.destination[0].block_hash is not None) == (outcome == "success")
        assert not controller.hybrid_pending() and not controller._hybrid_pending_keys
    assert retained.ref_cnt == gpu_blocks[0, 1].ref_cnt == 0


def test_clean_joint_stage_b_gate_9c_cell_b_cpu_latency(monkeypatch):
    manager, connector = hybrid_engine("gemma", capacity=49151, host_pages=106093)
    owner = configure_owner(manager, connector)
    tree, controller = owner.tree_cache, connector.scheduler_manager
    hybrid, pool, policy = tree.hybrid, manager.block_pool, tree.v8.v9
    index, host = hybrid.indexes
    pages, runner_pages, size = 3500, 3400, tree.page_size
    assert (len(hybrid.managers), pool.num_gpu_blocks - 1, host.pool.num_gpu_blocks - 1) == (6, 49151, 106093)
    for i in range(10):
        runner = hybrid_request(f"gate-9-runner-{i}", runner_pages * size, offset=1 + i * 10000, output=128)
        bind_program(tree, runner, runner.request_id)
        run_chunked(manager, runner)
        append_swa_tokens(runner, 1)
        process_swa(manager, runner, runner.num_tokens)
        owner.running.append(runner)
        owner.requests[runner.request_id] = runner
        drain_writes(controller)
    pool.evict_blocks(index.ready.copy())
    assert len(index.unused) >= 10 * (140 + sum(hybrid.bands.values())) + 3501 + 112 + 160

    waiters = []
    local_pages = 140
    prefix = swa_band_entries(hybrid, local_pages)
    host_entries = swa_band_entries(hybrid, pages)
    for i in range(10):
        waiter = hybrid_request(f"gate-9-waiter-{i}", pages * size + 1, offset=100001 + i * 10000, output=1)
        if i % 2:
            # Two waiters use the same cached system prefix and have distinct Host continuations.
            waiter.block_hashes[:local_pages] = waiters[-1].block_hashes[:local_pages]
            gate_6_seed(hybrid, waiter, 1, (entry for entry in host_entries if entry[1] >= local_pages))
        else:
            backed = sorted(host_entries + [entry for entry in prefix if entry[0]], key=lambda e: e[1])
            gate_6_seed(hybrid, waiter, 1, backed)
            local = gate_6_seed(hybrid, waiter, 0, prefix)
            tail = local[0, local_pages - 1]
            pool.touch([tail])
            pool.free_blocks([tail])
        ref = bind_program(tree, waiter, waiter.request_id)
        match = hybrid.lookup(waiter)
        assert (match.L, match.T) == (local_pages * size, pages * size)
        hybrid.claim(ref, match.path[-1], pages * hybrid.stride)
        enqueue_hybrid_waiter(owner, waiter)
        waiters.append(waiter)
    older = []
    for i, length in enumerate((3501, 112, 160)):
        request = hybrid_request(f"gate-9-old-{i}", length * size, offset=200001 + i * 10000)
        old = gate_6_seed(hybrid, request, 0, ((0, p) for p in range(length)))
        pool.touch([old[0, length - 1]])
        pool.free_blocks([old[0, length - 1]])
        older.append(old)

    for i in range(10):
        length = len(host.unused) // (10 - i)
        cold = hybrid_request(f"gate-9-host-{i}", length * size, offset=300001 + i * 10000)
        entries = gate_6_seed(hybrid, cold, 1, ((0, p) for p in range(length)))
        host.pool.touch([entries[0, length - 1]])
        host.pool.free_blocks([entries[0, length - 1]])
    pool.get_new_blocks(len(index.unused) + len(index.unindexed_hashed))
    assert not index.unused and not index.unindexed_hashed and not host.unused and len(host.frontier) == 30
    assert len(owner.running) == len(owner.waiting) == 10

    def timed(action):
        started = perf_counter_ns()
        result = action()
        return result, (perf_counter_ns() - started) / 1e6

    hybrid.sync_waiting_tips((waiter, hybrid.lookup(waiter), True) for waiter in waiters)
    collect()
    device_quotes = [timed(lambda: hybrid.plan_eviction(0, pages, policy=policy, max_price=1.0)) for _ in range(2)]
    host_quote, host_ms = timed(lambda: hybrid.plan_eviction(1, pages, policy=policy))
    hybrid.sync_waiting_tips(())
    unbacked_ids = tuple(older[0][0, pos].block_id for pos in range(pages, 0, -1))
    for plan, _ in device_quotes:
        assert plan is not None and len(plan.bundles) == pages
        assert plan.allocation == unbacked_ids
    assert host_quote is not None and len(host_quote.allocation) == pages
    print(
        f"Gate 9c quotes: HBM cold {device_quotes[0][1]:.3f} ms, HBM repeat {device_quotes[1][1]:.3f} ms, Host {host_ms:.3f} ms"
    )

    # Keep the old unbacked run's interior free while its attached tail
    # prevents a zero-price admission. Repinning the interior must keep the miss.
    tail = older[0][0, pages]
    ((old_edge, _, _),) = hybrid.slots[0][tail.block_id]
    pool.touch([tail])
    assert old_edge not in index.frontier
    quote = hybrid.plan_eviction
    rejected = []

    def observe(tier, count, **kwargs):
        plan = quote(tier, count, **kwargs)
        if tier == 0 and kwargs.get("max_price") is not None:
            assert plan is None or plan.price >= kwargs["max_price"]
            rejected.append(count)
        return plan

    monkeypatch.setattr(hybrid, "plan_eviction", observe)
    expected = {r.request_id: 1 for r in owner.running}

    def decode():
        for runner in owner.running:
            runner.num_in_flight_tokens = 0
            append_swa_tokens(runner, 1)
        step, ms = timed(owner.schedule)
        assert step.num_scheduled_tokens == expected
        assert list(owner.waiting) == waiters
        return ms

    decode()
    assert len(rejected) == 1 and hybrid.admission_miss is not None
    before = len(rejected)
    interior, revised = [], []
    for i in range(8):
        pulse = older[0][0, i]
        pool.touch([pulse])
        pool.free_blocks([pulse])
        interior.append(decode())
    assert len(rejected) == before
    for _ in range(8):
        hybrid.topology_epoch += 1
        before = len(rejected)
        revised.append(decode())
        assert len(rejected) - before == 1
    print("Gate 9c decode interior pin churn (ms): " + ", ".join(f"{ms:.3f}" for ms in interior))
    print("Gate 9c decode revision bumped (ms): " + ", ".join(f"{ms:.3f}" for ms in revised))

    pool.free_blocks([tail])
    collect()
    removed = list(older[0].values())[1:]
    assert len(removed) == pages
    _, remove_ms = timed(lambda: hybrid.remove_batch(0, removed))
    assert all(block.block_id not in hybrid.slots[0] for block in removed)
    print(f"Gate 9c remove_batch unbacked Full: {remove_ms:.3f} ms")
    assert max(ms for _, ms in device_quotes) < 10
    assert host_ms < 10
    assert max(interior) < 2
    assert max(revised) < 15
    assert remove_ms < 20


def test_clean_joint_stage_b_gate_9d_expired_swa_order():
    manager, connector = hybrid_engine("gemma", capacity=32, host_pages=32, window=2)
    hybrid = configure_owner(manager, connector).tree_cache.hybrid
    index = hybrid.indexes[0]
    slots = []
    for i, accessed in enumerate((10, 2, 20, 1)):
        request = hybrid_request(f"expiry-{i}", 8 * 16 + 1, offset=1 + i * 100)
        entries = [(0, 7)]
        if i != 3:
            entries.extend(((2, 0), (1, 2), (1, 0)))
        bound = gate_6_seed(hybrid, request, 0, entries)
        edge = hybrid.insert(request.block_hashes, 8)[-1]
        edge.accessed = accessed
        if i < 2:
            gate_6_tip(hybrid, request)
        elif i == 2:
            hybrid._add_tip(HybridTip(edge, 8, request.request_id))
        slots.append(bound)
    index.pool.get_new_blocks(len(index.unused))
    expired = ((1, 0), (1, 2), (2, 0))
    expected = [slots[2][key] for key in expired] + [slots[3][0, 7], slots[2][0, 7]]
    expected += [slots[i][key] for i in (1, 0) for key in expired]
    search = _HybridEvictionSearch(hybrid, 0, frozenset(), frozenset(), None)
    assert list(search.expired_swa()) == [slots[i][key] for i in (2, 1, 0) for key in expired]
    plan = hybrid.plan_eviction(0, len(expected))
    assert plan.allocation == tuple(block.block_id for block in expected)
    assert not plan.price and all(len(bundle.ids) == 1 for bundle in plan.bundles)


def check_gate_9e_swa_tail_order():
    manager, connector = hybrid_engine("gemma", capacity=1300, host_pages=1300)
    tree = configure_owner(manager, connector).tree_cache
    hybrid, policy = tree.hybrid, tree.v8.v9
    pool = manager.block_pool
    unused = iter(hybrid.indexes[0].unused)
    protected, repins = frozenset((next(unused),)), frozenset((next(unused),))
    quote = hybrid.plan_eviction(0, 3, protected=protected, repins=repins, max_price=0.0, quote_only=True)
    assert quote is not None and quote.price == 0
    assert quote.allocation == quote.bundles == quote.generations == ()
    assert (quote.protected, quote.repins) == (protected, repins)

    pages = 110
    left, right = (
        hybrid_request(name, pages * tree.page_size + 1, offset=offset)
        for name, offset in (("left-tail", 1), ("right-tail", 1000))
    )
    top = [(g, pages - 1) for g in range(6)]
    left_blocks = gate_6_seed(hybrid, left, 0, top[:2])
    right_blocks = gate_6_seed(hybrid, right, 0, top)
    left_blocks.update(gate_6_seed(hybrid, left, 0, top[2:]))
    entries = swa_band_entries(hybrid, pages)
    for request, blocks in ((left, left_blocks), (right, right_blocks)):
        present = [entry for entry in entries if request is left or entry != (4, pages - 9)]
        blocks.update(gate_6_seed(hybrid, request, 0, (entry for entry in present if entry not in top)))
        gate_6_seed(hybrid, request, 1, present)
        gate_6_tip(hybrid, request)
        hybrid.insert(request.block_hashes, pages)[-1].accessed = 10
    gate_6_tip(hybrid, left, units=pages - 20)
    pool.get_new_blocks(len(hybrid.indexes[0].unused))

    def check(count, protected=frozenset(), credit=None):
        reference = BruteHybridEvictionSearch(hybrid, 0, protected, frozenset(), policy)
        search = _HybridEvictionSearch(hybrid, 0, protected, frozenset(), policy)
        expected = reference.run(count, credit)
        assert search.run(count, credit) == expected
        assert (search.selected, search.bundles, search.price) == (
            reference.selected,
            reference.bundles,
            reference.price,
        )
        quote = hybrid.plan_eviction(0, count, protected=protected, policy=policy, max_price=credit, quote_only=True)
        assert (quote is not None) == expected
        if quote is not None:
            assert quote.price == search.price
            assert quote.allocation == quote.bundles == quote.generations == ()
        return search

    tie = check(27)
    assert tie.selected[:12] == [
        block.block_id
        for block in (
            *(left_blocks[key] for key in top[:2]),
            *(right_blocks[key] for key in top),
            *(left_blocks[key] for key in top[2:]),
        )
    ]
    assert check(27, credit=tie.price).selected_count == 27
    assert check(28, credit=tie.price).selected_count == 27
    bid = left_blocks[3, pages - 45].block_id
    protected_search = check(800, frozenset((bid,)))
    assert len(protected_search.selected) == 800 and bid not in protected_search.selected


def test_clean_joint_stage_b_gate_9e_multigroup_swa_tail_batch_and_quote_only(monkeypatch):
    check_gate_9e_swa_tail_order()
    for kind in ("gemma", "qwen"):
        check_randomized_eviction(kind, range(18, 22), extended=True, quotes=True)

    manager, connector = hybrid_engine("gemma", capacity=49151, host_pages=106093)
    owner = configure_owner(manager, connector)
    tree, controller = owner.tree_cache, connector.scheduler_manager
    hybrid, pool, policy = tree.hybrid, manager.block_pool, tree.v8.v9
    index, host = hybrid.indexes
    pages, runner_pages, local_pages, size = 3500, 3400, 140, tree.page_size
    assert (len(hybrid.managers), pool.num_gpu_blocks - 1, host.pool.num_gpu_blocks - 1) == (6, 49151, 106093)
    assert set(hybrid.bands.values()) == {96}
    policy.physical.page_bytes = connector.slot_bytes
    for i in range(10):
        runner = hybrid_request(f"gate-9e-runner-{i}", runner_pages * size, offset=1 + i * 10000, output=128)
        bind_program(tree, runner, runner.request_id)
        run_chunked(manager, runner)
        append_swa_tokens(runner, 1)
        process_swa(manager, runner, runner.num_tokens)
        owner.running.append(runner)
        owner.requests[runner.request_id] = runner
        drain_writes(controller)
    pool.evict_blocks(index.ready.copy())
    assert len(owner.running) == 10
    assert all(
        block.ref_cnt
        for runner in owner.running
        for group in manager.get_blocks(runner.request_id).blocks
        for block in group
        if not block.is_null
    )

    history = hybrid_request("gate-9e-backed-history", (pages + 1) * size, offset=300001)
    history_entries = swa_band_entries(hybrid, pages + 1)
    victims = gate_6_seed(hybrid, history, 0, history_entries)
    gate_6_seed(hybrid, history, 1, history_entries)
    gate_6_tip(hybrid, history)

    waiters, matches = [], []
    prefix = swa_band_entries(hybrid, local_pages)
    host_entries = swa_band_entries(hybrid, pages)
    backed = sorted(host_entries + [entry for entry in prefix if entry[0]], key=lambda entry: entry[1])
    for i in range(10):
        waiter = hybrid_request(f"gate-9e-waiter-{i}", pages * size + 1, offset=100001 + i * 10000, output=1)
        gate_6_seed(hybrid, waiter, 1, backed)
        local = gate_6_seed(hybrid, waiter, 0, prefix)
        tail = local[0, local_pages - 1]
        pool.touch([tail])
        pool.free_blocks([tail])
        ref = bind_program(tree, waiter, waiter.request_id)
        match = hybrid.lookup(waiter)
        assert (match.L, match.T) == (local_pages * size, pages * size)
        hybrid.claim(ref, match.path[-1], pages * hybrid.stride)
        enqueue_hybrid_waiter(owner, waiter)
        waiters.append(waiter)
        matches.append((waiter, match, True))
    assert len({(request_program(waiter), waiter.block_hashes[0]) for waiter in waiters}) == 10
    for i in range(10):
        length = len(host.unused) // (10 - i)
        cold = hybrid_request(f"gate-9e-host-{i}", length * size, offset=400001 + i * 10000)
        tail = gate_6_seed(hybrid, cold, 1, ((0, p) for p in range(length)))[0, length - 1]
        host.pool.touch([tail])
        host.pool.free_blocks([tail])
    pool.get_new_blocks(len(index.unused) + len(index.unindexed_hashed))
    assert not index.unused and not index.unindexed_hashed and not host.unused
    hybrid.sync_waiting_tips(matches)

    def timed(action):
        started = perf_counter_ns()
        result = action()
        return result, (perf_counter_ns() - started) / 1e6

    collect()
    plan, plan_ms = timed(lambda: hybrid.plan_eviction(0, pages, policy=policy, max_price=1.0))
    quote, quote_ms = timed(lambda: hybrid.plan_eviction(0, pages, policy=policy, max_price=1.0, quote_only=True))
    print(f"Gate 9e HBM 3500 victims: plan {plan_ms:.3f} ms, quote-only {quote_ms:.3f} ms")
    assert plan is not None and quote is not None and 0 < plan.price == quote.price < 1.0
    assert quote.allocation == quote.bundles == quote.generations == ()
    expected = [
        bid for pos in range(pages, pages - 96, -1) for bid in sorted(victims[g, pos].block_id for g in range(6))
    ]
    assert plan.allocation[: len(expected)] == tuple(expected) and len(plan.allocation) == pages

    plan_eviction, observed = hybrid.plan_eviction, []

    def observe(tier, count, **kwargs):
        result = plan_eviction(tier, count, **kwargs)
        if tier == 0 and kwargs.get("max_price") is not None:
            assert kwargs["quote_only"]
            assert result is None or result.price >= kwargs["max_price"]
            observed.append(kwargs["repins"])
        return result

    monkeypatch.setattr(hybrid, "plan_eviction", observe)
    tokens = {request.request_id: 1 for request in owner.running}
    elapsed = []
    for _ in range(8):
        hybrid.topology_epoch += 1
        observed.clear()
        for runner in owner.running:
            runner.num_in_flight_tokens = 0
            append_swa_tokens(runner, 1)
        step, ms = timed(owner.schedule)
        elapsed.append(ms)
        assert step.num_scheduled_tokens == tokens and list(owner.waiting) == waiters
        assert len(observed) == 1
    print("Gate 9e decode with 10 distinct waiters (ms/step): " + ", ".join(f"{ms:.3f}" for ms in elapsed))

    host_plan, host_ms = timed(lambda: hybrid.plan_eviction(1, pages, policy=policy))
    print(f"Gate 9e Host 3500 victims: plan {host_ms:.3f} ms")
    assert host_plan is not None and len(host_plan.allocation) == pages
    assert plan_ms < 9
    assert host_ms < 12
    assert quote_ms < 2
    assert max(elapsed) < 7


def test_clean_joint_stage_b_gate_9f_mamba_release_preserves_host_restore():
    # A two-page boundary needs two Full pages and three Mamba states.
    manager, connector = hybrid_engine("qwen", capacity=10, host_pages=20, retention_interval=0)
    tree = configure_owner(manager, connector).tree_cache
    hybrid, controller = tree.hybrid, connector.scheduler_manager
    programs = HiRadixProgramCache(tree)
    boundary = 2 * tree.page_size
    normal = RequestStatus.FINISHED_STOPPED

    def prefill(name, offset, *, program=None):
        request = hybrid_request(name, boundary + 16, offset=offset, output=1)
        ref = bind_program(tree, request, program or name)
        assert finish_checkpoint(manager, request) == boundary
        checkpoint = hybrid.lookup(request).local
        request.status = normal
        manager.free(request)
        assert checkpoint.owners == {ref}
        return request, ref, checkpoint

    prime, owner, cp = prefill("prime", 1)
    (job,) = controller._hybrid_writes
    assert job.checkpoint is cp and cp.storing and cp.dirty_host
    ticket = announce(controller).store_event
    programs.retire_v8(owner)
    assert cp in hybrid.checkpoints and cp.storing and not cp.orphaned
    assert cp.owners == cp.roles == set() and not cp.edge.owners
    ack(controller, ticket)
    drain_writes(controller)
    host_ids = {block.block_id for block in job.destination}
    assert len(host_ids) == 5 and all(hybrid.indexes[1].valid_binding(bid) for bid in host_ids)
    assert not cp.storing and not cp.dirty_host and hybrid.full_is_live(cp, tier=1)
    assert cp.owners == set()

    _, live_owner, live = prefill("live", 1000)
    drain_writes(controller)
    search = _HybridEvictionSearch(hybrid, 1, frozenset(), frozenset(), tree.v8.v9)
    dead_rank = search.rank(next(iter(cp.sparse_deps.values()))[1])
    live_rank = search.rank(next(iter(live.sparse_deps.values()))[1])
    assert dead_rank[0][:3] == (1, 1, 0.0) and dead_rank[1] == 0.0
    assert dead_rank[0] < live_rank[0]
    plan = hybrid.plan_eviction(1, len(hybrid.indexes[1].unused) + 1)
    assert plan.allocation[-1] in host_ids and plan.price == 0.0

    def pressure(round_number):
        program = f"pressure-{round_number}"
        checkpoints = []
        for i in range(2):
            _, ref, checkpoint = prefill(f"{program}-{i}", 2000 + 1000 * (round_number * 2 + i), program=program)
            drain_writes(controller)
            checkpoints.append(checkpoint)
        programs.retire_v8(ref)
        assert all(checkpoint.owners == set() and not checkpoint.dirty_host for checkpoint in checkpoints)
        assert not hybrid.indexes[1].unused
        assert live in hybrid.checkpoints and live.owners == {live_owner} and not live.dirty_host
        return checkpoints

    def restore(branch):
        waiter = hybrid_request(f"warm-{branch}", boundary + 16, offset=7000 + branch * 1000, output=16)
        units = boundary // hybrid.hash_size
        waiter.block_hashes[:units] = prime.block_hashes[:units]
        assert waiter.block_hashes[units] != prime.block_hashes[units]
        ref = bind_program(tree, waiter, owner.program_id)
        offer = manager.hybrid_offer(waiter)
        assert (offer.local, offer.total, offer.prefix.mixed) == (0, boundary, cp)
        assert connector.get_num_new_matched_tokens(waiter, 0) == (boundary, True)
        accessed = cp.edge.accessed
        assert manager.allocate_slots(waiter, 0, hybrid_offer=offer, num_external_computed_tokens=boundary) is not None
        metadata = announce(controller)
        assert set(metadata.load_cpu_blocks) == host_ids and len(metadata.load_gpu_blocks) == len(host_ids)
        assert cp.edge.accessed > accessed
        controller.update_connector_output(KVConnectorOutput(finished_recving={waiter.request_id}))
        waiter.status = RequestStatus.WAITING_FOR_REMOTE_KVS
        waiter.num_computed_tokens = boundary
        manager.cache_blocks(waiter, boundary)
        assert hybrid.lookup(waiter).local is cp and cp.owners == {ref}
        waiter.status = normal
        manager.free(waiter)
        programs.retire_v8(ref)
        assert cp in hybrid.checkpoints and cp.owners == set() and not cp.orphaned

    old_pressure = pressure(0)
    restore(1)
    assert all(checkpoint.edge.accessed < cp.edge.accessed for checkpoint in old_pressure)
    pressure(1)
    assert all(checkpoint.orphaned and checkpoint not in hybrid.checkpoints for checkpoint in old_pressure)
    assert hybrid.full_is_live(cp, tier=1) and not cp.dirty_host
    restore(2)

    manager, connector = hybrid_engine("qwen", capacity=32, host_pages=1, retention_interval=0)
    hybrid = manager.hiradix.hybrid
    connector.scheduler_manager.writeback_bytes = 0
    owner = manager.hiradix.placement.register("last-two")
    first, oldest = qwen_growth_turn(manager, owner, "turn-1", 1, status=normal)
    second, previous = qwen_growth_turn(manager, owner, "turn-2", 2, ancestor=first, status=normal)
    assert hybrid.checkpoints == {oldest, previous}
    third, newest = qwen_growth_turn(manager, owner, "turn-3", 3, ancestor=second, status=normal)
    assert oldest.orphaned and oldest.owners == set() and hybrid.checkpoints == {previous, newest}
    for status in (RequestStatus.FINISHED_ABORTED, RequestStatus.PREEMPTED):
        attempt, temporary = qwen_growth_turn(manager, owner, f"cancel-{status}", 4, ancestor=third)
        assert temporary in hybrid.checkpoints and temporary.owners == {owner}
        attempt.status = status
        manager.free(attempt)
        assert temporary.orphaned and temporary.owners == set() and hybrid.checkpoints == {previous, newest}


def check_host_exclusive_oracle(kind, monkeypatch):
    pages = 12
    for seed in range(8):
        rng = Random(seed)
        manager, connector = hybrid_engine(kind, capacity=240, host_pages=240, window=(3, 3, 4, 4, 5))
        hybrid = configure_owner(manager, connector).tree_cache.hybrid
        gpu, host = hybrid.indexes
        policy = hybrid.tree.v8.v9
        heat = {}
        monkeypatch.setattr(hybrid, "_hit_probability", lambda tip, *_, heat=heat: heat[tip.program])
        for i in range(4):
            request = hybrid_request(f"host-fork-{i}", pages * hybrid.tree.page_size + 1, offset=1 + 1000 * i)
            program = bind_program(hybrid.tree, request, request.request_id)
            heat[program] = rng.choice((0.125, 0.25, 0.5))
            checkpoint = pages if hybrid.mamba else None
            entries = (
                [(0, pos) for pos in range(pages)] + [(g, pages - 1) for g in hybrid.sparse_groups]
                if hybrid.mamba
                else swa_band_entries(hybrid, pages)
            )
            local = gate_6_seed(hybrid, request, 1, entries, checkpoint=checkpoint)
            if i < 3:
                present = [entry for entry in entries if i != 2 or rng.random() < 0.8]
                peer = gate_6_seed(hybrid, request, 0, present, checkpoint=checkpoint)
                # Mix pinned and unpinned peers within both groups and compressed edges.
                gpu.pool.touch([block for (g, pos), block in peer.items() if (pos + g + i + seed // 2) % 4 < 2])
            edge = hybrid.insert(request.block_hashes, pages * hybrid.stride)[-1]
            if not hybrid.mamba:
                hybrid.claim(program, edge, pages * hybrid.stride)
            edge.accessed = rng.randrange(4)
            assert edge.end - edge.start > hybrid.stride and all(block.ref_cnt == 0 for block in local.values())
        host.pool.get_new_blocks(len(host.unused))

        uncapped = _HybridEvictionSearch(hybrid, 1, frozenset(), frozenset(), policy)
        brute = BruteHybridEvictionSearch(hybrid, 1, frozenset(), frozenset(), policy)
        classes = set()
        for bid in sorted(host.ready):
            block = host.pool.blocks[bid]
            (binding,) = hybrid.slots[1][bid]
            priority, sub, backed = brute._placement_priority((binding,))
            classes.add((priority, sub))
            if backed:
                assert uncapped._rank_backed(block, binding)[:5] == brute._rank_backed(block, binding)[:5]
        assert {(3, 0), (3, 1), (4, 0)} <= classes

        for max_priority in (None, 3):
            for count, credit in ((1, None), (rng.randrange(5, 30), 2.5), (len(host.ready), None)):
                for quote_only in (False, True):
                    options = {"max_priority": max_priority, "quote_only": quote_only}
                    reference = BruteHybridEvictionSearch(hybrid, 1, frozenset(), frozenset(), policy, **options)
                    optimized = _HybridEvictionSearch(hybrid, 1, frozenset(), frozenset(), policy, **options)
                    context = kind, seed, count, credit, max_priority, quote_only
                    expected = reference.run(count, credit)
                    assert optimized.run(count, credit) == expected, context
                    assert (optimized.selected_count, optimized.price) == (reference.selected_count, reference.price), (
                        context
                    )
                    assert (optimized.selected, optimized.bundles) == (reference.selected, reference.bundles), context
                    plan = hybrid.plan_eviction(1, count, max_price=credit, **options)
                    assert (plan is not None) == expected, context
                    if plan is not None:
                        assert (plan.allocation, plan.bundles, plan.price) == (
                            tuple(reference.selected),
                            tuple(reference.bundles),
                            reference.price,
                        ), context
                    if max_priority == 3 and count == len(host.ready):
                        assert not expected, context


def check_mamba_host_exclusive_writeback(monkeypatch):
    manager, connector = hybrid_engine("qwen", capacity=64, host_pages=35)
    hybrid = configure_owner(manager, connector).tree_cache.hybrid
    controller = connector.scheduler_manager
    gpu, host = hybrid.indexes
    size = hybrid.tree.page_size
    entries = [(g, 0) for g in range(len(hybrid.managers))]
    slot = entries[-1]
    heat = {}
    monkeypatch.setattr(hybrid, "_hit_probability", lambda tip, *_: heat[tip.program])

    def seed(name, offset, *, host_entries, backed=True, pinned=False, hit=0.5, accessed=0):
        request = hybrid_request(name, size + 1, offset=offset)
        program = bind_program(hybrid.tree, request, name)
        heat[program] = hit
        if backed:
            gate_6_seed(hybrid, request, 0, entries, checkpoint=1, free=not pinned)
        copies = gate_6_seed(hybrid, request, 1, host_entries, checkpoint=1)
        edge = hybrid.insert(request.block_hashes, hybrid.stride)[-1]
        hybrid.claim(program, edge, hybrid.stride)
        edge.accessed = accessed
        return request, edge.sparse_checkpoints[hybrid.stride], copies

    candidates = []
    for i, (pinned, hit, accessed) in enumerate(
        ((True, 0.875, 10), (True, 0.125, 20), (False, 0.75, 5), (False, 0.25, 30))
    ):
        _, cp, copies = seed(
            f"backed-{i}", 1 + i * 1000, host_entries=entries, pinned=pinned, hit=hit, accessed=accessed
        )
        host.pool.touch([block for binding, block in copies.items() if binding != slot])
        candidates.append((cp, copies[slot]))
    _, host_only, exclusive = seed("host-only", 5001, host_entries=entries, backed=False)
    sources = [seed(f"source-{i}", 6001 + i * 1000, host_entries=entries[:-1]) for i in range(5)]
    for _, _, copies in sources:
        host.pool.touch(list(copies.values()))
    assert not host.unused

    for i, (cp, victim) in enumerate(candidates[j] for j in (1, 0, 2, 3)):
        request, source, _ = sources[i]
        assert controller.queue_hybrid_checkpoint(request, source, hybrid.tables(hybrid.lookup(request)))
        (job,) = controller._hybrid_writes
        assert job.checkpoint is source and job.destination == [victim] and len(job.source) == 1
        assert cp.dirty_host and not cp.orphaned
        if i < 3:
            assert not candidates[3][0].dirty_host
        drain_writes(controller)
        assert controller.hybrid_d2h_blocks == i + 1 and not source.dirty_host
        host.pool.touch(job.destination)
        assert not host_only.dirty_host and all(host.valid_binding(block.block_id) for block in exclusive.values())

    request, source, _ = sources[-1]
    ready = host.ready.copy()
    assert hybrid.plan_eviction(1, 1).allocation[0] in {block.block_id for block in exclusive.values()}
    assert not controller.queue_hybrid_checkpoint(request, source, hybrid.tables(hybrid.lookup(request)))
    assert not source.storing and not controller.hybrid_pending() and not hybrid.pending_writeback
    assert host.ready == ready and not host_only.orphaned and not host_only.dirty_host
    assert all(host.valid_binding(block.block_id) for block in exclusive.values())
    assert_hybrid_accounting(gpu)
    assert_hybrid_accounting(host)


def check_mamba_backup_dedup(monkeypatch):
    manager, connector = hybrid_engine("qwen", capacity=32, host_pages=24, retention_interval=0)
    hybrid = configure_owner(manager, connector).tree_cache.hybrid
    controller, pool = connector.scheduler_manager, manager.block_pool
    allowance = controller.writeback_bytes
    controller.writeback_bytes = 0
    request = hybrid_request("decode", hybrid.tree.page_size + 2, output=2 * hybrid.tree.page_size)
    owner = bind_program(hybrid.tree, request, "decode")
    prompt_endpoint = finish_checkpoint(manager, request)
    prompt = hybrid.lookup(request).local
    assert hybrid._repair[owner] == {prompt}
    controller.writeback_bytes = allowance
    request.status = RequestStatus.RUNNING
    endpoint = 2 * prompt_endpoint
    request.append_output_token_ids([1] * (endpoint - request.num_tokens))
    hashes = hybrid_request("decode-keys", endpoint, offset=1000).block_hashes
    request.block_hashes.extend(hashes[len(request.block_hashes) :])
    assert manager.allocate_slots(request, endpoint - prompt_endpoint) is not None
    request.num_computed_tokens = endpoint
    for g in hybrid.sparse_groups:
        block = manager.get_blocks(request.request_id).blocks[g][1]
        key, tokens = hybrid.block_key(request.block_hashes, g, 1)
        pool._insert_block_hash(key, block, tokens)

    with monkeypatch.context() as patch:
        patch.setattr(hybrid, "retry_backups", lambda *_: pytest.fail("running decode retried a Host backup"))
        manager._confirm_hybrid(request, endpoint)
    deepest = hybrid.probe(request.block_hashes, endpoint).local
    assert deepest.covered_tokens == endpoint and deepest.owners == {owner}
    assert hybrid._repair[owner] == {prompt, deepest} and not controller.hybrid_pending()

    request.status = RequestStatus.FINISHED_STOPPED
    manager.finish_hybrid(request)
    (job,) = controller._hybrid_writes
    assert job.checkpoint is deepest and deepest.storing and not prompt.storing
    hybrid.retry_backups(request, controller)
    assert list(controller._hybrid_writes) == [job] and not prompt.storing

    # A storing membership also defers retries when it is absent from the repair set.
    hybrid._repair[owner].remove(deepest)
    assert deepest in hybrid._membership[owner]
    hybrid.retry_backups(request, controller)
    assert list(controller._hybrid_writes) == [job] and not prompt.storing
    drain_writes(controller)
    hybrid.retry_backups(request, controller)
    (job,) = controller._hybrid_writes
    assert job.checkpoint is prompt and prompt.storing and not deepest.storing
    drain_writes(controller)
    assert not controller.hybrid_pending() and not hybrid._repair.get(owner)


def check_mamba_dual_branch_host_overflow():
    """Keep dead HBM-backed prime on Host while evicting dead Host-only pressure first."""
    manager, connector = hybrid_engine("qwen", capacity=12, host_pages=16, retention_interval=0)
    hybrid = configure_owner(manager, connector).tree_cache.hybrid
    controller = connector.scheduler_manager
    gpu, host = hybrid.indexes[0], hybrid.indexes[1]
    prime = hybrid_request("prime", hybrid.tree.page_size + 2)
    bind_program(hybrid.tree, prime, "prime-prog")
    finish_checkpoint(manager, prime)
    drain_writes(controller)
    hybrid.forget_program("prime-prog")
    prefix = hybrid.probe(prime.block_hashes, prime.num_prompt_tokens)
    assert prefix.local is not None and prefix.mixed is not None
    prime_tip = HybridTip(prefix.local.edge, prefix.local.units, None)
    prime_gpu = {b.block_id for b in hybrid.owned_blocks(prime_tip, 0)}
    prime_host = {b.block_id for b in hybrid.owned_blocks(prime_tip, 1)}
    assert prime_gpu and prime_host
    # Put prime in dead HBM-backed state alongside dead Host-only pressure blocks.
    pressure = hybrid_request("pressure", 2 * hybrid.tree.page_size + 2, offset=5000)
    entries = [(0, 0), (0, 1), *((g, 1) for g in hybrid.sparse_groups)]
    pressure_host = {b.block_id for b in gate_6_seed(hybrid, pressure, 1, entries, checkpoint=2).values()}
    host.pool.get_new_blocks(len(host.unused))
    plan = hybrid.plan_eviction(1, len(pressure_host))
    assert plan is not None
    assert set(plan.allocation) == pressure_host
    assert all(host.valid_binding(bid) for bid in prime_host)
    assert all(gpu.valid_binding(bid) for bid in prime_gpu)
    assert_hybrid_accounting(gpu)
    assert_hybrid_accounting(host)


def test_clean_joint_stage_b_gate_9g_host_exclusive_p3a_p3b_and_mamba_d2h_dedup(monkeypatch):
    for kind in ("gemma", "qwen"):
        check_host_exclusive_oracle(kind, monkeypatch)
    check_mamba_host_exclusive_writeback(monkeypatch)
    check_mamba_backup_dedup(monkeypatch)
    check_mamba_dual_branch_host_overflow()


def test_clean_joint_stage_b_gate_9h_phase2_joint_scheduling_and_cpu(monkeypatch):
    # 1. LogBinnedHazard: outlier immunity, rapid age decay, Lomax tail, instant recovery, rate() parity.
    prog_h = EmpiricalHazard()
    glob_h = EmpiricalHazard(decay=0.99)
    for _ in range(10):
        prog_h.observe(0.5)
        glob_h.observe(0.5)
    prog_h.observe(500.0)
    glob_h.observe(500.0)
    p0 = prog_h.survival_prob(0.0, 1.0, global_hazard=glob_h)
    p4 = prog_h.survival_prob(4.0, 1.0, global_hazard=glob_h)
    ptail = prog_h.survival_prob(600.0, 10.0, global_hazard=glob_h)
    assert p0 > 0.5 and p4 < 0.25 and ptail > 0.0
    prog_h.observe(0.5)
    assert prog_h.survival_prob(0.0, 1.0, global_hazard=glob_h) > p0 - 0.02
    short, long = EmpiricalHazard(), EmpiricalHazard()
    for _ in range(2):
        short.observe(1.0)
        long.observe(100.0)
    assert short.rate(0.0) == pytest.approx(100.0 * long.rate(0.0))

    # 2. Two-zone hard_acting_hot_slots: burst Host-backed stays hard; aged Host-backed drops; unbacked stays hard.
    manager, connector = hybrid_engine("gemma", capacity=128, host_pages=128)
    owner = configure_owner(manager, connector)
    tree = owner.tree_cache
    hybrid, index, policy = tree.hybrid, tree.v8, tree.v8.v9
    for _ in range(10):
        index.factors.global_factors.hazard.observe(0.5)
    now = monotonic()
    index.now = now
    req_b = hybrid_request("backed-act", 160, offset=100)
    ref_b = bind_program(tree, req_b, "prog-backed")
    entries_b = swa_band_entries(hybrid, 10)
    b_gpu = {b.block_id for b in gate_6_seed(hybrid, req_b, 0, entries_b).values()}
    gate_6_seed(hybrid, req_b, 1, entries_b)
    edge_b = hybrid.insert(req_b.block_hashes, 10)[-1]
    hybrid.claim(ref_b, edge_b, 10)
    prog_b = SimpleNamespace(
        acting_since=now - 0.2,
        native_acting=True,
        turns_observed=3,
        hazard=index.factors.global_factors.hazard,
        open_tool_gap=True,
        last_tokens=160,
        hold_s=6.0,
    )
    index.factors.set_program_factors(ref_b, prog_b)
    index.changed(ref_b, prog_b)

    req_u = hybrid_request("unbacked-act", 160, offset=2000)
    ref_u = bind_program(tree, req_u, "prog-unbacked")
    u_gpu = {b.block_id for b in gate_6_seed(hybrid, req_u, 0, entries_b).values()}
    edge_u = hybrid.insert(req_u.block_hashes, 10)[-1]
    hybrid.claim(ref_u, edge_u, 10)
    prog_u = SimpleNamespace(
        acting_since=now - 0.2,
        native_acting=True,
        turns_observed=3,
        hazard=index.factors.global_factors.hazard,
        open_tool_gap=True,
        last_tokens=160,
        hold_s=6.0,
    )
    index.factors.set_program_factors(ref_u, prog_u)
    index.changed(ref_u, prog_u)

    assert b_gpu | u_gpu == hybrid.acting_hot_slots(index)
    assert b_gpu | u_gpu == hybrid.hard_acting_hot_slots(index, policy)
    prog_b.acting_since = now - 0.6
    index.changed(ref_b, prog_b)
    assert b_gpu | u_gpu == hybrid.hard_acting_hot_slots(index, policy)
    prog_b.acting_since = now - 20.0
    index.changed(ref_b, prog_b)
    assert b_gpu | u_gpu == hybrid.acting_hot_slots(index)
    hard_aged = hybrid.hard_acting_hot_slots(index, policy)
    assert hard_aged == u_gpu and b_gpu.isdisjoint(hard_aged)
    prog_u.acting_since = now - 20.0
    index.changed(ref_u, prog_u)
    assert hybrid.hard_acting_hot_slots(index, policy) == frozenset()
    assert b_gpu | u_gpu == hybrid.acting_hot_slots(index)

    # 3. Uncapped Ski-Rental Wait Credit + strictly future wake_at (>= now + 1.0).
    manager3, conn3 = hybrid_engine("gemma", capacity=80, host_pages=80)
    owner3 = configure_owner(manager3, conn3)
    tree3 = owner3.tree_cache
    hy3, pool3, pol3 = tree3.hybrid, manager3.block_pool, tree3.v8.v9
    pol3.physical.page_bytes = conn3.slot_bytes
    for _ in range(10):
        tree3.v8.factors.global_factors.hazard.observe(0.5)
    runner = hybrid_request("run3", 32, offset=100, output=16)
    start_hybrid_resident(owner3, runner, 32)
    append_swa_tokens(runner, 1)
    backed_req = hybrid_request("p3-holder", 80, offset=1000)
    ref3 = bind_program(tree3, backed_req, "p3-prog")
    entries3 = swa_band_entries(hy3, 5)
    gate_6_seed(hy3, backed_req, 0, entries3)
    gate_6_seed(hy3, backed_req, 1, entries3)
    hy3.claim(ref3, hy3.insert(backed_req.block_hashes, 5)[-1], 5)
    prog3 = SimpleNamespace(
        acting_since=monotonic() - 20.0,
        native_acting=True,
        turns_observed=3,
        hazard=tree3.v8.factors.global_factors.hazard,
        open_tool_gap=True,
        last_tokens=80,
        hold_s=6.0,
    )
    tree3.v8.factors.set_program_factors(ref3, prog3)
    tree3.v8.changed(ref3, prog3)
    pool3.get_new_blocks(max(0, len(hy3.indexes[0].unused) - 8))
    cold_w = hybrid_request("cold-turn0", 48, offset=5000, output=1)
    enqueue_hybrid_waiter(owner3, cold_w)
    pol3.state.enqueue(cold_w.request_id, monotonic() - 60.0, None)
    assert cold_w.request_id in owner3.schedule().num_scheduled_tokens

    # Strictly future wake_at even when rejected with stale queued_since; Host-warm local==0 excluded from pending_hot.
    manager3b, conn3b = hybrid_engine("qwen", capacity=120, host_pages=120)
    owner3b = configure_owner(manager3b, conn3b)
    tree3b = owner3b.tree_cache
    hy3b, pool3b, pol3b = tree3b.hybrid, manager3b.block_pool, tree3b.v8.v9
    pol3b.physical.page_bytes = conn3b.slot_bytes
    run3b = hybrid_request("run3b", 784 * 2 + 1, offset=100, output=16)
    start_hybrid_resident(owner3b, run3b, run3b.num_prompt_tokens)
    live_unbacked = hybrid_request("live-p4", 784 * 40 + 1, offset=1000)
    live_ref3b = bind_program(tree3b, live_unbacked, "live-p4-prog")
    live_entries3b = [(0, pos) for pos in range(40)] + [(g, 39) for g in hy3b.sparse_groups]
    gate_6_seed(hy3b, live_unbacked, 0, live_entries3b, checkpoint=40)
    live_edge3b = hy3b.insert(live_unbacked.block_hashes, 40)[-1]
    hy3b.claim(live_ref3b, live_edge3b, 40 * hy3b.stride)
    for _ in range(5):
        tree3b.v8.factors.global_factors.hazard.observe(0.5)
        tree3b.v8.factors.global_factors.hazard.observe(25.0)
    tree3b.v8.factors.global_factors.hazard.observe(600.0, returned=False)
    pool3b.get_new_blocks(max(0, len(hy3b.indexes[0].unused) - 10))
    now3b = monotonic()
    tree3b.v8.now = now3b
    live_prog3b = SimpleNamespace(
        acting_since=now3b - 0.1,
        native_acting=True,
        turns_observed=3,
        hazard=tree3b.v8.factors.global_factors.hazard,
        open_tool_gap=True,
        last_tokens=784 * 40,
        hold_s=6.0,
    )
    tree3b.v8.factors.set_program_factors(live_ref3b, live_prog3b)
    tree3b.v8.changed(live_ref3b, live_prog3b)
    w_aged = hybrid_request("w-aged", 784 * 60 + 1, offset=5000, output=1)
    enqueue_hybrid_waiter(owner3b, w_aged)
    pol3b.state.enqueue(w_aged.request_id, now3b - 60.0, None)
    # Strict dma-capped wait_credit stops aged saturated-GPU waiters from smashing live P4 Mamba even outside burst.
    live_prog3b.acting_since = now3b - 2.0
    tree3b.v8.changed(live_ref3b, live_prog3b)
    w_aged_quote = hybrid_request("w-aged-quote", 784 * 12 + 1, offset=5500, output=1)
    enqueue_hybrid_waiter(owner3b, w_aged_quote)
    pol3b.state.enqueue(w_aged_quote.request_id, now3b - 1.0, None)
    scheduled3b = owner3b.schedule().num_scheduled_tokens
    assert w_aged.request_id not in scheduled3b and w_aged_quote.request_id not in scheduled3b
    if hy3b.admission_miss is not None:
        assert hy3b.admission_miss[2] >= now3b + 1.0 - 0.1
    # Once live-p4 finishes (P1 unowned), dma-capped wait_credit clears it cleanly.
    tree3b.placement._classes.pop(live_ref3b, None)
    hy3b.forget_program(live_ref3b)
    pol3b.state.enqueue(w_aged_quote.request_id, now3b - 120.0, None)
    pol3b.state.revision += 1
    pol3b.invalidate_prices()
    hy3b.admission_miss = None
    assert w_aged_quote.request_id in owner3b.schedule().num_scheduled_tokens

    # 4. Strict _hybrid_waiting_key cache ordering: holds_kv > HBM-hit > Host-warm > Cold (SJF; no aged turn-0 promotion).
    tree3.v8.now = monotonic()
    k_warm = owner3._hybrid_waiting_key(
        hybrid_request("w", 256, offset=8000), HybridPrefix(0, 128, 0), tree3.v8, use_mixed=True, policy=pol3
    )
    k_cold_short = owner3._hybrid_waiting_key(
        hybrid_request("c1", 64, offset=8100), HybridPrefix(0, 0, 0), tree3.v8, use_mixed=False, policy=pol3
    )
    k_cold_long = owner3._hybrid_waiting_key(
        hybrid_request("c2", 256, offset=8200), HybridPrefix(0, 0, 0), tree3.v8, use_mixed=False, policy=pol3
    )
    k_cold_aged = hybrid_request("c3-aged", 512, offset=8250)
    pol3.state.enqueue(k_cold_aged.request_id, tree3.v8.now - 2 * tree3.v8.config.swap_wait_s - 5.0, None)
    k_cold_aged_key = owner3._hybrid_waiting_key(
        k_cold_aged, HybridPrefix(0, 0, 0), tree3.v8, use_mixed=False, policy=pol3
    )
    k_hbm_short = owner3._hybrid_waiting_key(
        hybrid_request("h1", 128, offset=8300), HybridPrefix(64, 64, 64), tree3.v8, use_mixed=False, policy=pol3
    )
    k_hbm_long = owner3._hybrid_waiting_key(
        hybrid_request("h2", 256, offset=8400), HybridPrefix(64, 64, 64), tree3.v8, use_mixed=False, policy=pol3
    )
    assert k_hbm_short < k_hbm_long < k_warm < k_cold_short < k_cold_long < k_cold_aged_key

    # 5. Causal Q90 output reserve drops below static 4096 while policy=None matches prefill_output_reserve.
    long_req = hybrid_request("out", 64, offset=9000, output=4096)
    assert owner._hybrid_output_reserve(long_req, None) == prefill_output_reserve(long_req) == 4096
    owner._hybrid_output_window = deque([250] * 20, maxlen=128)
    owner._hybrid_output_q90 = 250
    assert owner._hybrid_output_reserve(long_req, policy) < 4096

    # 6. Price-gated P4 SWA Host writeback: rejects hot P4, allows stale P4.
    manager6, conn6 = hybrid_engine("gemma", capacity=128, host_pages=100, window=2)
    owner6 = configure_owner(manager6, conn6)
    hy6, ctrl6 = owner6.tree_cache.hybrid, conn6.scheduler_manager
    pol6 = owner6.tree_cache.v8.v9
    pol6.physical.page_bytes = conn6.slot_bytes
    for _ in range(5):
        owner6.tree_cache.v8.factors.global_factors.hazard.observe(0.5)
        owner6.tree_cache.v8.factors.global_factors.hazard.observe(25.0)
    owner6.tree_cache.v8.factors.global_factors.hazard.observe(600.0, returned=False)
    owner6.tree_cache.v8.factors.global_factors.hazard.observe(600.0, returned=False)
    stale_pages = 30
    stale_req = hybrid_request("stale-p4", stale_pages * 16 + 1, offset=100)
    stale_ref = bind_program(owner6.tree_cache, stale_req, "stale-p4")
    entries6 = swa_band_entries(hy6, stale_pages)
    assert len(hy6.indexes[1].unused) >= len(entries6)
    gate_6_seed(hy6, stale_req, 1, entries6)
    hy6.indexes[1].pool.get_new_blocks(len(hy6.indexes[1].unused))
    assert not hy6.indexes[1].unused
    hy6.claim(stale_ref, hy6.insert(stale_req.block_hashes, stale_pages)[-1], stale_pages)
    now6 = monotonic()
    owner6.tree_cache.v8.now = now6
    stale_prog = SimpleNamespace(
        acting_since=now6 - 150.0,
        native_acting=True,
        turns_observed=3,
        hazard=EmpiricalHazard(),
        open_tool_gap=True,
        last_tokens=stale_pages * 16,
        hold_s=6.0,
    )
    stale_prog.hazard.observe(600.0, returned=False)
    stale_prog.hazard.observe(600.0, returned=False)
    owner6.tree_cache.v8.factors.set_program_factors(stale_ref, stale_prog)
    owner6.tree_cache.v8.changed(stale_ref, stale_prog)
    assert hy6.plan_eviction(1, 1, max_priority=3) is None
    src6 = hybrid_request("src6", 30 * 16 + 1, offset=5000)
    gate_6_seed(hy6, src6, 0, [(0, 29)])
    assert ctrl6._host_writeback_plan(src6, 1, 480, 464) is not None
    # Now reset stale program to very hot (age=0.2s, short gaps): writeback should NOT evict hotter P4.
    hot_h = EmpiricalHazard()
    for _ in range(10):
        hot_h.observe(0.5)
    stale_prog.acting_since = now6 - 0.2
    stale_prog.hazard = hot_h
    pol6.state.revision += 1
    owner6.tree_cache.v8.changed(stale_ref, stale_prog)
    pol6.invalidate_prices()
    ctrl6._host_wb_fail_state = None
    assert ctrl6._host_writeback_plan(src6, 1, 480, 464) is None

    # 7. Batched SWA parity + _frontier_run_floor ignores Host-only child + admission_epoch survives decode eviction.
    manager7, conn7 = hybrid_engine("gemma", capacity=32, host_pages=32, window=2)
    hy7 = configure_owner(manager7, conn7).tree_cache.hybrid
    r_parent = hybrid_request("p", 64 + 1, offset=100)
    r_c1 = hybrid_request("c1", 80 + 1, offset=100)
    r_c2 = hybrid_request("c2", 80 + 1, offset=100)
    r_c2.block_hashes[4] = hybrid_request("c2k", 16 + 1, offset=999).block_hashes[0]
    gpu_parent = gate_6_seed(hy7, r_parent, 0, [(0, 0), (0, 1), (0, 2), (0, 3)])
    gate_6_seed(hy7, r_c1, 1, [(0, 4)])
    gate_6_seed(hy7, r_c2, 1, [(0, 4)])
    hy7.indexes[0].pool.get_new_blocks(len(hy7.indexes[0].unused))
    choices = []
    orig_choose = _HybridEvictionSearch.choose

    def count_choose(self):
        choices.append(self.selected_count)
        return orig_choose(self)

    with monkeypatch.context() as patch:
        patch.setattr(_HybridEvictionSearch, "choose", count_choose)
        plan7 = hy7.plan_eviction(0, 3)
    assert plan7 is not None and len(plan7.bundles) == 3 and len(choices) <= 2
    assert set(plan7.allocation) == {gpu_parent[0, 1].block_id, gpu_parent[0, 2].block_id, gpu_parent[0, 3].block_id}
    r_swa = hybrid_request("swa-batch", 32 + 1, offset=2000)
    swa_blocks = gate_6_seed(hy7, r_swa, 0, [(1, 0), (1, 1)])
    hy7.remove_batch(0, swa_blocks.values())
    assert_hybrid_accounting(hy7.indexes[0])
    cold_dec = gate_6_seed(hy7, hybrid_request("dec-cold", 16 + 1, offset=4000), 0, [(0, 0)])
    ep = hy7.admission_epoch
    hy7.set_admission_watch(frozenset(), False)
    hy7.remove_batch(0, cold_dec.values())
    assert hy7.admission_epoch == ep

    # 8. v2.5: edge.accessed > 0 & _split inheritance, Host remove_batch(1,...) keeps admission_epoch,
    #    _batch_unbacked_zero_tail exactness & SWA/Full parity, pending_hot cap=2, and transient_swa headroom.
    edge_p = hy7.insert(r_parent.block_hashes, 4)[-1]
    assert edge_p.accessed > 0
    saved_acc = edge_p.accessed
    split_hashes = list(r_c1.block_hashes)
    split_hashes[2] = hybrid_request("split-k", 16 + 1, offset=7777).block_hashes[0]
    hy7.insert(split_hashes, 3)
    assert edge_p.parent.accessed == saved_acc
    host_cold = gate_6_seed(hy7, hybrid_request("host-cold", 16 + 1, offset=6000), 1, [(0, 0)])
    hy7.set_admission_watch(frozenset(), True)
    ep_host = hy7.admission_epoch
    hy7.remove_batch(1, host_cold.values())
    assert hy7.admission_epoch == ep_host

    # _batch_unbacked_zero_tail exactness against BruteHybridEvictionSearch on dead SWA+Full unbacked tail.
    m8, c8 = hybrid_engine("gemma", capacity=128, host_pages=256, window=3)
    o8 = configure_owner(m8, c8)
    hy8, p8 = o8.tree_cache.hybrid, o8.tree_cache.v8.v9
    r8 = hybrid_request("dead-swa-tail", 16 * 16 + 1, offset=100)
    gate_6_seed(hy8, r8, 1, swa_band_entries(hy8, 16))
    hy8.indexes[1].pool.get_new_blocks(len(hy8.indexes[1].unused))
    for cnt in (1, 7, 18, 60):
        brute8 = BruteHybridEvictionSearch(hy8, 1, frozenset(), frozenset(), p8)
        opt8 = _HybridEvictionSearch(hy8, 1, frozenset(), frozenset(), p8)
        assert opt8.run(cnt) == brute8.run(cnt)
        assert (opt8.selected, opt8.bundles, opt8.price) == (brute8.selected, brute8.bundles, brute8.price)

    # pending_hot caps HBM-hit waiters at 2 and skips Host-warm (local == 0), letting cold admit when slack > 0.
    m9, c9 = hybrid_engine("qwen", capacity=120, host_pages=120)
    o9 = configure_owner(m9, c9)
    t9 = o9.tree_cache
    hy9, pol9 = t9.hybrid, t9.v8.v9
    pol9.physical.page_bytes = c9.slot_bytes
    for i in range(4):
        src9 = hybrid_request(f"warm-src-{i}", 784 * 5 + 1, offset=100 + i * 1000)
        finish_checkpoint(m9, src9)
        drain_writes(c9.scheduler_manager)
        blks9 = {b.block_id for grp in m9.get_blocks(src9.request_id).blocks for b in grp if not b.is_null}
        m9.free(src9)
        hy9.indexes[0].pool.evict_blocks(blks9)
    # Seed 4 Host-warm waiters (local==0) blocked on P4 while 1 cold waiter admits when free room covers cold+1 SWA.
    for i in range(4):
        w9 = hybrid_request(f"warm-w-{i}", 784 * 5 + 1, offset=100 + i * 1000, output=1)
        enqueue_hybrid_waiter(o9, w9)
        pol9.state.enqueue(w9.request_id, monotonic() - 0.1, None)
    r9_live = hybrid_request("live-p4-9", 784 * 50 + 1, offset=20000)
    bind_program(t9, r9_live, "live-p4-9-prog")
    finish_checkpoint(m9, r9_live)
    hy9.indexes[0].pool.get_new_blocks(max(0, len(hy9.indexes[0].unused) - 8))
    cold9 = hybrid_request("cold-w9", 784 * 2 + 1, offset=30000, output=1)
    enqueue_hybrid_waiter(o9, cold9)
    pol9.state.enqueue(cold9.request_id, monotonic() - 10.0, None)
    assert cold9.request_id in o9.schedule().num_scheduled_tokens
    n_pages_r8 = (r8.num_tokens + o8.tree_cache.page_size - 1) // o8.tree_cache.page_size
    hy8_bands = o8.tree_cache.hybrid.bands[1] + 1
    assert (
        o8._hybrid_slots(r8, r8.num_prompt_tokens)
        == min(n_pages_r8, hy8_bands) * len(o8.tree_cache.hybrid.windows) + n_pages_r8
    )

    # 9. v2.6: Gate 7b P5 unbacked interior SWA fast ranking parity & 49K latency,
    #    admission_miss deficit hysteresis (+128 free does not bust) & Host-irrelevant mask,
    #    and _host_writeback_plan P<=3 fail-state caching + max_priority=4 bound.
    m10, c10 = hybrid_engine("gemma", capacity=180, host_pages=32, window=3)
    o10 = configure_owner(m10, c10)
    hy10, pol10 = o10.tree_cache.hybrid, o10.tree_cache.v8.v9
    pol10.physical.page_bytes = c10.slot_bytes
    r10 = hybrid_request("p5-parity", 20 * 16 + 1, offset=100)
    seeded10 = gate_6_seed(hy10, r10, 0, swa_band_entries(hy10, 20))
    pin_ref = bind_program(o10.tree_cache, r10, "p5-parity-prog")
    pin_edge = hy10.insert(r10.block_hashes, 20)[-1]
    hy10.claim(pin_ref, pin_edge, 20)
    m10.block_pool.touch([blk for (_, pos), blk in seeded10.items() if pos == 19])
    hy10.indexes[0].pool.get_new_blocks(len(hy10.indexes[0].unused))
    assert hy10.plan_eviction(0, 4, max_priority=4, policy=pol10) is None
    brute10 = BruteHybridEvictionSearch(hy10, 0, frozenset(), frozenset(), pol10)
    opt10 = _HybridEvictionSearch(hy10, 0, frozenset(), frozenset(), pol10)
    assert opt10.run(12) == brute10.run(12)
    assert (opt10.selected, opt10.bundles, opt10.price) == (brute10.selected, brute10.bundles, brute10.price)

    # Large Gemma P5 interior SWA benchmark: max_priority=4 fails fast (< 2 ms) and full P5 finishes fast (< 150 ms).
    m11, c11 = hybrid_engine("gemma", capacity=49000, host_pages=8, window=64)
    o11 = configure_owner(m11, c11)
    hy11, pol11 = o11.tree_cache.hybrid, o11.tree_cache.v8.v9
    pol11.physical.page_bytes = c11.slot_bytes
    for branch in range(3):
        rb = hybrid_request(f"p5-49k-{branch}", 200 * 16 + 1, offset=1000 + branch * 5000)
        seededb = gate_6_seed(hy11, rb, 0, swa_band_entries(hy11, 200))
        bref = bind_program(o11.tree_cache, rb, f"p5-49k-prog-{branch}")
        bedge = hy11.insert(rb.block_hashes, 200)[-1]
        hy11.claim(bref, bedge, 200)
        m11.block_pool.touch([blk for (_, pos), blk in seededb.items() if pos == 199])
    hy11.indexes[0].pool.get_new_blocks(len(hy11.indexes[0].unused))
    collect()
    t0_ns = perf_counter_ns()
    assert hy11.plan_eviction(0, 16, max_priority=4, policy=pol11) is None
    p4_ms = (perf_counter_ns() - t0_ns) / 1e6
    assert p4_ms < 2.0, f"max_priority=4 took {p4_ms:.2f} ms"
    t1_ns = perf_counter_ns()
    p5_plan = hy11.plan_eviction(0, 64, policy=pol11)
    p5_ms = (perf_counter_ns() - t1_ns) / 1e6
    assert p5_plan is not None and p5_ms < 150.0, f"full P5 took {p5_ms:.2f} ms"

    # admission_miss deficit hysteresis (+128 free blocks does not bust when deficit ~ 220) & Host-irrelevant mask.
    m12, c12 = hybrid_engine("gemma", capacity=800, host_pages=300, window=4)
    o12 = configure_owner(m12, c12)
    hy12, pol12 = o12.tree_cache.hybrid, o12.tree_cache.v8.v9
    run12 = hybrid_request("run12", 16 * 4 + 1, offset=100, output=16)
    start_hybrid_resident(o12, run12, run12.num_prompt_tokens)
    held12 = m12.block_pool.get_new_blocks(max(0, len(hy12.indexes[0].unused) - 150))
    cold12 = hybrid_request("cold12", 16 * 60 + 1, offset=5000, output=16)
    enqueue_hybrid_waiter(o12, cold12)
    now12 = monotonic()
    o12.tree_cache.v8.now = now12
    pol12.state.enqueue(cold12.request_id, now12 - 0.1, None)
    assert cold12.request_id not in o12.schedule().num_scheduled_tokens
    assert hy12.admission_miss is not None and not hy12._miss_watches_host
    # Free 128 GPU blocks (< min_deficit) and allocate Host blocks; admission_miss must skip re-scan.
    m12.block_pool.free_blocks(held12[:128])
    host_pool12 = hy12.indexes[1].pool
    host_tmp12 = host_pool12.get_new_blocks(64)
    host_pool12.free_blocks(host_tmp12[:32])
    key_calls12 = []
    orig_key12 = o12._hybrid_waiting_key

    def spy_key12(*args, **kwargs):
        key_calls12.append(1)
        return orig_key12(*args, **kwargs)

    with monkeypatch.context() as patch12:
        patch12.setattr(o12, "_hybrid_waiting_key", spy_key12)
        assert cold12.request_id not in o12.schedule().num_scheduled_tokens
        assert not key_calls12
    # Free remaining held blocks so slack >= 0; cold12 admits immediately.
    m12.block_pool.free_blocks(held12[128:])
    assert cold12.request_id in o12.schedule().num_scheduled_tokens

    # _host_writeback_plan P<=3 fail-state caching and max_priority=4 bound.
    plan_calls6 = []
    orig_plan6 = hy6.plan_eviction

    def spy_plan6(*args, **kwargs):
        plan_calls6.append(kwargs.get("max_priority"))
        return orig_plan6(*args, **kwargs)

    ctrl6._host_p3_fail_state = None
    ctrl6._host_wb_fail_state = None
    with monkeypatch.context() as patch6:
        patch6.setattr(hy6, "plan_eviction", spy_plan6)
        assert ctrl6._host_writeback_plan(src6, 1, 480, 464) is None
        assert ctrl6._host_writeback_plan(src6, 2, 480, 464) is None
        assert plan_calls6 == [3, 4]
        pol6.price_epoch = (pol6.price_epoch or 0) + 1
        assert ctrl6._host_writeback_plan(src6, 2, 480, 464) is None
    assert plan_calls6 == [3, 4, 4]

    # 10. v2.7 regressions: Mamba seed=324 tier-1 parity + zero duplicates, queue_hybrid_checkpoint Host P3 fail caching
    #     with zero admission_epoch bumps, 3-sparse-dep dedup parity, monotonic rejected_quotes subset pruning,
    #     and quote-gap admission_miss hysteresis across +5 SWA block retirements.
    check_randomized_eviction("qwen", (324,), extended=True, quotes=True)

    # Mamba 3-sparse-dep deduplication parity + queue_hybrid_checkpoint Host P3 caching & zero admission_epoch bump.
    m13, c13 = hybrid_engine("qwen", capacity=120, host_pages=30)
    o13 = configure_owner(m13, c13)
    hy13, ctrl13, pol13 = o13.tree_cache.hybrid, c13.scheduler_manager, o13.tree_cache.v8.v9
    pol13.physical.page_bytes = c13.slot_bytes
    for i in range(3):
        rm = hybrid_request(f"m13-{i}", 784 * 6 + 1, offset=100 + i * 200)
        entries13 = [(0, pos) for pos in range(6)] + [(g, 5) for g in hy13.sparse_groups]
        gate_6_seed(hy13, rm, 0, entries13, checkpoint=6)
        hy13.claim(
            bind_program(o13.tree_cache, rm, f"m13-prog-{i}"), hy13.insert(rm.block_hashes, 6)[-1], 6 * hy13.stride
        )
    # Also seed 3 Host-only P4 checkpoints filling all 30 Host slots (27 ready + 3 unused).
    for i in range(3):
        rh = hybrid_request(f"m13-h-{i}", 784 * 6 + 1, offset=2000 + i * 200)
        entries_h = [(0, pos) for pos in range(6)] + [(g, 5) for g in hy13.sparse_groups]
        gate_6_seed(hy13, rh, 1, entries_h, checkpoint=6)
        hy13.claim(
            bind_program(o13.tree_cache, rh, f"m13-hprog-{i}"), hy13.insert(rh.block_hashes, 6)[-1], 6 * hy13.stride
        )
    assert len(hy13.indexes[0].ready) == 27 and len(hy13.indexes[1].ready) == 27
    # Verify exact Brute parity on unbacked Mamba checkpoints with 3 sparse deps per checkpoint.
    for cnt13 in (1, 2, 3, 5):
        brute13 = BruteHybridEvictionSearch(hy13, 0, frozenset(), frozenset(), pol13, max_priority=4)
        opt13 = _HybridEvictionSearch(hy13, 0, frozenset(), frozenset(), pol13, max_priority=4)
        assert opt13.run(cnt13) == brute13.run(cnt13) and opt13.selected
        assert (opt13.selected, opt13.bundles, opt13.price) == (brute13.selected, brute13.bundles, brute13.price)
    # Build unbacked checkpoint on GPU whose source blocks exceed remaining Host unused (3 < 15) and verify P3 cache + 0 epoch bump.
    hy13.indexes[1].pool.get_new_blocks(len(hy13.indexes[1].unused))
    r_full13 = hybrid_request("m13-retry", 784 * 12 + 1, offset=5000)
    finish_checkpoint(m13, r_full13)
    cp13 = hy13.probe(r_full13.block_hashes, 784 * 12).mixed
    tabs13 = tuple(m13.get_blocks(r_full13.request_id).blocks[g][:12] for g in range(len(hy13.managers)))
    hy_plan_calls = []
    orig_hy_plan = hy13.plan_eviction

    def spy_hy_plan(*args, **kwargs):
        hy_plan_calls.append(args[0])
        return orig_hy_plan(*args, **kwargs)

    ctrl13._host_p3_fail_state = None
    ep_before13 = hy13.admission_epoch
    with monkeypatch.context() as patch13:
        patch13.setattr(hy13, "plan_eviction", spy_hy_plan)
        assert not ctrl13.queue_hybrid_checkpoint(r_full13, cp13, tabs13)
        assert not ctrl13.queue_hybrid_checkpoint(r_full13, cp13, tabs13)
    assert hy_plan_calls == [1]
    assert hy13.admission_epoch == ep_before13

    # Monotonic subset rejected_quotes pruning + quote-gap admission_miss hysteresis across +5 SWA retirements.
    m14, c14 = hybrid_engine("gemma", capacity=800, host_pages=300, window=4)
    o14 = configure_owner(m14, c14)
    hy14, pol14 = o14.tree_cache.hybrid, o14.tree_cache.v8.v9
    pol14.physical.page_bytes = c14.slot_bytes
    for _ in range(5):
        o14.tree_cache.v8.factors.global_factors.hazard.observe(0.5)
        o14.tree_cache.v8.factors.global_factors.hazard.observe(25.0)
    o14.tree_cache.v8.factors.global_factors.hazard.observe(600.0, returned=False)
    run14 = hybrid_request("run14", 16 * 4 + 1, offset=100, output=2)
    start_hybrid_resident(o14, run14, run14.num_prompt_tokens)
    holder14 = hybrid_request("holder14", 16 * 200 + 1, offset=5000)
    ref14 = bind_program(o14.tree_cache, holder14, "holder14-prog")
    gate_6_seed(hy14, holder14, 0, swa_band_entries(hy14, 200))
    hy14.claim(ref14, hy14.insert(holder14.block_hashes, 200)[-1], 200 * hy14.stride)
    now14 = monotonic()
    o14.tree_cache.v8.now = now14
    prog14 = SimpleNamespace(
        acting_since=now14 - 3.0,
        native_acting=True,
        turns_observed=3,
        hazard=o14.tree_cache.v8.factors.global_factors.hazard,
        open_tool_gap=True,
        last_tokens=16 * 200,
        hold_s=6.0,
    )
    o14.tree_cache.v8.factors.set_program_factors(ref14, prog14)
    o14.tree_cache.v8.changed(ref14, prog14)
    held14 = m14.block_pool.get_new_blocks(max(0, len(hy14.indexes[0].unused) - 16))
    # Two waiters: smaller demand hits P4 first; larger waiter shares hot set (E0 <= E1) so second quote is pruned.
    w14_a = hybrid_request("w14-a", 16 * 15 + 1, offset=9000, output=16)
    w14_b = hybrid_request("w14-b", 16 * 25 + 1, offset=9500, output=16)
    enqueue_hybrid_waiter(o14, w14_a)
    enqueue_hybrid_waiter(o14, w14_b)
    pol14.state.enqueue(w14_a.request_id, now14, None)
    pol14.state.enqueue(w14_b.request_id, now14, None)
    quote_calls14 = []
    orig_plan14 = hy14.plan_eviction

    def spy_plan14(*args, **kwargs):
        if kwargs.get("quote_only"):
            quote_calls14.append(args[1])
        return orig_plan14(*args, **kwargs)

    with monkeypatch.context() as patch14:
        patch14.setattr(hy14, "plan_eviction", spy_plan14)
        sched14 = o14.schedule().num_scheduled_tokens
    assert w14_a.request_id not in sched14 and w14_b.request_id not in sched14
    assert len(quote_calls14) == 1
    assert hy14.admission_miss is not None
    # Retiring 5 SWA blocks must NOT bust quote-gap admission_miss.
    m14.block_pool.free_blocks(held14[:5])
    key_calls14 = []
    orig_key14 = o14._hybrid_waiting_key

    def spy_key14(*args, **kwargs):
        key_calls14.append(1)
        return orig_key14(*args, **kwargs)

    with monkeypatch.context() as patch14b:
        patch14b.setattr(o14, "_hybrid_waiting_key", spy_key14)
        o14.schedule()
        assert not key_calls14
    # Freeing enough uncached blocks to satisfy w14-a wakes up admission_miss and admits w14-a.
    m14.block_pool.free_blocks(held14[5 : 5 + 32])
    assert w14_a.request_id in o14.schedule().num_scheduled_tokens

    # 11. v2.8 checks: _host_p3_fail_state retained_free soundness + Gemma live-tail multi_pop Brute parity.
    m15, c15 = hybrid_engine("qwen", capacity=160, host_pages=40)
    o15 = configure_owner(m15, c15)
    hy15, ctrl15 = o15.tree_cache.hybrid, c15.scheduler_manager
    # Pin 28 Host P4 blocks (un-evictable at max_priority=3): 25 Full + 3 SWA from a live Host-only program.
    h15_p4 = hybrid_request("h15-p4", 784 * 25 + 1, offset=100)
    ref15_p4 = bind_program(o15.tree_cache, h15_p4, "h15-p4-prog")
    gate_6_seed(hy15, h15_p4, 1, [(0, pos) for pos in range(25)] + [(g, 24) for g in hy15.sparse_groups], checkpoint=25)
    hy15.claim(ref15_p4, hy15.insert(h15_p4.block_hashes, 25)[-1], 25 * hy15.stride)
    # Seed 4 unowned P1 Host blocks from holder15 (40 - 28 = 12 Host blocks left).
    h15_p1 = hybrid_request("h15-p1", 784 * 1 + 1, offset=1000)
    gate_6_seed(hy15, h15_p1, 1, [(0, 0)] + [(g, 0) for g in hy15.sparse_groups], checkpoint=1)
    # Seed 6 of r15-a's Full blocks on Host (retained_free=6 P1 blocks), leaving 2 unused Host blocks (unused+P1 = 8).
    r15_a = hybrid_request("r15-a", 784 * 12 + 1, offset=2000)
    finish_checkpoint(m15, r15_a)
    cp15_a = hy15.probe(r15_a.block_hashes, 784 * 12).mixed
    tabs15_a = tuple(m15.get_blocks(r15_a.request_id).blocks[g][:12] for g in range(len(hy15.managers)))
    gate_6_seed(hy15, r15_a, 1, [(0, pos) for pos in range(6)], checkpoint=None)
    with monkeypatch.context() as patch_setup15:
        patch_setup15.setattr(ctrl15, "queue_hybrid_checkpoint", lambda *args, **kwargs: False)
        r15_b = hybrid_request("r15-b", 784 * 6 + 1, offset=5000)
        finish_checkpoint(m15, r15_b)
        r15_c = hybrid_request("r15-c", 784 * 12 + 1, offset=7000)
        finish_checkpoint(m15, r15_c)
    cp15_b = hy15.probe(r15_b.block_hashes, 784 * 6).mixed
    tabs15_b = tuple(m15.get_blocks(r15_b.request_id).blocks[g][:6] for g in range(len(hy15.managers)))
    cp15_c = hy15.probe(r15_c.block_hashes, 784 * 12).mixed
    tabs15_c = tuple(m15.get_blocks(r15_c.request_id).blocks[g][:12] for g in range(len(hy15.managers)))
    hy15.indexes[1].pool.get_new_blocks(len(hy15.indexes[1].unused))
    ctrl15._host_p3_fail_state = None
    # A needs source=9 while pinning retained_free=6 -> only 4 P1 blocks remain -> fails, storing bound=15.
    assert not ctrl15.queue_hybrid_checkpoint(r15_a, cp15_a, tabs15_a)
    assert ctrl15._host_p3_fail_state is not None and ctrl15._host_p3_fail_state[4] == 15
    # B has retained_free=0 and source=9 (== source_A < 15): all 10 P1 blocks are free -> must NOT be suppressed.
    # C has source=15 (>= bound=15): must be skipped without calling plan_eviction.
    c_calls = []
    orig_plan15 = hy15.plan_eviction

    def spy_plan15(*args, **kwargs):
        c_calls.append(args[1])
        return orig_plan15(*args, **kwargs)

    with monkeypatch.context() as patch15:
        patch15.setattr(hy15, "plan_eviction", spy_plan15)
        assert not ctrl15.queue_hybrid_checkpoint(r15_c, cp15_c, tabs15_c)
        assert not c_calls
        assert ctrl15.queue_hybrid_checkpoint(r15_b, cp15_b, tabs15_b)
        assert c_calls == [9]

    mg16, cg16 = hybrid_engine("gemma", capacity=8000, host_pages=200)
    og16 = configure_owner(mg16, cg16)
    hyg16, polg16 = og16.tree_cache.hybrid, og16.tree_cache.v8.v9
    polg16.physical.page_bytes = cg16.slot_bytes
    for i in range(6):
        rg16 = hybrid_request(f"gm16-{i}", 16 * 120 + 1, offset=100 + i * 5000)
        gate_6_seed(hyg16, rg16, 0, swa_band_entries(hyg16, 120))
        hyg16.claim(
            bind_program(og16.tree_cache, rg16, f"gm16-p-{i}"),
            hyg16.insert(rg16.block_hashes, 120)[-1],
            120 * hyg16.stride,
        )
    opt16 = hyg16.plan_eviction(0, 1200, policy=polg16)
    brute16 = BruteHybridEvictionSearch(hyg16, 0, frozenset(), frozenset(), polg16)
    assert brute16.run(1200) and opt16 is not None
    assert (list(opt16.allocation), list(opt16.bundles), opt16.price) == (
        brute16.selected,
        brute16.bundles,
        brute16.price,
    )
    hyg16.prepare(opt16)
    blks16 = mg16.block_pool.get_new_blocks(1200)
    assert len({b.block_id for b in blks16}) == 1200

    # 12. v2.9 checks: m17 _host_p3_fail_state retry hit + invalidation, m18 _confirm_swa + pin_changed_batch speed/parity,
    # m19 DrainWitness quote starvation + drain_ready bypass.
    m17, c17 = hybrid_engine("qwen", capacity=160, host_pages=40)
    o17 = configure_owner(m17, c17)
    hy17, ctrl17 = o17.tree_cache.hybrid, c17.scheduler_manager
    h17_p4 = hybrid_request("h17-p4", 784 * 25 + 1, offset=100)
    ref17_p4 = bind_program(o17.tree_cache, h17_p4, "h17-p4-prog")
    gate_6_seed(hy17, h17_p4, 1, [(0, pos) for pos in range(25)] + [(g, 24) for g in hy17.sparse_groups], checkpoint=25)
    hy17.claim(ref17_p4, hy17.insert(h17_p4.block_hashes, 25)[-1], 25 * hy17.stride)
    h17_p1 = hybrid_request("h17-p1", 784 * 1 + 1, offset=1000)
    gate_6_seed(hy17, h17_p1, 1, [(0, 0)] + [(g, 0) for g in hy17.sparse_groups], checkpoint=1)
    r17_a = hybrid_request("r17-a", 784 * 12 + 1, offset=2000)
    finish_checkpoint(m17, r17_a)
    cp17_a = hy17.probe(r17_a.block_hashes, 784 * 12).mixed
    tabs17_a = tuple(m17.get_blocks(r17_a.request_id).blocks[g][:12] for g in range(len(hy17.managers)))
    gate_6_seed(hy17, r17_a, 1, [(0, pos) for pos in range(6)], checkpoint=None)
    with monkeypatch.context() as patch_setup17:
        patch_setup17.setattr(ctrl17, "queue_hybrid_checkpoint", lambda *args, **kwargs: False)
        r17_b = hybrid_request("r17-b", 784 * 6 + 1, offset=5000)
        finish_checkpoint(m17, r17_b)
        r17_c = hybrid_request("r17-c", 784 * 12 + 1, offset=7000)
        finish_checkpoint(m17, r17_c)
    cp17_b = hy17.probe(r17_b.block_hashes, 784 * 6).mixed
    tabs17_b = tuple(m17.get_blocks(r17_b.request_id).blocks[g][:6] for g in range(len(hy17.managers)))
    cp17_c = hy17.probe(r17_c.block_hashes, 784 * 12).mixed
    tabs17_c = tuple(m17.get_blocks(r17_c.request_id).blocks[g][:12] for g in range(len(hy17.managers)))
    extra17 = hy17.indexes[1].pool.get_new_blocks(len(hy17.indexes[1].unused))
    ctrl17._host_p3_fail_state = None
    assert not ctrl17.queue_hybrid_checkpoint(r17_a, cp17_a, tabs17_a)
    assert ctrl17._host_p3_fail_state is not None and ctrl17._host_p3_fail_state[4] == 15
    c17_calls = []
    orig_plan17 = hy17.plan_eviction

    def spy_plan17(*args, **kwargs):
        c17_calls.append(args[1])
        return orig_plan17(*args, **kwargs)

    rev17_before = hy17.indexes[1].revision
    with monkeypatch.context() as patch17:
        patch17.setattr(hy17, "plan_eviction", spy_plan17)
        # Retrying same checkpoint must hit O(1) cache without bumping Host index revision.
        assert not ctrl17.queue_hybrid_checkpoint(r17_a, cp17_a, tabs17_a)
        assert not ctrl17.queue_hybrid_checkpoint(r17_c, cp17_c, tabs17_c)
        assert not c17_calls
        assert hy17.indexes[1].revision == rev17_before
        assert ctrl17.queue_hybrid_checkpoint(r17_b, cp17_b, tabs17_b)
        assert c17_calls == [9]
    # Freeing a Host block invalidates any subsequent fail cache entry cleanly.
    hy17.indexes[1].pool.free_blocks(extra17[:1])

    m18, c18 = hybrid_engine("gemma", capacity=35000, host_pages=12000, window=64, max_len=90000)
    hy18, ctrl18 = m18.hiradix.hybrid, c18.scheduler_manager
    r18_src = hybrid_request("g18-src", 5000 * 16 + 1, offset=100, output=16)
    end18 = finish_checkpoint(m18, r18_src)
    assert end18 == 5000 * 16
    drain_writes(ctrl18)
    m18.free(r18_src)
    r18_hit = hybrid_request("g18-hit", 5010 * 16 + 1, offset=100, output=16)
    prefix18 = hy18.lookup(r18_hit)
    assert prefix18.L == 5000 * 16
    offer18 = m18.hybrid_offer(r18_hit)
    assert offer18.local == 5000 * 16
    assert (
        m18.allocate_slots(r18_hit, 10 * 16, num_new_computed_tokens=prefix18.L, new_computed_blocks=offer18.native)
        is not None
    )
    r18_hit.num_computed_tokens = 5010 * 16
    t18_0 = perf_counter_ns()
    m18.confirm_hiradix(r18_hit, 5010 * 16)
    confirm_ms18 = (perf_counter_ns() - t18_0) / 1e6
    assert confirm_ms18 < 25.0
    r18_check = hybrid_request("g18-check", 5010 * 16 + 1, offset=100, output=16)
    assert hy18.lookup(r18_check).L == 5010 * 16
    assert sum(len(job.source) for job in ctrl18._hybrid_writes) < 200
    drain_writes(ctrl18)
    m18.free(r18_hit)
    idx18 = hy18.indexes[0]
    for edge18, g18 in tuple(idx18.ready_masks):
        expected_mask18 = 0
        for pos18 in range(edge18.start // hy18.stride, edge18.end // hy18.stride):
            if any(blk.block_id in idx18.ready for blk in hy18.copies(0, (edge18, g18, pos18))):
                expected_mask18 |= 1 << pos18
        assert idx18.ready_masks.get((edge18, g18), 0) == expected_mask18

    # Edge-split divergence regression: confirm_hiradix on a forking branch splits the parent edge safely.
    ms18, cs18 = hybrid_engine("gemma", capacity=512, host_pages=512, window=4)
    hys18 = ms18.hiradix.hybrid
    rs18_a = hybrid_request("g18-split-a", 12 * 16 + 1, offset=100, output=16)
    finish_checkpoint(ms18, rs18_a)
    ms18.free(rs18_a)
    fork_hashes = list(range(100, 108)) + list(range(5000, 5004))
    rs18_b = _request("g18-split-b", fork_hashes, 12 * 16 + 1, max_tokens=16)
    assert ms18.allocate_slots(rs18_b, 12 * 16) is not None
    rs18_b.num_computed_tokens = 12 * 16
    ms18.confirm_hiradix(rs18_b, 12 * 16)
    assert hys18.lookup(_request("g18-split-b-chk", fork_hashes, 12 * 16 + 1, max_tokens=16)).L == 12 * 16
    assert hys18.lookup(hybrid_request("g18-split-a-chk", 12 * 16 + 1, offset=100, output=16)).L == 12 * 16

    m19, c19 = hybrid_engine("qwen", capacity=160, host_pages=120)
    o19 = configure_owner(m19, c19)
    hy19, pol19 = o19.tree_cache.hybrid, o19.tree_cache.v8.v9
    idx19_v8 = o19.tree_cache.v8
    pol19.physical.page_bytes = c19.slot_bytes
    for _ in range(5):
        idx19_v8.factors.global_factors.hazard.observe(0.5)
        idx19_v8.factors.global_factors.hazard.observe(25.0)
    idx19_v8.factors.global_factors.hazard.observe(600.0, returned=False)
    now19 = monotonic()
    idx19_v8.now = now19
    run19 = hybrid_request("run19", 784 * 2 + 1, offset=100, output=16)
    start_hybrid_resident(o19, run19, run19.num_prompt_tokens)
    holder19 = hybrid_request("holder19", 784 * 30 + 1, offset=1000)
    ref19 = bind_program(o19.tree_cache, holder19, "holder19-prog")
    gate_6_seed(
        hy19, holder19, 0, [(0, pos) for pos in range(30)] + [(g, 29) for g in hy19.sparse_groups], checkpoint=30
    )
    hy19.claim(ref19, hy19.insert(holder19.block_hashes, 30)[-1], 30 * hy19.stride)
    prog19 = SimpleNamespace(
        acting_since=now19 - 0.1,
        native_acting=True,
        turns_observed=3,
        hazard=idx19_v8.factors.global_factors.hazard,
        open_tool_gap=True,
        last_tokens=784 * 30,
        hold_s=6.0,
    )
    idx19_v8.factors.set_program_factors(ref19, prog19)
    idx19_v8.changed(ref19, prog19)
    m19.block_pool.get_new_blocks(max(0, len(hy19.indexes[0].unused) - 6))
    waiters19 = []
    for k19 in range(10):
        w19 = hybrid_request(f"w19-cold-{k19}", 784 * (10 + k19) + 1, offset=9000 + k19 * 500, output=2)
        enqueue_hybrid_waiter(o19, w19)
        pol19.state.enqueue(w19.request_id, now19 - idx19_v8.config.swap_wait_s - 5.0, None)
        waiters19.append(w19.request_id)
    quote_calls19 = []
    orig_plan19 = hy19.plan_eviction

    def spy_plan19(*args, **kwargs):
        if kwargs.get("quote_only"):
            quote_calls19.append(args[1])
        return orig_plan19(*args, **kwargs)

    with monkeypatch.context() as patch19:
        patch19.setattr(hy19, "plan_eviction", spy_plan19)
        sched19 = o19.schedule().num_scheduled_tokens
    assert all(wid not in sched19 for wid in waiters19)
    assert 1 <= len(quote_calls19) <= 3
    assert idx19_v8.drain is None


def test_v211_simple_run_coalescing_and_partial_allocation():
    from agentinfer.agentcache.mori.hiradix import _HybridSimpleRun

    manager, connector = hybrid_engine("gemma", capacity=128, host_pages=32, window=4)
    policy = configure_owner(manager, connector).tree_cache.v8.v9
    hybrid, pool = manager.hiradix.hybrid, manager.block_pool
    request = hybrid_request("v211-run", 30 * 16 + 1, offset=100, output=16)
    entries = [(0, pos) for pos in range(25)]
    gate_6_seed(hybrid, request, 0, entries)
    gate_6_seed(hybrid, request, 1, entries)
    gate_6_tip(hybrid, request, units=25)
    pool.get_new_blocks(len(hybrid.indexes[0].unused))

    plan = hybrid.plan_eviction(0, 20, policy=policy)
    assert plan is not None and len(plan.allocation) == 20
    assert any(isinstance(b, _HybridSimpleRun) for b in plan._bundles)
    assert len(plan._bundles) < len(plan.allocation)
    assert len(plan.bundles) == len(plan.allocation)
    assert all(len(b.ids) == 1 and not b.remote for b in plan.bundles)

    hybrid.prepare(plan)
    reused = []
    for chunk in (7, 8, 5):
        reused.extend(pool.get_new_blocks(chunk))
    assert hybrid.indexes[0].prepared is None
    assert tuple(b.block_id for b in reused) == plan.allocation
    assert all(b.block_hash is None and b.ref_cnt == 1 and b.block_id not in hybrid.slots[0] for b in reused)


@pytest.mark.parametrize("emit_events", [False, True])
def test_v211_discard_detached_hashes_batch_parity(emit_events):
    from vllm.distributed.kv_events import BlockRemoved

    manager, _ = hybrid_engine("gemma", capacity=64, host_pages=16, window=4)
    pool = manager.block_pool
    pool.enable_kv_cache_events = emit_events
    index = manager.hiradix.hybrid.indexes[0]
    blocks = pool.get_new_blocks(6)
    dup_hash = make_block_hash_with_group_id(sha256(b"v211-dup").digest(), 0)
    extra_hash = make_block_hash_with_group_id(sha256(b"v211-extra").digest(), 0)
    for i, blk in enumerate(blocks):
        key = dup_hash if i < 2 else make_block_hash_with_group_id(sha256(f"v211-{i}".encode()).digest(), 0)
        pool._insert_block_hash(key, blk, (i + 1) * 16)
        if i == 2:
            pool._insert_block_hash(extra_hash, blk, 48)
        index.invalid.add(blk.block_id)
    pool.free_blocks(blocks)
    pool.discard_detached_hashes_batch(index, blocks)
    assert not pool.cached_block_hash_to_block._cache
    assert not pool.cached_block_hashes_by_block
    assert all(blk.block_hash is None and blk.block_id not in index.invalid for blk in blocks)
    if emit_events:
        removed = [ev for ev in pool.kv_event_queue if isinstance(ev, BlockRemoved)]
        assert len(removed) == len(blocks) + 1


def test_v211_pin_changed_batch_parity():
    manager, connector = hybrid_engine("gemma", capacity=96, host_pages=32, window=4)
    owner = configure_owner(manager, connector)
    tree = owner.tree_cache
    hybrid, pool, index = tree.hybrid, manager.block_pool, tree.hybrid.indexes[0]
    req = hybrid_request("v211-pin", 16 * 16 + 1, offset=200, output=16)
    entries = swa_band_entries(hybrid, 12)
    bound = gate_6_seed(hybrid, req, 0, entries)
    ref = bind_program(tree, req, "v211-pin-prog")
    hybrid.claim(ref, hybrid.insert(req.block_hashes, 12)[-1], 12)
    blocks = list(bound.values())
    now = monotonic()
    tree.v8.now = now
    for _ in range(5):
        tree.v8.factors.global_factors.hazard.observe(0.5)
    tree.v8.factors.set_program_factors(
        ref,
        SimpleNamespace(
            acting_since=now - 0.1,
            native_acting=True,
            turns_observed=3,
            hazard=tree.v8.factors.global_factors.hazard,
            open_tool_gap=True,
            last_tokens=192,
            hold_s=6.0,
        ),
    )
    tree.v8.changed(ref, tree.v8.factors.for_program(ref))
    _ = hybrid.hot_slots(tree.v8)
    _ = hybrid.hard_acting_hot_slots(tree.v8, tree.v8.v9)
    assert hybrid._hot_ready == len(blocks)
    assert hybrid._hard_hot_ready == len(blocks)

    plan = hybrid.plan_eviction(0, len(blocks) // 2, protected=frozenset(), policy=tree.v8.v9)
    assert plan is not None
    hybrid.prepare(plan)
    subset = blocks[:4]
    index.allowed_repins = {b.block_id for b in subset}
    rev_before = index.revision
    pin_before = hybrid.pin_epoch

    pool.touch(subset)
    assert index.revision == rev_before + len(subset)
    assert index.expected == index.version
    assert hybrid.pin_epoch == pin_before + len(subset)
    assert hybrid._hot_ready == len(blocks) - len(subset)
    assert hybrid._hard_hot_ready == len(blocks) - len(subset)
    assert all(b.block_id not in index.ready for b in subset)

    pool.free_blocks(subset)
    assert index.revision == rev_before + 2 * len(subset)
    assert hybrid._hot_ready == len(blocks)
    assert hybrid._hard_hot_ready == len(blocks)
    assert all(b.block_id in index.ready for b in subset)


def test_v213_tier3_turns_priority_and_cold_quote_cap(monkeypatch):
    manager, connector = hybrid_engine("qwen", capacity=160, host_pages=120)
    owner = configure_owner(manager, connector)
    hybrid, policy, idx_v8 = owner.tree_cache.hybrid, owner.tree_cache.v8.v9, owner.tree_cache.v8
    policy.physical.page_bytes = connector.slot_bytes
    for _ in range(5):
        idx_v8.factors.global_factors.hazard.observe(0.5)
        idx_v8.factors.global_factors.hazard.observe(25.0)
    idx_v8.factors.global_factors.hazard.observe(600.0, returned=False)
    now = monotonic()
    idx_v8.now = now

    runner = hybrid_request("v213-run", 784 * 2 + 1, offset=100, output=16)
    start_hybrid_resident(owner, runner, runner.num_prompt_tokens)
    holder = hybrid_request("v213-p4", 784 * 30 + 1, offset=1000)
    ref = bind_program(owner.tree_cache, holder, "v213-p4-prog")
    gate_6_seed(
        hybrid, holder, 0, [(0, pos) for pos in range(30)] + [(g, 29) for g in hybrid.sparse_groups], checkpoint=30
    )
    hybrid.claim(ref, hybrid.insert(holder.block_hashes, 30)[-1], 30 * hybrid.stride)
    prog = SimpleNamespace(
        acting_since=now - 0.1,
        native_acting=True,
        turns_observed=3,
        hazard=idx_v8.factors.global_factors.hazard,
        open_tool_gap=True,
        last_tokens=784 * 30,
        hold_s=6.0,
    )
    idx_v8.factors.set_program_factors(ref, prog)
    idx_v8.changed(ref, prog)
    manager.block_pool.get_new_blocks(max(0, len(hybrid.indexes[0].unused) - 6))

    # Even an aged (> 2 * swap_wait_s) turn-0 cold waiter must NOT overtake a turn >= 1 active-program cold miss.
    turn1_cold = hybrid_request("v213-turn1-cold", 784 * 15 + 1, offset=11000, output=2)
    ref_t1 = bind_program(owner.tree_cache, turn1_cold, "v213-turn1-prog")
    idx_v8.factors.set_program_factors(
        ref_t1,
        SimpleNamespace(
            acting_since=now - 5.0,
            native_acting=False,
            turns_observed=1,
            hazard=idx_v8.factors.global_factors.hazard,
            open_tool_gap=False,
            last_tokens=784 * 10,
            hold_s=0.0,
        ),
    )
    turn1_cold.arrival_time = now - 1.0
    enqueue_hybrid_waiter(owner, turn1_cold)
    policy.state.enqueue(turn1_cold.request_id, turn1_cold.arrival_time, None)

    aged = hybrid_request("v213-aged-63k", 784 * 20 + 1, offset=12000, output=2)
    aged.arrival_time = now - 2 * idx_v8.config.swap_wait_s - 5.0
    enqueue_hybrid_waiter(owner, aged)
    policy.state.enqueue(aged.request_id, aged.arrival_time, None)
    for k in range(5):
        yw = hybrid_request(f"v213-young-{k}", 784 * (8 + k) + 1, offset=20000 + k * 500, output=2)
        yw.arrival_time = now - 5.0 + k * 0.1
        enqueue_hybrid_waiter(owner, yw)
        policy.state.enqueue(yw.request_id, yw.arrival_time, None)

    seen_quotes = []
    orig_plan = hybrid.plan_eviction

    def spy_plan(*args, **kwargs):
        if kwargs.get("quote_only"):
            seen_quotes.append(args[1])
        return orig_plan(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(hybrid, "plan_eviction", spy_plan)
        scheduled = owner.schedule().num_scheduled_tokens
    assert not scheduled
    # turn1_cold must be quoted before aged turn-0, and total cold quote rejections remain bounded (<= 6).
    assert 1 <= len(seen_quotes) <= 6
    assert seen_quotes[0] == owner._hybrid_slots(turn1_cold, min(owner.max_model_len, turn1_cold.num_tokens + 2))
    assert idx_v8.drain is None

    # Verify backed P3 admission_miss wakes at ~now + 1.0 (<= now + 1.5) when gap <= dma and host_free >= needed.
    hybrid.admission_miss = None
    hybrid.topology_epoch += 1

    def spy_backed_p3_plan(tier, count, **kwargs):
        if tier == 0 and kwargs.get("quote_only"):
            return HybridEvictionPlan(
                0,
                manager.block_pool,
                (),
                (),
                float(kwargs["max_price"]),
                hybrid.indexes[0].version,
                (),
                frozenset(),
                frozenset(),
            )
        return orig_plan(tier, count, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(hybrid, "plan_eviction", spy_backed_p3_plan)
        now_before = monotonic()
        scheduled = owner.schedule().num_scheduled_tokens
        now_after = monotonic()
    assert not scheduled
    assert hybrid.admission_miss is not None
    wake_at = hybrid.admission_miss[2]
    assert now_before + 0.8 <= wake_at <= now_after + 1.5


def test_v211_gemma_80k_restore_and_confirm_microbenchmark():
    m, c = hybrid_engine("gemma", capacity=35000, host_pages=12000, window=64, max_len=90000)
    hy, ctrl = m.hiradix.hybrid, c.scheduler_manager
    src = hybrid_request("g211-src", 5000 * 16 + 1, offset=500, output=16)
    finish_checkpoint(m, src)
    drain_writes(ctrl)
    m.free(src)

    # Evict GPU copies of src so the entire 80k prefix is Host-only (exercising full 5000-block restore).
    m.block_pool.evict_blocks(set(hy.indexes[0].ready))
    req = hybrid_request("g211-restore", 5000 * 16 + 1, offset=500, output=16)
    prefix = hy.lookup(req)
    assert prefix.L == 0 and prefix.T == 5000 * 16
    offer = m.hybrid_offer(req)
    assert offer.mixed is not None

    t0 = perf_counter_ns()
    allocated = m.allocate_slots(
        req,
        0,
        num_new_computed_tokens=0,
        num_external_computed_tokens=offer.total,
        hybrid_offer=offer,
    )
    restore_ms = (perf_counter_ns() - t0) / 1e6
    assert allocated is not None
    assert len(ctrl._reqs_to_load) == 1
    assert restore_ms < 80.0


def test_v213_cold_demand_backfill_and_turns_preservation(monkeypatch):
    manager, connector = hybrid_engine("qwen", capacity=220, host_pages=120)
    owner = configure_owner(manager, connector)
    hybrid, policy, idx_v8 = owner.tree_cache.hybrid, owner.tree_cache.v8.v9, owner.tree_cache.v8
    policy.physical.page_bytes = connector.slot_bytes
    for _ in range(5):
        idx_v8.factors.global_factors.hazard.observe(0.5)
        idx_v8.factors.global_factors.hazard.observe(25.0)
    idx_v8.factors.global_factors.hazard.observe(600.0, returned=False)
    now = monotonic()
    idx_v8.now = now

    # 1. No Tier-3 aging override: mature turn-24 active program strictly precedes both mid and >2*swap_wait_s turn-0.
    prog_mature = SimpleNamespace(
        acting_since=now - 10.0,
        native_acting=False,
        turns_observed=24,
        hazard=idx_v8.factors.global_factors.hazard,
        open_tool_gap=False,
        last_tokens=784 * 10,
        hold_s=0.0,
    )
    mature_req = hybrid_request("v213-mature", 784 * 12 + 1, offset=500, output=1)
    ref_mature = bind_program(owner.tree_cache, mature_req, "v213-mature-prog")
    idx_v8.factors.set_program_factors(ref_mature, prog_mature)
    t0_mid = hybrid_request("v213-mid-cold", 784 * 10 + 1, offset=1500, output=1)
    policy.state.enqueue(t0_mid.request_id, now - idx_v8.config.swap_wait_s - 30.0, None)
    t0_old = hybrid_request("v213-old-cold", 784 * 20 + 1, offset=2500, output=1)
    policy.state.enqueue(t0_old.request_id, now - 2 * idx_v8.config.swap_wait_s - 5.0, None)
    assert (
        owner._hybrid_waiting_key(mature_req, HybridPrefix(0, 0, 0), idx_v8, use_mixed=False, policy=policy)
        < owner._hybrid_waiting_key(t0_mid, HybridPrefix(0, 0, 0), idx_v8, use_mixed=False, policy=policy)
        < owner._hybrid_waiting_key(t0_old, HybridPrefix(0, 0, 0), idx_v8, use_mixed=False, policy=policy)
    )

    # 2. Geometric 3/4-demand backfill: 3 big multi-turn cold waiters fail, 4th big pruned, med probed, small admits!
    runner = hybrid_request("v213-run", 784 * 2 + 1, offset=3000, output=2)
    start_hybrid_resident(owner, runner, runner.num_prompt_tokens)
    holder = hybrid_request("v213-p4", 784 * 130 + 1, offset=4000)
    ref_p4 = bind_program(owner.tree_cache, holder, "v213-p4-prog")
    gate_6_seed(
        hybrid, holder, 0, [(0, pos) for pos in range(130)] + [(g, 129) for g in hybrid.sparse_groups], checkpoint=130
    )
    hybrid.claim(ref_p4, hybrid.insert(holder.block_hashes, 130)[-1], 130 * hybrid.stride)
    p4_prog = SimpleNamespace(
        acting_since=now - 0.1,
        native_acting=True,
        turns_observed=3,
        hazard=idx_v8.factors.global_factors.hazard,
        open_tool_gap=True,
        last_tokens=784 * 130,
        hold_s=6.0,
    )
    idx_v8.factors.set_program_factors(ref_p4, p4_prog)
    idx_v8.changed(ref_p4, p4_prog)
    # Leave ~15 uncached GPU slots free so small cold admits (demand ~10) without touching P4, while >=70 fails!
    free_target = 15
    to_take = max(0, len(hybrid.indexes[0].unused) - free_target)
    if to_take:
        manager.block_pool.get_new_blocks(to_take)

    for idx_big, (pages, turns) in enumerate(((80, 20), (75, 18), (70, 16), (68, 14))):
        bw = hybrid_request(f"v213-big-{idx_big}", 784 * pages + 1, offset=10000 + idx_big * 1000, output=2)
        ref_big = bind_program(owner.tree_cache, bw, f"v213-big-prog-{idx_big}")
        idx_v8.factors.set_program_factors(
            ref_big,
            SimpleNamespace(
                acting_since=now - 10.0,
                native_acting=False,
                turns_observed=turns,
                hazard=idx_v8.factors.global_factors.hazard,
                open_tool_gap=False,
                last_tokens=784 * 10,
                hold_s=0.0,
            ),
        )
        bw.arrival_time = now - 5.0 + idx_big
        enqueue_hybrid_waiter(owner, bw)
        policy.state.enqueue(bw.request_id, bw.arrival_time, None)
    med_w = hybrid_request("v213-med-backfill", 784 * 20 + 1, offset=18000, output=2)
    med_w.arrival_time = now - 2.0
    enqueue_hybrid_waiter(owner, med_w)
    policy.state.enqueue(med_w.request_id, med_w.arrival_time, None)
    small_w = hybrid_request("v213-small-backfill", 784 * 8 + 1, offset=20000, output=2)
    small_w.arrival_time = now - 5.0
    enqueue_hybrid_waiter(owner, small_w)
    policy.state.enqueue(small_w.request_id, small_w.arrival_time, None)

    seen_demands = []
    orig_plan = hybrid.plan_eviction

    def spy_plan(*args, **kwargs):
        if kwargs.get("quote_only"):
            seen_demands.append(args[1])
        return orig_plan(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(hybrid, "plan_eviction", spy_plan)
        scheduled = owner.schedule().num_scheduled_tokens
    # First 3 big multi-turn (84, 79, 74) fail -> 4th big (72 > 74*3//4=55) pruned; med (24 <= 55) probed; small admits!
    assert small_w.request_id in scheduled
    assert med_w.request_id not in scheduled
    assert 72 not in seen_demands
    assert 24 in seen_demands
