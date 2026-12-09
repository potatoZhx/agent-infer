# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""v4.0 authoritative HybridHiRadix, cache-owned divergent prefetch, and physical budget tests."""

from __future__ import annotations

from collections import deque
from concurrent.futures import Future
from contextlib import nullcontext
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import pytest
import torch
from vllm.config import KVTransferConfig, SchedulerConfig
from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id
from vllm.v1.engine.core import EngineCore
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheTensor,
    MambaSpec,
    SlidingWindowSpec,
)
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import RequestStatus
from vllm.v1.simple_kv_offload.metadata import SimpleCPUOffloadWorkerMetadata

from agentinfer.agentcache.mori.runtime.bridge import MoriHybridAsyncSchedulerBridge
from agentinfer.agentcache.mori.serving.admission_api import _ChatAdd
from agentinfer.agentcache.mori.serving.profile import configure_embedded
from agentinfer.scheduling.domain import ProgramRef
from agentinfer.scheduling.transitions import ProgramPlacement
from tests.agentcache.mori.helpers import _request, key
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu", ci="ready")


def _hybrid_config(
    kind: str,
    *,
    gpu_blocks: int = 256,
    cpu_blocks: int = 512,
    step_blocks: int = 8,
    swa_window_blocks: int = 4,
    model_blocks: int = 256,
):
    size = 16 if kind == "gemma" else 784
    step = size * step_blocks
    maximum = size * model_blocks
    fa = FullAttentionSpec(block_size=size, num_kv_heads=1, head_size=8, dtype=torch.float16)
    if kind == "gemma":
        overlay = SlidingWindowSpec(
            block_size=size,
            num_kv_heads=1,
            head_size=8,
            dtype=torch.float16,
            sliding_window=size * swa_window_blocks,
        )
        count = 5
    else:
        overlay = MambaSpec(
            block_size=size,
            shapes=((8,),),
            dtypes=(torch.float16,),
            page_size_padded=fa.page_size_bytes,
            mamba_cache_mode="align",
        )
        count = 3
    layers = [f"layer_{i}" for i in range(count + 1)]
    groups = [KVCacheGroupSpec([layer], spec) for layer, spec in zip(layers, [fa, *([overlay] * count)], strict=True)]
    bytes_per_block = fa.page_size_bytes
    kv = KVCacheConfig(gpu_blocks, [KVCacheTensor(bytes_per_block * gpu_blocks, layers, 0, bytes_per_block)], groups)
    transfer = KVTransferConfig(
        kv_connector="HybridMoriCPUOffloadConnector",
        kv_connector_module_path="agentinfer.agentcache.mori.engine.hybrid_connector",
        kv_role="kv_both",
        kv_connector_extra_config={"cpu_bytes_to_use": cpu_blocks * bytes_per_block, "lazy_offload": False},
        kv_load_failure_policy="recompute",
    )
    config = SimpleNamespace(
        additional_config={"agentcache": {"strategy": "mori", "mori_hybrid_p0": True, "mori": {"policy": "safe"}}},
        scheduler_config=SchedulerConfig.default_factory(
            max_num_batched_tokens=step,
            max_num_seqs=min(16, step),
            max_model_len=maximum,
            scheduler_reserve_full_isl=True,
            disable_hybrid_kv_cache_manager=False,
            async_scheduling=True,
        ),
        cache_config=SimpleNamespace(
            num_gpu_blocks=gpu_blocks,
            enable_prefix_caching=True,
            block_size=size,
            prefix_match_unit=None,
            mamba_cache_mode="align" if kind == "qwen" else "none",
            enable_mamba_shared_prefix_checkpoint=False,
        ),
        parallel_config=SimpleNamespace(
            world_size=1,
            tensor_parallel_size=1,
            data_parallel_size=1,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_index=0,
        ),
        model_config=SimpleNamespace(
            max_model_len=maximum,
            uses_mrope=False,
            is_encoder_decoder=False,
            is_diffusion=False,
            supports_multimodal_inputs=False,
            return_sampling_mask=False,
        ),
        observability_config=SimpleNamespace(per_request_spec_decode_metrics=0, kv_cache_metrics=False),
        lora_config=None,
        speculative_config=None,
        kv_transfer_config=transfer,
        kv_events_config=None,
        ec_transfer_config=None,
        ec_manager_config=SimpleNamespace(get_encoder_cache_manager_obj=lambda: None),
        aux_output_config=SimpleNamespace(enabled=False),
        max_in_flight_tokens=2 * step,
        max_concurrent_batches=2,
        is_mm_encoder_only=False,
        num_speculative_tokens=0,
        num_lookahead_tokens=0,
        num_prefill_lookahead_tokens=0,
        use_v2_model_runner=False,
    )
    return config, kv


def _make_scheduler(kind: str = "gemma", **options):
    config, kv = _hybrid_config(kind, **options)
    grammar = SimpleNamespace(accept_tokens=lambda *_: True)
    return MoriHybridAsyncSchedulerBridge(config, kv, grammar, config.cache_config.block_size)


def _seed_tree_tier(tree, hashes, group_map, *, host: bool = False, program: str | ProgramRef | None = "p"):
    """Publish hashed blocks directly into GPU or Host pool + HybridHiRadix."""
    tier = tree.host if host else tree.device
    pool = tier.pool
    page_size = tree.page_size
    tree.extend_path(hashes)
    blocks = {}
    for g, indices in group_map.items():
        for idx in indices:
            blk = pool.get_new_blocks(1)[0]
            h = make_block_hash_with_group_id(hashes[idx], g)
            pool._insert_block_hash(h, blk, num_tokens=(idx + 1) * page_size)
            node = tree.pages[hashes[idx]]
            if not node.program and program is not None:
                node.program = program
            tier.bind(node, g, blk)
            pool.free_blocks([blk])
            blocks[g, idx] = blk
    return blocks


def _program_req(req_id: str, program_id: str, attempt: str, length: int, hashes, *, max_tokens: int = 1):
    req = _request(req_id, hashes, length, max_tokens=max_tokens)
    req.sampling_params.extra_args = {
        "mori_attempt": attempt,
        "mori_program_id": program_id,
        "mori_context_chars": length * 4,
        "mori_prefix_group": "g0",
    }
    req.sampling_params.stop_token_ids = [7]
    return req


def _managed_req(req_id: str, program_id: str, length: int, hashes):
    req = _request(req_id, hashes, length)
    req.sampling_params.extra_args = _ChatAdd(program_id, length * 4, "g0", 1).facts
    req.sampling_params.stop_token_ids = [7]
    return req


def _seed_divergent_restore(scheduler, request):
    tree = scheduler.hybrid_tree
    pages = len(request.block_hashes)
    gpu_blocks = _seed_tree_tier(tree, request.block_hashes, {0: range(pages)})
    cpu_blocks = _seed_tree_tier(tree, request.block_hashes, dict.fromkeys(tree.mamba, (pages - 1,)), host=True)
    return gpu_blocks, cpu_blocks


def _allocate_remote(scheduler, request):
    num_external, async_load = scheduler.hybrid_offload.get_num_new_matched_tokens(request, 0)
    assert async_load and num_external > 0
    return scheduler.kv_cache_manager.allocate_slots(
        request, 0, num_external_computed_tokens=num_external, delay_cache_blocks=True
    )


def _drive_ack(scheduler, step, *, finished_recving=None, invalid=None, stop=()):
    meta = step.kv_connector_metadata
    recving = set(finished_recving or ())
    if meta is not None and meta.load_event >= 0:
        recving.update(meta.load_event_to_reqs.get(meta.load_event, ()))
    ready_stores = {meta.store_event: 1} if (meta is not None and meta.store_gpu_blocks) else {}
    req_ids = list(step.num_scheduled_tokens)
    conn_out = (
        KVConnectorOutput(
            finished_recving=recving or None,
            invalid_block_ids=set(invalid or ()),
            kv_connector_worker_meta=SimpleCPUOffloadWorkerMetadata(ready_stores) if ready_stores else None,
        )
        if (recving or ready_stores or invalid)
        else None
    )
    return scheduler.update_from_output(
        step,
        ModelRunnerOutput(
            req_ids,
            {rid: i for i, rid in enumerate(req_ids)},
            [[7] if rid in stop else [] for rid in req_ids],
            kv_connector_output=conn_out,
        ),
    )


def test_profile_routes_to_v4_hybrid_modules_and_requires_no_aging():
    from argparse import Namespace

    args = Namespace(
        additional_config={"agentcache": {"mori": {"hybrid_p0": True}}},
        kv_transfer_config=KVTransferConfig(kv_connector="SimpleCPUOffloadConnector", kv_role="kv_both"),
    )
    profile = configure_embedded(args)
    assert profile.agentcache_config["mori"]["aging_threshold_s"] is None
    assert "HybridMoriCPUOffloadConnector" in args.kv_transfer_config.kv_connector
    assert args.kv_transfer_config.kv_connector_module_path.endswith("hybrid_connector")


def test_managed_program_admits_first_chat_request():
    scheduler = _make_scheduler("gemma")
    try:
        request = _managed_req("first-chat", "probe-cold", scheduler.block_size + 1, (1,))
        scheduler.add_request(request)
        assert request._mori_program_ref.program_id == "probe-cold"
        assert request.request_id in scheduler.program_admission._native_attempts
        step = scheduler.schedule()
        assert step.num_scheduled_tokens == {request.request_id: request.num_prompt_tokens}
        _drive_ack(scheduler, step, stop={request.request_id})
        assert request.request_id not in scheduler.program_admission._native_attempts
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize("full_in_dram", [False, True], ids=["mamba-only-dram", "full+mamba-dram"])
def test_qwen_divergent_gpu_full_plus_dram_state_prefetch(full_in_dram):
    """GPU holds Full[0..3], DRAM holds Mamba[3]: prefetch MUST copy only the 3 Mamba slots and hit 100% on retry."""
    scheduler = _make_scheduler("qwen", gpu_blocks=64, cpu_blocks=64)
    try:
        tree = scheduler.hybrid_tree
        size = scheduler.block_size
        req = _program_req("r1", "p1", "a1", 4 * size + 1, hashes=(1, 2, 3, 4))
        full_gpu = _seed_tree_tier(tree, req.block_hashes, {0: range(4)}, host=False, program="p1")
        host_map = {1: (3,), 2: (3,), 3: (3,)}
        if full_in_dram:
            host_map[0] = range(4)
        _seed_tree_tier(tree, req.block_hashes, host_map, host=True, program="p1")

        # Lookup finds GPU Full=4*size, HBM executable=0, Mixed executable=4*size, missing=3 Mamba slots.
        lookup = tree.lookup_executable(req)
        assert (lookup.hbm_tokens, lookup.full_hbm_tokens, lookup.mixed_tokens) == (0, 4 * size, 4 * size)
        assert lookup.divergent is True
        assert lookup.missing_host_blocks == 3
        assert len(lookup.restore_plan.gpu_deps) == 4

        scheduler.add_request(req)
        # Pin all Full GPU blocks as ref_cnt=0 before scheduling; prefetch must touch them BEFORE get_new_blocks!
        assert all(b.ref_cnt == 0 for b in full_gpu.values())

        step1 = scheduler.schedule()
        # Request transitions natively to WAITING_FOR_REMOTE_KVS while only the 3 Mamba blocks copy from Host -> GPU.
        assert step1.num_scheduled_tokens == {}
        assert req.status is RequestStatus.WAITING_FOR_REMOTE_KVS
        assert req.num_computed_tokens == 4 * size
        meta = step1.kv_connector_metadata
        assert meta is not None and len(meta.load_gpu_blocks) == 3
        assert meta.load_event_to_reqs.get(meta.load_event) == ["r1"]
        assert set(meta.load_gpu_blocks).isdisjoint(b.block_id for b in full_gpu.values())
        assert all(tree.device.pool.dma_pins[bid] > 0 for bid in meta.load_gpu_blocks)
        assert all(b.ref_cnt >= 1 for b in full_gpu.values())

        # Deliver worker ACK: DMA pins release; restored blocks publish to GPU; step2 promotes and schedules remaining 1 token.
        _drive_ack(scheduler, step1)
        assert all(tree.device.pool.dma_pins[bid] == 0 for bid in meta.load_gpu_blocks)

        step2 = scheduler.schedule()
        assert step2.num_scheduled_tokens == {"r1": 1}
        assert step2.scheduled_new_reqs[0].num_computed_tokens == 4 * size
        assert req.num_computed_tokens == 4 * size + 1
        assert scheduler.hybrid_counters["preemptions"] == 0
        assert scheduler.hybrid_counters["allocation_failures"] == 0
    finally:
        scheduler.shutdown()


def _admit_ref(scheduler, program_id: str) -> ProgramRef:
    from agentinfer.scheduling.identity import AgentIdentity

    prog, _ = scheduler.program_admission.runtime.registry.materialize(AgentIdentity(program_id=program_id))
    return prog.ref


def test_gemma_swa_checkpoint_stamping_zone0_reclamation_and_null_padding():
    """Turn 2 supersedes Turn 1's interior SWA tail -> Zone 0 immediate reclaim (0 D2H), null padding preserved."""
    scheduler = _make_scheduler("gemma", gpu_blocks=121, cpu_blocks=128, swa_window_blocks=4, step_blocks=16)
    try:
        tree = scheduler.hybrid_tree
        cache = scheduler.kv_cache_manager
        hashes = [key(i) for i in range(1, 21)]
        req = _program_req("t2", "prog", "att", 20 * 16 + 1, hashes=range(1, 21))
        from vllm.v1.core.kv_cache_utils import BlockHash

        bhashes = [BlockHash(h) for h in hashes]
        req.block_hashes[:] = bhashes
        ref = _admit_ref(scheduler, "prog")

        # Materialize Full[0..19] and SWA[0..19] for groups 1..5 in GPU.
        _seed_tree_tier(
            tree,
            bhashes,
            {0: range(20), **{g: range(20) for g in range(1, 6)}},
            host=False,
            program=ref,
        )
        assert tree.placement.register(ref) == ref

        # Turn 1 checkpoint at depth 8 -> protects SWA [4..7] (4 blocks * 5 = 20 blocks).
        tree.stamp_checkpoint(ref, bhashes, 8 * 16)
        assert len(tree.device.protected_sparse) == 20
        assert len(tree.device.reclaimable_sparse) == 80

        # Turn 2 advances checkpoint to depth 16 -> protects SWA [12..15]; old [4..7] drop to Zone 0 immediately!
        tree.stamp_checkpoint(ref, bhashes, 16 * 16)
        assert len(tree.device.protected_sparse) == 20
        assert len(tree.device.reclaimable_sparse) == 80
        assert all(not tree.pages[bhashes[idx]].sparse_owners.get(g) for idx in range(4, 8) for g in range(1, 6))

        # Stage eviction for 80 blocks: fulfilled 100% from Zone 0 reclaimable_sparse with 0 D2H writebacks!
        staged = tree.stage_evictions(80)
        assert staged == ()
        victims = cache.block_pool.get_new_blocks(80)
        assert len(victims) == 80
        cache.block_pool.free_blocks(victims)

        # Authoritative lookup still sees Turn 2's full 16-block executable cut and pads nulls for skipped SWA!
        blocks, hbm_toks, _ = cache.get_computed_blocks(req)
        assert hbm_toks == 16 * 16
        raw = blocks.blocks
        assert len(raw[0]) == 16 and all(not b.is_null for b in raw[0])
        for g in range(1, 6):
            assert len(raw[g]) == 16
            assert all(b.is_null for b in raw[g][:12])
            assert all(not b.is_null for b in raw[g][12:])
    finally:
        scheduler.shutdown()


def test_multi_branch_fork_preserves_sibling_checkpoint_on_eviction():
    """Sibling branch checkpoints on shared trunk stay independent when one branch advances or evicts."""
    scheduler = _make_scheduler("qwen", gpu_blocks=64, cpu_blocks=64)
    try:
        tree = scheduler.hybrid_tree
        ref = _admit_ref(scheduler, "prog")
        assert tree.placement.register(ref) == ref
        # Shared trunk: hashes 1, 2; branch A: 3, 4; branch B: 5
        from vllm.v1.core.kv_cache_utils import BlockHash

        branch_a = [BlockHash(key(i)) for i in (1, 2, 3, 4)]
        branch_b = [BlockHash(key(i)) for i in (1, 2, 5)]
        _seed_tree_tier(tree, branch_a, {0: range(4), 1: (1, 3), 2: (1, 3), 3: (1, 3)}, program=ref)
        blocks_b = _seed_tree_tier(tree, branch_b, {0: (2,), 1: (2,), 2: (2,), 3: (2,)}, program=ref)

        tree.stamp_checkpoint(ref, branch_a, 4 * scheduler.block_size)
        tree.stamp_checkpoint(ref, branch_b, 3 * scheduler.block_size)
        assert len(tree.active_checkpoints[ref]) == 2

        # Demote Program to ASYNC (IDLE); dead sibling leaf under INACTIVE evicts without touching trunk or branch A.
        tree.placement.mark(ref, ProgramPlacement.ASYNC.value)
        tree.update_program_checkpoints(ref, ProgramPlacement.ASYNC)

        # Shared Full[0..1] and branch A's Mamba[3] stay valid if only branch B leaf is reclaimed under INACTIVE.
        tree.pages[branch_b[2]].program = ProgramRef("dead", 99)
        dead_evict = {blocks_b[g, 2].block_id for g in range(4)}
        tree.device.pool.evict_blocks(dead_evict)

        req_a = _program_req("ra", "prog", "aa", 4 * scheduler.block_size + 1, hashes=(1, 2, 3, 4))
        assert tree.lookup_executable(req_a).hbm_tokens == 4 * scheduler.block_size
    finally:
        scheduler.shutdown()


def test_mamba_move_block_hashes_and_publish_on_confirm():
    """Verify Mamba CoW move_block_hashes updates HybridHiRadix atomically and confirm_hiradix defers publication."""
    scheduler = _make_scheduler("qwen", gpu_blocks=64, cpu_blocks=64, step_blocks=4)
    try:
        tree = scheduler.hybrid_tree
        cache = scheduler.kv_cache_manager
        gpu = cache.block_pool
        req = _program_req("cow", "p", "a", 2 * scheduler.block_size + 1, hashes=(10, 11))
        seeded = _seed_tree_tier(tree, req.block_hashes, {0: (0, 1), 1: (1,), 2: (1,), 3: (1,)}, program="p")

        # Move group 1 Mamba block via CoW redirect.
        old_blk = seeded[1, 1]
        dst_blk = gpu.get_new_blocks(1)[0]
        gpu.move_block_hashes(old_blk, dst_blk)
        gpu.free_blocks([dst_blk])
        assert old_blk.block_hash is None
        assert tree.pages[req.block_hashes[1]].device_groups[1][dst_blk.block_id] is dst_blk

        # Schedule a request with unconfirmed blocks: staged in cache_blocks, NOT visible until confirm_hiradix.
        # In mamba_cache_mode="align", chunk 1 schedules the 2 aligned blocks (2 * block_size).
        req2 = _program_req("new", "p2", "a2", 2 * scheduler.block_size + 1, hashes=(20, 21))
        scheduler.add_request(req2)
        step = scheduler.schedule()
        assert step.num_scheduled_tokens["new"] in (2 * scheduler.block_size, 2 * scheduler.block_size + 1)
        probe_peer = _program_req("peer", "p3", "a3", 2 * scheduler.block_size + 1, hashes=(20, 21))
        assert cache.get_computed_blocks(probe_peer)[1] == 0

        # Once compute finishes and confirms, HybridHiRadix exposes the confirmed prefix.
        _drive_ack(scheduler, step, stop={"new"} if step.num_scheduled_tokens["new"] > 2 * scheduler.block_size else ())
        if "new" in scheduler.requests:
            step2 = scheduler.schedule()
            _drive_ack(scheduler, step2, stop={"new"})
        _, hbm_toks, _ = cache.get_computed_blocks(probe_peer)
        assert hbm_toks == 2 * scheduler.block_size
    finally:
        scheduler.shutdown()


def test_abort_mid_prefetch_and_quiescent_wakeup_and_host_spill():
    """Aborted mid-prefetch keeps DMA fences until worker ACK with has_pending_push_work live; Host spill never hangs."""
    scheduler = _make_scheduler("qwen", gpu_blocks=32, cpu_blocks=10)
    try:
        tree = scheduler.hybrid_tree
        offload = scheduler.hybrid_offload
        gpu = scheduler.kv_cache_manager.block_pool
        size = scheduler.block_size

        # Fill host DRAM with an INACTIVE program so spill must evict Host pages cleanly.
        dead_req = _program_req("dead", "dead", "d0", 4 * size + 1, hashes=(50, 51, 52, 53))
        _seed_tree_tier(
            tree, dead_req.block_hashes, {0: range(4), 1: (3,), 2: (3,), 3: (3,)}, host=True, program="dead"
        )
        reserved = tree._reserve_host_pages(3, frozenset())
        assert len(reserved) == 3
        tree.host.pool.free_blocks(reserved)

        # Start prefetch on a request, then abort it mid-DMA while running == [].
        req = _managed_req("abortme", "p", 3 * size + 1, hashes=(60, 61, 62))
        _seed_divergent_restore(scheduler, req)

        scheduler.add_request(req)
        step = scheduler.schedule()
        assert req.status is RequestStatus.WAITING_FOR_REMOTE_KVS
        assert req.request_id in scheduler.program_admission._native_attempts
        meta = step.kv_connector_metadata
        assert len(meta.load_gpu_blocks) == 3

        # Abort while load is in flight and scheduler has no running requests.
        scheduler.finish_requests("abortme", RequestStatus.FINISHED_ABORTED)
        assert not scheduler.running
        assert scheduler.connector.has_pending_push_work() is True
        # Loaded GPU destination blocks keep ref_cnt + DMA pins until worker ACK arrives!
        assert gpu.get_num_free_blocks() <= 31 - len(meta.load_gpu_blocks)
        assert all(gpu.dma_pins[bid] > 0 for bid in meta.load_gpu_blocks)
        assert req.request_id in scheduler.program_admission._native_attempts

        _drive_ack(scheduler, step)
        assert req.request_id not in scheduler.requests
        assert req.request_id not in scheduler.program_admission._native_attempts
        assert not offload.has_pending_prefetches()
        assert all(gpu.dma_pins[bid] == 0 for bid in meta.load_gpu_blocks)
        assert gpu.get_num_free_blocks() == 31
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize("issued", [False, True], ids=["unsent", "in-flight"])
def test_reset_releases_restore_pins_and_restores_allocatable_capacity(issued):
    scheduler = _make_scheduler("qwen", gpu_blocks=32, cpu_blocks=32)
    try:
        tree = scheduler.hybrid_tree
        cache = scheduler.kv_cache_manager
        offload = scheduler.hybrid_offload
        gpu, cpu = tree.device.pool, tree.host.pool
        size = scheduler.block_size
        req = _request("remote-reset", (1, 2, 3), 3 * size + 1)
        _, cpu_blocks = _seed_divergent_restore(scheduler, req)
        if issued:
            scheduler.add_request(req)
            step = scheduler.schedule()
            assert req.status is RequestStatus.WAITING_FOR_REMOTE_KVS
            gpu_ids = step.kv_connector_metadata.load_gpu_blocks
        else:
            assert _allocate_remote(scheduler, req) is not None
            offload.update_state_after_alloc(req, cache.get_blocks(req.request_id), 3 * size)
            gpu_ids = offload._reqs_to_load[req.request_id].transfer_meta.gpu_block_ids

        cpu_ids = [block.block_id for block in cpu_blocks.values()]
        node = tree.pages[req.block_hashes[-1]]
        assert len(gpu_ids) == len(cpu_ids) == 3
        assert all(gpu.dma_pins[bid] == 1 for bid in gpu_ids)
        assert all(cpu.dma_pins[bid] == 1 for bid in cpu_ids)
        assert offload.reset() is not issued
        if issued:
            assert all(gpu.dma_pins[bid] == 1 for bid in gpu_ids)
            assert all(cpu.dma_pins[bid] == 1 for bid in cpu_ids)
            assert all(tree.has_loading_pair(node, g) for g in tree.mamba)
            scheduler.finish_requests(req.request_id, RequestStatus.FINISHED_ABORTED)
            _drive_ack(scheduler, step)
            assert all(gpu.blocks[bid].block_hash is None for bid in gpu_ids)
            assert offload.reset()
        else:
            cache.free(req)

        assert not offload.has_pending_prefetches()
        assert not any(tree.has_loading_pair(node, g) for g in tree.mamba)
        assert not any(gpu.dma_pins)
        assert not any(cpu.dma_pins)
        assert gpu.reset_prefix_cache()
        for pool in (gpu, cpu):
            assert pool.get_num_free_blocks() == 31
            blocks = pool.get_new_blocks(31)
            assert len(blocks) == 31
            pool.free_blocks(blocks)
    finally:
        scheduler.shutdown()


def test_restore_capacity_counts_only_unpinned_gpu_dependencies():
    scheduler = _make_scheduler("qwen", gpu_blocks=32, cpu_blocks=32)
    try:
        cache = scheduler.kv_cache_manager
        pool = cache.block_pool
        req = _request("remote-capacity", (1, 2, 3, 4), 4 * scheduler.block_size + 1)
        gpu_blocks, _ = _seed_divergent_restore(scheduler, req)
        shared = gpu_blocks[0, 0]
        pool.touch([shared])
        occupied = pool.get_new_blocks(pool.get_num_free_blocks() - 5)
        # Three unpinned dependencies plus three new destinations require six free slots.
        assert _allocate_remote(scheduler, req) is None
        assert shared.ref_cnt == 1
        assert all(block.ref_cnt == 0 for key, block in gpu_blocks.items() if key != (0, 0))

        pool.free_blocks([occupied.pop()])
        assert _allocate_remote(scheduler, req) is not None
        assert shared.ref_cnt == 2
        assert pool.get_num_free_blocks() == 0
        cache.free(req)
        scheduler.hybrid_offload.release_unused_hits()
        pool.free_blocks([shared, *occupied])
        assert pool.get_num_free_blocks() == 31
    finally:
        scheduler.shutdown()


def test_gemma_4250_block_schedule_microbenchmark(record_property):
    """Ensure read-only bitmask lookup + epoch caching keeps schedule() well under 1.5 ms on 4,250-block Gemma prefixes."""
    scheduler = _make_scheduler(
        "gemma", gpu_blocks=49_152, cpu_blocks=18_000, step_blocks=512, swa_window_blocks=64, model_blocks=8192
    )
    try:
        reqs = [
            _program_req(
                f"g-{i}", f"p-{i}", f"a-{i}", 4250 * 16 + 1, hashes=range(i * 5000 + 1, i * 5000 + 4280), max_tokens=256
            )
            for i in range(6)
        ]
        for r in reqs:
            scheduler.add_request(r)

        class _Replay:
            def __init__(self, sched):
                self.sched = sched
                self.core = SimpleNamespace(
                    batch_queue=deque(),
                    batch_queue_size=2,
                    scheduler=sched,
                    model_executor=SimpleNamespace(execute_model=self.exec_model),
                    is_mm_encoder_only=False,
                    is_pooling_model=True,
                    _should_throttle_prefills=lambda: False,
                    log_error_detail=lambda _: nullcontext(),
                    capture_iteration_details=lambda _: nullcontext(),
                    _process_aborts_queue=lambda: None,
                    _attach_iteration_details=lambda *_: None,
                )

            def exec_model(self, step, *, non_block):
                assert non_block
                ids = list(step.num_scheduled_tokens)
                f = Future()
                f.set_result(
                    ModelRunnerOutput(
                        ids,
                        {rid: idx for idx, rid in enumerate(ids)},
                        [
                            []
                            if self.sched.requests[rid].num_computed_tokens < self.sched.requests[rid].num_prompt_tokens
                            else [11]
                            for rid in ids
                        ],
                    )
                )
                return f

            def step(self):
                EngineCore.step_with_batch_queue(self.core)

        replay = _Replay(scheduler)
        for _ in range(180):
            replay.step()
            dec = sum(not r.is_prefill_chunk for r in scheduler.running)
            if dec >= 6:
                break
        assert sum(not r.is_prefill_chunk for r in scheduler.running) == 6

        sched_times = []
        orig_sched = scheduler.schedule

        def timed_sched(*a, **kw):
            t0 = perf_counter()
            try:
                return orig_sched(*a, **kw)
            finally:
                sched_times.append(1000.0 * (perf_counter() - t0))

        scheduler.schedule = timed_sched
        for i in range(64):
            if i < 16:
                shared = list(range(1, 4280)) if i % 2 else list(range(100_000 + i * 5000, 100_000 + i * 5000 + 4280))
                scheduler.add_request(
                    _program_req(f"arr-{i}", f"ap-{i}", f"aa-{i}", 4250 * 16 + 1, hashes=shared, max_tokens=256)
                )
            replay.step()

        med = median(sched_times)
        record_property("v4_schedule_median_ms", med)
        assert med < 1.5, f"schedule() median {med:.3f} ms exceeded 1.5 ms"
        assert scheduler.hybrid_counters["preemptions"] == 0
    finally:
        scheduler.shutdown()
