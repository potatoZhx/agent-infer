# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

from __future__ import annotations

import json
import random
from hashlib import sha256
from types import SimpleNamespace

import pytest

try:
    from vllm.v1.core.sched.output import KVConnectorBlockState as _KVConnectorBlockState  # noqa: F401
except ImportError:
    pytest.skip("MORI engine tests require the native KVConnectorBlockState ABI", allow_module_level=True)

import torch
from vllm.v1.core.encoder_cache_manager import EncoderCacheManager
from vllm.v1.core.kv_cache_utils import BlockHash, make_block_hash_with_group_id
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.request_queue import FCFSRequestQueue
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec

from agentinfer.agentcache.mori.admission import (
    BackendObservation,
    InvalidMoriAdmission,
    MoriProgramAdmissionController,
)
from agentinfer.agentcache.mori.block_pool import MoriBlockPool
from agentinfer.agentcache.mori.bridge import MoriAsyncSchedulerBridge, MoriSyncSchedulerBridge
from agentinfer.agentcache.mori.hiradix import HiRadix, V8Protection
from agentinfer.agentcache.mori.ipc import ATTEMPT_ARG, CHILD_COUNT_ARG, CONTEXT_CHARS_ARG, PREFIX_ARG, PROGRAM_ARG
from agentinfer.agentcache.mori.kv_cache_manager import MoriKVCacheManager
from agentinfer.agentcache.mori.policy_trace import TRACE_ENV
from agentinfer.agentcache.mori.program_cache import HiRadixProgramCache
from agentinfer.agentcache.mori.schedule_batch import ScheduleBatch
from agentinfer.agentcache.mori.vllm_compat import mori_block_pool_constructor
from agentinfer.scheduling.clean_joint import CleanJointConfig, build_clean_joint_strategy
from agentinfer.scheduling.clean_joint.v8 import CleanJointV8Program
from agentinfer.scheduling.domain import ProgramRef
from tests.agentcache.mori.helpers import _request, _test_controller, backup, key
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu")


def configure_tree(tree):
    config = CleanJointConfig(version="v8")
    factors = build_clean_joint_strategy(config).initial_factors
    refs = {}
    tree.placement.current_ref = refs.get
    tree.bind_v8(factors, config)
    return refs, factors


def insert_v8(tree, hashes, ref=None, parent=None, *, pin=False):
    blocks = tree.device.pool.get_new_blocks(len(hashes))
    depth = 0 if parent is None else next(iter(tree.pages[key(parent)].device.values())).block_hash_num_tokens
    for number, block in zip(hashes, blocks, strict=True):
        depth += tree.page_size
        tree.device.pool._insert_block_hash(
            make_block_hash_with_group_id(BlockHash(key(number)), 0), block, num_tokens=depth
        )
        tree.publish(block, key(number), None if parent is None else key(parent), ref)
        parent = number
    if not pin:
        tree.device.pool.free_blocks(blocks)
    return blocks


def make_owner(cls, capacity, *, threads=128, budget=8192, version="v8", host_pages=128, page=16):
    spec = FullAttentionSpec(block_size=page, num_kv_heads=1, head_size=64, dtype=torch.float16)
    config = KVCacheConfig(capacity + 1, [], [KVCacheGroupSpec(["layer"], spec)])
    with mori_block_pool_constructor():
        manager = MoriKVCacheManager(
            config,
            max_model_len=(capacity + 1) * page,
            scheduler_block_size=page,
            hash_block_size=page,
        )
    host = MoriBlockPool(num_gpu_blocks=host_pages + 1, enable_caching=True, hash_block_size=page)
    tree = manager.hiradix = HiRadix(manager.block_pool, host, page)
    manager.block_pool.bind_hiradix_index(tree.device, authoritative=True)
    host.bind_hiradix_index(tree.host, authoritative=True)
    manager._install_hiradix_capacity_check()

    owner = cls.__new__(cls)
    owner.kv_cache_manager = manager
    owner.program_admission = MoriProgramAdmissionController(
        HiRadixProgramCache(tree), CleanJointConfig(version=version)
    )
    tree.placement.current_ref = owner.program_admission.runtime.registry.current_ref
    if version == "v8":
        tree.bind_v8(owner.program_admission.v8_factors, owner.program_admission.config)
    owner.scheduler_config = SimpleNamespace(max_num_batched_tokens=budget, enable_chunked_prefill=True)
    owner.kv_cache_config = config
    owner.max_num_scheduled_tokens = owner.max_prefill_tokens = budget
    owner.max_num_active_reqs = owner.max_num_running_reqs = threads
    owner.max_model_len = manager.max_model_len
    owner.num_sampled_tokens_per_step = 1
    owner.block_size = page
    owner.num_lookahead_tokens = 0
    owner.scheduler_reserve_full_isl = True
    owner.dense_kv = True
    owner.lora_config = None
    owner.failed_decodes = set()
    owner._pause_state = PauseState.UNPAUSED
    owner.new_token_ratio = 0.7
    owner.prefill_capacity_bound = False
    owner.waiting = FCFSRequestQueue()
    owner.kv_holding_waiting = FCFSRequestQueue()
    owner.running = []
    owner.requests = {}
    owner.deferred_waiting = set()
    owner.deferred_frees = []
    owner._inflight_prefills = set()
    owner.finished_recving_kv_req_ids = set()
    owner.failed_recving_kv_req_ids = set()
    owner.finished_req_ids = set()
    owner.finished_req_ids_dict = None
    owner.aux_output_connector = owner.ec_connector = None
    owner.defer_block_free = False
    owner.vllm_config = SimpleNamespace(kv_transfer_config=None)
    owner.encoder_cache_manager = SimpleNamespace(free=lambda request: None)
    owner.num_waiting_for_streaming_input = 0
    owner.current_step = 0
    owner.spec_decode_metrics_level = "none"
    owner.log_stats = True
    owner.connector_prefix_cache_stats = None
    owner.connector = SimpleNamespace(
        supports_divergent_local_hybrid_hits=False,
        on_new_request=lambda request: None,
        get_num_new_matched_tokens=lambda request, local: (0, False),
        update_state_after_alloc=lambda request, blocks, external: None,
    )
    return owner


def add_request(owner, request, attempt=None, program="agent", children=1):
    hashes = request.block_hashes
    for position in range(len(hashes), request.num_tokens // owner.block_size):
        parent = hashes[-1] if hashes else b""
        seed = f"{request.request_id}:{position}".encode()
        hashes.append(BlockHash(sha256(parent + seed).digest()))
    if attempt is not None:
        request.sampling_params.extra_args = {
            ATTEMPT_ARG: attempt,
            PROGRAM_ARG: program,
            PREFIX_ARG: "prefix",
            CONTEXT_CHARS_ARG: request.num_prompt_tokens,
            CHILD_COUNT_ARG: children,
        }
    owner.add_request(request)


def cpu_forward(batch):
    """Apply the native token frontier at the worker boundary of a CPU test."""
    for rid, tokens in batch.tokens.items():
        request = batch.scheduler.requests[rid]
        request.num_computed_tokens += tokens
        request.is_prefill_chunk = request.num_computed_tokens < request.num_tokens
    return SimpleNamespace(num_scheduled_tokens=batch.tokens, preempted_req_ids=set())


@pytest.fixture
def cpu_worker(monkeypatch):
    monkeypatch.setattr(ScheduleBatch, "finish", cpu_forward)


@pytest.mark.parametrize("cls", [MoriSyncSchedulerBridge, MoriAsyncSchedulerBridge])
def test_immediate_add_release_retry_and_old_sibling(cls, monkeypatch, tmp_path):
    path = tmp_path / "policy.jsonl"
    monkeypatch.setenv(TRACE_ENV, str(path))
    owner = make_owner(cls, 16)
    admission = owner.program_admission
    first, late, second, raw = [_request(name, (), 17) for name in ("first", "late", "second", "raw")]
    add_request(owner, first, "a", children=2)
    age = owner.tree_cache.v8.factors.global_factors.queued["first"]
    ref = first._mori_program_ref
    assert ref == admission.runtime.registry.current_ref("agent")
    assert owner.tree_cache.placement.has_program(ref)
    assert next(iter(owner.waiting)) is first
    assert admission.runtime.retained_request_count == 0
    add_request(owner, raw)
    assert raw._mori_program_ref is None

    retire = admission.cache.retire_v8
    with monkeypatch.context() as patch:

        def fail(_):
            raise RuntimeError("cache owner did not ACK")

        patch.setattr(admission.cache, "retire_v8", fail)
        assert admission.release("agent") is False
        assert admission.runtime.registry.current_ref("agent") == ref
        assert admission._attempts["a"].admitted
        assert owner.tree_cache.placement.has_program(ref)
    assert admission.cache.retire_v8 == retire
    assert admission.release("agent")
    add_request(owner, second, "b")
    add_request(owner, late, "a", children=2)
    assert late._mori_program_ref == ref != second._mori_program_ref
    assert admission.v8_factors.global_factors.queued["first"] == age
    assert tuple(owner.waiting) == (first, raw, second, late)
    assert admission.v8_factors.global_factors.queued["late"].sequence > age.sequence
    with pytest.raises(InvalidMoriAdmission, match="duplicate"):
        add_request(owner, late, "a", children=2)
    admission.finish("a", 88, 16, 0)
    advance = admission.v8_factors.for_program(second._mori_program_ref)
    assert advance.turns_observed == 0 and advance.attempts == {"b"}
    admission.shutdown_v8()
    admission.policy_trace.close()
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [(row["attempt"], row["status"]) for row in rows if row["event"] == "attempt_end"] == [
        ("a", "completed"),
        ("b", "cancelled"),
    ]
    assert [row["request"] for row in rows if row["event"] == "native_enqueue"] == ["first", "raw", "second", "late"]
    assert all(row["schema"] == 3 for row in rows)


@pytest.mark.parametrize("fails_after_insert", [False, True])
def test_add_failure_unwinds_only_unpublished_children(monkeypatch, fails_after_insert):
    owner = make_owner(MoriSyncSchedulerBridge, 16)
    admission = owner.program_admission
    request = _request("child", (), 17)

    def fail(_):
        raise InvalidMoriAdmission("injected native ADD error")

    if fails_after_insert:
        owner.connector.on_new_request = fail
    else:
        monkeypatch.setattr(owner, "_enqueue_waiting_request", fail)
    error = RuntimeError if fails_after_insert else InvalidMoriAdmission
    message = "inserted the child" if fails_after_insert else "injected"
    with pytest.raises(error, match=message):
        add_request(owner, request, "attempt")
    assert ("child" in owner.requests) is fails_after_insert
    assert ("child" in admission.v8_factors.global_factors.queued) is fails_after_insert
    assert ("attempt" in admission._attempts) is fails_after_insert
    assert (admission.runtime.registry.current_ref("agent") is not None) is fails_after_insert
    assert admission.runtime.retained_request_count == 0


def test_inactive_backend_and_invalid_tag_leave_no_live_group(monkeypatch):
    owner = make_owner(MoriSyncSchedulerBridge, 16)
    admission = owner.program_admission
    monkeypatch.setattr(admission.cache, "observe_backend", lambda: BackendObservation(False, None, None))
    admission.observe_backend()
    invalid = _request("invalid", (), 17)
    invalid.sampling_params.extra_args = {ATTEMPT_ARG: "incomplete"}
    with pytest.raises(InvalidMoriAdmission, match="metadata"):
        owner.add_request(invalid)
    with pytest.raises(InvalidMoriAdmission, match="unavailable"):
        add_request(owner, _request("unhealthy", (), 17), "unhealthy")
    assert not owner.requests and not admission._attempts
    assert not admission.runtime.registry.views()
    assert admission.runtime.retained_request_count == 0


@pytest.mark.parametrize("cls", [MoriSyncSchedulerBridge, MoriAsyncSchedulerBridge])
@pytest.mark.parametrize("previously_chunked", [False, True])
def test_swe_full_commitments_leave_third_50k_waiting(cls, previously_chunked, cpu_worker):
    owner = make_owner(cls, 7637, budget=8192 if previously_chunked else 58_192)
    requests = [_request(str(number), (), 50_000) for number in range(3)]
    if previously_chunked:
        add_request(owner, requests[0])
        assert owner.schedule().num_scheduled_tokens == {"0": 8192}
        assert owner.kv_cache_manager.v8_attached("0") == 512
    for request in requests[previously_chunked:]:
        add_request(owner, request)
    forwards = []
    while len(owner.running) < 2 or any(request.is_prefill_chunk for request in owner.running):
        output = owner.schedule()
        assert output.num_scheduled_tokens and not output.preempted_req_ids
        forwards.append(output.num_scheduled_tokens)
        assert tuple(owner.waiting)[-1] is requests[2]
        assert owner._full_prefill_running is None and not owner.failed_decodes
    assert {rid for row in forwards for rid in row} == {"0", "1"}
    if not previously_chunked:
        assert forwards[0] == {"0": 50_000, "1": 8192}
    assert [owner.kv_cache_manager.v8_attached(request.request_id) for request in requests] == [3125, 3125, 0]


@pytest.mark.parametrize(("capacity", "expected"), [(6, {"a", "b"}), (5, {"a"})])
def test_waiting_watermark_and_equality(capacity, expected, cpu_worker):
    owner = make_owner(MoriSyncSchedulerBridge, capacity, budget=64)
    owner.kv_cache_manager.watermark_blocks = 2
    add_request(owner, _request("a", (), 17))
    add_request(owner, _request("b", (), 17))
    assert owner.schedule().num_scheduled_tokens.keys() == expected


def test_release_never_discards_live_last_copy_without_host_destination(cache):
    refs, factors = configure_tree(cache)
    offload = _test_controller(cache)
    offload._in_flight_store_gpu_blocks = set()
    offload.enable_kv_cache_events = False
    hot = refs["p"] = ProgramRef("p", 0)
    cache.placement.register(hot)
    program = CleanJointV8Program(acting_since=10, hold_s=6)
    factors.set_program_factors(hot, program)
    factors.global_factors.update(hot, program)
    (block,) = insert_v8(cache, (1,), hot)
    filled = cache.host.pool.get_new_blocks(cache.host.free_uncached())
    context = V8Protection(protect_hot=False)
    cache.v8.begin(10, {object()})
    assert cache.stage_v8(1, context) is None
    assert block.block_id in cache.device.by_id and block.ref_cnt == 0
    assert all(block.ref_cnt == 1 for block in filled)
    assert not offload._pending_finished_stores

    cache.host.pool.free_blocks(filled[:1])
    assert cache.stage_v8(1, V8Protection()) is None
    assert cache.stage_v8(1, context) == (block.block_id,)
    assert offload._pending_finished_stores[0].gpu_block_ids == [block.block_id]
    assert cache.stage_v8(1, context) is None


def test_released_only_cold_path_drops_without_extra_host_even_after_pid_reuse(cache):
    refs, factors = configure_tree(cache)
    ref = refs["p"] = ProgramRef("p", 0)
    cache.placement.register(ref)
    factors.set_program_factors(ref, CleanJointV8Program())
    a, b = insert_v8(cache, (1, 2), ref)
    copies = backup(cache, (a, b))
    cache.device.pool.evict_blocks({b.block_id})
    cache.host.pool.evict_blocks({copies[0].block_id})
    cache.placement.release(ref)
    cache.v8.retire(ref)
    refs["p"] = ProgramRef("p", 1)
    cache.placement.register(refs["p"])
    assert cache.stage_v8(1, V8Protection()) == ()
    assert a.block_id not in cache.device.by_id and copies[1].block_id not in cache.host.by_id
    assert not cache.v8.by_node and not cache.v8.membership


def test_peek_is_read_only_and_host_warmth_erodes_within_epoch():
    owner = make_owner(MoriSyncSchedulerBridge, 2048, host_pages=2048)
    tree = owner.tree_cache
    pages = insert_v8(tree, range(1, 1537))
    host = backup(tree, pages)
    tree.device.pool.evict_blocks({block.block_id for block in pages})
    warm = _request("warm", range(1, 1537), 24_577)
    clock = tree.clock.__reduce__()
    before = [(node.accessed, node.boundary, node.load_epoch, node.write_epoch) for node in tree.pages.values()]
    assert tree.peek_prefix(warm, cache=True) == (0, 1536, False)
    assert tree.peek_prefix(warm, cache=True) == (0, 1536, False)
    assert tree.clock.__reduce__() == clock
    assert before == [(node.accessed, node.boundary, node.load_epoch, node.write_epoch) for node in tree.pages.values()]
    assert not tree._request_loads and not tree._prepared_hbm_matches and not tree._planned_load_edges
    assert all(block.ref_cnt == 0 for block in host)
    assert tree.peek_prefix(_request("aligned", range(1, 3), 32)) == (0, 1, False)
    epoch = tree.epoch
    tree.host.pool.evict_blocks({block.block_id for block in host[512:]})
    assert tree.epoch == epoch and tree.peek_prefix(warm, cache=True) == (0, 512, False)


def test_hot_owner_sets_match_exhaustive_physical_union(cache):
    refs, factors = configure_tree(cache)
    owners = [ProgramRef(str(i), 0) for i in range(5)]
    for ref in owners:
        refs[ref.program_id] = ref
        cache.placement.register(ref)
        program = CleanJointV8Program(acting_since=0, hold_s=2 + ref.generation + int(ref.program_id))
        factors.set_program_factors(ref, program)
        factors.global_factors.update(ref, program)
    pool = cache.device.pool
    labels = {}
    pinned = {}
    rng = random.Random(419)
    for step in range(100):
        victim = rng.randrange(1, 6)
        if victim not in labels:
            owner = rng.choice(owners)
            (block,) = insert_v8(cache, (victim,), owner, pin=True)
            labels[victim] = {owner}
            pinned[victim] = block
        else:
            node = cache.pages[key(victim)]
            owner = rng.choice(owners)
            block = next(iter(node.device.values()))
            action = rng.randrange(4)
            if action == 0:
                cache.v8.claim(node, owner, granted=True)
                labels[victim].add(owner)
            elif action == 1 and victim not in pinned:
                pinned[victim] = block
                pool.touch([block])
            elif action == 2 and victim in pinned:
                pool.free_blocks([pinned.pop(victim)])
            elif action == 3 and victim not in pinned:
                pool.evict_blocks({block.block_id})
                del labels[victim]
        if step in (20, 60):
            ref = owners[step // 20 - 1]
            cache.placement.release(ref)
            cache.v8.retire(ref)
        now = step / 19
        for scale in range(3):
            cache.v8.begin(now, set(range(scale)))
            expected = {
                bid
                for number, claimants in labels.items()
                for bid, block in cache.pages[key(number)].device.items()
                if not block.ref_cnt
                and bid in cache.device.ready
                and any(
                    cache.placement.has_program(ref) and now < factors.for_program(ref).hold_s * scale / 2
                    for ref in claimants
                )
            }
            assert cache.v8.hot_count(pool.get_num_free_blocks(), cache.device.free_uncached(), 8) == len(expected)


def age_waiter(owner, request, seconds):
    from dataclasses import replace

    queued = owner.tree_cache.v8.factors.global_factors.queued
    age = queued[request.request_id]
    queued[request.request_id] = replace(age, queued_since=age.queued_since - seconds)


def test_local_drain_keeps_the_original_cohort_and_services_decode(cpu_worker):
    from vllm.v1.request import RequestStatus

    owner = make_owner(MoriSyncSchedulerBridge, 16, threads=3, budget=16)
    running = _request("blocker", (), 97, max_tokens=4)
    add_request(owner, running)
    while not owner.running or running.is_prefill_chunk:
        assert owner.schedule().num_scheduled_tokens
    running.append_output_token_ids(1)

    tail = _request("tail", (), 177)
    young = _request("young", (), 17)
    add_request(owner, tail)
    add_request(owner, young)
    age_waiter(owner, tail, 281)
    first = owner.schedule().num_scheduled_tokens
    assert first == {"young": 16}
    assert owner.tree_cache.v8.drain.blockers == {"blocker"}

    younger = _request("younger", (), 17)
    add_request(owner, younger)
    assert owner.schedule().num_scheduled_tokens == {"blocker": 1}
    running.append_output_token_ids(2)
    assert owner.schedule().num_scheduled_tokens.get("young") == 1
    assert owner.tree_cache.v8.drain.blockers == {"blocker"}

    owner.running.remove(running)
    owner._inflight_prefills.discard(running)
    running.status = RequestStatus.FINISHED_ABORTED
    owner.requests.pop(running.request_id)
    owner.kv_cache_manager.free(running)
    for _ in range(3):
        if "tail" in owner.schedule().num_scheduled_tokens:
            break
    else:
        pytest.fail("aged tail missed its witnessed opening")
    assert owner.tree_cache.v8.drain is None
    assert not owner.failed_decodes


def test_large_direct_fit_occurs_before_score_rank(cpu_worker):
    owner = make_owner(MoriSyncSchedulerBridge, 10, budget=16)
    large, small = _request("large", (), 67), _request("small", (), 16)
    add_request(owner, small)
    add_request(owner, large)
    age_waiter(owner, large, 61)
    assert owner.schedule().num_scheduled_tokens == {"large": 16}


@pytest.mark.parametrize("batched", [False, True])
def test_restore_is_a_real_slot_claim_and_certified_borrowers_share_destinations(cpu_worker, batched):
    from vllm.v1.request import RequestStatus

    owner = make_owner(MoriSyncSchedulerBridge, 12, threads=2 if batched else 1, budget=64)
    tree = owner.tree_cache
    offload = _test_controller(tree)
    offload.enable_kv_cache_events = False
    offload._in_flight_store_gpu_blocks = set()
    manager = owner.kv_cache_manager
    manager.mori_batch_loads = offload.mori_batch_loads = tree.share_batch_loads = batched
    owner.connector.get_num_new_matched_tokens = offload.get_num_new_matched_tokens
    owner.connector.update_state_after_alloc = offload.update_state_after_alloc
    owner.connector.connector_scheduler = offload
    owner.prefix_replay_tokens = 0
    host = backup(tree, insert_v8(tree, (11, 12)))
    tree.device.pool.evict_blocks(set(tree.device.by_id))
    first, second = _request("first", (11, 12, 13), 49), _request("second", (11, 12, 14), 49)
    add_request(owner, first)
    add_request(owner, second)
    original_age = tree.v8.factors.global_factors.queued["first"]
    output = owner.schedule()
    (only_transfer,) = offload._reqs_to_load.values()
    assert only_transfer.request is first
    assert only_transfer.transfer_meta.cpu_block_ids == [page.block_id for page in host]
    (first_table,) = manager.get_blocks("first").blocks
    if batched:
        assert output.num_scheduled_tokens == {"first": 17, "second": 17}
        (second_table,) = manager.get_blocks("second").blocks
        assert first_table[:2] == second_table[:2]
        assert all(page.ref_cnt == 3 for page in first_table[:2])
    else:
        assert not output.num_scheduled_tokens
        assert first.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert tree.v8.factors.global_factors.queued["first"] == original_age
        assert tuple(owner.kv_holding_waiting) == (first,)
        assert not owner.schedule().num_scheduled_tokens
        assert manager.v8_attached("second") == 0
        owner.finished_recving_kv_req_ids.add(first.request_id)
        assert owner.schedule().num_scheduled_tokens == {"first": 17}
        assert "first" not in tree.v8.factors.global_factors.queued
    assert len(first_table) == (4 if batched or first.status == RequestStatus.RUNNING else 2)


@pytest.mark.parametrize("cls", [MoriSyncSchedulerBridge, MoriAsyncSchedulerBridge])
def test_v8_emits_native_output_and_keeps_async_placeholder_updates(cls, monkeypatch, tmp_path):
    path = tmp_path / "v8-physical.jsonl"
    monkeypatch.setenv(TRACE_ENV, str(path))
    owner = make_owner(cls, 8, budget=16)
    owner.policy_trace = owner.program_admission.policy_trace
    owner.policy_trace.owner = owner
    owner.use_v2_model_runner = owner.use_pp = owner.model_uses_mrope = False
    owner.needs_kv_cache_zeroing = False
    owner.prev_step_scheduled_req_ids = set()
    owner.reset_preempted_req_ids = set()
    owner.encoder_cache_manager = EncoderCacheManager(0)
    owner.connector.build_connector_meta = lambda output: None
    request = _request("child", (), 17, max_tokens=4)
    add_request(owner, request, "attempt")

    first = owner.schedule()
    assert first.num_scheduled_tokens == {"child": 16}
    (new,) = first.scheduled_new_reqs
    assert new.req_id == "child" and new.num_computed_tokens == 0
    assert new.block_ids == ([1],)
    assert request.is_prefill_chunk and request.num_output_placeholders == 0
    assert request.num_computed_tokens == request.num_in_flight_tokens == 16
    assert owner.tree_cache.v8.protection is None

    second = owner.schedule()
    assert not second.scheduled_new_reqs
    assert second.num_scheduled_tokens == {"child": 1}
    assert second.scheduled_cached_reqs.req_ids == ["child"]
    assert second.scheduled_cached_reqs.num_computed_tokens == [16]
    assert second.scheduled_cached_reqs.new_block_ids == [([2],)]
    assert request.num_computed_tokens == 17 and not request.is_prefill_chunk
    assert request.num_output_placeholders == int(cls is MoriAsyncSchedulerBridge)
    assert request not in owner._inflight_prefills
    owner.policy_trace.summary(owner.program_admission)
    owner.policy_trace.close()
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    step = next(row for row in rows if row["event"] == "v8_step")
    (row,) = step["candidates"]
    audit = dict(zip(step["candidate_columns"], row, strict=True))
    assert (audit["F"], audit["U"], audit["H"]) == (8, 8, 0)
    assert (audit["horizon"], audit["issue"], audit["tokens"]) == (2, 1, 16)
    assert next(row for row in rows if row["event"] == "summary")["future_oracle_reads"] == 0


def test_reserve_above_isolated_capacity_allows_solo_service(cpu_worker):
    owner = make_owner(MoriSyncSchedulerBridge, 4, budget=32)
    request = _request("solo", (), 33, max_tokens=4097)
    add_request(owner, request)
    assert owner.schedule().num_scheduled_tokens == {"solo": 32}
    assert owner.tree_cache.v8.capped == {"solo"}
    assert owner.schedule().num_scheduled_tokens == {"solo": 1}
    assert owner.kv_cache_manager.v8_attached("solo") == 3


def test_policy_does_not_inspect_future_suffix_or_injected_role(cpu_worker):
    class Forbidden:
        def __getattribute__(self, attribute):
            raise AssertionError(f"read forbidden policy input {attribute}")

    def history(future_suffix):
        owner = make_owner(MoriSyncSchedulerBridge, 32, budget=32)
        for name, tokens in (("plain", 31), ("other", 24)):
            request = _request(name, (), tokens)
            request.future_outputs = future_suffix
            request.future_arrivals = Forbidden()
            request.agent_role = Forbidden()
            add_request(owner, request, name, program=name)
        result = owner.schedule()
        assert owner.tree_cache.v8.factors.global_factors.future_oracle_reads == 0
        return result.num_scheduled_tokens

    assert history([Forbidden()]) == history([Forbidden(), Forbidden()])


def test_failed_host_plan_leaves_all_sources_and_existing_host_copies_intact(cache):
    refs, _ = configure_tree(cache)
    ref = refs["live"] = ProgramRef("live", 0)
    cache.placement.register(ref)
    offload = _test_controller(cache)
    offload._in_flight_store_gpu_blocks = set()
    (old,) = insert_v8(cache, (71,), ref)
    (host,) = backup(cache, [old])
    cache.device.pool.evict_blocks({old.block_id})
    cache.host.pool.get_new_blocks(cache.host.free_uncached())
    first, second = insert_v8(cache, (72, 73), ref)
    assert cache.stage_v8(2, V8Protection()) is None
    assert host.block_id in cache.host.by_id and host.ref_cnt == 0
    assert [block.ref_cnt for block in (first, second)] == [0, 0]
    assert first.block_id in cache.device.by_id and second.block_id in cache.device.by_id
    assert not offload._pending_finished_stores


def test_inline_writeback_publishes_backing_before_reusing_source(cache):
    refs, _ = configure_tree(cache)
    ref = refs["live"] = ProgramRef("live", 0)
    cache.placement.register(ref)
    offload = _test_controller(cache)
    offload._in_flight_store_gpu_blocks = set()
    offload.enable_kv_cache_events = False
    a, b = insert_v8(cache, (17, 18), ref)
    hashes = [a.block_hash, b.block_hash]
    copies = []

    def inline(sources, destinations):
        for src, dst in zip(sources, destinations, strict=True):
            assert cache.device.pool.blocks[src].ref_cnt == 1
            assert cache.host.pool.blocks[dst].ref_cnt == 1
        copies.append((sources.copy(), destinations.copy()))

    offload.inline_eviction_writeback = inline
    before = cache.device.free_uncached()
    assert cache.stage_v8(2, V8Protection()) == ()
    assert copies[0][0] == [b.block_id, a.block_id]
    assert cache.device.free_uncached() == before + 2
    assert not cache.evictions_pending()
    assert [next(iter(cache.pages[key(number)].host.values())).block_hash for number in (17, 18)] == hashes
    assert not cache.device.by_id
