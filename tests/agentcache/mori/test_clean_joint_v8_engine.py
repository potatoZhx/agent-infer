# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

from __future__ import annotations

import json
import random
from hashlib import sha256
from time import monotonic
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
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import RequestStatus

from agentinfer.agentcache.mori.admission import (
    BackendObservation,
    InvalidMoriAdmission,
    MoriProgramAdmissionController,
)
from agentinfer.agentcache.mori.block_pool import MoriBlockPool
from agentinfer.agentcache.mori.bridge import MoriAsyncSchedulerBridge, MoriSyncSchedulerBridge
from agentinfer.agentcache.mori.hiradix import HiRadix, V8Protection, _OwnerBucket
from agentinfer.agentcache.mori.ipc import ATTEMPT_ARG, CHILD_COUNT_ARG, CONTEXT_CHARS_ARG, PREFIX_ARG, PROGRAM_ARG
from agentinfer.agentcache.mori.kv_cache_manager import MoriKVCacheManager
from agentinfer.agentcache.mori.policy_trace import TRACE_ENV, PolicyTrace
from agentinfer.agentcache.mori.program_cache import HiRadixProgramCache
from agentinfer.agentcache.mori.schedule_batch import ScheduleBatch
from agentinfer.agentcache.mori.scheduler import PrefillBatch, _V8Commitments
from agentinfer.agentcache.mori.vllm_compat import mori_block_pool_constructor
from agentinfer.scheduling.clean_joint import CleanJointConfig, build_clean_joint_strategy
from agentinfer.scheduling.clean_joint.v8 import CleanJointV8Program, DrainWitness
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


def add_acting_program(tree, name, *, since, hold_s):
    ref = ProgramRef(name, 0)
    current_ref = tree.placement.current_ref
    tree.placement.current_ref = lambda pid: ref if pid == name else current_ref(pid)
    tree.placement.register(ref)
    program = CleanJointV8Program(acting_since=since, hold_s=hold_s)
    tree.v8.factors.set_program_factors(ref, program)
    tree.v8.factors.global_factors.update(ref, program)
    return ref


def install_cpu_writeback(tree):
    controller = _test_controller(tree)
    controller._in_flight_store_gpu_blocks = set()
    controller.enable_kv_cache_events = False
    return controller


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
    if version in ("v8", "v9"):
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
    return SimpleNamespace(
        num_scheduled_tokens=batch.tokens,
        preempted_req_ids=set(),
        has_sync_kv_loads=batch.has_sync_kv_loads,
    )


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


@pytest.mark.parametrize("aged", [False, True])
def test_hot_pages_require_an_idle_retry_or_aged_bypass(cpu_worker, monkeypatch, aged):
    owner = make_owner(MoriSyncSchedulerBridge, 12)
    tree = owner.tree_cache
    offload = install_cpu_writeback(tree)
    offload.inline_eviction_writeback = lambda *_: None
    monkeypatch.setattr("agentinfer.agentcache.mori.schedule_batch.monotonic", lambda: 1000.0)
    running = _request("running", (), 17, max_tokens=32)
    add_request(owner, running, "resident")
    assert owner.schedule().num_scheduled_tokens == {"running": 17}
    running.append_output_token_ids(1)
    hot = add_acting_program(tree, "hot", since=999, hold_s=100)
    hot_ids = {block.block_id for block in insert_v8(tree, range(1, 9), hot)}
    waiter = _request("waiter", (), 65)
    add_request(owner, waiter)
    tree.v8.factors.global_factors.enqueue("waiter", 719.0 if aged else 999.0, None)
    retries = []
    retry = owner._v8_retry_reclaim

    def observe_retry(selected, failures, ledger, batch):
        retries.append(tuple(ledger.requests))
        return retry(selected, failures, ledger, batch)

    monkeypatch.setattr(owner, "_v8_retry_reclaim", observe_retry)
    if aged:
        assert owner.schedule().num_scheduled_tokens == {"waiter": 65}
        assert hot_ids - tree.device.by_id.keys()
    else:
        assert owner.schedule().num_scheduled_tokens == {"running": 1}
        assert hot_ids <= tree.device.by_id.keys()
        assert not retries
        owner.running.remove(running)
        running.status = RequestStatus.FINISHED_ABORTED
        owner.kv_cache_manager.free(running)
        # Retain the prior heat view to exercise the idle escape even when
        # the normal idle pass would have zero heat protection.
        begin = tree.v8.begin
        monkeypatch.setattr(tree.v8, "begin", lambda now, _: begin(now, {hot}))
        assert owner.schedule().num_scheduled_tokens == {"waiter": 65}
        assert hot_ids - tree.device.by_id.keys()
        assert retries == [()]


@pytest.mark.parametrize("aged_tail", [False, True])
def test_hbm_return_bypasses_hot_commitment_but_respects_tail_drain(cpu_worker, monkeypatch, tmp_path, aged_tail):
    trace_path = tmp_path / "hbm-return.jsonl"
    monkeypatch.setenv(TRACE_ENV, str(trace_path))
    monkeypatch.setattr("agentinfer.agentcache.mori.bridge.monotonic", lambda: 1000.0)
    monkeypatch.setattr("agentinfer.agentcache.mori.schedule_batch.monotonic", lambda: 1000.0)
    owner = make_owner(MoriSyncSchedulerBridge, 2001, host_pages=2001)
    owner.policy_trace = owner.program_admission.policy_trace
    owner.policy_trace.owner = owner
    tree = owner.tree_cache
    copies = []
    install_cpu_writeback(tree).inline_eviction_writeback = lambda sources, _: copies.append(sources.copy())

    insert_v8(tree, range(1, 501))
    running = _request("running", range(1, 501), 500 * owner.block_size + 1, max_tokens=4)
    add_request(owner, running, "resident", program="resident")
    assert owner.schedule().num_scheduled_tokens == {"running": 1}
    running.append_output_token_ids(1)

    prompt = 1050 * owner.block_size - 1
    returning = _request("returning", range(1, 1001), prompt)
    cold = _request("cold", (), prompt)
    add_request(owner, returning, "returner", program="returner")
    add_request(owner, cold)
    prefix = insert_v8(tree, range(501, 1001), returning._mori_program_ref, parent=500)
    hot = add_acting_program(tree, "hot", since=999, hold_s=100)
    hot_blocks = insert_v8(tree, range(1001, 2001), hot)
    if aged_tail:
        tail = _request("tail", (), 1900 * owner.block_size - 1)
        add_request(owner, tail)
        age_waiter(owner, tail, 281)

    assert tree.device.free_uncached() == 0
    assert tree.device.pool.get_num_free_blocks() == 1500
    assert len(tree.v8_match(returning)[0]) == 1000
    output = owner.schedule()
    owner.policy_trace.close()
    step = [row for row in map(json.loads, trace_path.read_text().splitlines()) if row["event"] == "v8_step"][-1]
    assert (step["F"], step["H"], step["debt"]) == (1500, 1000, 0)
    candidates = {row[0]: dict(zip(step["candidate_columns"], row, strict=True)) for row in step["candidates"]}
    assert candidates["returning"]["mode"] == "hbm_return_bypass"
    assert candidates["cold"]["reason"] == "physical_commitment"
    assert running in owner.running and not output.preempted_req_ids
    assert {block.block_id for block in prefix} <= tree.device.by_id.keys()
    if aged_tail:
        assert output.num_scheduled_tokens == {"running": 1}
        assert step["drain"] == "tail" and step["blockers"] == ["running"]
        assert candidates["returning"]["reason"] == "tail_drain"
        assert not copies and returning in owner.waiting
    else:
        assert output.num_scheduled_tokens == {"returning": 50 * owner.block_size - 1}
        assert returning in owner.running and cold in owner.waiting
        assert copies == [[block.block_id for block in reversed(hot_blocks[-50:])]]


def test_hbm_return_and_reclaim_relief_break_waiting_reclaim_deadlock(cpu_worker, monkeypatch, tmp_path):
    trace_path = tmp_path / "reclaim-relief.jsonl"
    monkeypatch.setenv(TRACE_ENV, str(trace_path))
    monkeypatch.setattr("agentinfer.agentcache.mori.bridge.monotonic", lambda: 1000.0)
    monkeypatch.setattr("agentinfer.agentcache.mori.schedule_batch.monotonic", lambda: 1000.0)
    owner = make_owner(MoriSyncSchedulerBridge, 2001, host_pages=2001)
    owner.policy_trace = owner.program_admission.policy_trace
    owner.policy_trace.owner = owner
    tree = owner.tree_cache
    copies = []
    install_cpu_writeback(tree).inline_eviction_writeback = lambda sources, _: copies.append(sources.copy())

    insert_v8(tree, range(1, 501))
    running = _request("running", range(1, 501), 500 * owner.block_size + 1, max_tokens=4)
    add_request(owner, running, "resident", program="resident")
    assert owner.schedule().num_scheduled_tokens == {"running": 1}
    running.append_output_token_ids(1)

    # F=1500 = 500 (returning retention=3) + 400 (other_waiter retention=3) + 600 (hot ACTING).
    # deficit < 0 for returning (F-H=900 >= demand=50+repins=500), yet 0 reclaimable pages under protect_hot=True.
    returning = _request("returning", range(1, 1001), 1050 * owner.block_size - 1)
    other_waiter = _request("other_waiter", range(1001, 1401), 1800 * owner.block_size - 1)
    small_cold = _request("small_cold", (), 120 * owner.block_size - 1)
    add_request(owner, returning, "returner", program="returner")
    add_request(owner, other_waiter, "other_waiter", program="other_waiter")
    add_request(owner, small_cold)
    ret_prefix = insert_v8(tree, range(501, 1001), returning._mori_program_ref, parent=500)
    other_prefix = insert_v8(tree, range(1001, 1401), other_waiter._mori_program_ref)
    hot = add_acting_program(tree, "hot", since=999, hold_s=100)
    hot_blocks = insert_v8(tree, range(1401, 2001), hot)

    assert tree.device.free_uncached() == 0
    assert tree.device.pool.get_num_free_blocks() == 1500
    output = owner.schedule()
    owner.policy_trace.close()
    step = [row for row in map(json.loads, trace_path.read_text().splitlines()) if row["event"] == "v8_step"][-1]
    assert (step["F"], step["H"], step["debt"]) == (1500, 600, 0)
    candidates = {row[0]: dict(zip(step["candidate_columns"], row, strict=True)) for row in step["candidates"]}
    assert candidates["returning"]["mode"] == "hbm_return_bypass"
    assert candidates["returning"]["reason"] is None
    assert returning in owner.running and not output.preempted_req_ids
    assert {block.block_id for block in ret_prefix} <= tree.device.by_id.keys()
    assert {block.block_id for block in other_prefix} <= tree.device.by_id.keys()
    assert set(copies[0]) <= {block.block_id for block in hot_blocks}


@pytest.mark.parametrize("ack", ["completed", "returned_first", "aborted"])
def test_native_completion_protects_pages_before_the_api_report(monkeypatch, ack):
    clock = [1000.0]
    monkeypatch.setattr("agentinfer.agentcache.mori.scheduler.monotonic", lambda: clock[0])
    monkeypatch.setattr("agentinfer.agentcache.mori.schedule_batch.monotonic", lambda: clock[0])
    monkeypatch.setattr("agentinfer.scheduling.runtime.time.monotonic", lambda: clock[0])
    owner = make_owner(MoriSyncSchedulerBridge, 12)
    owner.use_v2_model_runner = owner.use_pp = owner.model_uses_mrope = False
    owner.needs_kv_cache_zeroing = owner.return_sampling_mask = owner.log_stats = False
    owner.prev_step_scheduled_req_ids = set()
    owner.reset_preempted_req_ids = set()
    owner.grammar_compile_error_reqs = set()
    owner.encoder_cache_mismatch_reqs = set()
    owner.encoder_cache_manager = EncoderCacheManager(0)
    owner.structured_output_manager = SimpleNamespace(accept_tokens=lambda *_: True)
    owner.kv_event_publisher = SimpleNamespace(publish=lambda _: None)
    owner.perf_metrics = None
    owner.connector.build_connector_meta = lambda _: None
    owner.connector.request_finished = lambda *_: (False, None)
    owner.connector.get_kv_connector_stats = lambda: None
    owner.connector.take_events = lambda: []
    tree = owner.tree_cache
    copies = []
    install_cpu_writeback(tree).inline_eviction_writeback = lambda sources, _: copies.extend(sources)
    resident = _request("R0", (), 17, max_tokens=8)
    finishing = _request("R1", (), 129)
    add_request(owner, resident, "resident", program="resident")
    add_request(owner, finishing, "first")
    scheduled = owner.schedule()
    assert scheduled.num_scheduled_tokens == {"R0": 17, "R1": 129}
    ref = finishing._mori_program_ref
    program = tree.v8.factors.for_program(ref)
    (allocated,) = owner.kv_cache_manager.get_blocks("R1").blocks
    finishing_ids = {block.block_id for block in allocated[:-1]}
    assert len(finishing_ids) == 8
    assert all(tree.device.pool.blocks[block_id].ref_cnt == 1 for block_id in finishing_ids)
    add_request(owner, _request("R2", (), 81))

    if ack == "aborted":
        assert owner.finish_requests("R1", RequestStatus.FINISHED_ABORTED) == [finishing]
        owner.program_admission.cancel("first")
        assert not program.native_acting and not program.open_tool_gap and program.turns_observed == 0
        assert not program.hazard._spells
        return

    ids = ["R0", "R1"]
    result = owner.update_from_output(scheduled, ModelRunnerOutput(ids, {"R0": 0, "R1": 1}, [[101], [102]]))
    assert result[0].outputs[1].finished
    assert "R1" not in owner.requests and resident in owner.running
    assert program.native_acting and program.acting_since == clock[0]
    assert not program.open_tool_gap and program.last_tokens == 130 and program.turns_observed == 0
    free = tree.device.pool.get_num_free_blocks()
    assert tree.v8.hot_count(free, tree.device.free_uncached(), 12) == len(finishing_ids)
    assert all(tree.v8.is_hot(tree.device.by_id[block_id]) for block_id in finishing_ids)
    tree.v8.begin(clock[0], set())
    assert tree.v8.hot_count(free, tree.device.free_uncached(), 12) == len(finishing_ids)
    tree.v8.note_native_completion(ref, "first", 999, clock[0] + 0.0001)
    assert (program.acting_since, program.last_tokens) == (1000.0, 130)
    assert tree.plan_v8(1, V8Protection()) is None
    clock[0] += 0.0001
    assert owner.schedule().num_scheduled_tokens == {"R0": 1}
    assert finishing_ids <= tree.device.by_id.keys()
    assert not copies

    if ack == "returned_first":
        clock[0] += 0.001
        add_request(owner, _request("new", (), 33), "next")
        assert not program.native_acting and program.acting_since is None
    clock[0] = 1000.005
    owner.program_admission.finish("first", 131, 129, 0)
    owner.program_admission.finish("first", 132, 129, 0)
    assert not program.native_acting and (program.turns_observed, program.last_tokens) == (1, 131)
    if ack == "completed":
        assert program.acting_since == 1000.0 and program.open_tool_gap
        clock[0] = 1000.010
        add_request(owner, _request("new", (), 33), "next")
        assert list(program.hazard._spells) == [(pytest.approx(0.010), True)]
        assert list(tree.v8.factors.global_factors.hazard._spells) == list(program.hazard._spells)
    else:
        assert program.acting_since is None and not program.open_tool_gap
        assert not program.hazard._spells


@pytest.mark.parametrize(("host_pages", "stores"), [(512, 256), (64, 64)])
def test_decode_shortfall_stages_one_retired_batch_up_to_available_host_space(monkeypatch, host_pages, stores):
    owner = make_owner(MoriSyncSchedulerBridge, 513, host_pages=host_pages)
    tree = owner.tree_cache
    offload = install_cpu_writeback(tree)
    cold = add_acting_program(tree, "cold", since=0, hold_s=1)
    hot = add_acting_program(tree, "hot", since=10, hold_s=100)
    blocks = insert_v8(tree, range(1, 513), cold)
    (hot_block,) = insert_v8(tree, (513,), hot)
    tree.v8.begin(10, {hot})
    queued, copies = [], []
    queue_writeback = offload.queue_writeback

    def queue(sources, destinations):
        queued.append(sources.copy())
        queue_writeback(sources, destinations)

    def retired(sources, destinations):
        assert all(tree.device.pool.blocks[src].ref_cnt == 1 for src in sources)
        copies.append((len(sources), len(destinations)))

    def blocking(*_):
        pytest.fail("idle cached blocks used the blocking writeback path")

    monkeypatch.setattr(offload, "queue_writeback", queue)
    offload.inline_eviction_writeback = blocking
    offload.inline_retired_writeback = retired
    assert tree.device.free_uncached() == 0
    assert tree.plan_v8(1, V8Protection()).stores == [blocks[-1].block_id]
    assert tree.stage_v8(1, V8Protection()) == ()
    assert queued == [[block.block_id for block in reversed(blocks[-stores:])]]
    assert copies == [(stores, stores)]
    assert tree.device.free_uncached() - 1 == stores - 1
    assert hot_block.block_id in tree.device.by_id


@pytest.mark.parametrize("has_hot", [True, False])
def test_decode_reclaim_prefers_hot_acting_over_ready_waiting(cpu_worker, has_hot):
    owner = make_owner(MoriSyncSchedulerBridge, 1025 if has_hot else 513, host_pages=512)
    tree = owner.tree_cache
    copies = []
    install_cpu_writeback(tree).inline_eviction_writeback = lambda sources, _: copies.append(sources.copy())
    running = _request("running", (), owner.block_size, max_tokens=2)
    add_request(owner, running, "resident", program="resident")
    assert owner.schedule().num_scheduled_tokens == {"running": owner.block_size}
    running.append_output_token_ids(1)

    waiter = _request("ready", range(1, 513), 512 * owner.block_size + 1)
    add_request(owner, waiter, "waiter", program="waiter")
    ready_blocks = insert_v8(tree, range(1, 513), waiter._mori_program_ref)
    if has_hot:
        hot = add_acting_program(tree, "hot", since=10, hold_s=100)
        hot_blocks = insert_v8(tree, range(513, 1025), hot)
        assert tree.v8.priority(tree.pages[key(1024)], False, False)[1] == 2
    tree.v8.begin(10, {running._mori_program_ref})
    assert owner._v8_ready(waiter) and tree.v8.priority(tree.pages[key(512)], False, False)[1] == 3
    assert tree.device.free_uncached() == 0
    assert tree.plan_v8(1, V8Protection()) is None

    selected = ScheduleBatch(owner, False)
    ledger = _V8Commitments(owner, [], [running], [])
    owner._v8_resident(selected, [running], ledger, PrefillBatch(), prefill=False)

    assert selected.tokens == {"running": 1}
    victim = hot_blocks if has_hot else ready_blocks
    assert copies == [[block.block_id for block in reversed(victim[-256:])]]
    if has_hot:
        assert {block.block_id for block in ready_blocks} <= tree.device.by_id.keys()
    assert tree.device.free_uncached() == 255


def test_protected_reclaim_pads_with_cold_host_victims_when_host_is_full():
    tree = make_owner(MoriSyncSchedulerBridge, 300, host_pages=300).tree_cache
    offload = install_cpu_writeback(tree)
    copies = []
    offload.inline_eviction_writeback = lambda sources, _: copies.append(sources.copy())
    cold = add_acting_program(tree, "cold", since=0, hold_s=1)
    host_only = insert_v8(tree, range(1, 301), cold)
    backup(tree, host_only)
    tree.device.pool.evict_blocks({block.block_id for block in host_only})
    blocks = insert_v8(tree, range(301, 601), cold)
    tree.v8.begin(10, {cold})
    assert tree.host.free_uncached() == tree.device.free_uncached() == 0
    context = V8Protection()
    plan = tree.plan_v8(1, context)
    assert len(plan.stores) == len(plan.host_victims) == 1
    assert tree.stage_v8(1, context) == ()
    assert copies == [[block.block_id for block in reversed(blocks[-256:])]]
    assert tree.device.free_uncached() - 1 == 255
    assert tree.host.free_uncached() == 0


@pytest.mark.parametrize("cheapest_pages", [100, 300])
def test_forced_reclaim_pads_only_the_cheapest_hot_suffix(cheapest_pages):
    tree = make_owner(MoriSyncSchedulerBridge, cheapest_pages + 300, host_pages=300).tree_cache
    offload = install_cpu_writeback(tree)
    copies = []
    offload.inline_eviction_writeback = lambda sources, _: copies.append(sources.copy())
    cheap = add_acting_program(tree, "cheap", since=10, hold_s=100)
    costly = add_acting_program(tree, "costly", since=10, hold_s=100)
    tree.v8.factors.for_program(costly).turns_observed = 3
    a = insert_v8(tree, range(1, cheapest_pages + 1), cheap)
    b = insert_v8(tree, range(301, 601), costly)
    tree.v8.begin(10, {cheap, costly})
    assert tree.plan_v8(1, V8Protection()) is None
    assert tree.stage_v8(1, V8Protection(protect_hot=False)) == ()
    assert copies == [[block.block_id for block in reversed(a[-256:])]]
    assert {block.block_id for block in b} <= tree.device.by_id.keys()
    assert tree.device.free_uncached() - 1 == min(256, cheapest_pages) - 1


def test_v8_cached_paths_follow_explicit_device_and_host_invalidation(cache):
    configure_tree(cache)
    a, b, c = insert_v8(cache, (71, 72, 73))
    host_a, host_b, _ = backup(cache, [a, b, c])
    context = V8Protection()
    assert cache.plan_v8(1, context).discard == [c.block_id]
    cache.device.pool.evict_blocks({a.block_id})
    assert cache.plan_v8(1, context).discard == [c.block_id]
    cache.host.pool.evict_blocks({host_b.block_id})
    assert cache.plan_v8(1, context) is None
    backup(cache, [b])
    assert cache.plan_v8(1, context).discard == [c.block_id]
    cache.host.pool.evict_blocks({host_a.block_id})
    assert cache.plan_v8(1, context) is None


def test_reclaim_padding_leaves_hot_running_and_shared_pages_on_device():
    owner = make_owner(MoriSyncSchedulerBridge, 6, host_pages=8)
    tree = owner.tree_cache
    offload = install_cpu_writeback(tree)
    offload.inline_eviction_writeback = lambda *_: None
    cold = add_acting_program(tree, "cold", since=0, hold_s=1)
    other_cold = add_acting_program(tree, "other-cold", since=0, hold_s=1)
    hot = add_acting_program(tree, "hot", since=10, hold_s=100)
    active = add_acting_program(tree, "active", since=None, hold_s=0)
    cold_blocks = insert_v8(tree, (1, 2, 3), cold)
    (active_block,) = insert_v8(tree, (4,), active)
    (shared_block,) = insert_v8(tree, (5,), cold)
    tree.v8.claim(tree.pages[key(5)], other_cold)
    (hot_block,) = insert_v8(tree, (6,), hot)
    tree.v8.begin(10, {active})
    assert tree.stage_v8(1, V8Protection(protect_hot=False)) == ()
    assert all(block.block_id not in tree.device.by_id for block in cold_blocks)
    assert tree.device.by_id.keys() == {active_block.block_id, shared_block.block_id, hot_block.block_id}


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


def test_released_suffix_keeps_a_protected_host_descendant(cache):
    configure_tree(cache)
    ref = add_acting_program(cache, "released", since=0, hold_s=1)
    blocks = insert_v8(cache, (1, 2, 3, 4), ref)
    copies = backup(cache, blocks[1:3])
    cache.placement.release(ref)
    cache.v8.retire(ref)
    protected = V8Protection(host=frozenset({copies[1].block_id}))
    assert cache.plan_v8(4, protected) is None
    assert {block.block_id for block in blocks} == cache.device.by_id.keys()
    assert {block.block_id for block in copies} == cache.host.by_id.keys()
    assert cache.stage_v8(4, V8Protection()) == ()
    assert not cache.pages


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


@pytest.mark.parametrize("wake", ["completion", "heat", "direct_fit", "score", "swap"])
def test_v8_steady_decode_reuses_one_admission_miss_for_50_steps(cpu_worker, monkeypatch, tmp_path, wake):
    monkeypatch.setenv(TRACE_ENV, str(tmp_path / "decode.jsonl"))
    now = 1000.0
    monkeypatch.setattr("agentinfer.agentcache.mori.schedule_batch.monotonic", lambda: now)
    owner = make_owner(MoriSyncSchedulerBridge, 64)
    owner.policy_trace = owner.program_admission.policy_trace
    owner.policy_trace.owner = owner
    tree = owner.tree_cache
    running = [_request(f"decode-{i}", (), 320, max_tokens=128) for i in range(2)]
    for request in running:
        add_request(owner, request, request.request_id)
    assert owner.schedule().num_scheduled_tokens == {request.request_id: 320 for request in running}
    if wake == "heat":
        hot = add_acting_program(tree, "hot", since=now, hold_s=40)
        insert_v8(tree, (1,), hot)
    for i in range(14):
        request = _request(f"wait-{i}", (), 384)
        add_request(owner, request)
        tree.v8.factors.global_factors.enqueue(request.request_id, now, None)

    counts = {}

    def spy(target, name):
        original = getattr(target, name)
        counts[name] = 0

        def count(*args, **kwargs):
            counts[name] += 1
            return original(*args, **kwargs)

        monkeypatch.setattr(target, name, count)

    for name in ("_v8_order", "_v8_audit", "_v8_fit", "_v8_drain_fits", "_v8_retry_reclaim"):
        spy(owner, name)
    for name in ("peek_prefix", "v8_match", "plan_v8"):
        spy(tree, name)

    def decode():
        for request in running:
            request.append_output_token_ids(1)
        return owner.schedule().num_scheduled_tokens

    assert decode() == {request.request_id: 1 for request in running}
    assert counts == {
        "_v8_order": 1,
        "_v8_audit": 14,
        "_v8_fit": 14,
        "_v8_drain_fits": 0,
        "_v8_retry_reclaim": 0,
        "peek_prefix": 14,
        "v8_match": 14,
        "plan_v8": 0,
    }
    first = counts.copy()
    for _ in range(49):
        now += 0.005
        assert decode() == {request.request_id: 1 for request in running}
    assert counts == first
    if wake == "completion":
        completed = running.pop()
        owner.running.remove(completed)
        completed.status = RequestStatus.FINISHED_ABORTED
        owner.kv_cache_manager.free(completed)
    else:
        now = 1000.0 + {"heat": 20, "score": 45, "direct_fit": 65, "swap": 80}[wake]
    assert decode()
    assert counts["_v8_order"] == 2
    owner.policy_trace.close()


def test_v8_steady_decode_reuses_admission_miss_during_active_tail_drain(cpu_worker, monkeypatch, tmp_path):
    monkeypatch.setenv(TRACE_ENV, str(tmp_path / "drain-miss.jsonl"))
    now = 1000.0
    monkeypatch.setattr("agentinfer.agentcache.mori.schedule_batch.monotonic", lambda: now)
    owner = make_owner(MoriSyncSchedulerBridge, 64, host_pages=64)
    owner.policy_trace = owner.program_admission.policy_trace
    owner.policy_trace.owner = owner
    tree = owner.tree_cache
    running = _request("blocker", (), 20 * owner.block_size, max_tokens=128)
    add_request(owner, running, "blocker")
    assert owner.schedule().num_scheduled_tokens == {"blocker": 20 * owner.block_size}

    tail = _request("tail", (), 50 * owner.block_size - 1)
    younger = _request("younger", (), 20 * owner.block_size - 1)
    add_request(owner, tail)
    add_request(owner, younger)
    tree.v8.factors.global_factors.enqueue(tail.request_id, now - 85.0, None)
    tree.v8.factors.global_factors.enqueue(younger.request_id, now, None)

    counts = {}

    def spy(target, name):
        original = getattr(target, name)
        counts[name] = 0

        def count(*args, **kwargs):
            counts[name] += 1
            return original(*args, **kwargs)

        monkeypatch.setattr(target, name, count)

    for name in ("_v8_order", "_v8_drain_fits"):
        spy(owner, name)
    spy(tree, "plan_v8")

    def decode():
        running.append_output_token_ids(1)
        return owner.schedule().num_scheduled_tokens

    assert decode() == {"blocker": 1}
    assert tree.v8.drain is not None and tree.v8.drain.child == "tail"
    first = counts.copy()
    assert first["_v8_order"] == 1 and first["_v8_drain_fits"] >= 1
    for _ in range(49):
        now += 0.005
        assert decode() == {"blocker": 1}
    assert counts == first

    owner.running.remove(running)
    running.status = RequestStatus.FINISHED_ABORTED
    owner.kv_cache_manager.free(running)
    assert owner.schedule().num_scheduled_tokens == {"tail": 50 * owner.block_size - 1}
    assert counts["_v8_order"] == 2
    owner.policy_trace.close()


def test_v8_order_places_hbm_return_above_direct_fit_and_below_swap(cpu_worker, monkeypatch):
    now = 1000.0
    owner = make_owner(MoriSyncSchedulerBridge, 256, host_pages=256)
    tree = owner.tree_cache
    state = tree.v8.factors.global_factors

    fresh_cold = _request("fresh_cold", (), 40 * owner.block_size - 1)
    direct_cold = _request("direct_cold", (), 40 * owner.block_size - 1)
    hbm_return = _request("hbm_return", range(1, 31), 40 * owner.block_size - 1)
    aged_swap = _request("aged_swap", (), 40 * owner.block_size - 1)
    insert_v8(tree, range(1, 31))
    state.enqueue(aged_swap.request_id, now - 85.0, None)
    state.enqueue(direct_cold.request_id, now - 70.0, None)
    state.enqueue(fresh_cold.request_id, now - 1.0, None)
    state.enqueue(hbm_return.request_id, now, None)

    ranked = owner._v8_order([fresh_cold, direct_cold, hbm_return, aged_swap], now)
    assert [req.request_id for req in ranked] == ["aged_swap", "hbm_return", "direct_cold", "fresh_cold"]


def test_v8_trace_emits_only_admission_drain_debt_and_signature_changes(tmp_path):
    path = tmp_path / "steps.jsonl"
    trace = PolicyTrace(path, "clean_joint_v8")
    request = _request("waiter", (), 17)
    audit = (8, 8, 0, (0, 0, False))
    offer = SimpleNamespace(tokens=1, horizon=2, capped=False, repins=0, host_pages=0, issue=1, watermark=0, reserve=0)

    def step(reason="physical_commitment", mode="normal", drain=None, debt=0, skip=False):
        if not skip:
            trace.v8_candidate(request, 0, mode, reason, offer, audit, 1, 0, 0, drain)
        trace.v8_step(
            free=8, unused=8, hot=0, outstanding={}, debt=debt, tokens={}, drain=drain, admissions_skipped=skip
        )

    step()
    step()
    step(skip=True)
    step(mode="aged_bypass")
    step(reason="active_slots")
    drain = DrainWitness("waiter", frozenset({"resident"}))
    step(reason="active_slots", drain=drain)
    step(reason="active_slots", drain=drain)
    step(reason="active_slots")
    step(reason="active_slots", debt=1)
    step(reason="active_slots", debt=1)
    step(reason=None)
    step(reason=None)
    trace.close()
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    steps = [row for row in rows if row["event"] == "v8_step"]
    assert len(steps) == 9
    assert [row["blockers"] for row in steps if row["drain"] == "waiter"] == [["resident"]]
    assert [row["debt"] for row in steps if row["debt"]] == [1, 1]
    assert [row["reason"] for row in rows if row["event"] == "native_blocked"] == [
        "physical_commitment",
        "active_slots",
    ]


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


def test_v9_causal_native_decisions_under_future_suffix_perturbation(cpu_worker, monkeypatch):
    class Unobservable:
        def __getattribute__(self, name):
            raise AssertionError(f"future or injected metadata was read: {name}")

    now = 100.0
    ticks = iter(range(0, 1_000_000_000, 10))
    monkeypatch.setattr("agentinfer.agentcache.mori.clean_joint_v9.perf_counter_ns", lambda: next(ticks))
    monkeypatch.setattr("agentinfer.agentcache.mori.schedule_batch.monotonic", lambda: now)

    def history(suffix, names):
        nonlocal now
        now = 100.0
        owner = make_owner(MoriSyncSchedulerBridge, 64, budget=64, version="v9")
        for (rid, tokens), program in zip((("a", 17), ("b", 33), ("c", 63)), names, strict=True):
            child = _request(rid, (), tokens)
            child.future_outputs = suffix
            child.future_arrivals = Unobservable()
            child.agent_role = Unobservable()
            add_request(owner, child, rid, program=program)
        decisions = []
        for _ in range(3):
            decisions.append(owner.schedule().num_scheduled_tokens)
            for request in owner.running:
                if not request.is_prefill_chunk:
                    request.append_output_token_ids(1)
            now += 0.01
        assert owner.tree_cache.v8.v9.report(1)["future_oracle_reads"] == 0
        return decisions

    assert history([Unobservable()], ("opaque", "root", "child")) == history(
        [Unobservable(), Unobservable()], ("some:deep/role", "opaque-cold", "root:terminal")
    )


def test_v91_cold_reclaim_never_strands_pending_backing(cpu_worker):
    from agentinfer.agentcache.mori.hiradix import _EvictionPlan

    owner = make_owner(MoriSyncSchedulerBridge, 16, version="v9", host_pages=1)
    tree = owner.tree_cache
    install_cpu_writeback(tree)
    parent, child = insert_v8(tree, (1, 2))
    context = V8Protection(protect_hot=False)
    orphan = _EvictionPlan(discard=[parent.block_id], stores=[child.block_id], cold={parent.block_id})
    assert tree.stage_v8(2, context, plan=orphan) is None
    assert parent.block_id in tree.device.by_id and child.block_id in tree.device.by_id
    tree.v8.begin(0.2, set())
    controller = tree.cache_controller
    controller._in_flight_store_gpu_blocks.add(child.block_id)
    assert tree.plan_v8(2, context) is None
    controller._in_flight_store_gpu_blocks.clear()
    tree.v8.v9.physical.page_bytes = 1 << 30
    tree.v8.begin(0.3, set())
    plan = tree.plan_v8(2, context)
    assert plan.cold == {parent.block_id, child.block_id}
    assert tree.stage_v8(2, context, plan=plan) == ()


def test_v91_non_retiring_store_defers_resident_exhaustion(cpu_worker, monkeypatch):
    owner = make_owner(MoriSyncSchedulerBridge, 64, version="v9")
    tree = owner.tree_cache
    resident = _request("resident", (), 17, max_tokens=16)
    add_request(owner, resident)
    assert owner.schedule().num_scheduled_tokens == {"resident": 17}
    resident.append_output_token_ids(1)
    controller = install_cpu_writeback(tree)
    controller._in_flight_store_gpu_blocks.add(63)
    monkeypatch.setattr(owner.kv_cache_manager, "v8_count", lambda *args: 64)
    monkeypatch.setattr(tree, "plan_v8", lambda *args: None)
    selected = SimpleNamespace(tokens={})
    owner._v8_exhausted_resident([], [resident], selected)
    assert "resident" not in owner.failed_decodes
    controller._in_flight_store_gpu_blocks.clear()
    owner._v8_exhausted_resident([], [resident], selected)
    assert "resident" in owner.failed_decodes


def test_r6_bucket_counters_follow_native_pins_backing_and_owner_transfer():
    owner = make_owner(MoriSyncSchedulerBridge, 32, version="v9")
    tree, index = owner.tree_cache, owner.tree_cache.v8
    ref = add_acting_program(tree, "resident", since=0.1, hold_s=0)
    replacement = add_acting_program(tree, "returner", since=0.1, hold_s=0)
    blocks = insert_v8(tree, (1, 2, 3), ref)
    (copy,) = backup(tree, blocks[-1:])
    page = tree.device.by_id[blocks[-1].block_id]

    def check(backed, unbacked):
        assert all(b.dev_backed + b.dev_unbacked == b.ready for b in index.buckets.values())
        assert sum(b.dev_backed for b in index.buckets.values()) == backed
        assert sum(b.dev_unbacked for b in index.buckets.values()) == unbacked

    check(1, 2)
    index.claim(page, replacement)
    check(1, 2)
    tree.host.pool.touch([copy])
    check(0, 3)
    tree.host.pool.free_blocks([copy])
    check(1, 2)
    tree.device.pool.touch(blocks[-1:])
    check(0, 2)
    tree.device.pool.free_blocks(blocks[-1:])
    check(1, 2)
    tree.device.pool.evict_blocks({blocks[-1].block_id})
    check(0, 2)
    assert sum(b.host_only for b in index.buckets.values()) == 1
    tree.host.pool.evict_blocks({copy.block_id})
    assert sum(b.host_only for b in index.buckets.values()) == 0


def test_r63b_host_pin_transitions_keep_v9_device_leaf_backing_current():
    tree = make_owner(MoriSyncSchedulerBridge, 16, version="v9").tree_cache
    (device,) = insert_v8(tree, (1,))
    (host,) = backup(tree, [device])
    page = tree.device.by_id[device.block_id]
    bucket = tree.v8.by_node[page]
    assert page in bucket.dev_leaves[1] and page not in bucket.dev_leaves[0]

    tree.host.pool.touch([host])
    assert page in bucket.dev_leaves[0] and page not in bucket.dev_leaves[1]

    tree.host.pool.free_blocks([host])
    assert page in bucket.dev_leaves[1] and page not in bucket.dev_leaves[0]


def test_r63b_prefix_memo_ignores_unrelated_leaves_and_tracks_waiter_frontier():
    tree = make_owner(MoriSyncSchedulerBridge, 16, version="v9").tree_cache
    index = tree.v8
    waiter = _request("waiter", (1, 2, 3), 49)
    revision = index.prefix_revision
    assert tree.peek_prefix(waiter, cache=True) == (0, 0, False)
    assert index.wait_next_hashes == {key(1)}

    insert_v8(tree, (10,), pin=True)
    assert index.prefix_revision == revision
    insert_v8(tree, (1,))
    assert index.prefix_revision == revision + 1 and not index.wait_next_hashes
    assert tree.peek_prefix(waiter, cache=True) == (1, 0, False)
    assert index.wait_next_hashes == {key(2)}

    insert_v8(tree, (11,), parent=10, pin=True)
    assert index.prefix_revision == revision + 1
    assert tree.peek_prefix(waiter, cache=True) == (1, 0, False)
    insert_v8(tree, (2,), parent=1)
    assert index.prefix_revision == revision + 2 and not index.wait_next_hashes
    assert tree.peek_prefix(waiter, cache=True) == (2, 0, False)


def test_r63b_decode_retry_schedules_request_blocked_by_hot_protection(cpu_worker):
    owner = make_owner(MoriSyncSchedulerBridge, 8, version="v9")
    tree = owner.tree_cache
    within_page = _request("within-page", (), 15, max_tokens=2)
    needs_page = _request("needs-page", (), 16, max_tokens=2)
    for request in (within_page, needs_page):
        add_request(owner, request)
    assert owner.schedule().num_scheduled_tokens == {"within-page": 15, "needs-page": 16}
    for request in (within_page, needs_page):
        request.append_output_token_ids(1)

    hot = add_acting_program(tree, "hot", since=0.0, hold_s=10)
    cold = add_acting_program(tree, "cold", since=0.0, hold_s=0)
    hot_blocks = insert_v8(tree, (1,), hot)
    backup(tree, hot_blocks)
    insert_v8(tree, range(2, 7), cold)
    tree.v8.begin(1.0, {hot})
    assert tree.device.free_uncached() == 0
    assert tree.plan_v8(1, V8Protection()) is None

    selected = ScheduleBatch(owner, False)
    ledger = _V8Commitments(owner, [], [within_page, needs_page], [])
    owner._v8_resident(selected, [within_page, needs_page], ledger, PrefillBatch(), prefill=False)
    assert selected.tokens == {"within-page": 1, "needs-page": 1}
    assert hot_blocks[0].block_id not in tree.device.by_id


def test_r63b_hybrid_offer_tracks_prefix_without_the_dense_check():
    owner = make_owner(MoriSyncSchedulerBridge, 16, version="v9")
    owner.dense_kv = False
    tree = owner.tree_cache
    waiter = _request("waiter", (1,), 17)
    ledger = _V8Commitments(owner, [], [], [])
    offer, _ = owner._v8_offer(waiter, ledger, 64)
    assert not offer.protection.match[0] and tree.v8.wait_next_hashes == {key(1)}

    blocks = insert_v8(tree, (1,), pin=True)
    offer, _ = owner._v8_offer(waiter, ledger, 64)
    assert offer.protection.match[0] == blocks


def test_r63b_zero_loss_tier_zero_reclaim_admits_zero_gain_waiter(cpu_worker):
    owner = make_owner(MoriSyncSchedulerBridge, 64, version="v9")
    tree, policy = owner.tree_cache, owner.tree_cache.v8.v9
    short = _request("short", (), 17, max_tokens=2)
    long = _request("long", (), 17, max_tokens=64)
    for request in (short, long):
        add_request(owner, request)
    assert owner.schedule().num_scheduled_tokens == {"short": 17, "long": 17}
    for request in (short, long):
        request.append_output_token_ids(1)
    released = add_acting_program(tree, "released", since=0.0, hold_s=0)
    blocks = insert_v8(tree, range(1, 61), released)
    tree.placement.release(released)
    tree.v8.retire(released)
    assert tree.device.free_uncached() == 0
    assert policy.tier_costs(tree.v8.by_node[tree.device.by_id[blocks[-1].block_id]])[0] == 0
    assert policy.quote(3) == 0
    waiter = _request("waiter", (), 33, max_tokens=8)
    add_request(owner, waiter)
    assert owner.schedule().num_scheduled_tokens == {"waiter": 33}
    assert policy.total_winner_plans == 1 and policy.rejected == policy.pos == 0
    assert tree.v8.released_ready == 57


def test_r6_only_the_highest_rate_winner_is_planned_and_staged(cpu_worker, monkeypatch):
    owner = make_owner(MoriSyncSchedulerBridge, 512, budget=8192, version="v9")
    tree = owner.tree_cache
    resident = _request("resident", (), 17, max_tokens=128)
    add_request(owner, resident)
    assert owner.schedule().num_scheduled_tokens == {"resident": 17}
    resident.append_output_token_ids(1)
    ref = add_acting_program(tree, "cached", since=monotonic(), hold_s=0)
    blocks = insert_v8(tree, range(1, 511), ref)
    backup(tree, blocks[-32:])
    add_request(owner, _request("slow", (), 5000, max_tokens=127))
    add_request(owner, _request("warm", range(1, 101), 1850, max_tokens=127))
    native_plan = tree.plan_v8
    planned = []

    def plan(shortage, context, **kwargs):
        planned.append(context.request.request_id)
        return native_plan(shortage, context, **kwargs)

    monkeypatch.setattr(tree, "plan_v8", plan)
    result = owner.schedule()
    assert set(result.num_scheduled_tokens) == {"warm"}
    assert planned == ["warm"]
    report = tree.v8.v9.report(0)
    assert report["pos"] == 1 and report["loser_plans"] == 0 and report["winner_plans"] == 1


def test_r6_native_plan_spends_host_victims_only_once():
    owner = make_owner(MoriSyncSchedulerBridge, 24, version="v9", host_pages=2)
    tree = owner.tree_cache
    controller = install_cpu_writeback(tree)
    controller.inline_eviction_writeback = lambda *_: None
    tree.v8.v9.physical.page_bytes = 16
    sources = insert_v8(tree, (1,)) + insert_v8(tree, (2,))
    copies = backup(tree, sources)
    tree.device.pool.evict_blocks({b.block_id for b in sources})
    refs = [add_acting_program(tree, f"holder-{i}", since=0.0, hold_s=0) for i in range(2)]
    for i, ref in enumerate(refs):
        tree.v8.v9.state.prefixes[ref] = (b"prefix",) * 500
        insert_v8(tree, (3 + i,), ref)
    context = V8Protection(protect_hot=False)
    plan = tree.plan_v8(2, context)
    assert len(plan.stores) == 2
    assert len(plan.host_victims) == 2 and set(plan.host_victims) == {copy.block_id for copy in copies}
    assert tree.stage_v8(2, context, plan=plan) == ()
    assert tree.host.free_uncached() == 0 and len(tree.host.by_id) == 2


def test_r63_host_only_counts_non_leaves_and_survives_owner_transfer():
    tree = make_owner(MoriSyncSchedulerBridge, 16, version="v9").tree_cache
    index = tree.v8
    first = add_acting_program(tree, "first", since=0, hold_s=0)
    second = add_acting_program(tree, "second", since=0, hold_s=0)
    blocks = insert_v8(tree, (1, 2), first)
    copies = backup(tree, blocks)
    stem, leaf = (tree.device.by_id[b.block_id] for b in blocks)
    tree.device.pool.evict_blocks({b.block_id for b in blocks})
    bucket = index.by_node[stem]
    assert bucket.host_only == 2 and set(bucket.host_leaves) == {leaf}

    index.claim(leaf, second)
    shared = index.by_node[stem]
    assert shared.host_only == 2 and set(shared.host_leaves) == {leaf}
    assert bucket not in index.reclaimable
    tree.host.pool.touch(copies[:1])
    assert shared.host_only == 1 and set(shared.host_leaves) == {leaf}
    tree.host.pool.free_blocks(copies[:1])
    replica = insert_v8(tree, (1,), second, pin=True)[0]
    assert shared.host_only == 1 and stem.host_only == 0
    tree.device.pool.evict_blocks({replica.block_id})
    assert shared.host_only == 2 and set(shared.host_leaves) == {leaf}
    tree.host.pool.evict_blocks({copies[1].block_id})
    assert shared.host_only == 1 and set(shared.host_leaves) == {stem}


def test_r63_restore_preserves_active_hold_and_invalidates_prices():
    tree = make_owner(MoriSyncSchedulerBridge, 16, version="v9").tree_cache
    index, policy = tree.v8, tree.v8.v9
    ref = add_acting_program(tree, "restored", since=1.0, hold_s=4.0)
    insert_v8(tree, (1, 2), ref)
    policy.state.enqueue("returning", 1.0, ref)
    index.begin(2.0, {ref})
    policy.quote(1, protect_hot=False)
    spell = index.spells[ref]
    tree.collect_restored_host("returning", [1], [1], set(), {})
    assert policy.state.restored[ref] == 2.0
    assert not policy.prices and not index.price_changes
    assert policy.price_epoch is policy.price_order_key is policy.no_admit is None
    assert index.spells[ref] == spell and index.totals == [2, 2]
    index.begin(3.0, {ref})
    assert index.totals == [0, 2]
    index.begin(5.0, {ref})
    assert index.totals == [0, 0] and ref not in index.spells


@pytest.mark.parametrize("extra_batch", [0, 1])
@pytest.mark.parametrize("controller", [False, True])
def test_r63_never_cold_discards_live_last_copy(extra_batch, controller):
    tree = make_owner(MoriSyncSchedulerBridge, 16, version="v9", host_pages=1).tree_cache
    if controller:
        install_cpu_writeback(tree)
        source = insert_v8(tree, (1,))
        (copy,) = backup(tree, source)
        tree.device.pool.evict_blocks({source[0].block_id})
    ref = add_acting_program(tree, "live", since=0.0, hold_s=0)
    (live,) = insert_v8(tree, (2,), ref)
    context = V8Protection(protect_hot=False, host=frozenset({copy.block_id}) if controller else frozenset())
    assert tree.plan_v8(1, context, extra_batch=extra_batch) is None
    assert live.block_id in tree.device.by_id


def test_r63_quote_reuses_price_order_and_reads_live_supply(monkeypatch):
    tree = make_owner(MoriSyncSchedulerBridge, 16, version="v9", host_pages=1).tree_cache
    install_cpu_writeback(tree)
    index, policy = tree.v8, tree.v8.v9
    expensive, cheap = (_OwnerBucket(frozenset(), dev_backed=2) for _ in range(2))
    middle = _OwnerBucket(frozenset(), dev_unbacked=1, host_only=1)
    costs = {
        expensive: (2, 0.7, 0.7, 0, float("inf")),
        cheap: (2, 0.1, 0.1, 0, float("inf")),
        middle: (2, 0.2, 0.2, 0.5, float("inf")),
    }
    monkeypatch.setattr(policy, "tier_costs", costs.__getitem__)
    index.buckets = dict(enumerate((expensive, middle, cheap)))
    write = policy.physical.transfer(1, tree.page_size, "d2h")
    assert policy.quote(3) == pytest.approx(0.4 + write)
    assert policy.host_order is None
    order = policy.backed_order
    elapsed = policy.quote_elapsed
    index.revision += 1
    index.readiness += 1
    cheap.dev_backed -= 1
    assert policy.quote(3) == pytest.approx(1.0 + write)
    assert policy.backed_order is order and policy.quote_elapsed > elapsed
    index.running_scale, cheap.half = 1, 1
    assert policy.quote(1) == pytest.approx(0.2 + write)
    assert policy.quote(1, protect_hot=False) == pytest.approx(0.1)
    assert policy.quote(0) == 0.0
    new = _OwnerBucket(frozenset(), nodes=1, dev_backed=1)
    requested_prices = []

    def price(bucket):
        requested_prices.append(bucket)
        return 2, 0.05, 0.05, 0, float("inf")

    monkeypatch.setattr(policy, "tier_costs", price)
    index.buckets[3] = new
    index.price_changes.update(dict.fromkeys((new, expensive)))
    assert policy.quote(1) == pytest.approx(0.05)
    assert requested_prices == [new]


def test_r63_quote_picks_up_device_ready_bucket_from_host_only():
    tree = make_owner(MoriSyncSchedulerBridge, 16, version="v9").tree_cache
    index, policy = tree.v8, tree.v8.v9
    returning = add_acting_program(tree, "returning", since=0.0, hold_s=0)
    resident = add_acting_program(tree, "resident", since=0.0, hold_s=0)
    host_sources = insert_v8(tree, (1, 2), returning)
    backup(tree, host_sources)
    tree.device.pool.evict_blocks({block.block_id for block in host_sources})
    bucket = index.by_node[tree.pages[key(1)]]
    (backed,) = insert_v8(tree, (3,), resident)
    backup(tree, [backed])

    assert bucket.ready == 0 and bucket.host_only == 2
    assert bucket in index.reclaimable
    assert policy.quote(2) == float("inf")
    assert len(policy.backed_order) == 2

    insert_v8(tree, (1,), returning)
    assert bucket.ready == bucket.host_only == 1
    assert bucket in index.reclaimable and bucket in policy.prices
    resident_bucket = index.by_node[tree.device.by_id[backed.block_id]]
    expected = policy.tier_costs(bucket)[2] + policy.tier_costs(resident_bucket)[2]
    assert policy.quote(2) == pytest.approx(expected)


def test_r63_released_supply_is_quoted_without_sorting():
    tree = make_owner(MoriSyncSchedulerBridge, 16, version="v9").tree_cache
    index, policy = tree.v8, tree.v8.v9
    ref = add_acting_program(tree, "released", since=0.0, hold_s=0)
    blocks = insert_v8(tree, (1, 2, 3), ref)
    tree.placement.release(ref)
    index.retire(ref)
    assert index.released_ready == 3
    assert policy.quote(3) == 0 and policy.price_order_key is None
    tree.device.pool.touch(blocks[:1])
    assert index.released_ready == 2
    assert policy.quote(3) == float("inf")
    tree.device.pool.free_blocks(blocks[:1])
    tree.device.pool.evict_blocks({block.block_id for block in blocks})
    assert index.released_ready == 0


@pytest.mark.parametrize("action", ["backed", "store"])
def test_r63_quote_matches_undiscounted_plan(action):
    tree = make_owner(MoriSyncSchedulerBridge, 16, version="v9", host_pages=1).tree_cache
    policy = tree.v8.v9
    ref = add_acting_program(tree, "live", since=19, hold_s=0)
    tree.v8.factors.for_program(ref).last_tokens = 8_000
    tree.v8.now = 20
    (device,) = insert_v8(tree, (1,), ref)
    if action == "backed":
        backup(tree, [device])
    else:
        install_cpu_writeback(tree)
        old = add_acting_program(tree, "old-host", since=3, hold_s=0)
        tree.v8.factors.for_program(old).last_tokens = 2_000
        (source,) = insert_v8(tree, (2,), old)
        (copy,) = backup(tree, [source])
        tree.device.pool.evict_blocks({source.block_id})
    context = V8Protection(protect_hot=False, request=_request("waiter", (), 16))
    plan = tree.plan_v8(1, context)
    assert plan.stores == ([device.block_id] if action == "store" else [])
    assert plan.host_victims == ([copy.block_id] if action == "store" else [])
    assert not plan.cold
    loss = policy.exact_loss(plan)
    assert loss > 0 and policy.quote(1, protect_hot=False) == pytest.approx(loss)


def test_r63_economic_hold_and_right_censored_price():
    tree = make_owner(MoriSyncSchedulerBridge, 16, version="v9", page=32).tree_cache
    index, policy = tree.v8, tree.v8.v9
    state, model = policy.state, policy.physical
    model.page_bytes = 16_000_000
    ref = add_acting_program(tree, "live", since=1.0, hold_s=0)
    prog = index.factors.for_program(ref)
    prog.last_tokens, prog.turns_observed, prog.open_tool_gap = 4096, 2, True
    prog.hazard.observe(3.0, returned=True)
    pages = prog.last_tokens // tree.page_size
    assert state.physical is model and state.page_size == 32 and model.width == 2
    assert state.hold_time(prog, 1) == pytest.approx(0.5 * model.transfer(pages * 2, 32, "h2d") * 7.5)
    model.width = 1
    assert state.hold_time(prog, 1) == pytest.approx(0.5 * model.transfer(pages * 2, 32, "h2d") * 7.5)
    model.width = 2
    assert state.hold_time(prog, 2) > state.hold_time(prog, 1)
    previous = state.hold_time(prog, 1)
    model.observe_step(0.014, 0, 6, 0.0)
    assert state.hold_time(prog, 1) > previous
    assert model.hold_seconds(1, 32, 0) == 0.25 and model.hold_seconds(1_000_000, 32, 1) == 6.0

    index.now = 7.0
    (block,) = insert_v8(tree, (1,), ref)
    bucket = index.by_node[tree.device.by_id[block.block_id]]
    tier, density, cb, ch, cold = policy.tier_costs(bucket)
    assert tier == 2 and cold == float("inf")
    assert density == pytest.approx(prog.maturity * prog.hazard.rate(6, live_exposure_s=6))
    state.restored[ref] = index.now
    policy.invalidate_prices()
    hit = min(model.transfer(1, 32, "h2d"), model.prefill(prog.last_tokens) / pages)
    assert policy.tier_costs(bucket) == (tier, density, hit, ch, cold)
    assert cb < policy.tier_costs(bucket)[2]
    assert policy.report(0)["future_oracle_reads"] == 0


@pytest.mark.parametrize("boundary", ["host", "shared", "held", "pinned"])
def test_r6_store_walk_matches_heap_plan_at_parent_boundary(boundary):
    tree = make_owner(MoriSyncSchedulerBridge, 24, version="v9", host_pages=2 if boundary == "host" else 3).tree_cache
    controller = install_cpu_writeback(tree)
    controller.inline_eviction_writeback = lambda *_: None
    policy = tree.v8.v9
    policy.physical.page_bytes = 16
    ref = add_acting_program(tree, "holder", since=0.0, hold_s=0)
    policy.state.prefixes[ref] = (b"prefix",) * 500
    stem, parent, leaf = insert_v8(tree, (1, 2, 3), ref)
    held = frozenset({stem.block_id}) if boundary == "held" else frozenset()
    context = V8Protection(device=held, protect_hot=False)
    if boundary == "shared":
        tree.device.by_id[stem.block_id].shared = True
        insert_v8(tree, (4,), ref, parent=1, pin=True)
    elif boundary == "pinned":
        tree.device.pool.touch([stem])

    fast = tree.plan_v8(2, context)
    # Padding disables the direct walk. Each boundary makes the extra slot unavailable.
    slow = tree.plan_v8(2, context, extra_batch=1)
    assert fast == slow
    assert fast.stores == [leaf.block_id, parent.block_id]
    assert tree.v9_reachable(fast, context)
    assert tree.plan_v8(3, context) is None
    assert tree.stage_v8(2, context, plan=fast) == ()
    assert tree.host.free_uncached() == (0 if boundary == "host" else 1)
    assert stem.block_id in tree.device.by_id
    assert all(block.block_id not in tree.device.by_id for block in (parent, leaf))


def test_r63_rejected_winner_does_not_stage_or_plan_a_loser(cpu_worker, monkeypatch):
    owner = make_owner(MoriSyncSchedulerBridge, 512, version="v9")
    tree, policy = owner.tree_cache, owner.tree_cache.v8.v9
    resident = _request("resident", (), 17, max_tokens=128)
    add_request(owner, resident)
    assert owner.schedule().num_scheduled_tokens == {"resident": 17}
    resident.append_output_token_ids(1)
    insert_v8(tree, range(1, 511))
    for name in ("waiter", "loser"):
        add_request(owner, _request(name, (), 500, max_tokens=80))

    monkeypatch.setattr(policy, "quote", lambda *args, **kwargs: 0.0)
    monkeypatch.setattr(policy, "exact_loss", lambda plan: float("inf"))
    stages = []
    monkeypatch.setattr(tree, "stage_v8", lambda *args, **kwargs: stages.append(args))
    assert owner.schedule().num_scheduled_tokens == {"resident": 1}
    assert not stages
    assert policy.rejected == policy.max_winner_plans == policy.total_winner_plans == 1
    assert policy.loser_plans == policy.pos == 0


def test_r63_multi_admits_direct_requests_without_planning(cpu_worker, monkeypatch):
    owner = make_owner(MoriSyncSchedulerBridge, 512, version="v9")
    called = []
    monkeypatch.setattr(owner.tree_cache, "plan_v8", lambda *args, **kwargs: called.append(args))
    for name in ("one", "two", "three"):
        add_request(owner, _request(name, (), 160, max_tokens=80))
    assert owner.schedule().num_scheduled_tokens == dict.fromkeys(("one", "two", "three"), 160)
    assert not called and owner.tree_cache.v8.v9.max_winner_plans == 0


def test_r61_drain_allows_safe_backfill_and_prioritizes_large_tail(cpu_worker):
    owner = make_owner(MoriSyncSchedulerBridge, 4096, threads=4, version="v9")
    running = _request("blocker", (), 30_000, max_tokens=128)
    add_request(owner, running)
    while running.num_computed_tokens < running.num_prompt_tokens:
        assert owner.schedule().num_scheduled_tokens
    running.append_output_token_ids(1)

    tail = _request("tail", (), 43_000, max_tokens=16)
    young = _request("young", (), 512, max_tokens=64)
    oversized = _request("oversized-backfill", (), 24_000, max_tokens=64)
    for request in (tail, young, oversized):
        add_request(owner, request)
    age_waiter(owner, tail, int(owner.tree_cache.v8.config.swap_wait_s) + 1)
    assert set(owner.schedule().num_scheduled_tokens) == {"young"}
    assert owner.tree_cache.v8.drain.blockers == {"blocker"}
    assert "oversized-backfill" not in owner.schedule().num_scheduled_tokens
    assert owner.tree_cache.v8.drain.blockers == {"blocker"}

    owner.running.remove(running)
    owner._inflight_prefills.discard(running)
    running.status = RequestStatus.FINISHED_ABORTED
    owner.requests.pop(running.request_id)
    owner.kv_cache_manager.free(running)
    assert "tail" in owner.schedule().num_scheduled_tokens
    assert owner.tree_cache.v8.drain is None and not owner.failed_decodes


def test_r61_released_host_suffix_is_cold_dropped_under_v9():
    tree = make_owner(MoriSyncSchedulerBridge, 24, version="v9", host_pages=2).tree_cache
    install_cpu_writeback(tree)
    ref = add_acting_program(tree, "released", since=0, hold_s=0)
    stem, leaf = insert_v8(tree, (1, 2), ref)
    (copy,) = backup(tree, [leaf])
    tree.device.pool.evict_blocks({leaf.block_id})
    tree.placement.release(ref)
    tree.v8.retire(ref)
    context = V8Protection(protect_hot=False, request=_request("donor", (), 16))
    plan = tree.plan_v8(1, context)
    assert plan.discard == [stem.block_id] and not plan.stores
    assert plan.host_victims == [copy.block_id] and plan.steps == [(stem.block_id, 1)]
    assert tree.v9_reachable(plan, context) and tree.stage_v8(1, context, plan=plan) == ()
    assert not tree.pages


def test_r61_full_host_store_walk_matches_heap_plan():
    tree = make_owner(MoriSyncSchedulerBridge, 24, version="v9", host_pages=3).tree_cache
    controller = install_cpu_writeback(tree)
    controller.inline_eviction_writeback = lambda *_: None
    host_sources = insert_v8(tree, (1, 2, 3))
    copies = backup(tree, host_sources)
    tree.device.pool.evict_blocks({block.block_id for block in host_sources})
    ref = add_acting_program(tree, "returning", since=0, hold_s=0)
    tree.v8.v9.state.prefixes[ref] = (b"prefix",) * 500
    stem, parent, leaf = insert_v8(tree, (4, 5, 6), ref)
    context = V8Protection(device=frozenset({stem.block_id}), protect_hot=False)
    assert tree.host.free_uncached() == 0
    plan = tree.plan_v8(2, context)
    assert plan == tree.plan_v8(2, context, extra_batch=1)
    assert plan.stores == [leaf.block_id, parent.block_id]
    assert plan.host_victims == [copies[2].block_id, copies[1].block_id]
    assert tree.v9_reachable(plan, context) and tree.stage_v8(2, context, plan=plan) == ()


def test_r63c_batched_h2d_ack_preserves_restored_owner_after_dequeue():
    tree = make_owner(MoriSyncSchedulerBridge, 16, version="v9", host_pages=4).tree_cache
    index, policy = tree.v8, tree.v8.v9
    ref = add_acting_program(tree, "restored", since=1.0, hold_s=4.0)
    (source,) = insert_v8(tree, (1,), ref)
    (host_copy,) = backup(tree, [source])
    tree.device.pool.evict_blocks({source.block_id})
    (dst,) = tree.device.pool.get_new_blocks(1)
    tree.host.pool.touch([host_copy])

    policy.state.enqueue("returning", 1.0, ref)
    tree.reserve_load("returning", [dst.block_id], [host_copy.block_id])
    policy.state.dequeue("returning")
    tree.release_load("returning")
    index.begin(2.0, {ref})
    before_context_pages = policy.physical.context_pages
    tree.collect_restored_host("returning", [dst.block_id], [host_copy.block_id], set(), {})

    assert policy.state.restored[ref] == 2.0
    assert policy.physical.context_pages == before_context_pages + 1


def test_r63c_idle_reset_clears_v9_previous_forward():
    owner = make_owner(MoriSyncSchedulerBridge, 16, version="v9")
    policy = owner.tree_cache.v8.v9
    policy.previous_forward = True
    owner._reset_idle_ratio()
    assert policy.previous_forward is False


def test_r63d_first_overlap_eliminates_high_batch_procrastination(cpu_worker, monkeypatch):
    from agentinfer.scheduling.clean_joint.v9 import batching_gain

    owner = make_owner(MoriSyncSchedulerBridge, 512, budget=2048, version="v9", host_pages=512)
    tree, policy = owner.tree_cache, owner.tree_cache.v8.v9
    install_cpu_writeback(tree).inline_eviction_writeback = lambda *_: None
    monkeypatch.setattr(ScheduleBatch, "finish", cpu_forward)
    policy.physical.page_bytes = 16
    policy.physical.t0 = 0.005
    policy.output_estimate = 250.0
    # 7 short-to-medium + 1 long running request: first + incoming <= longest (batching_gain == 0), yet first > 0.
    for i in range(8):
        req = _request(f"r{i}", tuple(range(1 + i * 8, 9 + i * 8)), 128, max_tokens=250 if i == 0 else 118)
        add_request(owner, req, f"r{i}")
    assert len(owner.schedule().num_scheduled_tokens) == 8
    for r in owner.running:
        r.append_output_token_ids(1)
    # Fill remaining free slots with evictable unbacked pages so incoming must win an economic eviction.
    free_slots = tree.device.free_uncached()
    assert free_slots > 2
    fill = add_acting_program(tree, "fill", since=99.0, hold_s=0.0)
    insert_v8(tree, range(1000, 1000 + free_slots - 2), fill)
    first = min(policy.remaining(r) for r in owner.running)
    longest = max(policy.remaining(r) for r in owner.running)
    incoming = _request("inc", (), 256, max_tokens=118)
    assert batching_gain(first, longest, policy.remaining(incoming), policy.physical.t0) == 0.0
    assert min(policy.remaining(incoming), first) * policy.physical.t0 == pytest.approx(0.585)
    add_request(owner, incoming, "inc")
    assert "inc" in owner.schedule().num_scheduled_tokens
    assert policy.total_winner_plans == 1 and policy.pos == 1


def test_r63d_dram_warm_bounded_wait_admits_short_output_with_host_headroom(monkeypatch):
    from agentinfer.agentcache.mori import admission, bridge, schedule_batch, scheduler
    from agentinfer.scheduling import program_registry, runtime

    now = 99.0
    vt = SimpleNamespace(monotonic=lambda: now)
    for mod in (bridge, schedule_batch, scheduler):
        monkeypatch.setattr(mod, "monotonic", vt.monotonic)
    for mod in (admission, program_registry, runtime):
        monkeypatch.setattr(mod, "time", vt)
    monkeypatch.setattr(ScheduleBatch, "finish", cpu_forward)
    owner = make_owner(MoriSyncSchedulerBridge, 16, budget=512, version="v9", host_pages=32)
    tree, policy = owner.tree_cache, owner.tree_cache.v8.v9
    connector = install_cpu_writeback(tree)
    owner.kv_cache_manager.mori_batch_loads = connector.mori_batch_loads = tree.share_batch_loads = True
    owner.connector.get_num_new_matched_tokens = connector.get_num_new_matched_tokens
    owner.connector.update_state_after_alloc = connector.update_state_after_alloc
    owner.connector.connector_scheduler = connector
    connector.inline_eviction_writeback = lambda *_: None
    policy.physical.page_bytes = 100_000_000
    policy.physical.bw_d2h = policy.physical.bw_h2d = 25e9
    policy.physical.t0 = 0.005
    ret = add_acting_program(tree, "ret", since=90.0, hold_s=1.0)
    fill = add_acting_program(tree, "fill", since=99.0, hold_s=0.5)
    # Seed 8 DRAM-only pages, admit a 1-step runner (2 blocks), then 10 unbacked HBM victim pages (3 free).
    dram_src = insert_v8(tree, range(100, 108), ret)
    assert backup(tree, dram_src)
    tree.device.pool.evict_blocks({b.block_id for b in dram_src})
    runner = _request("run", tuple(range(50, 52)), 32, max_tokens=1)
    add_request(owner, runner, "run")
    assert "run" in owner.schedule().num_scheduled_tokens
    insert_v8(tree, range(1, 11), fill)
    now = 100.0
    req = _request("warm_dram", tuple(range(100, 109)), 160, max_tokens=13)
    add_request(owner, req, "warm_dram", program="ret")
    b_dma = policy.physical.transfer(7, tree.page_size, "d2h") + policy.physical.transfer(7, tree.page_size, "h2d")
    wait_thr = max(4.0, b_dma)
    assert 0.05 < b_dma < 4.0
    now = 100.0 + b_dma + 1e-4
    assert "warm_dram" not in owner.schedule().num_scheduled_tokens
    now = 100.0 + wait_thr + 1e-4
    assert "warm_dram" in owner.schedule().num_scheduled_tokens


def test_r63d_commit_rejection_records_no_admit_backoff(cpu_worker, monkeypatch):
    owner = make_owner(MoriSyncSchedulerBridge, 512, version="v9")
    tree, policy = owner.tree_cache, owner.tree_cache.v8.v9
    resident = _request("resident", (), 17, max_tokens=128)
    add_request(owner, resident)
    assert owner.schedule().num_scheduled_tokens == {"resident": 17}
    resident.append_output_token_ids(1)
    insert_v8(tree, range(1, 511))
    add_request(owner, _request("waiter", (), 500, max_tokens=80))

    monkeypatch.setattr(policy, "quote", lambda *args, **kwargs: 0.0)
    monkeypatch.setattr(policy, "exact_loss", lambda plan: float("inf"))
    assert owner.schedule().num_scheduled_tokens == {"resident": 1}
    assert policy.no_admit is not None and policy.rejected == 1 and policy.total_winner_plans == 1
    resident.append_output_token_ids(1)
    assert owner.schedule().num_scheduled_tokens == {"resident": 1}
    assert policy.rejected == 1 and policy.total_winner_plans == 1


def test_r63d_offer_and_v8_match_caches_survive_limit_jitter():
    owner = make_owner(MoriSyncSchedulerBridge, 32, budget=512, version="v9", host_pages=16)
    tree, index = owner.tree_cache, owner.tree_cache.v8
    owner.kv_cache_manager.mori_batch_loads = tree.share_batch_loads = True
    pages = insert_v8(tree, range(1, 5))
    assert backup(tree, pages)
    tree.device.pool.evict_blocks({b.block_id for b in pages})
    req_a = _request("req_a", tuple(range(1, 5)), 80, max_tokens=16)
    req_b = _request("req_b", tuple(range(1, 6)), 96, max_tokens=16)
    ledger = _V8Commitments(owner, [], [], [])
    offer1, _ = owner._v8_offer(req_a, ledger, 512)
    assert offer1 is not None and "req_a" in index.matches
    rev_before = index.prefix_revision
    # Second request doesn't evict req_a's match; limit jitter (512 -> 500 >= remaining 16) hits offer cache!
    owner._v8_offer(req_b, ledger, 512)
    offer2, _ = owner._v8_offer(req_a, ledger, 500)
    assert offer2 is offer1 and "req_a" in index.matches and "req_b" in index.matches
    assert index.prefix_revision == rev_before
    # Forgetting req_b preserves req_a's cached offer & match!
    tree.forget_v8_child("req_b")
    assert "req_b" not in index.matches and "req_a" in index.matches
    offer3, _ = owner._v8_offer(req_a, ledger, 490)
    assert offer3 is offer1
