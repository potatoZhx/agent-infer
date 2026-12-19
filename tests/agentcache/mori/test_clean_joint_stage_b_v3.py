# SPDX-License-Identifier: Apache-2.0
"""CPU gates for the EngineCore-only Stage B scheduler."""

from argparse import Namespace
from bisect import bisect_right
from math import exp, inf, prod
from random import Random
from time import monotonic
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import RequestStatus

from agentinfer.agentcache.entrypoints.cli import mori_serve
from agentinfer.agentcache.mori import admission, bridge, offload, timer
from agentinfer.agentcache.mori.admission import InvalidMoriAdmission
from agentinfer.agentcache.mori.hiradix import HybridTip, _HybridEvictionSearch, _repeat_price
from agentinfer.agentcache.mori.ipc import Event, handle_event
from agentinfer.agentcache.mori.joint_v3 import BurstSurvival, Claim, JointV3, OutputSurvival, banker
from agentinfer.agentcache.mori.program_lifecycle import ProgramLifecycle
from agentinfer.agentcache.mori.schedule_batch import ScheduleBatch
from agentinfer.agentcache.mori.scheduler import PrefillBatch
from agentinfer.scheduling.clean_joint.core import quadratic_prefill_cost
from tests.agentcache.mori import test_clean_joint_stage_b_v2 as v2
from tests.agentcache.mori.test_clean_joint_v8_engine import add_request
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu")


def engine(kind="qwen", *, capacity=256, budget=8192, host_pages=256, window=64):
    manager, connector = v2.hybrid_engine(kind, capacity=capacity, host_pages=host_pages, window=window)
    # Reuse the vLLM CPU fixture's native queues, discarding its legacy bridge.
    fixture = v2.configure_owner(manager, connector, budget=budget)
    manager.hiradix.unbind_v8()
    owner = bridge.CleanJointV3SyncSchedulerBridge.__new__(bridge.CleanJointV3SyncSchedulerBridge)
    owner.__dict__.update(vars(fixture))
    owner.pp_size = 1
    owner.lifecycle = owner.program_admission = ProgramLifecycle(owner)
    owner.sched_step_seq = owner.processed_step_seq = 0
    return owner


@pytest.mark.parametrize("cls", [bridge.CleanJointV3AsyncSchedulerBridge, bridge.CleanJointV3SyncSchedulerBridge])
def test_opt_in_no_external_admission(cls, monkeypatch):
    fixture = engine()
    settings = {"strategy": "clean_joint", "stage_b": "v3"}
    ns = Namespace(additional_config={"agentcache": settings})
    monkeypatch.setattr(mori_serve, "_configure_kv", lambda ns: None)
    profile = mori_serve.configure_embedded(ns, "clean_joint")
    assert any(n.endswith(cls.__name__) for n in (profile.async_scheduler_cls, profile.sync_scheduler_cls))

    def init(self, *args):
        self.__dict__.update(vars(fixture))

    monkeypatch.setattr(bridge.MoriScheduler, "__init__", init)

    def forbidden(*args, **kwargs):
        pytest.fail("external admission or periodic timer")

    monkeypatch.setattr(bridge.MoriProgramAdmissionController, "__init__", forbidden)
    monkeypatch.setattr(admission.ProgramScheduler, "__init__", forbidden)
    monkeypatch.setattr(bridge, "install_mori_timer", forbidden)
    monkeypatch.setattr(timer.MoriTimer, "__init__", forbidden)
    monkeypatch.setattr(bridge, "install_core_utility", lambda: None)
    monkeypatch.setattr(bridge, "install_invalid_add_handler", lambda: None)
    scheduler = cls(SimpleNamespace(additional_config=ns.additional_config), None)
    assert not scheduler.lifecycle.uses_periodic_timer and scheduler.tree_cache.v8 is None
    for invalid in ("v2", None, 3, True):
        ns.additional_config = {"agentcache": {**settings, "stage_b": invalid}}
        with pytest.raises(mori_serve.AgentInferServeError):
            mori_serve.configure_embedded(ns, "clean_joint")


def test_invalid_add_handling(monkeypatch):
    from vllm.v1.engine import EngineCoreRequestType
    from vllm.v1.engine.core import EngineCoreProc

    before = EngineCoreProc.run_busy_loop
    owner = engine()
    req = v2.hybrid_request("bad", 32)

    def reject(*args):
        add_request(owner, req, "duplicate", children=0)

    monkeypatch.setattr(EngineCoreProc, "_handle_client_request", reject)
    timer.install_invalid_add_handler()
    aborted = []
    core = SimpleNamespace(_send_abort_outputs_to_client=lambda ids, client: aborted.extend(ids))
    EngineCoreProc._handle_client_request(core, EngineCoreRequestType.ADD, (req, None))
    assert aborted == ["bad"] and not owner.requests and before is EngineCoreProc.run_busy_loop
    with pytest.raises(InvalidMoriAdmission):
        EngineCoreProc._handle_client_request(core, EngineCoreRequestType.WAKEUP, None)


def test_native_parallel_children_release_and_cancel():
    owner = engine()
    life = owner.lifecycle
    a, b = [v2.hybrid_request(name, 37) for name in ("a", "b")]
    for req in (a, b):
        add_request(owner, req, "pair", children=2)
    assert list(owner.waiting) == [a, b]
    ref = a._mori_program_ref
    assert b._mori_program_ref == ref
    output = owner.schedule()
    assert set(output.num_scheduled_tokens) == {"a", "b"}
    handle_event(life, Event.PROGRESS, ["pair", 1])
    for i, r in enumerate((a, b)):
        r.status = RequestStatus.FINISHED_STOPPED
        owner.requests.pop(r.request_id)
        life.on_step_completed(output, SimpleNamespace(req_ids=[r.request_id]), 100.0 + i)
        assert life.program(ref).acting_since == (101.0 if i else None)
    handle_event(life, Event.FINISH, ["pair", 0, 37, 0])
    assert life.program(ref).turns == 1
    assert handle_event(life, Event.RELEASE, ["agent"])
    c = v2.hybrid_request("c", 17)
    add_request(owner, c, "new")
    assert c._mori_program_ref != ref
    life.on_restore(a, 102, success=True)
    assert life.program(c._mori_program_ref).last_restored_at is None
    handle_event(life, Event.CANCEL, ["new"])
    assert life.take_aborted_requests() == [c] and not life.take_aborted_requests()
    assert not life.children and not owner.waiting


def test_atomic_tip_and_stale_release():
    owner = engine()
    life = owner.lifecycle
    tree = owner.tree_cache
    h = tree.hybrid
    src = v2.hybrid_request("src", 2354)
    v2.finish_checkpoint(owner.kv_cache_manager, src)
    owner.kv_cache_manager.free(src)
    a = v2.hybrid_request("a", 2354)
    add_request(owner, a, "old")
    ref = a._mori_program_ref
    prog = life.program(ref)
    life.on_request_abort(["a"])
    prog.acting_since = monotonic() - 0.3
    b = v2.hybrid_request("b", 2354)
    original = life.policy.survival.observe

    def check(*args, **kwargs):
        assert h._waiting_tips_by_req["b"] and prog.acting_since is not None
        original(*args, **kwargs)

    with patch.object(life.policy.survival, "observe", check):
        add_request(owner, b, "new")
    tip = h._waiting_tips_by_req["b"][0]
    assert h._hit_probability(tip, life.policy, 12) == 1
    assert life.release("agent")
    assert not h._waiting_tips_by_req and h._hit_probability(tip, life.policy, 12) == 0
    assert not life.release("agent")


def test_blind_survival_and_adversarial_gain():
    policy = JointV3(48 << 20)
    for i in range(32):
        policy.outputs.update(i, 100, completed=True)
    assert policy.gain(0, 1, 1, 0) == pytest.approx(0.4)
    # A near-complete peer reduces the saving, but cannot zero it.
    assert policy.gain(0, 8, 0, 0, next_complete=policy.outputs.expected_min_residual([99])) == pytest.approx(0.008 / 9)
    assert policy.gain(0, 0, 0, 0) > 0
    assert policy.gain(0, 8, 20, 100) - policy.gain(0, 8, 0, 0) == pytest.approx(0.5 * policy.physical.h2d(20))
    assert policy.gain(0, 8, 20, 10, host_full=True) == policy.gain(0, 8, 20, 10, host_full=False)
    assert policy.gain(0, 8, 20, 10, tier=2, cliff=4, host_full=True) > policy.gain(0, 8, 20, 10)
    assert policy.key(2, 800, 1, 300, 1) < policy.key(2, 1800, 18, 0, 0)


def test_censoring_and_burst_shift():
    model = BurstSurvival()
    for _ in range(12):
        model.observe("p", 0.3, returned=True)
    mean = model.means["p"]
    assert mean == 1.25
    assert model.probability("p", 0.3, 8) > 0.8
    assert model.w_burst("p", 8) < 0.05
    assert model.w_event("p", 410) < 1e-10
    model.observe("p", 410, returned=True)
    assert model.means["p"] == pytest.approx(mean)
    model.observe("p", 0.3, returned=True)
    assert model.means["p"] == pytest.approx(mean)
    model.observe("p", 314, returned=False)
    lengths = OutputSurvival()
    for i in range(31):
        lengths.update(i, 329, completed=True)
    assert lengths.quantile(0.9) >= 1024 and lengths.quantile(0.99) >= 3072
    lengths.update(32, 500, completed=True)
    lengths.update("live", 9000)
    assert lengths.quantile(0.99) > 9000
    lengths.update("live", 9500)
    assert sum(lengths.censored.values()) == 1
    lengths.update("live", 9700, completed=True)
    assert not lengths.censored


@pytest.mark.parametrize("kind", ["gemma", "qwen"])
def test_replay_caps_do_not_affect_any_decision(kind):
    def run(cap):
        owner = engine(kind, capacity=8192)
        r = v2.hybrid_request("trial", 3201, output=cap)
        add_request(owner, r, "a")
        policy = owner.lifecycle.policy
        key = owner._v3_candidates(list(owner.waiting), [], owner.lifecycle.children["trial"].queued_since)[0][0]
        check = owner._v3_safe(r, owner.kv_cache_manager.hybrid_offer(r), 1568, set())
        return policy.gain(0, 8, 100, 1), key, check, owner.schedule().num_scheduled_tokens

    a = run(100)
    assert a == run(100000) and a[2] is not None and a[3]


def test_banker_last_owner_and_counterexample():
    assert not banker(5, [Claim(5, 1), Claim(100, 100)])
    assert banker(5, [Claim(5, 95), Claim(100, 1)])
    assert not banker(5, [Claim(5, 0, (1,)), Claim(6, 0, (1,))])
    assert banker(5, [Claim(5, 0, (1,)), Claim(5, 0, (1,)), Claim(6, 0)])


def test_swa_peak_fences_leases_and_dma_source():
    owner = engine("gemma", capacity=8192)
    manager = owner.kv_cache_manager
    req = v2.hybrid_request("long", 32001)
    add_request(owner, req, "a")
    peak = manager.completion_peak(req, 36097, chunk=8192, overlap=True)
    single = manager.completion_peak(req, 36097, chunk=8192, overlap=False)
    assert sum(peak) - sum(single) == 5 * 512
    assert manager.allocate_slots(req, 1024)
    req.num_computed_tokens = 1024
    manager.confirm_hiradix(req, 1024)
    pool = manager.block_pool
    slots = manager.hybrid_occupancy(req.request_id)
    assert slots == [64] * 6
    block = manager.get_blocks(req.request_id).blocks[1][-1]
    pool.touch([block])
    owner.deferred_frees.append((1, [block]))
    assert pool.get_num_free_blocks() == 8192 - 6 * 64
    assert manager.hybrid_releasable(req.request_id)[block.block_id] < block.ref_cnt
    assert manager.hybrid_occupancy(req.request_id) == slots
    assert owner._v3_safe(req, None, 1024, {req}) is not None


def test_mamba_defer_free_grace_and_emergency(monkeypatch):
    owner = engine()
    for i in range(2):
        v2.start_hybrid_resident(owner, v2.hybrid_request(str(i), 17 + i), 17 + i)
        owner.running[-1].append_output_token_ids(1)
    monkeypatch.setattr(owner.kv_cache_manager, "allocate_slots", lambda *args, **kwargs: None)
    owner.deferred_frees.append((1, []))
    assert not owner.schedule().num_scheduled_tokens
    assert len(owner.running) == 2 and not owner.lifecycle.policy.counters["safety_violations"]
    owner.deferred_frees.clear()
    owner.schedule()
    assert owner.lifecycle.policy.counters["safety_violations"] == 1


def test_restore_alongside_decode_cancel_and_late_ack():
    owner = engine()
    manager = owner.kv_cache_manager
    controller = owner.tree_cache.cache_controller
    src = v2.hybrid_request("src", 4706)
    v2.finish_checkpoint(manager, src)
    v2.drain_writes(controller)
    ids = {b.block_id for group in manager.get_blocks("src").blocks for b in group if not b.is_null}
    manager.free(src)
    manager.block_pool.evict_blocks(ids)
    assert controller.hybrid_completed_d2h_blocks
    run = v2.hybrid_request("run", 17, offset=900)
    v2.start_hybrid_resident(owner, run, 17)
    run.append_output_token_ids(1)
    r = v2.hybrid_request("r", 4706)
    add_request(owner, r, "restore")
    out = owner.schedule()
    assert out.num_scheduled_tokens == {"run": 1}
    assert r.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    destinations = controller.hybrid_load_ids("r")
    assert destinations
    owner.lifecycle.cancel("restore")
    assert "r" not in owner.lifecycle.children
    owner._update_from_kv_xfer_finished(KVConnectorOutput(finished_recving={"r"}))
    assert all(not manager.block_pool.blocks[bid].ref_cnt for bid in destinations)
    assert not owner.lifecycle.policy.physical.restore_samples


def test_calibration_and_one_step_itl_guard():
    policy = JointV3(1 << 20)
    m = policy.physical
    args = {"eligible": True, "age": 0.01, "itl_cap": 0.2}
    assert not m.split(8, 1024, 2, **args)
    m.observe(0.03, 0, 1024, False)
    m.observe(0.05, 8, 1024, False)
    m.observe(0.02, 10, 0, True)
    assert m.split(8, 1024, 2, **args)
    assert not m.split(8, 1024, 2, eligible=False, age=0.01, itl_cap=0.2)
    assert not m.split(8, 1024, 2, eligible=True, age=0.16, itl_cap=0.2)


def test_matured_cohorts_only():
    policy = JointV3(1 << 20)
    policy.evicted({"a"})
    policy.restored(["a"], 1)
    assert policy.q_restore == 0.5
    policy.mature(21)
    weight = 64 * exp(-20 / 120)
    assert policy.q_restore == pytest.approx((weight + 1 + 16) / (2 * weight + 1 + 32))
    policy.now = 22
    policy.evicted({"b"})
    policy.mature(44)
    decay = exp(-23 / 120)
    assert policy.q_restore == pytest.approx(((weight + 1) * decay + 16) / ((2 * weight + 1) * decay + 33))
    assert policy.counters["p3_restored_cohorts"] == 1


class BruteJoint(v2.BruteHybridEvictionSearch):
    """Keep the independent exhaustive closures, repricing the backed part per slot."""

    def price_change(self, changes, cliff_cache=None):
        if self.tier == 1:
            return super().price_change(changes)
        *losses, backed = changes
        cliff = super().price_change((*losses, set()))
        groups = backed if isinstance(backed, tuple) else (backed,)
        hits = sum(
            max((self.tree._hit_probability(t, self.policy, self.policy.h_hbm) for t in group), default=0.0)
            for group in groups
        )
        return cliff + hits * (self.policy.physical.p3_transfer(1) / (1 - self.policy.q_restore))

    def rank(self, *args, **kwargs):
        result = super().rank(*args, **kwargs)
        if result is None:
            return None
        key, price, ids, lost, dropped, changes = result
        if self.tier == 0 and key[0] in (3, 4):
            grouped = {}
            for side, ref, bid in lost:
                if side == 0 and self.bind_loss(0, ref, lost) and not self.bind_loss(1, ref, lost):
                    grouped.setdefault(bid, set()).update(self._binding_tips(ref, *self._binding_owner(ref)))
            changes = (*changes[:4], tuple(grouped.values()))
            price = self.price_change(changes)
            key = (3, 0, price / len(ids), *key[3:])
        return key, price, ids, lost, dropped, changes


def seed(h, i, depth, *, host=False, shared=0, offset=None):
    page = h.tree.page_size
    req = v2.hybrid_request(str(i), depth * page + 1, offset=offset or 1 + i * 10000)
    if shared:
        req.block_hashes[: shared * h.stride] = v2.hybrid_request("common", shared * page + 1).block_hashes
    ref = v2.bind_program(h.tree, req, req.request_id)
    h.insert(req.block_hashes, depth * h.stride)
    for tier in range(1 + int(host)):
        entries = [(0, p) for p in range(shared, depth)]
        if h.mamba:
            entries.extend((g, depth - 1) for g in h.sparse_groups)
            v2.gate_6_seed(h, req, tier, entries, checkpoint=depth)
        else:
            entries.extend((g, p) for g in h.windows for p in range(shared, depth))
            v2.gate_6_seed(h, req, tier, entries)
    edge = h.insert(req.block_hashes, depth * h.stride)[-1]
    h._add_tip(HybridTip(edge, depth * h.stride, ref))
    return req


@pytest.mark.parametrize("kind", ["gemma", "qwen"])
@pytest.mark.parametrize("trial", range(8))
def test_unified_exhaustive_small_tree_oracle(kind, trial):
    rng = Random(trial)
    owner = engine(kind, capacity=384, host_pages=384, window=(2, 3, 2, 5, 3))
    h = owner.tree_cache.hybrid
    policy = h.joint
    policy.refine_limit = None
    policy.q_restore = rng.uniform(0.25, 0.75)
    policy.physical.observe_restore_wall(0.02, 2)
    for i in range(5):
        req = seed(h, i, rng.randrange(5, 11), host=i % 2 == 0, shared=2 if i else 0)
        policy.survival.open[req._mori_program_ref] = -rng.uniform(0, 15)
    index = h.indexes[0]
    index.pool.get_new_blocks(len(index.unused))
    ids = sorted(index.ready)
    for size in (1, len(ids) // 3, len(ids)):
        protected = frozenset(rng.sample(ids, trial % 3))
        args = h, 0, protected, frozenset(), policy
        brute, fast = BruteJoint(*args), _HybridEvictionSearch(*args)
        assert fast.run(size) == brute.run(size)
        assert fast.selected == brute.selected
        assert fast.bundles == brute.bundles
        assert fast.price == pytest.approx(brute.price, abs=1e-12)
        assert not policy.counters["p4_lb_approximations"]


def test_zero_lb_cap_and_mamba_generation_guard():
    owner = engine("gemma", capacity=49151, window=1)
    h = owner.tree_cache.hybrid
    for i in range(48):
        seed(h, i, 1)
    index = h.indexes[0]
    index.pool.get_new_blocks(len(index.unused))
    plan = h.plan_eviction(0, 1)
    assert plan and h.joint.counters["p4_lb_approximations"] == 1
    owner = engine()
    h = owner.tree_cache.hybrid
    seed(h, 0, 27, host=True)
    index = h.indexes[0]
    index.pool.get_new_blocks(len(index.unused))
    plan = h.plan_eviction(0, 1)
    assert plan.price == pytest.approx(h.joint.physical.p3_transfer(1) * 2)
    index.generations[plan.allocation[0]] += 1
    with pytest.raises(ValueError, match="stale Hybrid eviction plan"):
        h.prepare(plan)
        index.allocation_ids(1)
    assert not h.joint.counters["p3_evicted_cohorts"]


def test_indivisible_thirty_block_closure_no_slope_pruning():
    owner = engine()
    h = owner.tree_cache.hybrid
    seed(h, 0, 27)
    index = h.indexes[0]
    index.pool.get_new_blocks(len(index.unused))
    plan = h.plan_eviction(0, 1)
    assert len(plan.bundles[0].ids) == 30
    q = h.plan_eviction(0, 30, max_price=plan.price * 1.01, quote_only=True)
    assert q and q.price == plan.price


def test_short_extend_before_chunk_then_reservation():
    owner = engine("gemma", capacity=16000, budget=2048)
    src = v2.hybrid_request("src", 1025)
    v2.finish_checkpoint(owner.kv_cache_manager, src)
    owner.kv_cache_manager.free(src)
    chunk = v2.hybrid_request("chunk", 9000, offset=20000)
    add_request(owner, chunk, "long")
    assert owner.schedule().num_scheduled_tokens["chunk"] == 2048
    for i in range(2):
        chunk.num_in_flight_tokens = 0
        req = v2.hybrid_request("warm" + str(i), 3072)
        add_request(owner, req, "warm" + str(i))
        out = owner.schedule()
        assert out.num_scheduled_tokens[req.request_id] == (2048 if not i else 1024)
        assert out.num_scheduled_tokens.get("chunk", 0) == (0 if not i else 1024)
        req.num_in_flight_tokens = 0


def test_step_down_and_same_step_mamba_follower():
    owner = engine("gemma", capacity=3000)
    r = v2.hybrid_request("long", 10000)
    add_request(owner, r, "long")
    out = owner.schedule()
    assert out.num_scheduled_tokens["long"] in (1024, 2048, 4096)
    owner = engine()
    manager = owner.kv_cache_manager
    src = v2.hybrid_request("src", 4706)
    v2.finish_checkpoint(manager, src)
    v2.drain_writes(owner.tree_cache.cache_controller)
    bids = {b.block_id for g in manager.get_blocks("src").blocks for b in g if not b.is_null}
    manager.free(src)
    manager.block_pool.evict_blocks(bids)
    for i in range(2):
        add_request(owner, v2.hybrid_request(str(i), 4706), "pair", children=2)
    out = owner.schedule()
    assert not out.num_scheduled_tokens
    assert len(owner.tree_cache.cache_controller._reqs_to_load) == 1
    child = owner.lifecycle.children["0"]
    start = child.queued_since
    owner._update_from_kv_xfer_finished(KVConnectorOutput(finished_recving={"0"}))
    out = owner.schedule()
    assert "0" in out.num_scheduled_tokens
    assert owner.lifecycle.program(child.ref).last_restored_at and child.queued_since == start


@pytest.mark.parametrize("kind", ["gemma", "qwen"])
def test_backed_eviction_across_group_allocations(kind):
    owner = engine(kind, capacity=512, host_pages=512)
    h = owner.tree_cache.hybrid
    seed(h, 0, 12, host=True)
    index = h.indexes[0]
    pool = index.pool
    pool.get_new_blocks(len(index.unused))
    plan = h.plan_eviction(0, 6)
    h.prepare(plan)
    first = pool.get_new_blocks(1)
    assert index.cursor == 1
    rest = pool.get_new_blocks(5)
    assert tuple(b.block_id for b in first + rest) == plan.allocation
    assert index.prepared is None
    assert h.joint.counters["p3_evicted_cohorts"]
    assert h.plan_eviction(1, 2, max_priority=3).price == 0


def test_parallel_metadata_mismatch_and_abort_sibling():
    owner = engine()
    first = v2.hybrid_request("one", 31)
    second = v2.hybrid_request("two", 31)
    add_request(owner, first, "parallel", children=2)
    with pytest.raises(InvalidMoriAdmission):
        add_request(owner, v2.hybrid_request("invalid", 32), "parallel", children=2)
    add_request(owner, second, "parallel", children=2)
    owner.finish_requests(["one"], RequestStatus.FINISHED_ABORTED)
    assert list(owner.waiting) == [second]
    assert set(owner.lifecycle.children) == {"two"}
    assert owner.schedule().num_scheduled_tokens == {"two": 31}
    owner.lifecycle.cancel("parallel")
    assert owner.lifecycle.take_aborted_requests() == [second]
    assert not owner.lifecycle.attempts and not owner.lifecycle.children


def test_eight_last_tokens_do_not_collapse_admission():
    def batch(cap):
        owner = engine(capacity=384)
        for i in range(8):
            r = v2.hybrid_request(str(i), 17, offset=1000 + i * 100, output=cap)
            v2.start_hybrid_resident(owner, r, 17)
            r.append_output_token_ids(1)
        new = v2.hybrid_request("new", 129, output=cap)
        add_request(owner, new, "new")
        return owner.schedule().num_scheduled_tokens

    assert batch(2) == batch(100000) == {**{str(i): 1 for i in range(8)}, "new": 129}


def test_no_sync_load_calibration_and_one_token_graph():
    policy = JointV3(1 << 20)
    out = SimpleNamespace(total_num_scheduled_tokens=2, num_scheduled_tokens={"d": 1, "p": 1}, has_sync_kv_loads=True)
    policy.scheduled(out, 1, 1, 1)
    policy.completed(out, 1.1)
    assert not policy.physical.decode and not policy.physical.mixed
    out.has_sync_kv_loads = False
    policy.scheduled(out, 1.2, 1, 1)
    policy.completed(out, 1.22)
    assert policy.physical.decode[2] == pytest.approx(0.02)
    assert not policy.physical.mixed
    assert policy.h_hbm == 20
    assert policy.physical.turnover(1, 49151, 65536) == (20, 180)
    policy.physical.context_flux = 49151 / 20
    assert policy.physical.turnover(1, 49151, 65536) == pytest.approx((10, 180))
    policy.physical.new_pages = policy.physical.context_pages = 1 << 30
    assert policy.physical.turnover(3, 49151, 65536) == (4, 30)


@pytest.mark.parametrize("kind", ["qwen", "gemma"])
def test_bounded_zero_lb_leaf_matches_exact_closure(kind):
    owner = engine(kind, capacity=512, host_pages=512)
    h = owner.tree_cache.hybrid
    for i in range(24):
        seed(h, i, 1)
    index = h.indexes[0]
    index.pool.get_new_blocks(len(index.unused))
    plan = h.plan_eviction(0, 1)
    assert h.joint.counters["p4_lb_approximations"] == 1
    h.joint.refine_limit = None
    exact = h.plan_eviction(0, 1)
    assert plan.allocation == exact.allocation
    assert plan.bundles == exact.bundles
    assert plan.price == pytest.approx(exact.price)


def test_waiting_tip_strictly_outranks_acting_and_burst_drift_is_bounded():
    policy = JointV3(1 << 20)
    model = policy.survival
    model.open["acting"] = 0
    with patch.object(model, "probability", return_value=1.0):
        assert policy.probability("acting", 20) == 0.99
        assert policy.probability("waiting", 20) == 1.0
    for _ in range(100):
        model.observe("slow", 100, returned=True)
    assert model.fast == 0.20
    assert 1.25 <= model.mu_fast <= 6.0 and 1.25 <= model.means["slow"] <= 6.0
    for _ in range(200):
        model.observe("burst", 0.1, returned=True)
    assert model.fast == 0.95
    assert model.mu_fast == model.means["burst"] == 1.25
    assert model.w_burst("burst", 10) < 0.01


def test_oldest_cold_gets_one_minimum_chunk_only():
    owner = engine("gemma", capacity=16000, budget=2048)
    for rid, n, offset in (("oldest", 5000, 1000), ("old", 4096, 2000), ("short", 1024, 3000)):
        add_request(owner, v2.hybrid_request(rid, n, offset=offset), rid, rid)
    for rid, age in (("oldest", 100), ("old", 90)):
        owner.lifecycle.children[rid].queued_since -= age
    assert owner.schedule().num_scheduled_tokens == {"oldest": 1024, "short": 1024}
    assert owner.lifecycle.policy.counters["aged_cold_attempts"] == 1
    assert owner.lifecycle.policy.counters["aged_cold_admissions"] == 1


def test_aged_cold_credit_uses_raw_bandwidth_and_width():
    policy = JointV3(48 << 20)
    policy.physical.q_pcie_1 = 1
    raw = policy.physical.raw_h2d(20)
    base = policy.gain(0, 8, 20, 0)
    assert policy.gain(0, 8, 20, 80) - base == pytest.approx(0.5 * raw)
    assert policy.gain(0, 8, 20, 80, aged_cold=True) - base == pytest.approx(raw)
    assert policy.gain(0, 8, 20, raw, aged_cold=True) - base == pytest.approx(raw / 8)


@pytest.mark.parametrize("width", [0, 8])
def test_emergency_relief_covers_p3_round_trip_and_first_demotion(width):
    policy = JointV3(49 << 20)
    policy.q_restore = 0.6
    model = policy.physical
    model.q_pcie_1 = model.raw_h2d(1) / 2
    model.decode[max(1, width)] = 0.04
    cap = model.p3_transfer(3) / (1 - policy.q_restore) + 1.5 * model.delta_first(max(1, width))
    base = policy.gain(0, width, 3, 0)
    assert policy.gain(0, width, 3, 160, emergency_cold=True) - base == pytest.approx(cap)
    assert policy.gain(0, width, 3, cap / 2, emergency_cold=True) - base == pytest.approx(cap / 2 / max(1, width))


@pytest.mark.parametrize(("age", "backed"), [(159.99, True), (160, True), (161, False)])
def test_only_emergency_head_can_displace_backed_tip_under_pressure(monkeypatch, age, backed):
    owner = engine()
    h = owner.tree_cache.hybrid
    policy = h.joint
    resident = v2.hybrid_request("decode", 17, offset=110000)
    v2.start_hybrid_resident(owner, resident, 17)
    resident.append_output_token_ids(1)
    # A near completion leaves little batching credit. Only the live tip is reclaimable.
    monkeypatch.setattr(policy.outputs, "expected_min_residual", lambda _: 1)
    src = seed(h, 0, 27, host=backed)
    policy.survival.open[src._mori_program_ref] = -1
    local = h.lookup(src).L
    index = h.indexes[0]
    index.pool.get_new_blocks(len(index.unused))
    head = v2.hybrid_request("head", 5000, offset=70000)
    other = v2.hybrid_request("other", 4500, offset=40000)
    for req in (head, other):
        add_request(owner, req, req.request_id)
    step = ScheduleBatch(owner, False)
    owner.lifecycle.children["head"].queued_since = step.timestamp - age
    owner.lifecycle.children["other"].queued_since = step.timestamp - (age - 1)
    with patch.object(policy, "gain", wraps=policy.gain) as gain:
        owner._v3_prefills(step, PrefillBatch(), [], [head, other], [], [resident], 2048, 0)
    assert [(c.args[3], c.kwargs["emergency_cold"]) for c in gain.call_args_list] == [
        (pytest.approx(age), age >= 2 * policy.swap_wait_s),
        (pytest.approx(age - 1), False),
    ]
    admitted = backed and age >= 2 * policy.swap_wait_s
    assert set(step.tokens) == ({"head"} if admitted else set())
    assert h.lookup(src).T == local > 0
    assert (h.lookup(src).L < local) == admitted
    assert policy.banker_drain_rid is None
    assert owner.kv_cache_manager.hybrid_admission_quote is None


@pytest.mark.parametrize(
    ("age", "running", "solo", "drain"),
    [(79, 3, True, False), (80, 3, True, False), (160, 2, True, False), (160, 3, False, False), (160, 3, True, True)],
)
def test_aged_cold_restore_order_and_banker_drain(monkeypatch, age, running, solo, drain):
    owner = engine()
    manager, life = owner.kv_cache_manager, owner.lifecycle
    src = v2.hybrid_request("src", 4706)
    v2.finish_checkpoint(manager, src)
    v2.drain_writes(owner.tree_cache.cache_controller)
    ids = {b.block_id for group in manager.get_blocks("src").blocks for b in group if not b.is_null}
    manager.free(src)
    manager.block_pool.evict_blocks(ids)
    for i in range(running):
        req = v2.hybrid_request(f"d{i}", 17, offset=10000 + 100 * i)
        v2.start_hybrid_resident(owner, req, 17)
        req.append_output_token_ids(1)
    head = v2.hybrid_request("head", 5000, offset=20000)
    host = v2.hybrid_request("host", 4706)
    other = v2.hybrid_request("other", 784, offset=30000)
    for req in (head, host, other):
        add_request(owner, req, req.request_id)
    step = ScheduleBatch(owner, False)
    life.children["head"].queued_since = step.timestamp - age
    life.children["other"].queued_since = step.timestamp - age + 1
    order = []
    safe = owner._v3_safe_prefix

    def check(req, *args, **kwargs):
        order.append(req)
        if req is not head:
            return safe(req, *args, **kwargs)
        return None

    need = owner._v3_need
    capacity = manager.block_pool.num_gpu_blocks - 1 - manager.watermark_blocks
    monkeypatch.setattr(owner, "_v3_need", lambda r, **kw: capacity + int(not solo) if r is head else need(r, **kw))
    monkeypatch.setattr(owner, "_v3_safe_prefix", check)
    owner._v3_prefills(step, PrefillBatch(), [], [head, host, other], [], list(owner.running), 8192, 0)
    assert life.policy.banker_drain_rid == ("head" if drain else None)
    assert life.policy.counters["aged_cold_attempts"] == int(age >= 80)
    assert life.policy.counters["aged_cold_admissions"] == 0
    if age < 80:
        assert order[:2] == [host, other]
    elif age < 160:
        assert order == [host, head, other]
    else:
        assert order == ([head] if drain else [head, host, other])
    if drain:
        # Even with the drain active, allow decode, a chunk and a long HBM hit.
        chunk = v2.hybrid_request("chunk", 1569, offset=40000)
        v2.start_hybrid_resident(owner, chunk, 784)
        warm = v2.hybrid_request("warm", 4706, offset=50000)
        src = v2.hybrid_request("local", 1570, offset=50000)
        v2.finish_checkpoint(manager, src)
        manager.free(src)
        add_request(owner, warm, "warm")
        order.clear()
        out = owner.schedule()
        assert order == [warm, head]
        assert set(out.num_scheduled_tokens) == {"d0", "d1", "d2", "chunk", "warm"}
        monkeypatch.setattr(owner, "_v3_need", need)
        monkeypatch.setattr(owner, "_v3_safe_prefix", safe)
        step = ScheduleBatch(owner, False)
        owner._v3_prefills(step, PrefillBatch(), [], [head, host, other], [], [], 8192, 0)
        assert life.policy.banker_drain_rid is None
        assert life.policy.counters["aged_cold_admissions"] == 1
        assert "head" in step.tokens and host.status == RequestStatus.WAITING_FOR_REMOTE_KVS


def test_decode_growth_preserves_only_safe_completion(monkeypatch):
    owner = engine("gemma", capacity=512)
    residents = []
    for i in range(2):
        r = v2.hybrid_request(f"d{i}", 16, offset=100 * i + 1)
        v2.start_hybrid_resident(owner, r, 16)
        r.append_output_token_ids(1)
        residents.append(r)
    # One more page per group. Prohibit just the second growth at this pressure.
    manager = owner.kv_cache_manager
    assert manager.immediate_slots(residents[0], 1, 0) == 6
    monkeypatch.setattr(owner, "_v3_need", lambda r, **kw: 501 if r is residents[0] else 502)
    monkeypatch.setattr(owner, "_v3_safe", lambda r, *a, **kw: (6, (), 0) if r is residents[0] else None)
    out = owner.schedule()
    assert out.num_scheduled_tokens == {"d0": 1}
    assert not out.preempted_req_ids and len(owner.running) == 2


@pytest.mark.parametrize("kind", ["gemma", "qwen"])
def test_peak_probe_does_not_create_native_tables(kind):
    owner = engine(kind, capacity=2048)
    r = v2.hybrid_request("probe", 8193)
    managers = owner.tree_cache.hybrid.managers
    before = [(dict(m.req_to_blocks), dict(getattr(m, "_checkpoints", {}))) for m in managers]
    assert owner.kv_cache_manager.immediate_slots(r, 1568, 1) > 0
    assert before == [(dict(m.req_to_blocks), dict(getattr(m, "_checkpoints", {}))) for m in managers]


@pytest.mark.parametrize("kind", ["gemma", "qwen"])
def test_restore_footprint_matches_physical_tables(kind):
    owner = engine(kind, capacity=512, host_pages=512, window=5)
    h = owner.tree_cache.hybrid
    seed(h, 0, 7, host=True)
    r = seed(h, 1, 12, host=True, shared=2)
    index = h.indexes[0]
    pool = index.pool
    pool.get_new_blocks(len(index.unused))
    for _ in range(5):
        prefix = h.lookup(r)
        actual = [b for group in h.tables(prefix, mixed=True, omit_nulls=True) for b in group]
        assert h.restore_footprint(prefix) == (
            sum(b.pool is not pool for b in actual),
            sum(b.pool is pool and not b.ref_cnt for b in actual),
        )
        pool.get_new_blocks(1)


def test_completed_d2h_is_successful_ack_only():
    owner = engine()
    manager = owner.kv_cache_manager
    controller = owner.tree_cache.cache_controller
    source = v2.hybrid_request("source", 4706)
    v2.finish_checkpoint(manager, source)
    first = v2.announce(controller)
    second = v2.announce(controller)
    assert first.store_gpu_blocks and second.store_gpu_blocks
    assert not controller.hybrid_completed_d2h_blocks
    v2.ack(controller, second.store_event)
    v2.ack(controller, second.store_event)
    v2.ack(controller, first.store_event, failed=True)
    v2.ack(controller, first.store_event)
    assert controller.hybrid_completed_d2h_blocks == len(second.store_gpu_blocks)
    report = owner.lifecycle.diagnostics_policy()
    assert report["completed_d2h_blocks"] == len(second.store_gpu_blocks)
    assert report["future_oracle_reads"] == 0


def test_ipc_core_diagnostics_release_and_generation(monkeypatch):
    from vllm.v1.engine.core import EngineCore

    from agentinfer.agentcache.mori import ipc

    owner = engine()
    core = SimpleNamespace(scheduler=owner)
    for name in (ipc.UTILITY_METHOD, "agentinfer_mori_diagnostics"):
        monkeypatch.setattr(EngineCore, name, None, raising=False)
    ipc.install_core_utility()
    invoke = getattr(EngineCore, ipc.UTILITY_METHOD)
    diagnostics = EngineCore.agentinfer_mori_diagnostics
    req = v2.hybrid_request("first", 257)
    add_request(owner, req, "first")
    assert diagnostics(core, "programs") == {"agent": "queued"}
    assert diagnostics(core, "policy")["stage_b"] == "v3"
    assert diagnostics(core, "metrics")["backends"]
    assert isinstance(diagnostics(core, "cache"), dict)
    assert invoke(core, Event.RELEASE, ["agent"])
    fresh = v2.hybrid_request("next", 257)
    add_request(owner, fresh, "next")
    assert fresh._mori_program_ref != req._mori_program_ref
    owner.finish_requests(["first"], RequestStatus.FINISHED_ABORTED)
    assert owner.lifecycle.current_ref("agent") == fresh._mori_program_ref
    assert diagnostics(core, "programs") == {"agent": "queued"}


@pytest.mark.parametrize("kind", ["gemma", "qwen"])
def test_unreadable_replay_cap_and_opaque_program(kind, monkeypatch):
    owner = engine(kind, capacity=8192)
    req = v2.hybrid_request("trial", 3201, output=100)

    class Opaque(str):
        def forbidden(self, *args, **kwargs):
            pytest.fail("interpreting opaque program identity")

        split = rsplit = partition = rpartition = __getitem__ = forbidden

    def unreadable(self):
        pytest.fail("the scheduler read the replay output cap")

    add_request(owner, req, "trial", Opaque("unrelated.3:opaque"))
    monkeypatch.setattr(type(req), "max_tokens", property(unreadable), raising=False)
    assert owner._hybrid_output_reserve(req, None) == 4096
    assert owner.schedule().num_scheduled_tokens["trial"] > 0
    owner.lifecycle.on_step_completed(SimpleNamespace(), SimpleNamespace(req_ids=["trial"]), monotonic())


def test_streaming_recovery_only_one_shortest_residual(monkeypatch):
    owner = engine("gemma", capacity=512)
    model = owner.lifecycle.policy.outputs
    for i in (0, 1):
        r = v2.hybrid_request(str(i), 16 - i, offset=100 * i + 1)
        if i:
            r.append_output_token_ids(1)
        v2.start_hybrid_resident(owner, r, 16)
        r.append_output_token_ids(1)
    monkeypatch.setattr(owner, "_v3_need", lambda r, **kw: 510)
    monkeypatch.setattr(owner, "_v3_safe", lambda *args, **kw: None)
    monkeypatch.setattr(model, "residual", lambda n: 10 - n)
    out = owner.schedule()
    assert out.num_scheduled_tokens == {"1": 1}
    assert owner.lifecycle.policy.counters["growth_recoveries"] == 1
    assert not out.preempted_req_ids


def test_blocked_mamba_allocation_does_not_preempt_progressing_peer(monkeypatch):
    owner = engine()
    for i in range(2):
        r = v2.hybrid_request(str(i), 17 + i)
        v2.start_hybrid_resident(owner, r, 17 + i)
        r.append_output_token_ids(1)
    original = owner.kv_cache_manager.allocate_slots

    def block_one(r, *args, **kwargs):
        return None if r.request_id == "0" else original(r, *args, **kwargs)

    monkeypatch.setattr(owner.kv_cache_manager, "allocate_slots", block_one)
    out = owner.schedule()
    assert out.num_scheduled_tokens == {"1": 1}
    assert not out.preempted_req_ids and len(owner.running) == 2
    assert owner.lifecycle.policy.counters["blocked_allocations"] == 1


def test_expected_min_conditional_km():
    out = OutputSurvival()
    assert out.expected_min_residual([]) == inf
    for i, n in enumerate((3, 3, 7, 16, 20, 40, 64, 109, 128, 256)):
        out.update(i, n, completed=True)
    out.update("live", 12)
    out._fit()
    lengths, p, _ = out._curve

    def survival(n):
        return p[bisect_right(lengths, n)]

    for observed in ([0], [2, 3], [3, 3, 3], [1, 6, 7, 17, 26], [20, 21, 22, 23], [0, 0, 0], [1, 64], [0, 0, 0]):
        exact = sum(prod(survival(o + k) / survival(o) for o in observed) for k in range(lengths[-1]))
        assert out.expected_min_residual(observed) == pytest.approx(exact)
    assert 0 < out.expected_min_residual([4, 10000]) < inf


def test_marginal_prefill_and_no_positive_pcie_feedback():
    joint = JointV3(1 << 20)
    m = joint.physical
    m.decode[3] = 0.04
    m.observe(0.03, 3, 4096, False, 0.001)
    m.observe(0.2, 0, 511, False, 0.001)
    assert m.c_pf == 1e-4
    m.observe(0.2, 0, 512, False)
    slope = 0.9e-4 + 0.1 * 0.2 / 512
    assert m.c_pf == pytest.approx(slope)
    assert m.s_pf == 10
    m.observe(0.06, 3, 1024, False, 0.001)
    assert m.c_pf == pytest.approx(0.9 * slope + 0.1 * 0.02 / 1024)
    assert m.prefill(0) == 0
    assert m.prefill(8192) == 8 * m.prefill(1024) == 8192 * m.c_pf
    assert m.s_pf == pytest.approx(11)
    m.observe(0.2, 0, 512, False, 0.001)
    assert m.s_pf == pytest.approx(19.9)
    before = joint.gain(0, 3, 20, 100)
    raw = m.raw_h2d(1)
    m.observe_restore_wall(100, 1)
    assert m.q_pcie_1 == pytest.approx(0.05 * raw)
    assert m.h2d(100) == pytest.approx(105 * raw)
    assert joint.gain(0, 3, 20, 100) == before
    m.observe_restore_wall(0, 1)
    assert m.q_pcie_1 == pytest.approx(0.95 * 0.05 * raw)


def test_mixed_marginal_is_sum_at_each_native_offset():
    owner = engine("gemma", capacity=8192)
    decode = v2.hybrid_request("d", 81, offset=40000)
    v2.start_hybrid_resident(owner, decode, 81)
    decode.append_output_token_ids(1)
    chunk = v2.hybrid_request("c", 2400, offset=5000)
    v2.start_hybrid_resident(owner, chunk, 1024)
    add_request(owner, v2.hybrid_request("w", 1000), "w")
    out = owner.schedule()
    _, width, n, uniform, marginal = owner.lifecycle.policy.forward[id(out)]
    assert (width, n, uniform) == (1, 2376, False)
    cost = quadratic_prefill_cost
    assert marginal == pytest.approx(cost(2400) - cost(1024) + cost(1000))


def test_burst_calibration_open_exposure_and_epoch():
    policy = JointV3(1 << 20)
    m = policy.survival
    assert (m.mu_fast, m.fast) == (1.5, 0.8)
    assert set(m.hazards) == {0.05}
    policy.start(100, 100, 200)
    policy.start(100.9, 100, 200)
    assert policy.price_epoch == 1
    # Twenty observed bursts and two still-open 30 s tools.
    for i in range(20):
        m.observe(i, 1.5, returned=True)
    m.open.update(a=71, b=71)
    assert policy._survival_dirty
    policy.start(101, 100, 200)
    assert policy.price_epoch == 2 and not policy._survival_dirty
    for age, expected in ((0.5, 0.88), (1.5, 0.78), (3, 0.65)):
        assert m.probability("new", age, 20) == pytest.approx(expected, abs=0.025)
    for age in (8, 12):
        assert m.w_burst("new", age) < 0.05
        assert 0.25 <= m.probability("new", age, 20) <= 0.35
    m.observe("a", 30.1, returned=True)
    policy.start(101.1, 100, 200)
    assert policy.price_epoch == 3
    policy.start(102.1, 100, 200)
    assert policy.price_epoch == 3
    policy.start(105.1, 100, 200)
    assert policy.price_epoch == 4


def test_epoch_pair_cached_for_both_horizons():
    owner = engine()
    h = owner.tree_cache.hybrid
    seed(h, 1, 3)
    tip = next(iter(next(iter(h.root.children.values())).owners))
    policy = h.joint
    policy.start(0, 200, 200)
    with patch.object(policy, "probability", wraps=policy.probability) as prob:
        for _ in range(3):
            for horizon in (policy.h_hbm, policy.h_as):
                h._hit_probability(tip, policy, horizon)
        assert prob.call_count == 2
        policy.start(4, 200, 200)
        h._hit_probability(tip, policy, policy.h_hbm)
        assert prob.call_count == 4


@pytest.mark.parametrize("failed", [False, True])
def test_restore_clock_starts_at_submit(monkeypatch, failed):
    owner = engine()
    m = owner.kv_cache_manager
    c = owner.tree_cache.cache_controller
    source = v2.hybrid_request("s", 4706)
    v2.finish_checkpoint(m, source)
    v2.drain_writes(c)
    groups = m.get_blocks("s").blocks
    m.free(source)
    m.block_pool.evict_blocks({group[-1].block_id for group in groups[1:]})
    req = v2.hybrid_request("load", 4706)
    assert m.allocate_slots(req, 0, num_external_computed_tokens=4704) is not None
    assert c._reqs_to_load["load"].submit_time is None
    monkeypatch.setattr(offload, "monotonic", lambda: 100.0)
    assert len(v2.announce(c).load_gpu_blocks) == 3
    assert c._reqs_to_load["load"].submit_time == 100
    assert c._reqs_to_load["load"].submit_step == owner.lifecycle.policy.current_step
    owner.lifecycle.policy.current_step += 3
    monkeypatch.setattr(offload, "monotonic", lambda: 100.018)
    c.update_connector_output(
        KVConnectorOutput(finished_recving={"load"}, failed_recving={"load"} if failed else set())
    )
    model = owner.lifecycle.policy.physical
    assert model.restore_pages == (0 if failed else 3)
    assert model.q_pcie_1 == pytest.approx(0 if failed else 0.05 * model.raw_h2d(1))
    if not failed:
        assert model.restore_overhead_s == pytest.approx(0.018 - model.raw_h2d(3))


def test_writeback_uses_available_host_space_even_with_zero_net(monkeypatch):
    owner = engine()
    h = owner.tree_cache.hybrid
    controller = owner.tree_cache.cache_controller
    req = v2.hybrid_request("s", 16000)
    with patch.object(h, "plan_eviction", wraps=h.plan_eviction) as plan:
        assert controller._host_writeback_plan(req, 4, 16000, 16000) is not None
        assert plan.call_count == 1 and plan.call_args.kwargs["max_priority"] == 3
    monkeypatch.setattr(h, "plan_eviction", lambda *args, **kw: None)
    assert controller._host_writeback_plan(req, 4, 16000, 16000) is None
    with patch.object(h, "plan_eviction", side_effect=AssertionError("repeated structural miss or P4")):
        assert controller._host_writeback_plan(req, 5, 16000, 16000) is None


def test_two_stage_writeback_cache_and_strict_budget(monkeypatch):
    owner = engine()
    h = owner.tree_cache.hybrid
    c = owner.tree_cache.cache_controller
    req = v2.hybrid_request("s", 16000)
    j = h.joint
    model = j.physical
    calls = []

    def plan(tier, needed, **kwargs):
        calls.append(kwargs)
        return None if kwargs["max_priority"] == 3 else SimpleNamespace(price=kwargs["max_price"])

    monkeypatch.setattr(h, "plan_eviction", plan)
    monkeypatch.setattr(j.survival, "probability", lambda ref, age, horizon: 0.9 if horizon == j.h_as else 0.6)
    model.q_pcie_1 = 100.0
    assert c._host_writeback_plan(req, 4, 16000, 8000) is None
    assert [row["max_priority"] for row in calls] == [3, 4]
    net = model.prefill(16000) - model.prefill(8000) - model.raw_h2d(4)
    assert calls[1]["max_price"] == pytest.approx(0.3 * net - model.transfer(4, h.tree.page_size, "d2h"))
    assert c._host_writeback_plan(req, 4, 16000, 8000) is None and len(calls) == 2
    assert c._host_writeback_plan(req, 4, 16000, 0) is None and len(calls) == 3
    assert c._host_writeback_plan(req, 3, 16000, 0) is None and len(calls) == 5
    j.price_epoch += 1
    assert c._host_writeback_plan(req, 3, 16000, 0) is None and len(calls) == 6
    h.indexes[1].revision += 1
    monkeypatch.setattr(j.survival, "probability", lambda *a: 0.9)
    assert c._host_writeback_plan(req, 3, 16000, 0) is None and len(calls) == 7
    assert calls[-1]["max_priority"] == 3


def test_mamba_surviving_host_checkpoint():
    owner = engine()
    m = owner.kv_cache_manager
    c = owner.tree_cache.cache_controller
    s = v2.hybrid_request("s", 4706)
    v2.finish_checkpoint(m, s)
    v2.drain_writes(c)
    m.free(s)
    req = v2.hybrid_request("second", 7842)
    with patch.object(c, "_host_writeback_plan", wraps=c._host_writeback_plan) as plan:
        v2.finish_checkpoint(m, req)
        assert plan.call_args.args[2:] == (7840, 4704)


def check_pins(manager, *requests):
    pool = manager.block_pool
    assert pool.multi_ref == {b.block_id for b in pool.blocks if not b.is_null and b.ref_cnt >= 2}
    released = {}
    brute_released = {}
    for req in requests:
        rid = req.request_id
        expected = manager.hybrid_releasable(rid)
        assert manager._resident_block_counts.get(rid, {}) == expected
        assert pool.resident_pins.shared.get(rid, set()) == expected.keys() & pool.multi_ref
        credit, shared = manager.resident_credit(rid)
        for bid in shared:
            released[bid] = released.get(bid, 0) + expected[bid]
            credit += released[bid] == pool.blocks[bid].ref_cnt
        brute = 0
        for bid, n in expected.items():
            brute_released[bid] = brute_released.get(bid, 0) + n
            brute += brute_released[bid] == pool.blocks[bid].ref_cnt
        assert credit == brute


def test_incremental_shared_lease_dma_retirement_and_deferred_free():
    owner = engine("gemma", capacity=4096, host_pages=4096, window=4)
    m = owner.kv_cache_manager
    c = owner.tree_cache.cache_controller
    a, b = (v2.hybrid_request(rid, 1025) for rid in ("a", "b"))
    v2.finish_checkpoint(m, a)
    assert c.hybrid_pending() and m._swa_leases["a"]
    check_pins(m, a)
    offer = m.hybrid_offer(b)
    assert offer.local == 1024
    assert m.allocate_slots(b, 1, num_new_computed_tokens=1024, new_computed_blocks=offer.native)
    b.num_computed_tokens = 1025
    m.confirm_hiradix(b, 1024)
    check_pins(m, a, b)
    v2.drain_writes(c)
    check_pins(m, b, a)
    m.remove_skipped_blocks("a", 1024)
    assert m.swa_detached_blocks("a", 1, m.get_blocks("a").blocks[1]) > 0
    check_pins(m, a, b)
    deferred = m.pop_blocks_for_free(a)
    check_pins(m, a, b)
    m.block_pool.free_blocks(reversed(deferred))
    check_pins(m, b)
    m.free(b)
    check_pins(m, a, b)


def test_incremental_restore_rollback(monkeypatch):
    owner = engine()
    m = owner.kv_cache_manager
    c = owner.tree_cache.cache_controller
    src = v2.hybrid_request("src", 4706)
    v2.finish_checkpoint(m, src)
    v2.drain_writes(c)
    groups = m.get_blocks("src").blocks
    m.free(src)
    m.block_pool.evict_blocks({group[-1].block_id for group in groups[1:]})
    req = v2.hybrid_request("load", 4706)

    def reject(*args):
        check_pins(m, req)
        raise RuntimeError("rollback")

    monkeypatch.setattr(c, "bind_hybrid_load", reject)
    with pytest.raises(RuntimeError, match="rollback"):
        m.allocate_slots(req, 0, num_external_computed_tokens=4704)
    check_pins(m, req)
    assert not m._resident_block_counts and not m.block_pool.resident_pins.owners


@pytest.mark.parametrize("kind", ["gemma", "qwen"])
def test_prefix_before_offer_matches_native(kind, monkeypatch):
    owner = engine(kind, capacity=1024, host_pages=1024, window=5)
    h = owner.tree_cache.hybrid
    m = owner.kv_cache_manager
    req = seed(h, 1, 12, host=True)
    for mixed in (False, True):
        if mixed:
            m.block_pool.evict_blocks({h.tables(h.lookup(req))[0][-1].block_id})
        prefix = h.lookup(req)
        use_mixed = h.can_restore(req, prefix)
        assert use_mixed == mixed
        with patch.object(h, "tables", side_effect=AssertionError("expanded before quote")):
            summary = h.restore_summary(prefix, use_mixed=use_mixed)
            demand = owner._v3_safe_prefix(req, prefix, summary, 0 if mixed else 1, set())
        offer = m.hybrid_offer(req)
        assert offer.total == prefix.T
        exact = owner._v3_safe(req, offer, 0 if mixed else 1, set())
        attached, external, pins = summary
        assert attached == [sum(not b.is_null for b in group) for group in offer.device_tables]
        assert exact == (demand, pins.ids(pins.idle), sum(external))


def test_miss_cache_before_candidates_and_lifecycle(monkeypatch):
    owner = engine()
    h = owner.tree_cache.hybrid
    life = owner.lifecycle
    d = v2.hybrid_request("d", 17, offset=10000)
    v2.start_hybrid_resident(owner, d, 17)
    r = v2.hybrid_request("r", 4706)
    add_request(owner, r, "wait")
    m = owner.kv_cache_manager
    m.block_pool.get_new_blocks(len(h.indexes[0].unused))
    step = ScheduleBatch(owner, False)
    life.children["r"].queued_since = step.timestamp - life.policy.swap_wait_s + 0.2
    original = owner._v3_candidates

    def attempt(chunked=()):
        owner._v3_prefills(step, PrefillBatch(), list(chunked), [r], [], [d], 8192, 0)

    with patch.object(m, "hybrid_offer", side_effect=AssertionError("rejected before offer")):
        attempt()
        assert h.admission_miss[2] == pytest.approx(step.timestamp + 0.2)
        with patch.object(owner, "_v3_candidates", wraps=original) as probe:
            h.pin_epoch += 1
            attempt()
            assert probe.call_count == 0
            step.timestamp += 0.21
            attempt()
            h.frontier_expand_epoch += 1
            attempt()
            life.policy.price_epoch += 1
            attempt()
            assert probe.call_count == 3
            life.on_restore(r, step.timestamp, success=False)
            assert h.admission_miss is None
            attempt()
            attempt([d])
            assert h.admission_miss is None and probe.call_count == 5
            attempt()
            life.on_request_abort(["r"])
            assert h.admission_miss is None


def test_cached_miss_wakes_for_drain_and_tracks_its_owner():
    owner = engine()
    policy = owner.lifecycle.policy
    req = v2.hybrid_request("head", 4096)
    add_request(owner, req, "head")
    for i in range(3):
        v2.start_hybrid_resident(owner, v2.hybrid_request(f"d{i}", 17, offset=5000 + i * 10), 17)
    step = ScheduleBatch(owner, False)
    owner.lifecycle.children["head"].queued_since = step.timestamp - 2 * policy.swap_wait_s + 0.5

    def attempt():
        owner._v3_prefills(step, PrefillBatch(), [], [req], [], list(owner.running), 8192, 0)

    with patch.object(owner, "_v3_safe_prefix", return_value=None) as check:
        attempt()
        assert owner.tree_cache.hybrid.admission_miss[2] == step.timestamp + 0.5
        attempt()
        assert check.call_count == 1 and policy.banker_drain_rid is None
        step.timestamp += 0.5
        attempt()
        assert check.call_count == 2 and policy.banker_drain_rid == "head"
        attempt()
        attempt()
        assert check.call_count == 3
        policy.banker_drain_rid = None
        attempt()
        assert check.call_count == 4


def test_idle_dispatch_and_outstanding_chunk_growth(monkeypatch):
    owner = engine("gemma", capacity=8192, budget=1024)
    m = owner.kv_cache_manager
    h = owner.tree_cache.hybrid
    chunk = v2.hybrid_request("c", 16000)
    add_request(owner, chunk, "c")
    h.admission_miss = (None, (), inf)
    assert owner.schedule().num_scheduled_tokens == {"c": 1024}
    chunk.num_in_flight_tokens = 0
    growth = owner._v3_pending_growth(chunk, 0)
    assert growth >= (16000 - 1024) // 16
    r = v2.hybrid_request("new", 17, offset=50000)
    add_request(owner, r, "w")
    step = ScheduleBatch(owner, False)
    monkeypatch.setattr(h, "free_uncached", lambda tier: 0)
    monkeypatch.setattr(owner, "_v3_safe_prefix", lambda *a, **kw: 10)
    with patch.object(h, "plan_eviction", return_value=None) as plan, patch.object(m, "hybrid_offer") as offer:
        owner._v3_prefills(step, PrefillBatch(), [chunk], [r], [], [], 2048, 0)
        assert any(c.kwargs.get("quote_only") and c.args[1] > 10 for c in plan.call_args_list)
        offer.assert_not_called()


def test_dma_events_preserve_bounded_non_dma_excess():
    joint = JointV3(1 << 20)
    model = joint.physical
    raw = model.raw_h2d(1)
    for elapsed in (None, 0, -1, inf, float("nan")):
        model.observe_dma("h2d", 1 << 20, elapsed)
    assert not model.has_dma_samples
    model.observe_restore_wall(10 * raw, 10, steps_elapsed=1)
    model.observe_restore_wall(0.02 + 10 * raw, 10, poll_window=0.02, steps_elapsed=2)
    assert model.q_pcie_1 == pytest.approx(0)
    model.observe_restore_wall(15 * raw, 10, steps_elapsed=2)
    assert model.q_pcie_1 == pytest.approx(0.025 * raw)
    model.observe_dma("h2d", 1 << 20, 0.1)
    model.observe_dma("d2h", 1 << 20, 0.2)
    assert model.has_dma_samples and model.q_pcie_1 == pytest.approx(0.025 * raw)
    assert model.raw_h2d(1) != raw
    assert model.raw_d2h(3) == pytest.approx(3 * (1 << 20) / joint.report(0)["bw_d2h"])
    model.observe_restore_wall(2.0, 20, steps_elapsed=10)
    assert model.q_pcie_1 == pytest.approx(0.95 * 0.025 * raw + 0.05 * model.raw_h2d(1))
    assert model.p3_transfer(3) == pytest.approx(model.h2d(3) + model.raw_d2h(3))
    assert (model.restore_samples, model.restore_pages, model.ema_restore_pages) == (4, 50, 10.5)
    for _ in range(1000):
        model.observe_restore_wall(5, 1)
    model.observe_dma("h2d", 1 << 20, 0.001)
    assert 0 < model.q_pcie_1 <= model.raw_h2d(1)


@pytest.mark.parametrize(
    ("pages", "raw", "poll", "wall"),
    [(3713, 26.4e-6, 0.025, 0.186), (68, 0.00095, 0.035, 0.44), (68, 0.00095, 0.035, 0.08)],
)
def test_restore_excess_discounts_only_poll_window(pages, raw, poll, wall):
    m = JointV3(1 << 20).physical
    m.observe_dma("d2h", m.page_bytes, 0.1)
    m.bw_h2d = m.page_bytes / raw
    for _ in range(500):
        m.observe_restore_wall(wall, pages, poll_window=poll, steps_elapsed=3)
    assert m.restore_overhead_s == pytest.approx(wall - pages * raw)
    assert m.q_pcie_1 == pytest.approx(min(raw, max(0.0, (wall - poll) / pages - raw)))
    assert 0 <= m.q_pcie_1 <= m.raw_h2d(1)


def test_poll_window_current_step_and_overhead():
    policy = JointV3(1 << 20)
    model = policy.physical
    raw = model.raw_h2d(1)
    assert model.restore_overhead_s is None
    model.observe_restore_wall(0.1 + 17 * raw, 17, poll_window=0.1)
    assert model.q_pcie_1 == pytest.approx(0)
    assert model.restore_overhead_s == pytest.approx(0.1)
    model.observe_restore_wall(0.2 + 9 * raw, 3, poll_window=0.2)
    assert model.q_pcie_1 == pytest.approx(0.05 * raw)
    assert model.restore_overhead_s == pytest.approx(0.095 + 0.05 * (0.2 + 6 * raw))
    model.observe_restore_wall(1, 1, poll_window=0)
    assert model.q_pcie_1 == pytest.approx((0.95 * 0.05 + 0.05) * raw)
    model.observe_restore_wall(2, 0)
    assert (model.restore_pages, model.restore_samples) == (21, 3)


def test_first_demotion_uses_event_size_and_decode_only():
    model = JointV3(48 << 20).physical
    model.decode[1] = 0.024
    assert model.ema_restore_pages == 0 and model.delta_first(0) == 0.024
    model.observe_restore_wall(120, 100)
    assert model.ema_restore_pages == 100
    model.observe_restore_wall(0.01, 20)
    model.observe_restore_wall(100, 0)
    assert model.ema_restore_pages == 96
    assert model.delta_first(1) == model.raw_h2d(96)
    assert model.delta_first(1) < model.h2d(96)
    model.observe_restore_wall(1, 10000)
    assert model.delta_first(1) == 0.5


def test_load_event_aggregates_only_successful_live_requests(monkeypatch):
    from agentinfer.agentcache.mori import scheduler

    owner = engine()
    policy = owner.lifecycle.policy
    controller = owner.tree_cache.cache_controller
    monkeypatch.setattr(scheduler, "monotonic", lambda: 42.0)
    owner.schedule()
    assert policy.last_poll_at == 42.0
    policy.last_completed = 41.0
    monkeypatch.setattr(offload, "monotonic", lambda: 42.13)
    states = controller._reqs_to_load
    for i in range(6):
        states[str(i)] = SimpleNamespace(
            load_event=12 if i != 2 else 15,
            submit_time=42.0,
            submit_step=policy.current_step - 2,
            transfer_meta=SimpleNamespace(cpu_block_ids=[1] * (i + 1)),
            request=SimpleNamespace(is_finished=lambda i=i: i == 4),
            finished=i == 3,
        )
    parent = type(controller).__mro__[1]
    monkeypatch.setattr(parent, "update_connector_output", lambda *_: None)
    model = policy.physical
    with patch.object(model, "observe_restore_wall", wraps=model.observe_restore_wall) as observe:
        controller.update_connector_output(KVConnectorOutput(finished_recving=set(states), failed_recving={"5"}))
        assert observe.call_count == 2
        for call in observe.call_args_list:
            assert call.args == pytest.approx((0.13, 3))
            assert call.kwargs["poll_window"] == pytest.approx(0.13)
            assert call.kwargs["steps_elapsed"] == 2
    assert (model.restore_samples, model.restore_pages, model.q_pcie_1) == (2, 6, 0)
    assert model.ema_restore_pages == 3


def test_slot_weighted_maturation_and_clamping():
    p = JointV3(1 << 20)
    p.start(0, 49151, 100000)
    for i in range(100):
        p.evicted({i})
    p.evicted(set(range(100, 5100)))
    p.restored([100], 1)
    assert p.q_restore == 0.5
    p.mature(21)
    scale = 49151 // 2
    weight = scale * (exp(-21 / 120) + 0.05)
    assert p.q_restore == pytest.approx((weight + 5000) / (2 * weight + 5100))
    assert p.counters["p3_matured_slots"] == 5100
    assert p.counters["p3_redeemed_slots"] == 5000
    assert not p._cohorts
    for restored, bound in [(True, 0.75), (False, 0.25)]:
        for _ in range(60):
            p.evicted(set(range(1000)))
            if restored:
                p.restored([0], p.now)
            p.now += 21
            p.mature(p.now)
        assert p.q_restore == bound


def test_first_demotion_prices_only_a_real_local_loss():
    h = engine("gemma", capacity=1600, host_pages=1600, window=64).tree_cache.hybrid
    req = seed(h, 0, 120, host=True)
    policy = h.joint
    ref = req._mori_program_ref
    policy.survival.open[ref] = -1
    policy.physical.observe_restore_wall(1.0, 2000)
    index = h.indexes[0]
    index.pool.get_new_blocks(len(index.unused))
    edge = h.lookup(req).path[0]
    # W=64 protects 96 slots for ranking. Losing an extra retained slot at
    # distance 80 leaves the actual endpoint executable.
    assert set(h.bands.values()) == {96}
    simulator = _HybridEvictionSearch(h, 0, frozenset(), frozenset(), policy, quote_only=True)
    for position, charged in ((40, False), (90, True), (91, True)):
        binding = edge, 1, position
        lost = {(0, binding, h.copies(0, binding)[0].block_id)}
        simulator.remove_from_frontier(lost)
        simulator._charge_demotion(lost)
        surcharge = policy.probability(ref, policy.h_hbm) * policy.physical.raw_h2d(2000)
        assert simulator.price == pytest.approx(surcharge if charged else 0)
    # All five groups have 24 expired slots before the first live tail.
    count = 5 * 24 + 3
    base = h.plan_eviction(0, count)
    quoted = h.plan_eviction(0, count, quote_only=True)
    assert quoted.price == pytest.approx(base.price + surcharge)
    admission = h.plan_eviction(0, count, max_price=100, max_priority=4)
    assert admission.price == pytest.approx(quoted.price)
    assert base.allocation == admission.allocation
    h.prepare(base)
    index.pool.get_new_blocks(count)
    assert h.lookup(req).L < h.lookup(req).T
    assert h.plan_eviction(0, 10, quote_only=True).price == pytest.approx(h.plan_eviction(0, 10).price)


def test_mamba_first_demotion_requires_intact_checkpoint():
    h = engine().tree_cache.hybrid
    req = seed(h, 0, 27, host=True)
    policy = h.joint
    ref = req._mori_program_ref
    policy.survival.open[ref] = -1
    policy.q_restore = 0.75
    index = h.indexes[0]
    index.pool.get_new_blocks(len(index.unused))
    base = h.plan_eviction(0, 2)
    quoted = h.plan_eviction(0, 2, quote_only=True)
    prob = policy.probability(ref, policy.h_hbm)
    assert quoted.price == pytest.approx(base.price + prob * policy.physical.t_pure_decode(2))
    # Isolate the page EMA from the additive per-slot PCIe price.
    policy.physical.observe_restore_wall(5, 80, poll_window=5)
    quoted = h.plan_eviction(0, 2, quote_only=True)
    assert quoted.price == pytest.approx(base.price + prob * policy.physical.raw_h2d(80))
    # Aging within one price epoch changes the admission surcharge alone.
    policy.now += 2
    aged = policy.probability(ref, policy.h_hbm)
    assert aged < prob
    assert h.plan_eviction(0, 2).price == base.price
    assert h.plan_eviction(0, 2, quote_only=True).price == pytest.approx(
        base.price + aged * policy.physical.raw_h2d(80)
    )
    assert base.allocation == h.plan_eviction(0, 2, max_price=100, max_priority=4).allocation
    h.prepare(base)
    index.pool.get_new_blocks(2)
    assert h.lookup(req).L < h.lookup(req).T
    assert h.plan_eviction(0, 1, quote_only=True).price == pytest.approx(h.plan_eviction(0, 1).price)


@pytest.mark.parametrize("kind", ["gemma", "qwen"])
@pytest.mark.parametrize("trial", range(4))
def test_cursor_bitmask_vs_fresh_brute(kind, trial):
    rng = Random(trial)
    h = engine(kind, capacity=256, host_pages=256, window=(2, 3, 2, 5, 3)).tree_cache.hybrid
    policy = h.joint
    policy.refine_limit = None
    for i in range(3):
        req = seed(h, i, 10 + i, host=i != 2 or trial % 2 == 0, shared=2 if i else 0)
        policy.survival.open[req._mori_program_ref] = -1.25 * i
    index = h.indexes[0]
    index.pool.get_new_blocks(len(index.unused) - 2)
    guards = rng.sample(sorted(index.ready), trial)
    repins = frozenset(guards[:1])
    protected = frozenset(guards[1:])
    args = h, 0, protected, repins, policy
    kw = {"quote_only": True, "max_priority": 4}
    options = dict(**kw, protected=protected, repins=repins)
    free = index.pool.get_num_free_blocks()
    oracle = BruteJoint(*args, **kw)
    oracle.run(free)
    limit = oracle.price / 3
    counts = [3, free // 2, free, 7, free - 1, free // 3, free]
    for n, budget in zip(counts, [None, limit, limit, None, None, limit * 2, None], strict=True):
        brute = BruteJoint(*args, **kw)
        possible = brute.run(n, budget)
        result = h.plan_eviction(0, n, max_price=budget, **options)
        assert (result is not None) == possible
        if possible:
            assert result.price == pytest.approx(brute.price, abs=1e-12)
        else:
            assert h.quote_miss is not None
    assert policy.counters["quote_cursor_hits"] >= 5
    if guards:
        cursor = next(iter(h._quote_cursors.values()))
        assert cursor.search.exhausted
        assert h.quote_miss == (cursor.search.exhausted_count + 1, inf)


def test_resume_partial_closure_and_invalidate_pricing():
    h = engine().tree_cache.hybrid
    seed(h, 1, 27)
    seed(h, 2, 10)
    index = h.indexes[0]
    index.pool.get_new_blocks(len(index.unused))
    plan = h.plan_eviction(0, 1)
    cost = plan.price
    n = len(plan.bundles[0].ids)
    assert n > 1
    assert h.plan_eviction(0, n + 1, quote_only=True, max_price=cost) is None
    c = next(iter(h._quote_cursors.values()))
    assert not c.search.exhausted
    assert h.plan_eviction(0, n, quote_only=True).price == cost
    assert h.plan_eviction(0, n + 1, quote_only=True).price == h.plan_eviction(0, n + 1).price
    assert next(iter(h._quote_cursors.values())) is c
    h.joint.physical.c_pf *= 2
    h.plan_eviction(0, n, quote_only=True)
    assert next(iter(h._quote_cursors.values())) is not c


def test_fast_expiry_backed_commit_and_offer(monkeypatch):
    h_owner = engine("gemma", capacity=512, host_pages=512, window=8)
    h = h_owner.tree_cache.hybrid
    req = seed(h, 0, 28, host=True)
    index = h.indexes[0]
    index.pool.get_new_blocks(len(index.unused))
    with patch.object(_HybridEvictionSearch, "_low_positions", side_effect=AssertionError("linear expiry")):
        assert h.plan_eviction(0, 64, quote_only=True).price == 0
    pool = index.pool
    expired = sum(mask.bit_count() for mask in index.expired_masks.values())
    assert expired == 80
    pool.get_new_blocks(expired)
    assert not index.expired_masks
    with patch.object(_HybridEvictionSearch, "_init_expired", side_effect=AssertionError("full expiry scan")):
        a = h.plan_eviction(0, 1)
        b = h.plan_eviction(0, 1)
        assert index.backed_frontier and a == b
        pool.get_new_blocks(1)
    manager = h_owner.kv_cache_manager
    native = super(type(manager), manager).get_computed_blocks(req)
    with patch.object(manager.coordinator, "find_longest_cache_hit", side_effect=AssertionError("native rehash")):
        with patch.object(h, "block_key", side_effect=AssertionError("mixed rehash")):
            offer = manager.hybrid_offer(req)
            assert offer.local == native[1] and offer.boundary == native[2]
            assert offer.native.blocks == native[0].blocks
            assert offer.mixed is not None
    corrupted = tuple(g.copy() for g in offer.mixed)
    corrupted[0][-1] = corrupted[0][-2]
    assert not manager._valid_mixed_tables(req, offer.prefix, corrupted)


def test_rounded_run_matches_sequential_price_and_strict_budget():
    unit = 0.0009491009382968782
    expected = 0.0
    for _ in range(561):
        expected += unit
    assert _repeat_price(0.0, unit, 561) == expected
    h = engine("gemma", capacity=800, host_pages=800, window=8).tree_cache.hybrid
    seed(h, 0, 120, host=True)
    idx = h.indexes[0]
    idx.pool.get_new_blocks(len(idx.unused))
    n = sum(mask.bit_count() for mask in idx.expired_masks.values()) + 98
    base = h.plan_eviction(0, n)
    assert h.plan_eviction(0, n + 1, quote_only=True, max_price=base.price) is None
    assert h.quote_miss == (n, base.price)
    assert h.plan_eviction(0, n, quote_only=True).price == base.price
    for need in [n + 5, n - 4, n + 2]:
        assert h.plan_eviction(0, need, quote_only=True).price == h.plan_eviction(0, need).price


def test_alias_guard_survives_split_and_unbind():
    h = engine("gemma", capacity=300, host_pages=300, window=4).tree_cache.hybrid
    request = seed(h, 1, 16)
    original = h.lookup(request).path[-1]
    block = h.copies(0, (original, 0, 0))[0]
    other = v2.hybrid_request("other", 16 * 16 + 1, offset=90000)
    sibling = h.insert(other.block_hashes, 16)[-1]
    h._bind(sibling, 0, 0, block, 0)
    assert original.aliased_count[0] == sibling.aliased_count[0] == 1
    prefix = h._split(original, 3)
    assert original.aliased_count[0] == 0
    assert prefix.aliased_count[0] == 1
    h._bind(sibling, 0, 0, block, 0, remove=True)
    assert prefix.aliased_count[0] == sibling.aliased_count[0] == 0


def test_bulk_pin_and_incremental_expiry_match_slow_path():
    h = engine("gemma", capacity=850, host_pages=850, window=8).tree_cache.hybrid
    req = seed(h, 0, 128, host=True)
    idx = h.indexes[0]
    edge = h.lookup(req).path[0]
    group = next(iter(h.windows))
    blocks = [b for i, b in enumerate(edge.swa_device[group]) if i % 5]
    old = idx.ready_masks[edge, group]
    with patch.object(idx, "_pin_prefix", wraps=idx._pin_prefix) as fast:
        idx.pool.touch(blocks)
        fast.assert_called_once()
    expected = sum(1 << i for i in range(128) if not i % 5)
    assert idx.ready_masks[edge, group] == expected
    assert idx.expired_masks[edge, group] == expected & ((1 << (128 - h.bands[group])) - 1)
    idx.pool.free_blocks(blocks)
    assert idx.ready_masks[edge, group] == old


def test_miss_net_room_width_and_pending_growth(monkeypatch):
    owner = engine()
    h = owner.tree_cache.hybrid
    r = v2.hybrid_request("pending", 4706)
    d = v2.hybrid_request("d", 17, offset=10000)
    v2.start_hybrid_resident(owner, d, 17)
    add_request(owner, r, "pending")
    step = ScheduleBatch(owner, False)
    with patch.object(owner, "_v3_candidates", return_value=[]) as rank:

        def attempt(reserve, decode):
            owner._v3_prefills(step, PrefillBatch(), [], [r], [], decode, 8192, reserve)

        attempt(1, [d])
        assert h.admission_miss[2] == step.timestamp + 4.0
        attempt(2, [d])
        assert rank.call_count == 1
        attempt(0, [d])
        assert rank.call_count == 2
        attempt(0, [])
        assert rank.call_count == 3
        owner._inflight_prefills.add(d)
        monkeypatch.setattr(owner, "_v3_pending_growth", lambda *_: 5)
        attempt(0, [])
        assert rank.call_count == 4


def test_pending_growth_excludes_self_replaces_on_accept_and_keeps_resident_progress(monkeypatch):
    owner = engine("gemma", capacity=8192)
    h = owner.tree_cache.hybrid
    step = ScheduleBatch(owner, False)
    flight, held, fresh = [v2.hybrid_request(rid, 1025, offset=i * 10000) for i, rid in enumerate(("f", "h", "w"))]
    owner._inflight_prefills.add(flight)
    rows = []
    for r in (flight, held, fresh):
        r.num_computed_tokens = 1
        rows.append(((0,), r, 0, 1024, False))
    monkeypatch.setattr(owner, "_v3_candidates", lambda *_: rows)
    monkeypatch.setattr(owner, "_v3_safe", lambda *a, **kw: (10, frozenset(), 0))
    monkeypatch.setattr(h, "free_uncached", lambda tier: 0)
    monkeypatch.setattr(
        owner, "_v3_pending_growth", lambda r, n: ({flight: 3, held: 7, fresh: 0} if n else {flight: 23, held: 31})[r]
    )
    demands = []

    def quote(tier, count, **kw):
        assert tier == 0 and kw["quote_only"]
        demands.append(count)
        return SimpleNamespace(price=0.0)

    monkeypatch.setattr(h, "plan_eviction", quote)
    with patch.object(step, "_admit", return_value=1024) as admit:
        owner._v3_prefills(step, PrefillBatch(), [], [fresh], [flight, held], [], 8192, 0)
    # The resident is also held. It must be accepted without a quote and
    # contribute only its new growth to the subsequent two admissions.
    assert [c.args[1] for c in admit.call_args_list] == [flight, held, fresh]
    assert demands == [10 + 3, 10 + 3 + 7]


def test_backed_commit_same_depth_and_competing_tails_against_brute():
    h = engine("gemma", capacity=700, host_pages=700, window=(8, 12, 8, 12, 8)).tree_cache.hybrid
    for i in range(4):
        req = seed(h, i, 12, host=True)
        h.joint.survival.open[req._mori_program_ref] = -i
    index = h.indexes[0]
    index.pool.get_new_blocks(len(index.unused))
    assert not index.expired_masks
    for size in (6, 1, 3, 6, 4, 5, 1, 2, 6):
        brute = BruteJoint(h, 0, frozenset(), frozenset(), h.joint)
        assert brute.run(size)
        if size == 1:
            with patch.object(_HybridEvictionSearch, "run", side_effect=AssertionError("rebuilt the frontier")):
                plan = h.plan_eviction(0, size)
        else:
            plan = h.plan_eviction(0, size)
        assert plan.allocation == tuple(brute.selected)
        assert plan.bundles == tuple(brute.bundles)
        assert plan.price == pytest.approx(brute.price, abs=1e-12)
        h.prepare(plan)
        assert tuple(b.block_id for b in index.pool.get_new_blocks(size)) == plan.allocation


def test_restore_ratio_invariant_to_cohort_splitting_and_recovers():
    def sample(split):
        p = JointV3(1 << 20)
        p.start(0, 49151, 100000)
        if split:
            for i in range(4000):
                p.evicted({i})
        else:
            p.evicted(set(range(4000)))
        p.restored(range(4000), 1)
        p.mature(21)
        return p

    p = sample(False)
    assert p.q_restore == sample(True).q_restore
    assert 0.5 < p.q_restore < 0.75
    p.mature(1e6)
    assert p._q_last == 21
    # A burst of small misses should not dominate a much larger redemption.
    p.start(1e6, 49151, 100000)
    p.evicted(set(range(72000)))
    for i in range(72000, 100000):
        p.evicted({i})
    p.restored([0], p.now + 1)
    p.mature(p.now + 21)
    assert p.q_restore == pytest.approx(0.72, abs=0.006)


def test_d2h_update_invalidates_backed_frontier_and_quote_cursor():
    h = engine("gemma", capacity=256, host_pages=256).tree_cache.hybrid
    seed(h, 0, 8, host=True)
    index = h.indexes[0]
    index.pool.get_new_blocks(len(index.unused))
    old = h.plan_eviction(0, 1, quote_only=True)
    assert index.backed_frontier
    epoch = index.backed_epoch
    joint = h.joint
    joint.physical.observe_dma("d2h", joint.physical.page_bytes, 1.0)
    new = h.plan_eviction(0, 1, quote_only=True)
    assert index.backed_epoch != epoch
    assert index.backed_epoch == (
        joint,
        joint.price_epoch,
        h.valuation_revision,
        joint.q_restore,
        joint.physical.p3_transfer(),
    )
    assert new.price > old.price
    assert new.price == h.plan_eviction(0, 1).price == joint.physical.p3_transfer() / (1 - joint.q_restore)


@pytest.mark.parametrize("kind", ["gemma", "qwen"])
def test_host_waiter_protected_and_acting_backups_ordered_by_heat_then_lru(kind):
    h = engine(kind, capacity=256, host_pages=256).tree_cache.hybrid
    host = h.indexes[1]
    edges = []
    for i, (age, accessed) in enumerate(((0.2, 1), (120, 3), (120, 2), (150, 0))):
        req = seed(h, i, 4, host=True)
        ref = req._mori_program_ref
        h.joint.survival.open[ref] = -age
        edge = h.lookup(req).path[-1]
        edge.accessed = accessed
        edges.append(edge)
        if i == 3:
            h._add_tip(HybridTip(edge, edge.end, ref, waiting=True))
    host.pool.get_new_blocks(len(host.unused))
    ids = [{bid for bid in host.ready if any(getattr(b[0], "edge", b[0]) is e for b in h.slots[1][bid])} for e in edges]
    n = sum(map(len, ids[:3]))
    plan = h.plan_eviction(1, n, max_priority=3)
    assert plan.price == 0
    assert [next(i for i, group in enumerate(ids) if bid in group) for bid in plan.allocation] == [
        i for i in (2, 1, 0) for _ in ids[i]
    ]
    assert h.plan_eviction(1, n + 1, max_priority=3) is None
    plan = h.plan_eviction(1, n + 1, max_priority=4)
    assert plan.allocation[-1] in ids[3]
    assert plan.price == h.joint.physical.p3_transfer() / (1 - h.joint.q_restore)


@pytest.mark.parametrize("kind", ["gemma", "qwen"])
@pytest.mark.parametrize("trial", range(6))
def test_joint_host_against_brute_with_pins_waiters_and_sole_copies(kind, trial):
    rng = Random(trial)
    h = engine(kind, capacity=384, host_pages=384, window=(3, 3, 4, 4, 5)).tree_cache.hybrid
    gpu, host = h.indexes
    h.joint.q_restore = rng.uniform(0.25, 0.75)
    for i in range(5):
        pages = rng.randrange(5, 10)
        req = v2.hybrid_request(str(i), pages * h.tree.page_size + 1, offset=1 + i * 10000)
        ref = v2.bind_program(h.tree, req, req.request_id)
        h.joint.survival.open[ref] = -rng.uniform(0, 150)
        entries = (
            [(0, pos) for pos in range(pages)] + [(g, pages - 1) for g in h.sparse_groups]
            if h.mamba
            else v2.swa_band_entries(h, pages)
        )
        checkpoint = pages if h.mamba else None
        v2.gate_6_seed(h, req, 1, entries, checkpoint=checkpoint)
        if i != 4:
            peer = v2.gate_6_seed(h, req, 0, entries, checkpoint=checkpoint)
            gpu.pool.touch([block for block in peer.values() if rng.random() < 0.4])
        edge = h.insert(req.block_hashes, pages * h.stride)[-1]
        edge.accessed = rng.randrange(3)
        h._add_tip(HybridTip(edge, edge.end, ref, waiting=i == 3))
        if i == 2:
            h._add_tip(HybridTip(edge, (pages - 2) * h.stride, ref, waiting=True))
    host.pool.get_new_blocks(len(host.unused))
    args = h, 1, frozenset(), frozenset(), h.joint
    fast, brute = _HybridEvictionSearch(*args), BruteJoint(*args)
    classes = set()
    for bid in sorted(host.ready):
        block = host.pool.blocks[bid]
        (binding,) = h.slots[1][bid]
        priority, sub, backed = brute._placement_priority((binding,))
        classes.add((priority, sub, backed))
        assert fast.rank(block)[:5] == brute.rank(block)[:5]
        if backed:
            assert fast._rank_backed(block, binding)[:5] == brute.rank(block)[:5]
    assert {(3, 0, True), (3, 1, True), (4, 0, True), (4, 0, False)} <= classes
    total = len(host.ready)
    price = h.joint.physical.p3_transfer() / (1 - h.joint.q_restore)
    for priority in (3, 4):
        for count, budget in ((total, None), (total, 3.5 * price), (rng.randrange(2, total), 1.0)):
            for quote in (False, True):
                options = {"max_priority": priority, "quote_only": quote}
                fast, brute = _HybridEvictionSearch(*args, **options), BruteJoint(*args, **options)
                assert fast.run(count, budget) == brute.run(count, budget)
                assert (fast.selected_count, fast.price) == (brute.selected_count, brute.price)
                assert (fast.selected, fast.bundles) == (brute.selected, brute.bundles)
