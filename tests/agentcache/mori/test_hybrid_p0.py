# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""CPU coverage of native hybrid scheduling and physical Program budgets."""

from argparse import Namespace
from dataclasses import replace
from itertools import permutations
from pathlib import Path
from subprocess import run
from sys import executable
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.config import KVTransferConfig, SchedulerConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator
from vllm.v1.core.kv_cache_utils import make_block_hash_with_group_id
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheTensor,
    MambaSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import RequestStatus
from vllm.v1.simple_kv_offload.metadata import SimpleCPUOffloadWorkerMetadata
from vllm.v1.simple_kv_offload.worker import SimpleCPUOffloadWorker

from agentinfer.agentcache.entrypoints.cli.serve_profile import AgentInferServeError
from agentinfer.agentcache.mori.engine.hybrid import (
    MAX_REMOTE_DEFER_STEPS,
    MoriHybridAsyncScheduler,
    MoriHybridCPUOffloadConnector,
    validate_hybrid_kv_layout,
)
from agentinfer.agentcache.mori.ipc import ATTEMPT_ARG, CHILD_COUNT_ARG, CONTEXT_CHARS_ARG, PREFIX_ARG, PROGRAM_ARG
from agentinfer.agentcache.mori.runtime.bridge import MoriHybridAsyncSchedulerBridge, MoriHybridSyncSchedulerBridge
from agentinfer.agentcache.mori.runtime.controller import BackendObservation, MoriProgramAdmissionController
from agentinfer.agentcache.mori.runtime.program_cache import HybridProgramCache
from agentinfer.agentcache.mori.serving.profile import configure_embedded
from agentinfer.scheduling.domain import ProgramRef, ProgramState, ProgramStatus, ProgramTokenObservation, ProgramView
from agentinfer.scheduling.mori.config import MoriConfig, MoriHybridKVLayout, parse_mori_program_config
from agentinfer.scheduling.mori.factors import MoriFactors, MoriGlobalFactors, MoriProgramFactors
from agentinfer.scheduling.mori.ledger import MoriHybridProgramFactors, MoriLedger
from agentinfer.scheduling.mori.safe.relief import displacement_plan
from agentinfer.scheduling.mori.safe.reservations import age_holder, protected_backfill_room
from agentinfer.scheduling.mori.strategy import MoriStrategy
from agentinfer.scheduling.snapshot import SchedulingSnapshot
from agentinfer.scheduling.transitions import ProgramPlacement, TransitionKind, TransitionRequest
from tests.agentcache.mori.helpers import _request
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu", ci="ready")

BASE = "acf04ca7f3e060cf558c74ff23227b026c4c1593"


def test_dense_sources_match_baseline_and_default_ledger_is_token_based():
    root = Path(__file__).resolve().parents[3]
    if run(["git", "cat-file", "-e", f"{BASE}^{{commit}}"], cwd=root, capture_output=True).returncode:
        pytest.skip("Dense baseline commit is absent from this checkout")
    engine = "agentinfer/agentcache/mori/engine"
    run(
        [
            "git",
            "diff",
            "--exit-code",
            BASE,
            "--",
            *(
                f"{engine}/{name}"
                for name in ("scheduler.py", "schedule_batch.py", "connector.py", "vllm_compat.py", "kv")
            ),
        ],
        cwd=root,
        check=True,
    )
    assert parse_mori_program_config({}) == MoriConfig(policy="safe", kv_layout=None)
    snapshot, factors, active, _, warm, holder = ledger_inputs()
    ledger = MoriLedger(snapshot, factors, kv_layout=None)
    ledger.update_shared_prefix(10)
    assert (ledger.hbm_room, ledger.dram_room, ledger.future_release) == (200 - 2 * 196 + 48, 40 - 96, 96)
    assert ledger.required(active) == 196
    assert ledger.program_dram_blocks(warm) == 96
    assert ledger.safety_required(holder) == 196


def native_configs(
    kind,
    *,
    gpu_blocks=96,
    cpu_blocks=128,
    step_blocks=2,
    cap=None,
    failure_policy="recompute",
    swa_window_blocks=2,
    model_blocks=128,
):
    size = 16 if kind == "gemma" else 784
    step = size * step_blocks
    maximum = size * model_blocks
    fa = FullAttentionSpec(block_size=size, num_kv_heads=1, head_size=8, dtype=torch.float16)
    if kind == "gemma":
        overlay = SlidingWindowSpec(
            block_size=size, num_kv_heads=1, head_size=8, dtype=torch.float16, sliding_window=size * swa_window_blocks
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
    extra = {"cpu_bytes_to_use": cpu_blocks * bytes_per_block}
    if cap is not None:
        extra["remote_parking_cap"] = cap
    transfer = KVTransferConfig(
        kv_connector="MoriHybridCPUOffloadConnector",
        kv_connector_module_path="agentinfer.agentcache.mori.engine.hybrid",
        kv_role="kv_both",
        kv_connector_extra_config=extra,
        kv_load_failure_policy=failure_policy,
    )
    config = SimpleNamespace(
        additional_config={"agentcache": {"strategy": "mori", "mori_hybrid_p0": True, "mori": {"policy": "safe"}}},
        scheduler_config=SchedulerConfig.default_factory(
            max_num_batched_tokens=step,
            max_num_seqs=min(8, step),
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


class _LegacyHybridBridge(MoriHybridAsyncSchedulerBridge):
    """Exercise P0 Runtime lifecycle and holder regressions without a serving profile."""

    _use_soft_kv = False

    def _install_program_admission(self, settings, backend_id):
        config = parse_mori_program_config(settings["mori"])
        legacy = replace(config, kv_layout=self.kv_layout, aging_threshold_s=None)
        # Only this historical fixture drives the retired hybrid holder path.
        object.__setattr__(legacy, "aging_threshold_s", config.aging_threshold_s)
        self.program_admission = MoriProgramAdmissionController(
            HybridProgramCache(self, self.kv_layout),
            legacy,
            backend_id,
            holder_needs_peer=self.holder_needs_peer,
            native_program_refs=self.native_program_refs,
        )


def native_scheduler(kind="gemma", cls=MoriHybridAsyncScheduler, **options):
    config, kv = native_configs(kind, **options)
    grammar = SimpleNamespace(accept_tokens=lambda *_: True)
    return cls(config, kv, grammar, config.cache_config.block_size)


def ledger_inputs(tokens=96):
    a, b, warm, holder = (ProgramRef(name, 0) for name in ("a", "b", "warm", "holder"))
    views = tuple(
        ProgramView(
            ref,
            ProgramState.ACTIVE if ref in (a, b) else ProgramState.PAUSED,
            ProgramStatus.REASONING if ref != warm else ProgramStatus.ACTING,
            ProgramTokenObservation(tokens),
        )
        for ref in (a, b, warm, holder)
    )
    snapshot = SchedulingSnapshot(10, "cpu-test", 200, views, (warm, holder), total_dram_kv_tokens=40)
    state = MoriGlobalFactors(
        active={a: None, b: None},
        warm={warm: tokens},
        waiting={holder: None},
        prefix_lengths={"prefix": tokens // 2},
        queued_since={holder: 0},
    )
    factors = MoriFactors(state)
    for ref in (a, b, warm, holder):
        factors.set_program_factors(ref, MoriProgramFactors(tokens=tokens, prefix_group="prefix"))
    factors.for_program(a).future_credit = tokens
    return snapshot, factors, a, b, warm, holder


@pytest.mark.parametrize(("kind", "size", "count", "bound"), [("gemma", 16, 5, 7), ("qwen", 784, 3, 3)])
def test_layout_ledger_and_relief_in_physical_blocks(kind, size, count, bound):
    config, kv = native_configs(kind)
    layout = validate_hybrid_kv_layout(config, kv)
    assert layout.block_size == size and layout.full_groups == 1
    assert (layout.swa_window_blocks or layout.mamba_active_blocks) == (bound,) * count
    steady = 3 if kind == "gemma" else bound
    tokens = size * 12
    assert layout.hbm_working_set_blocks(tokens, decode_horizon=0) == 12 + count * bound
    assert layout.hbm_working_set_blocks(tokens) == 13 + count * bound
    assert layout.hbm_working_set_blocks(tokens, steady_swa=True) == 13 + count * steady
    assert layout.dram_resident_blocks(tokens) == 12 * (count + 1)
    assert layout.shared_prefix_blocks(tokens - 1) == 11

    snapshot, factors, a, b, warm, holder = ledger_inputs(tokens)
    snapshot = replace(snapshot, total_dram_kv_tokens=2 * layout.dram_resident_blocks(tokens))
    ledger = MoriLedger(snapshot, factors, layout)
    state = factors.global_factors
    factors.for_program(a).future_credit = ledger.required(a)
    ledger.update_shared_prefix(10)
    footprint = 14 + count * bound
    assert ledger.hbm_room == 200 - 2 * footprint
    assert ledger.dram_room == 12 * (count + 1)
    assert ledger.future_release == footprint
    assert list(ledger.release_prefixes((a, b), 10)) == [footprint, 2 * footprint]
    assert displacement_plan(ledger, (a,), holder)[0].placement is ProgramPlacement.ASYNC
    assert displacement_plan(ledger, (a, b), holder)[1].program == warm
    assert ledger.program_dram_blocks(warm) == 12 * (count + 1)
    state.first_step_tokens[holder] = 10**9
    assert age_holder(ledger, 5) is None
    assert ledger.backfill_room(holder, room=2) == 0
    state.first_step_tokens[holder] = footprint + 1
    assert age_holder(ledger, 5) == holder
    assert ledger.safety_required(holder) == footprint + 1
    assert protected_backfill_room(2, 7, (3, 4, 5), usable_hbm_blocks=200) == 0
    assert protected_backfill_room(4, 9, (3, 3, 4), usable_hbm_blocks=200) == 1


def test_hybrid_disjoint_chats_with_historical_prefix_samples_pay_full_physical_demand():
    config, kv = native_configs("gemma")
    layout = validate_hybrid_kv_layout(config, kv)
    tokens = 23 * layout.block_size
    first = _request("a", range(1, 24), tokens)
    second = _request("b", range(101, 124), tokens)
    assert set(first.block_hashes).isdisjoint(second.block_hashes)
    snapshot, factors, a, b, _, _ = ledger_inputs(tokens)
    snapshot = replace(snapshot, total_kv_tokens=95)
    state = factors.global_factors
    state.prefix_lengths["_empty_"] = 1024
    state.shared_tokens = 64
    for ref in (a, b):
        factors.for_program(ref).prefix_group = "_empty_"
    ledger = MoriLedger(snapshot, factors, layout)
    assert ledger.hbm_room == -25
    ledger.update_shared_prefix(10)
    assert state.shared_tokens == 0
    assert ledger.hbm_room == -25
    assert list(ledger.release_prefixes((a, b), 10)) == [60, 120]
    dense = MoriLedger(snapshot, factors)
    dense.update_shared_prefix(10)
    assert state.shared_tokens == 1024
    assert dense.hbm_room == 95 - 2 * (tokens + 100) + 1024
    assert ledger.hbm_room == -25


def test_swa_budget_tracks_acting_and_pending_native_teardown():
    config, kv = native_configs("gemma")
    config.max_in_flight_tokens = 16_384
    config.model_config.max_model_len = 65_536
    for index, group in enumerate(kv.kv_cache_groups[1:], 1):
        kv.kv_cache_groups[index] = replace(
            group, kv_cache_spec=replace(group.kv_cache_spec, sliding_window=1021, extra_retained_tokens=3)
        )
    layout = validate_hybrid_kv_layout(config, kv)
    assert layout.swa_window_blocks == (1089,) * 5
    assert layout.swa_steady_blocks == (65,) * 5
    assert layout.hbm_working_set_blocks(32_767) == 2048 + 5445
    assert layout.hbm_working_set_blocks(32_767, steady_swa=True) == 2048 + 325
    legacy = MoriHybridKVLayout(16, 1, layout.swa_window_blocks, ())
    assert legacy.hbm_working_set_blocks(32_767, steady_swa=True) == 2048 + 5445

    snapshot, factors, a, b, _, holder = ledger_inputs(32_767)
    state = factors.global_factors
    program = MoriHybridProgramFactors(tokens=32_767, future_credit=7494, native_teardown_pending=True)
    factors.set_program_factors(a, program)
    snapshot = replace(snapshot, total_kv_tokens=49_152)
    ledger = MoriLedger(snapshot, factors, layout)
    assert ledger.hbm_room == 49_152 - 2 * 7494
    assert ledger.required(a) == ledger.required(b) == ledger.required(holder) == 7494

    after_reporting = replace(
        snapshot,
        programs=tuple(
            replace(view, status=ProgramStatus.ACTING) if view.ref == a else view for view in snapshot.programs
        ),
    )
    settled = MoriLedger(after_reporting, factors, layout)
    assert settled.required(a) == 7494
    program.native_teardown_pending = False
    assert settled.required(a) == 2374
    assert settled.hbm_room - ledger.hbm_room == 5120
    assert list(settled.release_prefixes((a, b), 10)) == [2374, 2374 + 7494]
    assert settled.future_release == 2374

    state.first_step_tokens[holder] = 49_153
    assert age_holder(ledger, 5) is None
    assert ledger.backfill_room(holder, room=49_170) == 0
    state.first_step_tokens[holder] = 49_152
    assert age_holder(ledger, 5) == holder
    assert ledger.backfill_room(holder, room=49_170) == 18


def test_gemma_cell_b_long_prefills_wait_for_admission_swa_capacity():
    scheduler = native_scheduler(
        "gemma",
        cls=_LegacyHybridBridge,
        gpu_blocks=49_153,
        step_blocks=512,
        swa_window_blocks=64,
        model_blocks=8192,
    )
    try:
        admission = scheduler.program_admission
        runtime = admission.runtime
        layout = scheduler.kv_layout
        assert layout.swa_window_blocks == (1089,) * 5
        assert layout.swa_steady_blocks == (65,) * 5
        length = 111_984
        names = [f"long-{index}" for index in range(6)]
        for index, name in enumerate(names):
            request = program_child(name, name, name, length, hashes=range(index * 7000, index * 7000 + 6999))
            request.sampling_params.stop_token_ids = [7]
            scheduler.add_request(request)
        refs = [runtime.registry.current_ref(name) for name in names]
        ledger = MoriLedger(runtime._snapshot(), runtime.strategy_factors, layout)
        active = runtime.strategy_factors.global_factors.active
        assert list(active) == refs[:3]
        assert set(scheduler.requests) == set(names[:3])
        assert [ledger.required(ref) for ref in refs] == [12_446] * 6
        assert ledger.hbm_room == 49_152 - 3 * 12_446

        for _ in range(20):
            step = scheduler.schedule()
            req_ids = list(step.num_scheduled_tokens)
            completed = [req_id for req_id in req_ids if scheduler.requests[req_id].num_computed_tokens >= length]
            meta = step.kv_connector_metadata
            transfer = (
                KVConnectorOutput(kv_connector_worker_meta=SimpleCPUOffloadWorkerMetadata({meta.store_event: 1}))
                if meta.store_gpu_blocks
                else None
            )
            scheduler.update_from_output(
                step,
                ModelRunnerOutput(
                    req_ids,
                    {req_id: index for index, req_id in enumerate(req_ids)},
                    [[7] if req_id in completed else [] for req_id in req_ids],
                    kv_connector_output=transfer,
                ),
            )
            if completed:
                break
        assert completed == [names[0]]
        assert scheduler.hybrid_counters["allocation_failures"] == 0
        assert names[0] not in scheduler.requests
        admission.finish(names[0], length + 1, length, 0)

        settled = MoriLedger(runtime._snapshot(), runtime.strategy_factors, layout)
        assert settled.required(refs[0]) == 12_446 - 5120
        assert list(active) == refs[:4]
        assert set(scheduler.requests) == set(names[1:4])
        assert settled.hbm_room == 49_152 - 3 * 12_446 - 7326

        returning = program_child("returning", names[0], "returning", length, hashes=range(6999))
        scheduler.add_request(returning)
        repriced = MoriLedger(runtime._snapshot(), runtime.strategy_factors, layout)
        assert repriced.required(refs[0]) == 12_446
        assert runtime.registry.require(refs[0]).state is ProgramState.PAUSED
        assert "returning" not in scheduler.requests and repriced.hbm_room >= 0
    finally:
        scheduler.shutdown()


def test_program_prefill_quote_uses_admission_swa_and_only_credits_pinned_full_attention():
    scheduler = native_scheduler("gemma", cls=_LegacyHybridBridge)
    try:
        request = _request("long-prompt", (1, 2), 160)
        cache = scheduler.program_admission.cache
        assert cache.first_step_blocks(request) == 11 + 5 * 7
        assert scheduler._runway(request) == 11 + 5 * 7
        assert scheduler.hybrid_offload._conservative_continuation_blocks(request, 0, ()) == 11 + 5 * 7
        pool = scheduler.kv_cache_manager.block_pool
        for group in range(6):
            blocks = pool.get_new_blocks(2)
            for index, (key, block) in enumerate(zip(request.block_hashes, blocks, strict=True), 1):
                pool._insert_block_hash(make_block_hash_with_group_id(key, group), block, num_tokens=index * 16)
            if group:
                pool.free_blocks(blocks)
        assert cache.first_step_blocks(request) == 11 + 5 * 7 - 2
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize("overlay", ["gemma", "qwen"])
def test_hybrid_ignores_named_historical_prefix_credit_when_budgeting_and_releasing(overlay):
    config, kv = native_configs(overlay)
    layout = replace(validate_hybrid_kv_layout(config, kv), full_groups=2)
    size = layout.block_size
    snapshot, factors, a, b, _, _ = ledger_inputs()
    state = factors.global_factors
    c = ProgramRef("third", 0)
    snapshot = replace(snapshot, programs=(*snapshot.programs, replace(snapshot.program(a), ref=c)))
    state.active[c] = None
    factors.set_program_factors(c, MoriProgramFactors(prefix_group="prefix"))
    state.prefix_lengths["prefix"] = 64 * size
    for ref, pages in zip((a, b, c), (80, 70, 3), strict=True):
        factors.for_program(ref).tokens = pages * size

    ledger = MoriLedger(snapshot, factors, layout)
    demand = sum(ledger.required(ref) for ref in (a, b, c))
    state.shared_tokens = 51
    assert ledger.hbm_room == snapshot.total_kv_tokens - demand
    ledger.update_shared_prefix(10)
    assert state.shared_tokens == 0
    for order in permutations((a, b, c)):
        freed = 0
        expected = []
        for victim in order:
            freed += ledger.required(victim)
            expected.append(freed)
        assert list(ledger.release_prefixes(order, 10)) == expected
    factors.for_program(a).future_credit = ledger.required(a)
    assert ledger.future_release == ledger.required(a)
    del state.active[a]
    assert ledger.hbm_room == snapshot.total_kv_tokens - ledger.required(b) - ledger.required(c)


@pytest.mark.parametrize(
    "reason", ["tp", "dp", "pcp", "policy", "prefix", "spec", "dense", "hash", "mamba", "mtp", "full"]
)
def test_layout_rejects_unsupported_native_configs(reason):
    config, kv = native_configs("qwen")
    if reason in {"tp", "dp", "pcp"}:
        attr = {"tp": "tensor_parallel_size", "dp": "data_parallel_size", "pcp": "prefill_context_parallel_size"}[
            reason
        ]
        setattr(config.parallel_config, attr, 2)
    elif reason == "policy":
        config.scheduler_config.policy = "priority"
    elif reason == "prefix":
        config.cache_config.enable_prefix_caching = False
    elif reason == "spec":
        config.speculative_config = object()
    elif reason == "dense":
        kv = replace(kv, kv_cache_groups=kv.kv_cache_groups[:1])
    elif reason == "hash":
        config.cache_config.prefix_match_unit = 16
    elif reason in {"mamba", "mtp", "full"}:
        group = kv.kv_cache_groups[0 if reason == "full" else 1]
        update = {
            "mamba": {"mamba_cache_mode": "none"},
            "mtp": {"num_speculative_blocks": 1},
            "full": {"attention_chunk_size": 10},
        }
        kv.kv_cache_groups[0 if reason == "full" else 1] = replace(
            group, kv_cache_spec=replace(group.kv_cache_spec, **update[reason])
        )
    with pytest.raises(ValueError, match="MORI hybrid P0"):
        validate_hybrid_kv_layout(config, kv)


@pytest.mark.parametrize("value", [None, False, True, 1, "true"])
def test_profile_routes_only_explicit_hybrid_p0(value):
    settings = {"remote_parking_cap": 2} if value is True else {}
    if value is not None:
        settings["hybrid_p0"] = value
    args = Namespace(
        additional_config={"agentcache": {"mori": settings}},
        kv_transfer_config=KVTransferConfig(kv_connector="SimpleCPUOffloadConnector", kv_role="kv_both"),
    )
    if value is not None and type(value) is not bool:
        with pytest.raises(AgentInferServeError, match="must be a boolean"):
            configure_embedded(args)
        return
    profile = configure_embedded(args)
    path = "MoriHybrid" if value else "Mori"
    assert profile.async_scheduler_cls.endswith(f".{path}AsyncSchedulerBridge")
    assert profile.sync_scheduler_cls.endswith(f".{path}SyncSchedulerBridge")
    assert args.kv_transfer_config.kv_connector == f"{path}CPUOffloadConnector"
    assert args.kv_transfer_config.kv_connector_module_path.endswith(".hybrid" if value else ".connector")
    assert profile.agentcache_config.get("mori_hybrid_p0") is (True if value else None)
    assert profile.agentcache_config.get("mori_remote_parking_cap") == (2 if value else None)
    assert profile.agentcache_config["mori"]["aging_threshold_s"] is None


@pytest.mark.parametrize(
    "settings,expected",
    [({"aging_threshold_s": None}, None), ({"aging_threshold_s": 10}, 10), ({"policy": "mori"}, None)],
)
def test_hybrid_profile_requires_disabled_aging(settings, expected):
    args = Namespace(
        additional_config={"agentcache": {"mori": {"hybrid_p0": True, **settings}}},
        kv_transfer_config=KVTransferConfig(kv_connector="SimpleCPUOffloadConnector", kv_role="kv_both"),
    )
    if expected is not None:
        with pytest.raises(AgentInferServeError, match="aging_threshold_s=None"):
            configure_embedded(args)
    else:
        assert configure_embedded(args).agentcache_config["mori"]["aging_threshold_s"] is None


@pytest.mark.parametrize("threshold", [None, 60, 20, 0])
def test_hybrid_parked_order_preserves_returner_priority(threshold):
    now = 100.0
    state = MoriGlobalFactors()
    factors = MoriFactors(state)
    views = []
    for name, tier, waited, tokens in (
        ("warm-fresh", "warm", 2, 100),
        ("warm-aged", "warm", 21, 150),
        ("return-fresh", "returning", 3, 100),
        ("return-aged", "returning", 22, 150),
        ("urgent-a", "new", 40, 80),
        ("urgent-b", "new", 50, 900),
        ("aged-a", "new", 20, 400),
        ("aged-b", "new", 30, 750),
        ("fresh-large", "new", 5, 96),
        ("fresh-small", "new", None, 32),
    ):
        ref = ProgramRef(name, 0)
        views.append(ProgramView(ref, ProgramState.PAUSED, ProgramStatus.REASONING, ProgramTokenObservation(tokens)))
        factors.set_program_factors(ref, MoriProgramFactors(steps=1 if tier == "new" else 2, tokens=tokens))
        if tier == "warm":
            state.warm[ref] = tokens
        else:
            state.waiting[ref] = None
        if waited is not None:
            state.queued_since[ref] = now - waited
    snapshot = SchedulingSnapshot(now, "cpu-test", 500, tuple(views), tuple(view.ref for view in views))
    layout = MoriHybridKVLayout(16, 1, (), (2,))
    strategy = MoriStrategy(MoriConfig(policy="safe", aging_threshold_s=threshold))
    order = strategy._parked_order(MoriLedger(snapshot, factors, layout), now)
    legacy = [
        "warm-fresh",
        "warm-aged",
        "return-fresh",
        "return-aged",
        "fresh-small",
        "urgent-a",
        "fresh-large",
        "aged-a",
        "aged-b",
        "urgent-b",
    ]
    assert [ref.program_id for ref, _ in order] == legacy
    assert [ref.program_id for ref, _ in strategy._parked_order(MoriLedger(snapshot, factors), now)] == legacy


@pytest.mark.parametrize("settings", [{"remote_parking_cap": 1}, {"hybrid_p0": False, "remote_parking_cap": None}])
def test_dense_profile_rejects_remote_parking_cap(settings):
    args = Namespace(
        additional_config={"agentcache": {"mori": settings}},
        kv_transfer_config=KVTransferConfig(kv_connector="SimpleCPUOffloadConnector", kv_role="kv_both"),
    )
    with pytest.raises(AgentInferServeError, match="Unknown.*remote_parking_cap"):
        configure_embedded(args)


def test_dense_bridge_import_defers_hybrid_engine_loading():
    run(
        [
            executable,
            "-B",
            "-c",
            """
import sys
from vllm.utils.import_utils import resolve_obj_by_qualname
from agentinfer.agentcache.mori.runtime import bridge
module = "agentinfer.agentcache.mori.engine.hybrid"
assert bridge.MoriSyncSchedulerBridge
assert bridge.MoriAsyncSchedulerBridge
assert module not in sys.modules
hybrid = resolve_obj_by_qualname(f"{bridge.__name__}.MoriHybridAsyncSchedulerBridge")
assert module in sys.modules
assert hybrid is bridge.MoriHybridAsyncSchedulerBridge
assert issubclass(hybrid, sys.modules[module].MoriHybridAsyncScheduler)
""",
        ],
        check=True,
    )


@pytest.mark.parametrize("cls", [MoriHybridSyncSchedulerBridge, MoriHybridAsyncSchedulerBridge])
def test_hybrid_bridge_and_worker_use_native_pools_and_physical_capacities(cls):
    scheduler = native_scheduler("qwen", cls=cls, gpu_blocks=96, cpu_blocks=128, cap=2)
    cache = scheduler.program_admission.cache
    assert cache.observe_backend() == BackendObservation(True, 95, 127)
    assert scheduler.program_admission.config.kv_layout is scheduler.kv_layout
    assert type(scheduler.kv_cache_manager.block_pool) is BlockPool
    assert type(scheduler.hybrid_offload.cpu_block_pool) is BlockPool
    assert isinstance(scheduler.kv_cache_manager.coordinator, HybridKVCacheCoordinator)
    assert scheduler.hybrid_offload.remote_parking_cap == 2
    worker = MoriHybridCPUOffloadConnector(scheduler.vllm_config, KVConnectorRole.WORKER, scheduler.kv_cache_config)
    assert type(worker.worker_handler) is SimpleCPUOffloadWorker
    scheduler.shutdown()


def test_hybrid_worker_accepts_packed_uniform_type_cache_groups():
    config, kv = native_configs("qwen")
    packed = replace(
        kv,
        kv_cache_groups=[
            replace(
                group,
                kv_cache_spec=UniformTypeKVCacheSpecs(
                    block_size=group.kv_cache_spec.block_size,
                    kv_cache_specs=dict.fromkeys(group.layer_names, group.kv_cache_spec),
                ),
            )
            for group in kv.kv_cache_groups
        ],
    )
    worker = MoriHybridCPUOffloadConnector(config, KVConnectorRole.WORKER, packed)
    assert type(worker.worker_handler) is SimpleCPUOffloadWorker


def seed_cpu(scheduler, request):
    offload = scheduler.hybrid_offload
    pool = offload.cpu_block_pool
    size = scheduler.block_size
    for group in range(len(scheduler.kv_cache_config.kv_cache_groups)):
        for index, key in enumerate(request.block_hashes):
            block = pool.get_new_blocks(1)[0]
            pool._insert_block_hash(make_block_hash_with_group_id(key, group), block, num_tokens=(index + 1) * size)
            pool.free_blocks((block,))


def finish_transfer(scheduler, step, **kwargs):
    scheduler.update_from_output(step, ModelRunnerOutput([], {}, kv_connector_output=KVConnectorOutput(**kwargs)))


@pytest.mark.parametrize("kind", ["gemma", "qwen"])
def test_remote_cap_pins_only_one_and_ready_lane_released_on_compute(kind, monkeypatch):
    scheduler = native_scheduler(kind, cap=1)
    size = scheduler.block_size
    first = _request("first", (1, 2), 2 * size + 1)
    other = _request("other", (3, 4), 2 * size + 1)
    seed_cpu(scheduler, first)
    seed_cpu(scheduler, other)
    offload = scheduler.hybrid_offload
    scheduler.add_request(first)
    first_step = scheduler.schedule()
    assert first.status is RequestStatus.WAITING_FOR_REMOTE_KVS
    assert first_step.num_scheduled_tokens == {}
    assert offload.active_remote_lanes == {"first"}
    cpu_find = Mock(wraps=offload.cpu_coordinator.find_longest_cache_hit)
    monkeypatch.setattr(offload.cpu_coordinator, "find_longest_cache_hit", cpu_find)
    assert offload.get_num_new_matched_tokens(other, 0) == (0, False)
    cpu_find.assert_not_called()
    assert not offload._pending_cpu_hits
    finish_transfer(scheduler, first_step, finished_recving={"first"})
    assert offload.has_active_remote_lane("first") and offload.is_ack_ready("first")
    assert scheduler.schedule().num_scheduled_tokens["first"] > 0
    assert not offload.active_remote_lanes and not offload.is_ack_ready("first")


def test_default_four_remote_lanes_defer_large_hit_without_blocking_cold_work():
    scheduler = native_scheduler("qwen")
    try:
        offload = scheduler.hybrid_offload
        assert offload.remote_parking_cap == 4
        for index in range(5):
            request = _request(f"hit-{index}", (2 * index + 1, 2 * index + 2), 1569)
            seed_cpu(scheduler, request)
            scheduler.add_request(request)
        scheduler.add_request(_request("cold", (), 1))
        waiting = scheduler.waiting
        parked = scheduler.schedule()
        assert parked.num_scheduled_tokens == {"cold": 1}
        assert offload.active_remote_lanes == {f"hit-{index}" for index in range(4)}
        assert scheduler.waiting is waiting and [req.request_id for req in waiting] == ["hit-4"]
        assert scheduler._remote_defer_steps == {"hit-4": 1}
        assert scheduler.hybrid_counters["remote_hit_deferrals"] == 1
        scheduler.update_from_output(
            parked,
            ModelRunnerOutput(
                ["cold"], {"cold": 0}, [[7]], kv_connector_output=KVConnectorOutput(finished_recving={"hit-0"})
            ),
        )
        step = scheduler.schedule()
        assert step.num_scheduled_tokens == {"hit-0": 1}
        scheduler.update_from_output(step, ModelRunnerOutput(["hit-0"], {"hit-0": 0}, [[7]]))
        scheduler.schedule()
        assert "hit-4" in offload.active_remote_lanes
        assert "hit-4" not in scheduler._remote_defer_steps
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize("retry", [True, False], ids=["retry-after-headroom", "abort-while-deferred"])
def test_remote_hit_deferral_under_transient_physical_headroom_pressure(retry):
    scheduler = native_scheduler("qwen")
    try:
        offload = scheduler.hybrid_offload
        resident = _request("resident", (), 1, max_tokens=8)
        scheduler.add_request(resident)
        step = scheduler.schedule()
        scheduler.update_from_output(step, ModelRunnerOutput(["resident"], {"resident": 0}, [[7]]))
        request = _request("hit", (1, 2), 1569)
        seed_cpu(scheduler, request)
        pool = scheduler.kv_cache_manager.block_pool
        pinned = pool.get_new_blocks(pool.get_num_free_blocks() - scheduler._runway(request))
        groups, hit, _ = offload.cpu_coordinator.find_longest_cache_hit(request.block_hashes, 1568)
        assert hit == 1568 and offload._remote_lookup_allowed(request.request_id)
        assert not offload._remote_load_fits(request, 0, hit, groups)
        scheduler.add_request(request)
        step = scheduler.schedule()
        assert step.num_scheduled_tokens == {"resident": 1}
        assert list(scheduler.waiting) == [request] and scheduler._remote_defer_steps == {"hit": 1}
        assert not offload.active_remote_lanes and not offload._pending_cpu_hits
        pool.free_blocks(pinned)
        scheduler.update_from_output(step, ModelRunnerOutput(["resident"], {"resident": 0}, [[7]]))
        if retry:
            scheduler.schedule()
            assert offload.active_remote_lanes == {"hit"}
        else:
            assert scheduler.finish_requests("hit", RequestStatus.FINISHED_ABORTED) == [request]
        assert "hit" not in scheduler._remote_defer_steps
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize("selected_holder", [False, True], ids=["64-step-limit", "selected-holder"])
def test_busy_remote_lane_allows_cold_fallback_after_bound_or_for_selected_holder(selected_holder):
    scheduler = native_scheduler("qwen", cap=1)
    try:
        owner = _request("owner", (1, 2), 1569)
        request = _request("hit", (3, 4), 1569)
        for child in (owner, request):
            seed_cpu(scheduler, child)
        scheduler.add_request(owner)
        assert scheduler.schedule().num_scheduled_tokens == {}
        assert scheduler.hybrid_offload.active_remote_lanes == {"owner"}
        scheduler.add_request(request)
        if selected_holder:
            fake_admission(scheduler, ProgramRef("aged", 0), [request])
            expected_deferrals = 0
        else:
            assert MAX_REMOTE_DEFER_STEPS == 64
            scheduler._remote_defer_steps["hit"] = MAX_REMOTE_DEFER_STEPS - 1
            assert scheduler.schedule().num_scheduled_tokens == {}
            assert scheduler._remote_defer_steps["hit"] == MAX_REMOTE_DEFER_STEPS
            expected_deferrals = 1
        assert scheduler.schedule().num_scheduled_tokens["hit"] > 0
        assert "hit" not in scheduler._remote_defer_steps
        assert scheduler.hybrid_counters["remote_hit_deferrals"] == expected_deferrals
    finally:
        scheduler.shutdown()


def test_idle_remote_hit_can_fall_back_without_deferring(monkeypatch):
    scheduler = native_scheduler("qwen")
    try:
        request = _request("hit", (1, 2), 1569)
        seed_cpu(scheduler, request)
        monkeypatch.setattr(scheduler.hybrid_offload, "_remote_load_fits", lambda *_: False)
        scheduler.add_request(request)
        assert scheduler.schedule().num_scheduled_tokens == {"hit": 1568}
        assert not scheduler._remote_defer_steps and not scheduler.hybrid_counters["remote_hit_deferrals"]
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize("cap", [1, 2])
def test_parked_remote_lane_owns_last_active_sequence_slot(cap):
    scheduler = native_scheduler(cap=cap)
    scheduler.max_num_active_reqs = 1
    owner = _request("owner", (1, 2), 33)
    competitor = _request("competitor", (3, 4), 33)
    seed_cpu(scheduler, owner)
    if cap == 2:
        seed_cpu(scheduler, competitor)
    scheduler.add_request(owner)
    scheduler.add_request(competitor)
    parked = scheduler.schedule()
    assert parked.num_scheduled_tokens == {} and not scheduler.running
    assert scheduler.hybrid_offload.active_remote_lanes == {"owner"}
    assert list(scheduler.waiting) == [competitor]
    finish_transfer(scheduler, parked, finished_recving={"owner"})
    assert scheduler.schedule().num_scheduled_tokens == {"owner": 1}


def test_remote_parking_reserves_full_promotion_tail_and_watermark():
    scheduler = native_scheduler(step_blocks=1)
    resident = _request("resident", (), 8)
    scheduler.add_request(resident)
    assert scheduler.schedule().num_scheduled_tokens == {"resident": 8}
    request = _request("candidate", (1, 2, 3, 4), 65)
    seed_cpu(scheduler, _request("prefix", (1, 2), 33))
    cache = scheduler.kv_cache_manager
    assert scheduler.scheduler_reserve_full_isl
    cache.watermark_blocks = 4
    pool = cache.block_pool
    initial_runway = scheduler._runway(request)
    busy = pool.get_new_blocks(pool.get_num_free_blocks() - initial_runway - 1)
    offload = scheduler.hybrid_offload
    assert offload.get_num_new_matched_tokens(request, 0) == (0, False)
    assert not offload._pending_cpu_hits
    pool.free_blocks(busy[:4])
    scheduler.add_request(request)
    parked = scheduler.schedule()
    assert not parked.num_scheduled_tokens and offload.active_remote_lanes == {"candidate"}
    finish_transfer(scheduler, parked, finished_recving={"candidate"})
    assert scheduler.schedule().num_scheduled_tokens == {"candidate": 16}
    pool.free_blocks(busy[4:])


def test_runway_rejection_frees_temporary_cpu_pins(monkeypatch):
    scheduler = native_scheduler()
    offload = scheduler.hybrid_offload
    request = _request("candidate", (1, 2), 33)
    seed_cpu(scheduler, request)
    destination, hits, _ = offload.cpu_coordinator.find_longest_cache_hit(request.block_hashes, 32)
    assert hits == 32
    pool = scheduler.kv_cache_manager.block_pool
    allocated = pool.get_new_blocks(pool.get_num_free_blocks() - sum(not b.is_null for g in destination for b in g))
    release = Mock(wraps=offload._free_pending_cpu_hit)
    monkeypatch.setattr(offload, "_free_pending_cpu_hit", release)
    assert offload.get_num_new_matched_tokens(request, 0) == (0, False)
    release.assert_called_once()
    assert all(block.ref_cnt == 0 for group in destination for block in group if not block.is_null)
    assert not offload.active_remote_lanes and not offload._pending_cpu_hits
    pool.free_blocks(allocated)


def test_full_sequence_guard_preserves_an_accepted_lanes_runway(monkeypatch):
    monkeypatch.setenv("AGENTINFER_MORI_HYBRID_TRACE", "1")
    scheduler = native_scheduler(step_blocks=1)
    owner = _request("owner", (1, 2), 33)
    seed_cpu(scheduler, owner)
    scheduler.add_request(owner)
    assert scheduler.schedule().num_scheduled_tokens == {}
    assert scheduler._runway(owner) == 6

    pool = scheduler.kv_cache_manager.block_pool
    busy = pool.get_new_blocks(pool.get_num_free_blocks() - 15)
    cold = _request("cold", (30,), 25)
    scheduler.add_request(cold)
    # The next 6-block chunk fits alongside the parked lane's 7-block
    # runway. The full 12-block sequence would consume that runway.
    assert scheduler.schedule().num_scheduled_tokens == {}
    assert list(scheduler.waiting) == [cold]
    assert {
        "request_id": "cold",
        "phase": "full_sequence",
        "demand": 19,
        "free": 15,
        "reserved": 7,
        "active_remote_lanes": 1,
    }.items() <= scheduler.hybrid_trace[-1].items()
    assert scheduler.hybrid_counters["preemptions"] == 0
    pool.free_blocks(busy)


def test_rejected_native_allocation_discards_pending_hit_and_preserves_queue(monkeypatch):
    scheduler = native_scheduler("qwen")
    request = _request("parked", (1, 2), 1569)
    seed_cpu(scheduler, request)
    scheduler.add_request(request)
    cache = scheduler.kv_cache_manager
    fail = Mock(return_value=None)
    monkeypatch.setattr(cache, "allocate_slots", fail)
    waiting, holding = scheduler.waiting, scheduler.kv_holding_waiting
    assert scheduler.schedule().num_scheduled_tokens == {}
    assert scheduler.waiting is waiting and scheduler.kv_holding_waiting is holding
    assert list(waiting) == [request] and not holding
    assert cache.allocate_slots is fail
    assert not scheduler.hybrid_offload.active_remote_lanes and not scheduler.hybrid_offload._pending_cpu_hits


@pytest.mark.parametrize("event", ["cancel", "failed", "invalid", "finish", "fail_policy"])
def test_remote_lane_cleanup_on_cancel_invalid_and_finish(event):
    scheduler = native_scheduler("qwen", failure_policy="fail" if event == "fail_policy" else "recompute")
    request = _request("parked", (1, 2), 1569)
    seed_cpu(scheduler, request)
    scheduler.add_request(request)
    step = scheduler.schedule()
    offload = scheduler.hybrid_offload
    assert offload.has_active_remote_lane("parked")
    if event == "cancel":
        assert scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED) == [request]
        assert "parked" in offload._reqs_to_load
        finish_transfer(scheduler, step, finished_recving={"parked"})
        assert "parked" not in scheduler.requests
    elif event in ("failed", "fail_policy"):
        finish_transfer(scheduler, step, failed_recving={"parked"}, finished_recving={"parked"})
    elif event == "invalid":
        block = offload._reqs_to_load["parked"].transfer_meta.gpu_block_ids[0]
        finish_transfer(scheduler, step, invalid_block_ids={block}, finished_recving={"parked"})
    else:
        finish_transfer(scheduler, step, finished_recving={"parked"})
        offload.request_finished_all_groups(request, scheduler.kv_cache_manager.get_block_ids("parked"))
    assert not offload._reqs_to_load and not offload.active_remote_lanes and not offload.is_ack_ready("parked")
    if event in ("failed", "invalid"):
        assert scheduler.schedule().num_scheduled_tokens["parked"] > 0
    elif event == "fail_policy":
        assert request.status is RequestStatus.FINISHED_ERROR and "parked" not in scheduler.requests


def test_early_invalid_blocks_keep_both_dma_pins_until_real_ack():
    scheduler = native_scheduler("qwen")
    request = _request("parked", (1, 2), 1569)
    seed_cpu(scheduler, request)
    scheduler.add_request(request)
    first = scheduler.schedule()
    offload = scheduler.hybrid_offload
    load = offload._reqs_to_load["parked"]
    transfer = load.transfer_meta
    gpu = [scheduler.kv_cache_manager.block_pool.blocks[bid] for bid in transfer.gpu_block_ids]
    cpu = [offload.cpu_block_pool.blocks[bid] for bid in transfer.cpu_block_ids]
    before = [block.ref_cnt for block in (*gpu, *cpu)]
    finish_transfer(scheduler, first, invalid_block_ids={gpu[0].block_id})
    assert [block.ref_cnt for block in (*gpu, *cpu)] == before
    assert offload._reqs_to_load["parked"] is load and offload.active_remote_lanes == {"parked"}
    assert not offload.is_ack_ready("parked") and not scheduler.finished_recving_kv_req_ids
    empty = scheduler.schedule()
    assert empty.num_scheduled_tokens == {} and request.status is RequestStatus.WAITING_FOR_REMOTE_KVS
    finish_transfer(scheduler, empty, finished_recving={"parked"})
    assert [block.ref_cnt for block in (*gpu, *cpu)] == [count - 1 for count in before]
    assert not offload._reqs_to_load and not offload.active_remote_lanes
    assert scheduler.schedule().num_scheduled_tokens["parked"] > 0


@pytest.mark.parametrize("failure", ["invalid_before_reset", "invalid_after_reset", "failed_with_ack_after_reset"])
def test_failed_h2d_across_reset_recomputes_the_abandoned_prefix(failure):
    scheduler = native_scheduler("qwen")
    request = _request("parked", (1, 2), 1569)
    seed_cpu(scheduler, request)
    scheduler.add_request(request)
    first = scheduler.schedule()
    offload = scheduler.hybrid_offload
    load = offload._reqs_to_load["parked"]
    transfer = load.transfer_meta
    gpu = [scheduler.kv_cache_manager.block_pool.blocks[bid] for bid in transfer.gpu_block_ids]
    cpu = [offload.cpu_block_pool.blocks[bid] for bid in transfer.cpu_block_ids]
    before = [block.ref_cnt for block in (*gpu, *cpu)]
    if failure == "invalid_before_reset":
        finish_transfer(scheduler, first, invalid_block_ids={gpu[0].block_id})
    assert scheduler.reset_connector_cache() is False
    assert not offload._reqs_to_load and offload._abandoned_reqs_to_load["parked"] is load
    if failure == "invalid_after_reset":
        finish_transfer(scheduler, first, invalid_block_ids={gpu[0].block_id})
    assert [block.ref_cnt for block in (*gpu, *cpu)] == before
    assert offload.active_remote_lanes == {"parked"} and not offload.is_ack_ready("parked")
    empty = scheduler.schedule()
    assert empty.num_scheduled_tokens == {} and request.num_computed_tokens == 1568

    failed = {"parked"} if failure == "failed_with_ack_after_reset" else set()
    finish_transfer(scheduler, empty, finished_recving={"parked"}, failed_recving=failed)
    assert not offload._abandoned_reqs_to_load and not offload.active_remote_lanes
    assert [block.ref_cnt for block in (*gpu, *cpu)] == [count - 1 for count in before]
    assert request.num_computed_tokens == 0
    assert scheduler.schedule().num_scheduled_tokens == {"parked": 1568}


def fake_admission(scheduler, holder, children, *, reserve=None, drain=()):
    reserve = scheduler._runway(children[0]) if reserve is None else reserve
    state = SimpleNamespace(holder=holder, commits=[])
    admission = Mock()
    admission.safe_reservation.side_effect = lambda: (state.holder, reserve)
    admission.holder_child_ids.return_value = frozenset(request.request_id for request in children)
    admission.safe_drain_prerequisite.side_effect = lambda ref: ref in drain
    admission.holder_queued_since.return_value = None

    def commit(ref):
        state.commits.append(ref)
        state.holder = None

    admission.native_first_step.side_effect = commit
    scheduler.program_admission = admission
    return state


@pytest.mark.parametrize("holder_in_holding", [False, True])
def test_holder_precedes_both_native_queue_heads(holder_in_holding):
    scheduler = native_scheduler()
    waiting_head, holding_head, holder = (_request(name, (), 9) for name in ("waiting", "holding", "holder"))
    waiting, holding = scheduler.waiting, scheduler.kv_holding_waiting
    scheduler.add_request(waiting_head)
    scheduler.add_request(holding_head)
    waiting.remove_request(holding_head)
    holding.add_request(holding_head)
    scheduler.add_request(holder)
    if holder_in_holding:
        waiting.remove_request(holder)
        holding.add_request(holder)
    ref = ProgramRef("holder", 0)
    state = fake_admission(scheduler, ref, [holder])
    assert scheduler.schedule().num_scheduled_tokens == {"holder": 9}
    assert state.commits == [ref]
    assert scheduler.waiting is waiting and scheduler.kv_holding_waiting is holding
    assert list(waiting) == [waiting_head] and list(holding) == [holding_head]


def test_blocked_holder_allows_ack_ready_lane_and_drain_prerequisite():
    scheduler = native_scheduler(gpu_blocks=44)
    owner = _request("owner", (1, 2), 33)
    seed_cpu(scheduler, owner)
    scheduler.add_request(owner)
    remote_step = scheduler.schedule()
    finish_transfer(scheduler, remote_step, finished_recving={"owner"})
    holder = _request("large", (), 512)
    unrelated = _request("unrelated", (), 7)
    drain = _request("drain", (), 7)
    drain_ref = drain._mori_program_ref = ProgramRef("drain", 0)
    for request in (unrelated, holder, drain):
        scheduler.add_request(request)
    state = fake_admission(scheduler, ProgramRef("large", 0), [holder], drain=(drain_ref,))
    assert scheduler.schedule().num_scheduled_tokens == {"owner": 1, "drain": 7}
    assert not state.commits
    assert list(scheduler.waiting) == [unrelated, holder]


def test_holder_that_cannot_fit_beside_lane_does_not_block_the_ack():
    scheduler = native_scheduler(step_blocks=1)
    owner = _request("owner", (1, 2), 33)
    seed_cpu(scheduler, owner)
    scheduler.add_request(owner)
    step = scheduler.schedule()
    finish_transfer(scheduler, step, finished_recving={"owner"})
    holder = _request("holder", (30,), 25)
    scheduler.add_request(holder)
    pool = scheduler.kv_cache_manager.block_pool
    busy = pool.get_new_blocks(pool.get_num_free_blocks() - 15)
    state = fake_admission(scheduler, ProgramRef("holder", 0), [holder])
    assert scheduler.schedule().num_scheduled_tokens == {"owner": 1}
    assert not state.commits and list(scheduler.waiting) == [holder]
    pool.free_blocks(busy)


def test_ack_ready_lane_precedes_a_capacity_blocked_streaming_session_without_holder():
    scheduler = native_scheduler(step_blocks=1)
    session = _request("session", (), 8)
    session.resumable = True
    scheduler.add_request(session)
    first = scheduler.schedule()
    scheduler.update_from_output(first, ModelRunnerOutput(["session"], {"session": 0}, [[7]]))
    assert session.status is RequestStatus.WAITING_FOR_STREAMING_REQ

    owner = _request("owner", (1, 2), 33)
    seed_cpu(scheduler, owner)
    scheduler.add_request(owner)
    parked = scheduler.schedule()
    assert owner.status is RequestStatus.WAITING_FOR_REMOTE_KVS
    finish_transfer(scheduler, parked, finished_recving={"owner"})
    update = _request("session", (), 64)
    update.resumable = True
    scheduler.add_request(update)
    holding = scheduler.kv_holding_waiting
    assert list(holding) == [session, owner] and session.status is RequestStatus.WAITING
    assert scheduler._holder_snapshot() is None
    pool = scheduler.kv_cache_manager.block_pool
    busy = pool.get_new_blocks(pool.get_num_free_blocks() - 7)
    assert scheduler.schedule().num_scheduled_tokens == {"owner": 1}
    assert scheduler.kv_holding_waiting is holding and list(holding) == [session]
    assert not scheduler.hybrid_offload.active_remote_lanes
    pool.free_blocks(busy)


@pytest.mark.parametrize("with_holder", [False, True])
def test_runnable_ack_lane_skips_older_unchunked_lane_over_step_budget(with_holder):
    scheduler = native_scheduler(step_blocks=2, cap=2)
    scheduler.scheduler_config.enable_chunked_prefill = False
    older = _request("older", (1, 2, 3), 49)
    newer = _request("newer", (11, 12), 33)
    seed_cpu(scheduler, _request("older-prefix", (1, 2), 33))
    seed_cpu(scheduler, newer)
    scheduler.add_request(older)
    scheduler.add_request(newer)
    parked = scheduler.schedule()
    assert parked.num_scheduled_tokens == {}
    assert list(scheduler.kv_holding_waiting) == [older, newer]
    assert (older.num_tokens - older.num_computed_tokens, newer.num_tokens - newer.num_computed_tokens) == (17, 1)
    finish_transfer(scheduler, parked, finished_recving={"older", "newer"})
    scheduler.max_num_scheduled_tokens = 16
    assert scheduler.hybrid_offload.active_remote_lanes == {"older", "newer"}
    if with_holder:
        holder = _request("holder", (), 1600)
        scheduler.add_request(holder)
        state = fake_admission(scheduler, ProgramRef("holder", 0), [holder])
    assert scheduler.schedule().num_scheduled_tokens == {"newer": 1}
    assert list(scheduler.kv_holding_waiting) == [older]
    assert older.status is RequestStatus.WAITING_FOR_REMOTE_KVS
    assert scheduler.hybrid_offload.is_ack_ready("older")
    assert scheduler.hybrid_offload.active_remote_lanes == {"older"}
    if with_holder:
        assert not state.commits


@pytest.fixture
def stalled_ack_lane():
    scheduler = native_scheduler(step_blocks=2, cap=1)
    scheduler.scheduler_config.enable_chunked_prefill = False
    scheduler.scheduler_config.long_prefill_token_threshold = 0
    older = _request("older", (1, 2, 3), 49)
    seed_cpu(scheduler, _request("older-prefix", (1, 2), 33))
    scheduler.add_request(older)
    parked = scheduler.schedule()
    assert parked.num_scheduled_tokens == {} and older.status is RequestStatus.WAITING_FOR_REMOTE_KVS
    finish_transfer(scheduler, parked, finished_recving={"older"})
    # The restore was legal when parked. Reproduce the smaller promotion
    # budget with its real native GPU blocks and ACK still present.
    scheduler.max_num_scheduled_tokens = 16
    assert older.num_tokens - older.num_computed_tokens == 17
    assert scheduler.hybrid_offload.is_ack_ready("older")
    return scheduler, older


def test_stalled_ack_lane_leaves_cap_one_available_for_a_younger_restore(stalled_ack_lane):
    scheduler, older = stalled_ack_lane
    newer = _request("newer", (11, 12), 33)
    seed_cpu(scheduler, newer)
    scheduler.add_request(newer)
    offload = scheduler.hybrid_offload
    older_blocks = scheduler.kv_cache_manager.get_block_ids("older")
    parked = scheduler.schedule()
    assert parked.num_scheduled_tokens == {} and newer.status is RequestStatus.WAITING_FOR_REMOTE_KVS
    assert offload.active_remote_lanes == {"older", "newer"}
    assert offload.reserving_remote_lanes() == {"newer"}
    finish_transfer(scheduler, parked, finished_recving={"newer"})
    assert scheduler.schedule().num_scheduled_tokens == {"newer": 1}
    assert offload.active_remote_lanes == {"older"} and older.status is RequestStatus.WAITING_FOR_REMOTE_KVS
    assert scheduler.kv_cache_manager.get_block_ids("older") == older_blocks


def test_stalled_ack_lane_leaves_last_sequence_slot_available_for_cold_request(stalled_ack_lane):
    scheduler, older = stalled_ack_lane
    scheduler.max_num_active_reqs = 1
    cold = _request("cold", (), 1)
    scheduler.add_request(cold)
    older_blocks = scheduler.kv_cache_manager.get_block_ids("older")
    assert scheduler.schedule().num_scheduled_tokens == {"cold": 1}
    assert scheduler.hybrid_offload.active_remote_lanes == {"older"}
    assert older.status is RequestStatus.WAITING_FOR_REMOTE_KVS
    assert scheduler.kv_cache_manager.get_block_ids("older") == older_blocks

    scheduler.finish_requests("cold", RequestStatus.FINISHED_ABORTED)
    scheduler.max_num_scheduled_tokens = 32
    assert scheduler.schedule().num_scheduled_tokens == {"older": 17}
    assert not scheduler.hybrid_offload.active_remote_lanes


def test_unfinishable_post_load_tail_is_rejected_before_parking():
    scheduler = native_scheduler(step_blocks=1, cap=1)
    scheduler.scheduler_config.enable_chunked_prefill = False
    scheduler.scheduler_config.long_prefill_token_threshold = 0
    oversized = _request("oversized", (1, 2, 3), 49)
    seed_cpu(scheduler, _request("prefix", (1, 2), 33))
    offload = scheduler.hybrid_offload
    free_cpu = offload.cpu_block_pool.get_num_free_blocks()
    assert offload.get_num_new_matched_tokens(oversized, 0) == (0, False)
    assert offload.cpu_block_pool.get_num_free_blocks() == free_cpu
    scheduler.add_request(oversized)
    scheduler.add_request(_request("cold", (), 1))
    assert scheduler.schedule().num_scheduled_tokens == {"cold": 1}
    assert oversized.status is RequestStatus.WAITING and not offload.active_remote_lanes


def test_ack_lane_is_rechecked_against_budget_spent_earlier_in_the_same_step():
    scheduler = native_scheduler(step_blocks=1, cap=3)
    scheduler.scheduler_config.enable_chunked_prefill = False
    for name, ids, tokens in (("first", (1, 2), 33), ("longer", (3, 4), 48), ("last", (5, 6), 33)):
        request = _request(name, ids, tokens)
        seed_cpu(scheduler, request)
        scheduler.add_request(request)
    parked = scheduler.schedule()
    assert parked.num_scheduled_tokens == {}
    finish_transfer(scheduler, parked, finished_recving={"first", "longer", "last"})
    assert scheduler.schedule().num_scheduled_tokens == {"first": 1, "last": 1}
    assert scheduler.hybrid_offload.active_remote_lanes == {"longer"}


@pytest.mark.parametrize("blocked_by", ["physical_capacity", "same_step_mamba_hit"])
def test_blocked_holder_allows_a_real_streaming_session_to_resume(blocked_by):
    scheduler = native_scheduler("qwen")
    size = scheduler.block_size
    session = _request("session", (), 8)
    session.resumable = True
    scheduler.add_request(session)
    first = scheduler.schedule()
    scheduler.update_from_output(first, ModelRunnerOutput(["session"], {"session": 0}, [[7]]))
    assert session.status is RequestStatus.WAITING_FOR_STREAMING_REQ

    if blocked_by == "same_step_mamba_hit":
        producer = _request("producer", (41, 42, 43, 44), 4 * size)
        scheduler.add_request(producer)
        first = scheduler.schedule()
        assert first.num_scheduled_tokens == {"producer": 2 * size}
        scheduler.update_from_output(first, ModelRunnerOutput(["producer"], {"producer": 0}, [[]]))
        holder = _request("holder", (41, 42, 43), 3 * size + 1)
    else:
        holder = _request("holder", (), 100 * size)

    update = _request("session", (), 3)
    update.resumable = True
    scheduler.add_request(update)
    assert session in scheduler.kv_holding_waiting and session.status is RequestStatus.WAITING
    unrelated = _request("unrelated", (), 5)
    scheduler.add_request(unrelated)
    scheduler.add_request(holder)
    state = fake_admission(scheduler, ProgramRef("holder", 0), [holder])
    step = scheduler.schedule()
    assert step.num_scheduled_tokens["session"] == 3
    assert "holder" not in step.num_scheduled_tokens and "unrelated" not in step.num_scheduled_tokens
    assert not state.commits and scheduler.hybrid_counters["allocation_failures"] == 0
    if blocked_by == "same_step_mamba_hit":
        assert step.num_scheduled_tokens["producer"] == size
        manager = scheduler.kv_cache_manager.coordinator.single_type_managers[1]
        assert make_block_hash_with_group_id(holder.block_hashes[-1], 1) in manager.cached_blocks_this_step


def test_holder_with_failed_grammar_reaches_native_error_cleanup():
    scheduler = native_scheduler(gpu_blocks=12)
    holder = _request("holder", (), 64)
    holder.status = RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
    holder.structured_output_request = SimpleNamespace(grammar=ValueError("grammar failed"))
    scheduler.add_request(holder)
    state = fake_admission(scheduler, ProgramRef("holder", 0), [holder])
    step = scheduler.schedule()
    assert step.num_scheduled_tokens == {} and not state.commits
    scheduler.update_from_output(step, ModelRunnerOutput([], {}))
    assert holder.status is RequestStatus.FINISHED_ERROR


def test_running_mamba_prefill_leaves_aligned_holder_quantum_and_no_synthetic_preemption():
    scheduler = native_scheduler("qwen")
    size = scheduler.block_size
    resident = _request("resident", range(1, 7), size * 6)
    scheduler.add_request(resident)
    first = scheduler.schedule()
    assert first.num_scheduled_tokens == {"resident": 2 * size}
    scheduler.update_from_output(first, ModelRunnerOutput(["resident"], {"resident": 0}, [[]]))
    holder = _request("holder", range(11, 14), size * 3)
    scheduler.add_request(holder)
    ref = ProgramRef("aged", 0)
    state = fake_admission(scheduler, ref, [holder])
    step = scheduler.schedule()
    assert step.num_scheduled_tokens == {"resident": size, "holder": size}
    assert not step.preempted_req_ids and scheduler.hybrid_counters["allocation_failures"] == 0
    assert type(scheduler.kv_cache_manager.block_pool) is BlockPool
    assert state.commits == [ref]


def test_zero_token_h2d_keeps_holder_until_positive_compute():
    scheduler = native_scheduler("qwen")
    holder = _request("holder", (1, 2), 1569)
    seed_cpu(scheduler, holder)
    scheduler.add_request(holder)
    ref = ProgramRef("p", 1)
    state = fake_admission(scheduler, ref, [holder])
    first = scheduler.schedule()
    assert not first.num_scheduled_tokens and holder.status is RequestStatus.WAITING_FOR_REMOTE_KVS
    assert state.commits == [] and state.holder == ref
    finish_transfer(scheduler, first, finished_recving={"holder"})
    scheduler.program_admission.on_native_requests_finished.assert_called_with([])
    assert state.commits == []
    assert scheduler.schedule().num_scheduled_tokens == {"holder": 1}
    assert state.commits == [ref]
    assert not scheduler.hybrid_offload.active_remote_lanes
    scheduler.schedule()
    assert state.commits == [ref]


def test_unchunked_holder_uses_a_read_only_cpu_hit_to_budget_its_short_tail():
    scheduler = native_scheduler(step_blocks=1)
    scheduler.scheduler_config.enable_chunked_prefill = False
    holder = _request("holder", (1, 2), 33)
    seed_cpu(scheduler, holder)
    scheduler.add_request(holder)
    ref = ProgramRef("aged", 0)
    state = fake_admission(scheduler, ref, [holder])
    offload = scheduler.hybrid_offload
    cpu_free = offload.cpu_block_pool.get_num_free_blocks()
    assert scheduler._holder_quantum(holder, 16) == 1
    assert not offload._pending_cpu_hits and offload.cpu_block_pool.get_num_free_blocks() == cpu_free

    parked = scheduler.schedule()
    assert parked.num_scheduled_tokens == {} and holder.status is RequestStatus.WAITING_FOR_REMOTE_KVS
    assert state.commits == []
    finish_transfer(scheduler, parked, finished_recving={"holder"})
    assert scheduler.schedule().num_scheduled_tokens == {"holder": 1}
    assert state.commits == [ref]


def test_unchunked_cpu_hit_holder_applies_native_long_prefill_cap_before_budget_check():
    scheduler = native_scheduler(step_blocks=1)
    scheduler.scheduler_config.enable_chunked_prefill = False
    scheduler.scheduler_config.long_prefill_token_threshold = 8
    holder = _request("holder", (1, 2, 3), 49)
    seed_cpu(scheduler, _request("prefix", (1, 2), 33))
    other = _request("other", (), 1)
    other.status = RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
    scheduler.add_request(other)
    scheduler.add_request(holder)
    ref = ProgramRef("holder", 0)
    state = fake_admission(scheduler, ref, [holder])

    assert scheduler._holder_quantum(holder, 16) == 8
    parked = scheduler.schedule()
    assert parked.num_scheduled_tokens == {} and not state.commits
    assert holder.status is RequestStatus.WAITING_FOR_REMOTE_KVS and holder.num_computed_tokens == 32
    finish_transfer(scheduler, parked, finished_recving={"holder"})
    assert [scheduler.schedule().num_scheduled_tokens for _ in range(3)] == [
        {"holder": 8},
        {"holder": 8},
        {"holder": 1},
    ]
    assert state.commits == [ref]


def program_child(name, program, attempt, length, *, hashes=None):
    request = _request(name, range(100, 100 + length // 784) if hashes is None else hashes, length)
    request.sampling_params.extra_args = {
        PROGRAM_ARG: program,
        ATTEMPT_ARG: attempt,
        PREFIX_ARG: "test-prefix",
        CONTEXT_CHARS_ARG: 0,
    }
    return request


@pytest.fixture
def holder_peer_scheduler(request):
    blocks = getattr(request, "param", 96)
    gpu_blocks, cpu_blocks = (blocks, 128) if isinstance(blocks, int) else blocks
    config, kv = native_configs("gemma", gpu_blocks=gpu_blocks, cpu_blocks=cpu_blocks, step_blocks=1, cap=1)
    config.additional_config["agentcache"]["mori"]["aging_threshold_s"] = 0
    config.scheduler_config.enable_chunked_prefill = False
    config.scheduler_config.long_prefill_token_threshold = 8
    config.scheduler_config.max_num_active_seqs = 1
    grammar = SimpleNamespace(accept_tokens=lambda *_: True)
    scheduler = _LegacyHybridBridge(config, kv, grammar, 16)
    yield scheduler
    scheduler.shutdown()


def park_lone_holder(scheduler, *, prompt_tokens=49):
    peer = _request("native-peer", (), 1)
    peer.status = RequestStatus.WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR
    scheduler.add_request(peer)
    holder = program_child("holder", "a", "a1", prompt_tokens, hashes=(1, 2, 3))
    seed_cpu(scheduler, _request("prefix", (1, 2), 33))
    scheduler.add_request(holder)
    admission = scheduler.program_admission
    ref = holder._mori_program_ref
    assert admission.safe_reservation()[0] == ref
    parked = scheduler.schedule()
    assert parked.num_scheduled_tokens == {}
    assert holder.status is RequestStatus.WAITING_FOR_REMOTE_KVS and holder.num_computed_tokens == 32
    scheduler.finish_requests(peer.request_id, RequestStatus.FINISHED_ABORTED)
    assert scheduler.get_request_counts() == (0, 1)
    return ref, parked


def native_finish_program_turn(scheduler, program, *, cpu_hit=False):
    request = program_child(
        f"{program}-previous", program, f"{program}0", 33 if cpu_hit else 1, hashes=(21, 22) if cpu_hit else ()
    )
    request.sampling_params.stop_token_ids = [7]
    if cpu_hit:
        seed_cpu(scheduler, request)
    scheduler.add_request(request)
    if cpu_hit:
        parked = scheduler.schedule()
        assert not parked.num_scheduled_tokens and request.status is RequestStatus.WAITING_FOR_REMOTE_KVS
        finish_transfer(scheduler, parked, finished_recving={request.request_id})
    step = scheduler.schedule()
    assert step.num_scheduled_tokens == {request.request_id: 1}
    scheduler.update_from_output(step, ModelRunnerOutput([request.request_id], {request.request_id: 0}, [[7]]))
    assert request.status is RequestStatus.FINISHED_STOPPED
    assert request.request_id not in scheduler.requests
    return request._mori_program_ref


def warm_holder_peer(scheduler):
    admission = scheduler.program_admission
    ref = native_finish_program_turn(scheduler, "b")
    admission.finish("b0", 2, 1, 0)
    assert (
        admission.runtime.transition_controller()
        .apply(TransitionRequest(TransitionKind.PAUSE, ref, "test_warm_peer", placement=ProgramPlacement.ASYNC))
        .applied
    )
    admission.tick()
    assert ref in admission.runtime.strategy_factors.global_factors.warm


@pytest.mark.parametrize("warm", [False, True])
def test_dispatched_holder_gets_one_peer_to_restore_native_prefill_cap(holder_peer_scheduler, warm):
    scheduler = holder_peer_scheduler
    admission = scheduler.program_admission
    state = admission.runtime.strategy_factors.global_factors
    if warm:
        warm_holder_peer(scheduler)

    holder, parked = park_lone_holder(scheduler)
    finish_transfer(scheduler, parked, finished_recving={"holder"})
    assert scheduler.hybrid_offload.active_remote_lanes == {"holder"}
    for _ in range(2):
        assert scheduler.schedule().num_scheduled_tokens == {}
        assert admission.safe_reservation()[0] == holder

    peer = program_child("peer", "b", "b1", 33 if warm else 1, hashes=(11, 12) if warm else ())
    if warm:
        seed_cpu(scheduler, peer)
    scheduler.add_request(peer)
    assert scheduler.get_request_counts() == (0, 2)
    third = program_child("third", "c", "c1", 1)
    scheduler.add_request(third)
    admission.tick()
    assert list(state.waiting) == [admission.runtime.registry.current_ref("c")]
    assert set(scheduler.requests) == {"holder", "peer"}
    assert scheduler.schedule().num_scheduled_tokens == {"holder": 8}
    assert peer.status is RequestStatus.WAITING
    assert not scheduler.hybrid_offload.active_remote_lanes
    assert admission.safe_reservation()[0] is None

    scheduler.finish_requests("holder", RequestStatus.FINISHED_ABORTED)
    step = scheduler.schedule()
    if warm:
        assert step.num_scheduled_tokens == {} and peer.status is RequestStatus.WAITING_FOR_REMOTE_KVS
        finish_transfer(scheduler, step, finished_recving={"peer"})
        assert scheduler.schedule().num_scheduled_tokens == {"peer": 1}
    else:
        assert step.num_scheduled_tokens == {"peer": 1}


@pytest.mark.parametrize(
    ("holder_peer_scheduler", "warm", "status"),
    [
        pytest.param(33, False, RequestStatus.FINISHED_ABORTED, id="cold-abort-32-blocks"),
        pytest.param(45, True, RequestStatus.FINISHED_ERROR, id="warm-error-44-blocks"),
    ],
    indirect=["holder_peer_scheduler"],
)
def test_exited_holder_peer_frees_hbm_for_replacement(holder_peer_scheduler, warm, status):
    scheduler = holder_peer_scheduler
    admission = scheduler.program_admission
    runtime = admission.runtime
    state = runtime.strategy_factors.global_factors
    if warm:
        warm_holder_peer(scheduler)
    holder, parked = park_lone_holder(scheduler)
    finish_transfer(scheduler, parked, finished_recving={"holder"})
    peer = program_child("peer", "b", "b1", 33 if warm else 1, hashes=(11, 12) if warm else ())
    if warm:
        seed_cpu(scheduler, peer)
        assert scheduler.hybrid_offload.cpu_coordinator.find_longest_cache_hit(peer.block_hashes, 32)[1] == 32
    replacement = program_child("replacement", "c", "c1", 1)
    scheduler.add_request(peer)
    scheduler.add_request(replacement)

    peer_ref = peer._mori_program_ref
    replacement_ref = runtime.registry.current_ref("c")
    ledger = MoriLedger(runtime._snapshot(), runtime.strategy_factors, scheduler.kv_layout)
    assert (ledger.required(holder), ledger.required(peer_ref), ledger.required(replacement_ref)) == (
        25,
        19 if warm else 7,
        7,
    )
    assert ledger.hbm_room == 0
    assert set(scheduler.requests) == {"holder", "peer"}

    assert scheduler.finish_requests("peer", status) == [peer]
    assert admission._attempts["b1"].cancelled
    assert runtime.registry.get(peer_ref).state is ProgramState.PAUSED
    assert runtime.registry.get(peer_ref).status is ProgramStatus.ACTING
    assert peer_ref not in state.active and peer_ref in (state.warm if warm else state.waiting)
    assert set(scheduler.requests) == {"holder", "replacement"}
    assert admission.safe_reservation()[0] == holder
    assert scheduler.schedule().num_scheduled_tokens == {"holder": 8}
    assert replacement.status is RequestStatus.WAITING


@pytest.mark.parametrize("replacement_first", [False, True], ids=["returner-first", "replacement-first"])
@pytest.mark.parametrize(
    ("holder_peer_scheduler", "prompt_tokens", "exit_status"),
    [
        pytest.param(33, 1, RequestStatus.FINISHED_ABORTED, id="cold-abort-32-blocks"),
        pytest.param(45, 33, RequestStatus.FINISHED_ERROR, id="cpu-hit-error-44-blocks"),
        pytest.param(33, 33, None, id="cpu-hit-overrun-32-blocks"),
    ],
    indirect=["holder_peer_scheduler"],
)
def test_active_returning_turn_respects_holder_hbm_and_releases_peer_charge(
    holder_peer_scheduler, prompt_tokens, exit_status, replacement_first
):
    scheduler = holder_peer_scheduler
    admission = scheduler.program_admission
    runtime = admission.runtime
    prior_cpu_hit = prompt_tokens == 33 and exit_status is not None
    returning_ref = native_finish_program_turn(scheduler, "b", cpu_hit=prior_cpu_hit)
    prior_prompt_tokens = 33 if prior_cpu_hit else 1
    admission.finish("b0", prior_prompt_tokens + 1, prior_prompt_tokens, 32 if prior_cpu_hit else 0)
    program = runtime.registry.require(returning_ref)
    assert (program.state, program.status) == (ProgramState.ACTIVE, ProgramStatus.ACTING)

    holder, parked = park_lone_holder(scheduler)
    if not replacement_first:
        finish_transfer(scheduler, parked, finished_recving={"holder"})
        assert scheduler.schedule().num_scheduled_tokens == {}
    returning = program_child("returning", "b", "b1", prompt_tokens, hashes=(11, 12) if prompt_tokens == 33 else ())
    if prompt_tokens == 33:
        seed_cpu(scheduler, returning)
        assert scheduler.hybrid_offload.cpu_coordinator.find_longest_cache_hit(returning.block_hashes, 32)[1] == 32
    replacement = program_child("replacement", "c", "c1", 1)
    if replacement_first:
        scheduler.add_request(replacement)
        assert set(scheduler.requests) == {"holder"}
    scheduler.add_request(returning)
    if replacement_first:
        assert set(scheduler.requests) == {"holder"}
        finish_transfer(scheduler, parked, finished_recving={"holder"})
    else:
        scheduler.add_request(replacement)

    factors = runtime.strategy_factors
    ledger = MoriLedger(runtime._snapshot(), factors, scheduler.kv_layout)
    assert ledger.required(holder) == 25
    assert ledger.required(returning_ref) == (19 if prompt_tokens == 33 else 7)
    assert ledger.hbm_room == 0
    if exit_status is None:
        assert (program.state, program.status) == (ProgramState.PAUSED, ProgramStatus.REASONING)
        assert set(admission._attempts["b1"].waiting) == {"returning"}
        assert admission.cache.placements[returning_ref] is ProgramPlacement.ASYNC
    else:
        assert set(scheduler.requests) == {"holder", "returning"}
        assert returning.status is RequestStatus.WAITING
        assert scheduler.finish_requests("returning", exit_status) == [returning]
        assert (program.state, program.status) == (ProgramState.PAUSED, ProgramStatus.ACTING)
        assert admission.cache.placements[returning_ref] is ProgramPlacement.ASYNC
    assert set(scheduler.requests) == {"holder", "replacement"}
    assert admission.safe_reservation()[0] == holder
    assert ledger.hbm_room >= 0
    assert scheduler.schedule().num_scheduled_tokens == {"holder": 8}
    assert replacement.status is RequestStatus.WAITING


@pytest.mark.parametrize("peer_present", [False, True], ids=["runnable-holder", "existing-peer"])
def test_active_returning_turn_waits_when_holder_needs_no_peer(holder_peer_scheduler, peer_present):
    scheduler = holder_peer_scheduler
    admission = scheduler.program_admission
    returning_ref = native_finish_program_turn(scheduler, "b")
    admission.finish("b0", 2, 1, 0)
    program = admission.runtime.registry.require(returning_ref)
    assert (program.state, program.status) == (ProgramState.ACTIVE, ProgramStatus.ACTING)

    holder, parked = park_lone_holder(scheduler, prompt_tokens=49 if peer_present else 48)
    finish_transfer(scheduler, parked, finished_recving={"holder"})
    if peer_present:
        peer = program_child("peer", "c", "c1", 1)
        scheduler.add_request(peer)
        assert set(scheduler.requests) == {"holder", "peer"}
    assert not scheduler.holder_needs_peer(admission.holder_child_ids(holder))

    returning = program_child("returning", "b", "b1", 1)
    scheduler.add_request(returning)
    assert (program.state, program.status) == (ProgramState.PAUSED, ProgramStatus.REASONING)
    assert set(scheduler.requests) == ({"holder", "peer"} if peer_present else {"holder"})
    assert set(admission._attempts["b1"].waiting) == {"returning"}
    assert scheduler.schedule().num_scheduled_tokens == {"holder": 8 if peer_present else 16}


@pytest.mark.parametrize("holder_peer_scheduler", [33], indirect=True)
def test_overlapping_turn_for_live_peer_is_abortable_without_consuming_hbm(holder_peer_scheduler):
    scheduler = holder_peer_scheduler
    admission = scheduler.program_admission
    runtime = admission.runtime
    holder, parked = park_lone_holder(scheduler)
    finish_transfer(scheduler, parked, finished_recving={"holder"})
    peer = program_child("peer", "b", "b1", 1)
    scheduler.add_request(peer)
    overlap = program_child("overlap", "b", "b2", 33, hashes=(11, 12))
    seed_cpu(scheduler, overlap)
    scheduler.add_request(overlap)
    ledger = MoriLedger(runtime._snapshot(), runtime.strategy_factors, scheduler.kv_layout)
    assert (ledger.required(holder), ledger.required(peer._mori_program_ref), ledger.hbm_room) == (25, 7, 0)
    assert set(scheduler.requests) == {"holder", "peer"}
    assert "b2" not in runtime._request_bindings
    assert scheduler.finish_requests("overlap", RequestStatus.FINISHED_ABORTED) == [overlap]
    admission.tick()
    assert ledger.hbm_room == 0
    assert set(scheduler.requests) == {"holder", "peer"}
    assert "b1" in runtime._request_bindings
    assert scheduler.schedule().num_scheduled_tokens == {"holder": 8}


@pytest.mark.parametrize("holder_peer_scheduler", [33], indirect=True)
def test_smaller_overlapping_holder_turn_preserves_live_hbm_charge(holder_peer_scheduler):
    scheduler = holder_peer_scheduler
    admission = scheduler.program_admission
    runtime = admission.runtime
    holder, parked = park_lone_holder(scheduler)
    finish_transfer(scheduler, parked, finished_recving={"holder"})
    scheduler.add_request(program_child("holder-overlap", "a", "a2", 1))
    scheduler.add_request(program_child("third", "c", "c1", 17))
    ledger = MoriLedger(runtime._snapshot(), runtime.strategy_factors, scheduler.kv_layout)
    assert ledger.required(holder) == 25
    assert scheduler.schedule().num_scheduled_tokens == {"holder": 8}
    assert ledger.required(holder) == 25
    assert runtime.strategy_factors.for_program(holder).materialized_tokens == 40
    assert set(scheduler.requests) == {"holder", "holder-overlap"}


def test_overlapping_turn_rechecks_hbm_without_a_holder():
    scheduler = native_scheduler("gemma", cls=_LegacyHybridBridge, gpu_blocks=33)
    try:
        admission = scheduler.program_admission
        runtime = admission.runtime
        other = program_child("other", "a", "a1", 49, hashes=(1, 2, 3))
        first = program_child("first", "b", "b1", 1)
        second = program_child("second", "b", "b2", 33, hashes=(11, 12))
        for child in (other, first, second):
            scheduler.add_request(child)
        assert admission.safe_reservation()[0] is None
        assert set(scheduler.requests) == {"other", "first"}
        assert "b2" not in runtime._request_bindings
        ledger = MoriLedger(runtime._snapshot(), runtime.strategy_factors, scheduler.kv_layout)
        assert ledger.hbm_room == 0

        assert admission.release("a")
        assert scheduler.requests["second"] is second
        assert ledger.required(first._mori_program_ref) == 19
        admission.cancel("b2")
        assert ledger.required(first._mori_program_ref) == 19
        assert scheduler.finish_requests("second", RequestStatus.FINISHED_ABORTED) == [second]
        assert ledger.required(first._mori_program_ref) == 7
        assert scheduler.requests["first"] is first
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize("overlap", [True, False], ids=["before-predecessor-finishes", "after-predecessor-finishes"])
def test_idle_return_displaces_other_idle_program_without_a_holder(overlap, monkeypatch):
    def store_ack(step):
        meta = step.kv_connector_metadata
        return SimpleCPUOffloadWorkerMetadata({meta.store_event: 1}) if meta.store_gpu_blocks else None

    scheduler = native_scheduler("gemma", cls=_LegacyHybridBridge, gpu_blocks=33, step_blocks=4)
    try:
        admission = scheduler.program_admission
        runtime = admission.runtime
        other = program_child("other", "a", "a1", 49, hashes=(1, 2, 3))
        other.sampling_params.stop_token_ids = [7]
        scheduler.add_request(other)
        step = scheduler.schedule()
        assert step.num_scheduled_tokens == {"other": 49}
        scheduler.update_from_output(
            step,
            ModelRunnerOutput(
                ["other"],
                {"other": 0},
                [[7]],
                kv_connector_output=KVConnectorOutput(kv_connector_worker_meta=store_ack(step)),
            ),
        )
        admission.finish("a1", 50, 49, 0)

        first = program_child("first", "b", "b1", 1)
        first.sampling_params.stop_token_ids = [7]
        second = program_child("second", "b", "b2", 33, hashes=(11, 12))
        seed_cpu(scheduler, second)
        scheduler.add_request(first)
        ledger = MoriLedger(runtime._snapshot(), runtime.strategy_factors, scheduler.kv_layout)
        other_ref, peer_ref = other._mori_program_ref, first._mori_program_ref
        assert (ledger.required(other_ref), ledger.required(peer_ref), ledger.hbm_room) == (20, 7, 5)
        assert admission.safe_reservation()[0] is None
        assert runtime.registry.require(other_ref).status is ProgramStatus.ACTING

        cache_ops = Mock(wraps=admission.cache.apply_program_ops)
        monkeypatch.setattr(admission.cache, "apply_program_ops", cache_ops)
        if overlap:
            scheduler.add_request(second)
            assert "b2" not in runtime._request_bindings and "second" not in scheduler.requests
            assert ledger.hbm_room == 5
        step = scheduler.schedule()
        assert step.num_scheduled_tokens == {"first": 1}
        scheduler.update_from_output(
            step,
            ModelRunnerOutput(
                ["first"],
                {"first": 0},
                [[7]],
                kv_connector_output=KVConnectorOutput(kv_connector_worker_meta=store_ack(step)),
            ),
        )
        admission.finish("b1", 2, 1, 0)
        if not overlap:
            assert runtime.registry.require(peer_ref).status is ProgramStatus.ACTING
            assert ledger.hbm_room == 5
            scheduler.add_request(second)

        assert runtime.registry.require(other_ref).state is ProgramState.PAUSED
        assert any(
            op.program == peer_ref and op.placement is ProgramPlacement.ASYNC
            for call in cache_ops.call_args_list
            for op in call.args[0]
        )
        assert admission.safe_reservation()[0] is None
        assert set(scheduler.requests) == {"second"}
        assert ledger.required(peer_ref) == 19 and ledger.hbm_room == 13
        restored = False
        for _ in range(8):
            admission.tick()
            step = scheduler.schedule()
            if step.num_scheduled_tokens:
                break
            loads = {"second"} if second.status is RequestStatus.WAITING_FOR_REMOTE_KVS else None
            restored |= bool(loads)
            finish_transfer(scheduler, step, finished_recving=loads, kv_connector_worker_meta=store_ack(step))
        assert restored and step.num_scheduled_tokens == {"second": 1}
    finally:
        scheduler.shutdown()


def test_cancellation_keeps_native_charge_until_teardown():
    scheduler = native_scheduler("gemma", cls=_LegacyHybridBridge, gpu_blocks=33)
    try:
        admission = scheduler.program_admission
        runtime = admission.runtime
        first = program_child("first", "b", "b1", 49, hashes=(1, 2, 3))
        second = program_child("second", "b", "b2", 1)
        other = program_child("other", "c", "c1", 33, hashes=(11, 12))
        scheduler.add_request(first)
        peer_ref = first._mori_program_ref
        admission.cancel("b1")
        assert runtime.registry.require(peer_ref).status is ProgramStatus.ACTING
        assert admission._native_attempts["first"] == "b1"
        ledger = MoriLedger(runtime._snapshot(), runtime.strategy_factors, scheduler.kv_layout)
        assert not ledger.is_idle(peer_ref)

        scheduler.add_request(second)
        scheduler.add_request(other)
        admission.tick()
        assert set(scheduler.requests) == {"first"}
        assert "b2" not in runtime._request_bindings
        assert runtime.registry.require(peer_ref).state is ProgramState.ACTIVE
        assert (ledger.required(peer_ref), ledger.hbm_room) == (25, 7)

        assert scheduler.finish_requests("first", RequestStatus.FINISHED_ABORTED) == [first]
        assert set(scheduler.requests) == {"second", "other"}
        assert "first" not in admission._native_attempts
        assert (ledger.required(peer_ref), ledger.hbm_room) == (7, 6)
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize(
    "utility_cancel", [None, "before", "after"], ids=["native-only", "utility-first", "utility-last"]
)
def test_mid_h2d_abort_keeps_program_charge_until_native_ack(utility_cancel):
    scheduler = native_scheduler("gemma", cls=_LegacyHybridBridge, gpu_blocks=33)
    try:
        admission = scheduler.program_admission
        runtime = admission.runtime
        first = program_child("first", "b", "b1", 49, hashes=(1, 2, 3))
        second = program_child("second", "b", "b2", 1)
        other = program_child("other", "c", "c1", 33, hashes=(11, 12))
        seed_cpu(scheduler, _request("prefix", (1, 2), 33))
        scheduler.add_request(first)
        parked = scheduler.schedule()
        assert first.status is RequestStatus.WAITING_FOR_REMOTE_KVS
        assert not parked.num_scheduled_tokens and parked.kv_connector_metadata.load_gpu_blocks
        pool = scheduler.kv_cache_manager.block_pool
        pinned_free = pool.get_num_free_blocks()
        assert pinned_free < 26

        if utility_cancel == "before":
            admission.cancel("b1")
        assert scheduler.finish_requests("first", RequestStatus.FINISHED_ABORTED) == [first]
        if utility_cancel == "after":
            admission.cancel("b1")
        assert scheduler.requests["first"] is first
        assert first.status is RequestStatus.FINISHED_ABORTED
        assert admission._attempts["b1"].native_live == {"first"}
        assert pool.get_num_free_blocks() == pinned_free

        scheduler.add_request(second)
        scheduler.add_request(other)
        admission.tick()
        ledger = MoriLedger(runtime._snapshot(), runtime.strategy_factors, scheduler.kv_layout)
        assert set(scheduler.requests) == {"first"}
        assert "b2" not in runtime._request_bindings
        assert (ledger.required(first._mori_program_ref), ledger.hbm_room) == (25, 7)

        finish_transfer(scheduler, parked, finished_recving={"first"})
        assert set(scheduler.requests) == {"second", "other"}
        assert pool.get_num_free_blocks() == 32
        assert "first" not in admission._native_attempts and "b1" not in runtime._request_bindings
        assert (ledger.required(second._mori_program_ref), ledger.hbm_room) == (7, 6)
    finally:
        scheduler.shutdown()


@pytest.mark.parametrize("holder_peer_scheduler", [33], indirect=True)
@pytest.mark.parametrize("extra_holder_reserve", [0, 1])
def test_holder_peer_reclaims_idle_hbm_without_spending_holder_reserve(holder_peer_scheduler, extra_holder_reserve):
    scheduler = holder_peer_scheduler
    admission = scheduler.program_admission
    runtime = admission.runtime
    idle = native_finish_program_turn(scheduler, "d")
    admission.finish("d0", 2, 1, 0)
    holder, parked = park_lone_holder(scheduler)
    state = runtime.strategy_factors.global_factors
    ledger = MoriLedger(runtime._snapshot(), runtime.strategy_factors, scheduler.kv_layout)
    assert (ledger.required(holder), ledger.required(idle), ledger.hbm_room) == (25, 7, 0)
    assert runtime.registry.require(idle).status is ProgramStatus.ACTING

    peer = program_child("peer", "c", "c1", 1)
    scheduler.add_request(peer)
    assert set(scheduler.requests) == {"holder"}
    state.first_step_tokens[holder] = ledger.required(holder) + extra_holder_reserve
    finish_transfer(scheduler, parked, finished_recving={"holder"})
    if extra_holder_reserve:
        assert set(scheduler.requests) == {"holder"}
        assert runtime.registry.require(idle).state is ProgramState.ACTIVE
        assert scheduler.schedule().num_scheduled_tokens == {}
        state.first_step_tokens[holder] -= extra_holder_reserve
        admission.tick()

    assert runtime.registry.require(idle).state is ProgramState.PAUSED
    assert admission.cache.placements[idle] is ProgramPlacement.ASYNC
    assert admission.safe_reservation()[0] == holder
    assert set(scheduler.requests) == {"holder", "peer"}
    assert ledger.hbm_room == 0
    assert scheduler.schedule().num_scheduled_tokens == {"holder": 8}
    assert peer.status is RequestStatus.WAITING


@pytest.mark.parametrize(
    ("holder_peer_scheduler", "previous_cpu_hit", "placement"),
    [
        pytest.param((45, 14), True, ProgramPlacement.INACTIVE, id="18-prior-blocks-13-dram-blocks"),
        pytest.param((45, 15), False, ProgramPlacement.ASYNC, id="6-prior-blocks-14-dram-blocks"),
    ],
    indirect=["holder_peer_scheduler"],
)
def test_uncomputed_peer_failure_keeps_prior_materialized_dram_footprint(
    holder_peer_scheduler, previous_cpu_hit, placement
):
    scheduler = holder_peer_scheduler
    admission = scheduler.program_admission
    runtime = admission.runtime
    peer_ref = native_finish_program_turn(scheduler, "b", cpu_hit=previous_cpu_hit)
    prior_prompt = 33 if previous_cpu_hit else 1
    admission.finish("b0", prior_prompt + 1, prior_prompt, 32 if previous_cpu_hit else 0)
    holder, parked = park_lone_holder(scheduler)
    finish_transfer(scheduler, parked, finished_recving={"holder"})
    peer = program_child("peer", "b", "b1", 1 if previous_cpu_hit else 33, hashes=() if previous_cpu_hit else (11, 12))
    if not previous_cpu_hit:
        seed_cpu(scheduler, peer)
    scheduler.add_request(peer)
    assert scheduler.requests["peer"] is peer and peer.num_computed_tokens == 0
    ledger = MoriLedger(runtime._snapshot(), runtime.strategy_factors, scheduler.kv_layout)
    assert ledger.dram_room == (13 if previous_cpu_hit else 14)
    scheduler.finish_requests("peer", RequestStatus.FINISHED_ERROR)

    program = runtime.registry.require(peer_ref)
    assert (program.state, program.status) == (ProgramState.PAUSED, ProgramStatus.ACTING)
    assert runtime.strategy_factors.for_program(peer_ref).tokens == prior_prompt + 1
    assert ledger.program_dram_blocks(peer_ref) == (18 if previous_cpu_hit else 6)
    assert admission.cache.placements[peer_ref] is placement
    assert ledger.dram_room == (13 if previous_cpu_hit else 8)
    scheduler.add_request(program_child("replacement", "c", "c1", 1))
    assert admission.safe_reservation()[0] == holder
    assert scheduler.schedule().num_scheduled_tokens == {"holder": 8}


def test_rejected_returning_pause_keeps_turn_unbound_until_retry(holder_peer_scheduler, monkeypatch):
    scheduler = holder_peer_scheduler
    admission = scheduler.program_admission
    runtime = admission.runtime
    peer_ref = native_finish_program_turn(scheduler, "b")
    admission.finish("b0", 2, 1, 0)
    holder, parked = park_lone_holder(scheduler)
    finish_transfer(scheduler, parked, finished_recving={"holder"})
    check_transition = runtime._transition_rejection

    def reject_pause(request, program):
        if request.kind is TransitionKind.PAUSE and request.program == peer_ref:
            return "test_pause_rejection"
        return check_transition(request, program)

    peer = program_child("peer", "b", "b1", 1)
    with monkeypatch.context() as patch:
        patch.setattr(runtime, "_transition_rejection", reject_pause)
        scheduler.add_request(peer)
        assert set(scheduler.requests) == {"holder"}
        assert "b1" not in runtime._request_bindings
        assert runtime.registry.require(peer_ref).status is ProgramStatus.ACTING
    admission.tick()
    assert set(scheduler.requests) == {"holder", "peer"}
    assert admission.safe_reservation()[0] == holder
    assert scheduler.schedule().num_scheduled_tokens == {"holder": 8}


@pytest.mark.parametrize(
    "exit_event", ["holder_compute", "holder_abort", "late_child_error", "late_child_first", "late_child_active_abort"]
)
def test_late_peer_child_obeys_one_program_bound(holder_peer_scheduler, exit_event):
    scheduler = holder_peer_scheduler
    admission = scheduler.program_admission
    holder, parked = park_lone_holder(scheduler)
    finish_transfer(scheduler, parked, finished_recving={"holder"})
    first = program_child("peer-first", "b", "b1", 1)
    late = program_child("peer-late", "b", "b1", 1)
    for child in (first, late):
        child.sampling_params.extra_args[CHILD_COUNT_ARG] = 2
    replacement = program_child("replacement", "c", "c1", 1)

    scheduler.add_request(first)
    assert set(scheduler.requests) == {"holder", "peer-first"}
    late_child_first = exit_event in {"late_child_first", "late_child_active_abort"}
    if not late_child_first:
        scheduler.add_request(replacement)
        assert "replacement" not in scheduler.requests
    scheduler.finish_requests(first.request_id, RequestStatus.FINISHED_ABORTED)
    assert not admission._attempts["b1"].cancelled
    scheduler.add_request(late)

    if late_child_first:
        scheduler.add_request(replacement)
        admission.tick()
        assert set(scheduler.requests) == {"holder", "peer-late"}
        if exit_event == "late_child_active_abort":
            assert scheduler.finish_requests(late.request_id, RequestStatus.FINISHED_ABORTED) == [late]
            assert admission._attempts["b1"].cancelled
            assert set(scheduler.requests) == {"holder", "replacement"}
        assert scheduler.schedule().num_scheduled_tokens == {"holder": 8}
        assert (replacement if exit_event == "late_child_active_abort" else late).status is RequestStatus.WAITING
        return

    admission.tick()
    assert set(scheduler.requests) == {"holder", "replacement"}
    assert set(admission._attempts["b1"].waiting) == {late.request_id}
    assert admission.safe_reservation()[0] == holder
    if exit_event == "holder_abort":
        scheduler.finish_requests("holder", RequestStatus.FINISHED_ABORTED)
    else:
        if exit_event == "late_child_error":
            assert scheduler.finish_requests(late.request_id, RequestStatus.FINISHED_ERROR) == [late]
            assert admission._attempts["b1"].cancelled
        assert scheduler.schedule().num_scheduled_tokens == {"holder": 8}
    assert admission.safe_reservation()[0] is None
    assert not admission._attempts["b1"].waiting
    assert (late.request_id in scheduler.requests) == (exit_event != "late_child_error")
    assert replacement.status is RequestStatus.WAITING


@pytest.mark.parametrize("event", ["tick", "reported_completion"])
def test_holder_peer_admission_protects_safety_delta_and_waits_for_ack(holder_peer_scheduler, event):
    scheduler = holder_peer_scheduler
    admission = scheduler.program_admission
    factors = admission.runtime.strategy_factors
    state = factors.global_factors
    if event == "reported_completion":
        completed = native_finish_program_turn(scheduler, "completed")
        assert (
            admission.runtime.transition_controller()
            .apply(TransitionRequest(TransitionKind.MARK_FOR_PAUSE, completed, "test_holder_release"))
            .applied
        )
        factors.for_program(completed).future_credit = 1
    holder, parked = park_lone_holder(scheduler)
    peer = program_child("peer", "b", "b1", 1)
    scheduler.add_request(peer)
    assert "peer" not in scheduler.requests
    ledger = MoriLedger(admission.runtime._snapshot(), factors, scheduler.kv_layout)
    peer_ref = admission.runtime.registry.current_ref("b")
    peer_need = ledger.safety_required(peer_ref)
    # Leave exactly one block less than the peer needs after charging the
    # holder's full reservation.
    state.first_step_tokens[holder] = int(ledger.hbm_room) + ledger.required(holder) - peer_need + 1
    finish_transfer(scheduler, parked, finished_recving={"holder"})
    admission.tick()
    assert ledger.safety_required(holder) > ledger.required(holder)
    assert "peer" not in scheduler.requests and scheduler.schedule().num_scheduled_tokens == {}

    if event == "tick":
        state.first_step_tokens[holder] -= 1
        admission.tick()
    else:
        admission.finish("completed0", 2, 1, 0)
    assert scheduler.requests["peer"] is peer
    assert scheduler.schedule().num_scheduled_tokens == {"holder": 8}
    assert peer.status is RequestStatus.WAITING


@pytest.mark.parametrize("child_count", [None, 2])
def test_last_native_abort_clears_dispatched_holder_and_wakes_other_program(child_count):
    scheduler = native_scheduler("qwen", cls=_LegacyHybridBridge, gpu_blocks=19)
    admission = scheduler.program_admission
    first = program_child("a-first", "a", "a1", 3136)
    if child_count is not None:
        first.sampling_params.extra_args[CHILD_COUNT_ARG] = child_count
    scheduler.add_request(first)
    ref = first._mori_program_ref
    state = admission.runtime.strategy_factors.global_factors
    state.drain_holder, state.holder_dispatched = ref, True
    second_program = program_child("b", "b", "b1", 784)
    scheduler.add_request(second_program)
    assert "b" not in scheduler.requests and admission.holder_child_ids(ref) == {"a-first"}

    assert scheduler.finish_requests("a-first", RequestStatus.FINISHED_ABORTED) == [first]
    if child_count is not None:
        assert state.drain_holder == ref and "b" not in scheduler.requests
        sibling = program_child("a-second", "a", "a1", 3136)
        sibling.sampling_params.extra_args[CHILD_COUNT_ARG] = child_count
        scheduler.add_request(sibling)
        assert admission.holder_child_ids(ref) == {"a-second"}
        assert scheduler.finish_requests("a-second", RequestStatus.FINISHED_ABORTED) == [sibling]
    assert state.drain_holder is None and not state.holder_dispatched
    assert admission._attempts["a1"].cancelled and "a1" not in admission.runtime._request_bindings
    assert scheduler.requests["b"] is second_program
    scheduler.shutdown()


def test_native_abort_leaves_attempt_live_while_a_started_sibling_remains():
    scheduler = native_scheduler("qwen", cls=_LegacyHybridBridge)
    admission = scheduler.program_admission
    for name in ("first", "second"):
        child = program_child(name, "p", "attempt", 8)
        child.sampling_params.extra_args[CHILD_COUNT_ARG] = 2
        scheduler.add_request(child)
    assert scheduler.schedule().num_scheduled_tokens == {"first": 8, "second": 8}
    scheduler.finish_requests("second", RequestStatus.FINISHED_ABORTED)
    assert "first" in scheduler.requests and "attempt" in admission.runtime._request_bindings
    scheduler.finish_requests("first", RequestStatus.FINISHED_ABORTED)
    assert "attempt" not in admission.runtime._request_bindings
    scheduler.shutdown()


def test_hybrid_arrival_refresh_and_usage_keep_exact_tokenized_lengths():
    dispatch = []
    cache = Mock(spec=HybridProgramCache)
    cache.observe_backend.return_value = BackendObservation(True, 7, 48)
    cache.first_step_tokens.return_value = 1
    config, kv = native_configs("qwen")
    layout = validate_hybrid_kv_layout(config, kv)
    admission = MoriProgramAdmissionController(cache, MoriConfig(policy="safe", kv_layout=layout))
    for label in ("a", "b"):
        request = program_child(label, label, label, 20)
        request.sampling_params.extra_args[CONTEXT_CHARS_ARG] = 50_000
        admission.add_request(request, dispatch.append)
    assert [child.request_id for child in dispatch] == ["a"]
    factors = admission.runtime.strategy_factors
    a, b = (admission.runtime.registry.current_ref(label) for label in ("a", "b"))
    assert (factors.for_program(a).tokens, factors.for_program(b).tokens) == (20, 20)
    admission.tick()
    assert factors.for_program(b).tokens == 20
    admission.progress("a", 7)
    admission.finish("a", 31, 20, 0)
    assert factors.for_program(a).tokens == 31
    assert factors.global_factors.char_to_token_ratio == 5


def test_exact_generation_and_attempt_children_and_read_only_first_step(monkeypatch):
    scheduler = native_scheduler("qwen", cls=_LegacyHybridBridge)
    admission = scheduler.program_admission
    old = program_child("old-child", "same", "old", 8)
    scheduler.add_request(old)
    old_ref = old._mori_program_ref
    assert admission.release("same")
    new = program_child("new-child", "same", "new", 784)
    coordinator = scheduler.kv_cache_manager.coordinator
    estimate = Mock(side_effect=AssertionError("live allocator queried during admission estimate"))
    with monkeypatch.context() as patch:
        patch.setattr(coordinator, "get_num_blocks_to_allocate", estimate)
        for manager in coordinator.single_type_managers:
            patch.setattr(manager, "get_num_blocks_to_allocate", estimate)
        assert admission.cache.first_step_blocks(new) == 8
        scheduler.add_request(new)
    estimate.assert_not_called()
    ref = new._mori_program_ref
    assert ref.generation == old_ref.generation + 1
    factors = admission.runtime.strategy_factors.global_factors
    factors.drain_holder = ref
    factors.holder_dispatched = True
    assert admission.holder_child_ids(ref) == {"new-child"}
    assert not admission.holder_child_ids(old_ref)
    commit = Mock(wraps=admission.native_first_step)
    monkeypatch.setattr(admission, "native_first_step", commit)
    # The old generation is a drain prerequisite and may compute while the
    # selected child is too large to fit the current free pool.
    pool = coordinator.block_pool
    busy = pool.get_new_blocks(pool.get_num_free_blocks() - 4)
    monkeypatch.setattr(admission, "safe_drain_prerequisite", lambda child_ref: child_ref == old_ref)
    assert scheduler.schedule().num_scheduled_tokens == {"old-child": 8}
    commit.assert_not_called()
    pool.free_blocks(busy)
    assert scheduler.schedule().num_scheduled_tokens["new-child"] > 0
    commit.assert_called_once_with(ref)
    scheduler.shutdown()


@pytest.mark.parametrize("event", ["arrival", "completion", "release", "native_finish", "ack"])
def test_light_pressure_rechecks_waiting_programs_without_periodic_timer(event):
    dispatch = []
    cache = Mock(spec=HybridProgramCache)
    cache.observe_backend.return_value = BackendObservation(True, 20, 48)
    cache.first_step_tokens.return_value = 1
    config, kv = native_configs("qwen")
    layout = validate_hybrid_kv_layout(config, kv)
    admission = MoriProgramAdmissionController(cache, MoriConfig(policy="safe", kv_layout=layout))
    admission.add_request(program_child("a", "a", "a1", 3136), dispatch.append)
    admission.add_request(program_child("b", "b", "b1", 784), dispatch.append)
    assert [child.request_id for child in dispatch] == ["a"]
    if event == "completion":
        admission.on_native_requests_finished(["a"])
        assert [child.request_id for child in dispatch] == ["a"]
    # Model a reduced active footprint as observed on an output boundary.
    factors = admission.runtime.strategy_factors
    a = admission.runtime.registry.current_ref("a")
    factors.for_program(a).tokens = 1
    if event == "arrival":
        admission.add_request(program_child("c", "c", "c1", 1), dispatch.append)
    elif event == "completion":
        admission.finish("a1", 1, 1, 0)
    elif event == "release":
        admission.release("a")
    else:
        admission.on_native_step_complete(capacity_changed=True)
    assert {child.request_id for child in dispatch} == ({"a", "b", "c"} if event == "arrival" else {"a", "b"})
