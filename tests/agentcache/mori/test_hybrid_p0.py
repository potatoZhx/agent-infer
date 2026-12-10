# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""CPU coverage of native hybrid scheduling, profiles, and physical Program budgets."""

from argparse import Namespace
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from vllm.config import KVTransferConfig, SchedulerConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheTensor,
    MambaSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.simple_kv_offload.worker import SimpleCPUOffloadWorker

from agentinfer.agentcache.entrypoints.cli.serve_profile import AgentInferServeError
from agentinfer.agentcache.mori.engine.connector import MoriCPUOffloadConnector
from agentinfer.agentcache.mori.engine.vllm_compat import _validate_kv_layout
from agentinfer.agentcache.mori.serving.profile import configure_embedded
from agentinfer.scheduling.domain import ProgramRef, ProgramState, ProgramStatus, ProgramTokenObservation, ProgramView
from agentinfer.scheduling.mori.config import MoriConfig, MoriHybridKVLayout, parse_mori_program_config
from agentinfer.scheduling.mori.factors import MoriFactors, MoriGlobalFactors, MoriProgramFactors
from agentinfer.scheduling.mori.ledger import MoriLedger
from agentinfer.scheduling.mori.safe.relief import displacement_plan
from agentinfer.scheduling.mori.safe.reservations import age_holder, protected_backfill_room
from agentinfer.scheduling.mori.strategy import MoriStrategy
from agentinfer.scheduling.snapshot import SchedulingSnapshot
from agentinfer.scheduling.transitions import ProgramPlacement
from tests.helpers.marks import test_marks

pytestmark = test_marks(hardware="cpu", ci="ready")


def test_default_ledger_is_token_based():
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
        kv_connector="MoriCPUOffloadConnector",
        kv_connector_module_path="agentinfer.agentcache.mori.engine.connector",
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
        factors.set_program_factors(
            ref, MoriProgramFactors(tokens=tokens, retained_tokens=tokens, prefix_group="prefix")
        )
    factors.for_program(a).future_credit = tokens
    return snapshot, factors, a, b, warm, holder


@pytest.mark.parametrize(("kind", "size", "count", "bound"), [("gemma", 16, 5, 7), ("qwen", 784, 3, 3)])
def test_layout_ledger_and_relief_in_physical_blocks(kind, size, count, bound):
    config, kv = native_configs(kind)
    layout = _validate_kv_layout(config, kv)
    assert layout.block_size == size and layout.full_groups == 1
    assert (layout.swa_window_blocks or layout.mamba_active_blocks) == (bound,) * count
    steady = 4 if kind == "gemma" else bound
    tokens = size * 12
    assert layout.hbm_working_set_blocks(tokens, decode_horizon=0) == 12 + count * bound
    assert layout.hbm_working_set_blocks(tokens) == 13 + count * bound
    assert layout.hbm_working_set_blocks(tokens, steady_swa=True) == 13 + count * steady
    swa = layout.swa_hit_blocks or layout.swa_steady_blocks or layout.swa_window_blocks
    dram_blocks = 12 * layout.full_groups + 2 * (sum(min(12, b) for b in swa) + len(layout.mamba_active_blocks))
    assert layout.dram_resident_blocks(tokens) == dram_blocks
    assert layout.dram_resident_blocks(0) == 0
    assert layout.dram_resident_blocks(0, decode_horizon=1) == 1 + 2 * (len(swa) + len(layout.mamba_active_blocks))
    assert layout.shared_prefix_blocks(tokens - 1) == 11

    snapshot, factors, a, b, warm, holder = ledger_inputs(tokens)
    snapshot = replace(snapshot, total_dram_kv_tokens=2 * layout.dram_resident_blocks(tokens))
    ledger = MoriLedger(snapshot, factors, layout)
    state = factors.global_factors
    factors.for_program(a).future_credit = ledger.required(a)
    ledger.update_shared_prefix(10)
    footprint = 13 + count * steady + layout.buffer_blocks
    credit = layout.shared_prefix_blocks(tokens // 2)
    reserve = layout.swa_transient_blocks
    assert ledger.hbm_room == 200 - 2 * footprint + credit - reserve
    assert ledger.dram_room == dram_blocks
    assert ledger.future_release == footprint
    assert list(ledger.release_prefixes((a, b), 10)) == [footprint - credit, 2 * footprint - credit + reserve]
    assert displacement_plan(ledger, (a,), holder)[0].placement is ProgramPlacement.ASYNC
    assert ledger.program_dram_blocks(warm) == dram_blocks
    state.first_step_tokens[holder] = 10**9
    assert age_holder(ledger, 5) is None
    assert ledger.backfill_room(holder, room=2) == 0
    state.first_step_tokens[holder] = footprint + 1
    assert age_holder(ledger, 5) == holder
    assert ledger.safety_required(holder) == footprint + 1
    assert protected_backfill_room(2, 7, (3, 4, 5), usable_hbm_blocks=200) == 0
    assert protected_backfill_room(4, 9, (3, 3, 4), usable_hbm_blocks=200) == 1


def test_gemma_steady_slots_and_shared_transient_reserve():
    config, kv = native_configs("gemma")
    config.max_in_flight_tokens = 16_384
    config.model_config.max_model_len = 65_536
    for index, group in enumerate(kv.kv_cache_groups[1:], 1):
        kv.kv_cache_groups[index] = replace(group, kv_cache_spec=replace(group.kv_cache_spec, sliding_window=1024))
    layout = _validate_kv_layout(config, kv)
    assert layout.swa_steady_blocks == (66,) * 5
    assert layout.swa_transient_blocks == 5120
    assert layout.buffer_blocks == 7

    snapshot, factors, a, b, _, holder = ledger_inputs(32_767)
    factors.global_factors.prefix_lengths["prefix"] = 1024
    snapshot = replace(snapshot, total_kv_tokens=49_151)
    ledger = MoriLedger(snapshot, factors, layout)
    steady = 2048 + 330 + 7
    shared_full = 64
    assert ledger.required(a) == ledger.required(b) == steady
    assert ledger.hbm_room == 49_151 - 2 * steady - 5120 + shared_full
    assert ledger.admission_blocks(holder) == steady - shared_full
    assert list(ledger.release_prefixes((a, b), 10)) == [steady - shared_full, 2 * steady - shared_full + 5120]
    after_reporting = replace(
        snapshot,
        programs=tuple(
            replace(view, status=ProgramStatus.ACTING) if view.ref in (a, b) else view for view in snapshot.programs
        ),
    )
    settled = MoriLedger(after_reporting, factors, layout)
    for ref in (a, b):
        factors.for_program(ref).acting_since = snapshot.observed_at_monotonic_s
    assert settled.hbm_room - ledger.hbm_room == 5120
    assert settled.admission_blocks(holder) == steady - shared_full + 5120


@pytest.mark.parametrize("reason", ["tp", "dp", "pcp", "policy", "prefix", "spec", "hash", "mamba", "mtp", "full"])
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
    with pytest.raises(ValueError, match="MORI hybrid"):
        _validate_kv_layout(config, kv)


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
    assert profile.async_scheduler_cls.endswith(".MoriAsyncSchedulerBridge")
    assert profile.sync_scheduler_cls.endswith(".MoriSyncSchedulerBridge")
    assert args.kv_transfer_config.kv_connector == "MoriCPUOffloadConnector"
    assert args.kv_transfer_config.kv_connector_module_path.endswith(".connector")
    assert profile.agentcache_config.get("mori_hybrid_p0") is (True if value else None)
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


def test_dense_layout_remains_single_full_attention():
    config, kv = native_configs("qwen")
    dense = replace(kv, kv_cache_groups=kv.kv_cache_groups[:1])
    assert _validate_kv_layout(config, dense) is None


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
    worker = MoriCPUOffloadConnector(config, KVConnectorRole.WORKER, packed)
    assert type(worker.worker_handler) is SimpleCPUOffloadWorker
    assert not worker.mori_batch_loads
    assert not worker._triton_writeback


def test_hybrid_worker_delegates_async_load_and_store(monkeypatch):
    from vllm.distributed.kv_transfer.kv_connector.v1.simple_cpu_offload_connector import SimpleCPUOffloadConnector

    config, kv = native_configs("gemma")
    worker = MoriCPUOffloadConnector(config, KVConnectorRole.WORKER, kv)
    calls = []
    context = object()
    monkeypatch.setattr(
        SimpleCPUOffloadConnector,
        "start_load_kv",
        lambda connector, forward_context, **kwargs: calls.append((connector, forward_context, kwargs)),
    )
    monkeypatch.setattr(SimpleCPUOffloadConnector, "wait_for_save", lambda connector: calls.append(connector))
    worker.start_load_kv(context, attn_metadata=None)
    worker.wait_for_save()
    assert calls == [(worker, context, {"attn_metadata": None}), worker]
