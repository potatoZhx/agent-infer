# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""CPU coverage of native hybrid scheduling, profiles, and physical Program budgets."""

from argparse import Namespace
from dataclasses import replace
from itertools import permutations
from os import environ
from pathlib import Path
from subprocess import run
from sys import executable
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
from agentinfer.agentcache.mori.engine.hybrid import MoriHybridCPUOffloadConnector, validate_hybrid_kv_layout
from agentinfer.agentcache.mori.serving.profile import configure_embedded
from agentinfer.scheduling.domain import ProgramRef, ProgramState, ProgramStatus, ProgramTokenObservation, ProgramView
from agentinfer.scheduling.mori.config import MoriConfig, MoriHybridKVLayout, parse_mori_program_config
from agentinfer.scheduling.mori.factors import MoriFactors, MoriGlobalFactors, MoriProgramFactors
from agentinfer.scheduling.mori.ledger import MoriHybridProgramFactors, MoriLedger
from agentinfer.scheduling.mori.safe.relief import displacement_plan
from agentinfer.scheduling.mori.safe.reservations import age_holder, protected_backfill_room
from agentinfer.scheduling.mori.strategy import MoriStrategy
from agentinfer.scheduling.snapshot import SchedulingSnapshot
from agentinfer.scheduling.transitions import ProgramPlacement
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
        kv_connector="HybridMoriCPUOffloadConnector",
        kv_connector_module_path="agentinfer.agentcache.mori.engine.hybrid_connector",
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
    footprint = 14 + count * bound
    assert ledger.hbm_room == 200 - 2 * footprint
    assert ledger.dram_room == dram_blocks
    assert ledger.future_release == footprint
    assert list(ledger.release_prefixes((a, b), 10)) == [footprint, 2 * footprint]
    assert displacement_plan(ledger, (a,), holder)[0].placement is ProgramPlacement.ASYNC
    assert displacement_plan(ledger, (a, b), holder)[1].program == warm
    assert ledger.program_dram_blocks(warm) == dram_blocks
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
    with pytest.raises(ValueError, match="MORI hybrid"):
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
    assert args.kv_transfer_config.kv_connector == (
        "HybridMoriCPUOffloadConnector" if value else "MoriCPUOffloadConnector"
    )
    assert args.kv_transfer_config.kv_connector_module_path.endswith(".hybrid_connector" if value else ".connector")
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


def test_dense_bridge_import_defers_hybrid_engine_loading():
    root = str(Path(__file__).resolve().parents[3])
    run(
        [
            executable,
            "-B",
            "-c",
            """
import sys
from vllm.utils.import_utils import resolve_obj_by_qualname
from agentinfer.agentcache.mori.runtime import bridge
module = "agentinfer.agentcache.mori.engine.hybrid_scheduler"
assert bridge.MoriSyncSchedulerBridge
assert bridge.MoriAsyncSchedulerBridge
assert module not in sys.modules
hybrid = resolve_obj_by_qualname(f"{bridge.__name__}.MoriHybridAsyncSchedulerBridge")
assert module in sys.modules
assert hybrid is bridge.MoriHybridAsyncSchedulerBridge
assert issubclass(hybrid, sys.modules[module].HybridMoriAsyncScheduler)
""",
        ],
        cwd=root,
        env={**environ, "PYTHONPATH": root},
        check=True,
    )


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
