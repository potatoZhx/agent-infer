# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Select the MORI Program scheduler, request scheduler and two-tier cache for vLLM."""

from __future__ import annotations

from argparse import Namespace
from contextlib import contextmanager
from dataclasses import replace

from agentinfer.agentcache.entrypoints.cli.serve_profile import (
    AgentInferServeError,
    ServeProfile,
    _coerce_additional_config,
)
from agentinfer.scheduling.mori.config import parse_mori_program_config

_MORI_BRIDGE = "agentinfer.agentcache.mori.runtime.bridge"
_MORI_CONNECTOR = "agentinfer.agentcache.mori.engine.connector"
_MORI_HYBRID_CONNECTOR = "agentinfer.agentcache.mori.engine.hybrid"
_MORI_MIDDLEWARE = "agentinfer.agentcache.mori.serving.admission_api.MoriSchedulingMiddleware"


def _settings(namespace: Namespace) -> tuple[dict, dict]:
    config = _coerce_additional_config(namespace.additional_config)
    agentcache = config.get("agentcache", {})
    if not isinstance(agentcache, dict) or not isinstance(agentcache.get("mori", {}), dict):
        raise AgentInferServeError("agentcache and agentcache.mori must be JSON objects")
    if agentcache.get("strategy", "mori") != "mori" or "progress_ttl" in agentcache:
        raise AgentInferServeError("agentcache config conflicts with --agentinfer-strategy mori")
    return agentcache, agentcache.get("mori", {})


@contextmanager
def embedded_runtime():
    from agentinfer.agentcache.mori.engine.vllm_compat import (
        MoriVllmABIError,
        mori_text_detokenizer,
        require_mori_engine_abi,
    )
    from agentinfer.agentcache.mori.serving.api import mori_parsed_request_body

    try:
        require_mori_engine_abi()
    except MoriVllmABIError as exc:
        raise AgentInferServeError(str(exc)) from exc
    with mori_parsed_request_body(), mori_text_detokenizer():
        yield


def _configure_kv(namespace: Namespace, *, hybrid_p0: bool = False) -> None:
    namespace.enable_prefix_caching = True
    namespace.enable_prompt_tokens_details = True

    transfer = getattr(namespace, "kv_transfer_config", None)
    connectors = ("SimpleCPUOffloadConnector", "MoriCPUOffloadConnector")
    if hybrid_p0:
        connectors += ("MoriHybridCPUOffloadConnector",)
    if (
        transfer is None
        or transfer.kv_connector not in connectors
        or transfer.kv_role != "kv_both"
        or transfer.kv_connector_extra_config.get("kv_offload_backend", "cpu") != "cpu"
    ):
        raise AgentInferServeError("MORI requires a RAM CPU offload --kv-transfer-config with kv_role=kv_both")
    namespace.kv_transfer_config = replace(
        transfer,
        kv_connector="MoriHybridCPUOffloadConnector" if hybrid_p0 else "MoriCPUOffloadConnector",
        kv_connector_module_path=_MORI_HYBRID_CONNECTOR if hybrid_p0 else _MORI_CONNECTOR,
    )


def configure_embedded(namespace: Namespace) -> ServeProfile:
    agentcache, settings = _settings(namespace)
    supported = {
        "interval_seconds",
        "scheduler_interval",
        "policy",
        "aging_threshold_s",
        "joint_flashinfer_sampling",
        "sglang_unseeded_chat",
        "sglang_text_chat",
        "max_prefill_tokens",
        "hybrid_p0",
    }
    if settings.get("hybrid_p0") is True:
        supported.update({"remote_parking_cap", "hybrid_admission", "hybrid_bypass_quota"})
    if unknown := set(settings) - supported:
        raise AgentInferServeError(f"Unknown agentcache.mori settings: {sorted(unknown)}")
    for key in ("joint_flashinfer_sampling", "sglang_unseeded_chat", "sglang_text_chat", "hybrid_p0"):
        if key in settings and type(settings[key]) is not bool:
            raise AgentInferServeError(f"agentcache.mori.{key} must be a boolean")
    hybrid_p0 = settings.get("hybrid_p0", False)
    cap = settings.get("remote_parking_cap")
    if cap is not None and (type(cap) is not int or cap < 1):
        raise AgentInferServeError("agentcache.mori.remote_parking_cap must be null or a positive integer")
    policy = settings.get("policy", "safe")
    program_options = {
        "interval_seconds": settings.get("interval_seconds", settings.get("scheduler_interval", 5)),
        "policy": policy,
        "aging_threshold_s": settings.get("aging_threshold_s"),
    }
    if hybrid_p0:
        program_options["hybrid_admission"] = settings.get("hybrid_admission", "fair")
        program_options["hybrid_bypass_quota"] = settings.get("hybrid_bypass_quota", 8)
        if program_options["hybrid_admission"] is None:
            raise AgentInferServeError("Hybrid MORI requires a hybrid_admission mode")
    try:
        parse_mori_program_config(program_options)
    except ValueError as exc:
        raise AgentInferServeError(str(exc)) from exc
    if hybrid_p0:
        _configure_kv(namespace, hybrid_p0=True)
    else:
        _configure_kv(namespace)
    # vLLM exposes this parsed Namespace to its API workers as app.state.args.
    namespace.agentinfer_mori_chat_mode = next(
        (key for key in ("sglang_unseeded_chat", "sglang_text_chat") if settings.get(key)), None
    )
    if "joint_flashinfer_sampling" in settings or settings.get("sglang_unseeded_chat"):
        agentcache = {**agentcache, "mori_joint_flashinfer_sampling": settings.get("joint_flashinfer_sampling", True)}
    if "max_prefill_tokens" in settings:
        agentcache = {**agentcache, "mori_max_prefill_tokens": settings["max_prefill_tokens"]}
    # vLLM installs --middleware entries in order; the last wraps the response wire.
    if _MORI_MIDDLEWARE in (getattr(namespace, "middleware", None) or ()):
        namespace.middleware = [name for name in namespace.middleware if name != _MORI_MIDDLEWARE]
    # The EngineCore Program controller consumes these normalized options.
    agentcache = {
        **agentcache,
        "strategy": "mori",
        "mori": program_options,
    }
    if hybrid_p0:
        agentcache["mori_hybrid_p0"] = True
        if cap is not None:
            agentcache["mori_remote_parking_cap"] = cap
    config = _coerce_additional_config(namespace.additional_config)
    namespace.additional_config = {**config, "agentcache": agentcache}
    scheduler_prefix = "MoriHybrid" if hybrid_p0 else "Mori"
    return ServeProfile(
        async_scheduler_cls=f"{_MORI_BRIDGE}.{scheduler_prefix}AsyncSchedulerBridge",
        sync_scheduler_cls=f"{_MORI_BRIDGE}.{scheduler_prefix}SyncSchedulerBridge",
        middlewares=(_MORI_MIDDLEWARE,),
        agentcache_config=agentcache,
    )
