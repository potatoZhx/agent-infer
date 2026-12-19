#!/usr/bin/env python3
"""Check Qwen3.8-27B dual-branch host restore and bit parity for CleanJoint v3."""

from __future__ import annotations

import json
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

from v30_dual_tools.diagnostics import capture

from run_stage_b_v3 import (
    EXPECTED_USABLE_SLOTS,
    FIG,
    HOST_BYTES,
    PT_ENV,
    QWEN_OLD,
    Cell,
    extract_usable_gpu_slots,
    fetch_metrics,
    interrupted,
    write_json,
)

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
WORKTREE = ROOT / ".worktrees/clean-joint-stage-b-v2"
MODEL = "/data/models/Qwen3.8-27B"
GATES = (
    "external_restore_observed",
    "both_full_boundaries_external",
    "identical_continuation",
    "distinct_cold_outputs",
)


def main() -> None:
    attempt = sys.argv[1] if len(sys.argv) > 1 else "01"
    dest = OUT / f"probe-v3-qwen38-{attempt}"
    cell = Cell(SimpleNamespace(directory=dest, arm="clean_joint"))
    tmpdir = tempfile.mkdtemp(prefix="ag-qwen38-probe-", dir="/tmp")
    triton_dir = tempfile.mkdtemp(prefix="ag-triton-qwen38-", dir="/tmp")
    cell.env.update(
        OMP_NUM_THREADS="1",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        OPENBLAS_NUM_THREADS="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TMPDIR=tmpdir,
        TRITON_CACHE_DIR=triton_dir,
    )
    cell.default_timeout = 2400

    connector = {
        "kv_connector": "SimpleCPUOffloadConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {"cpu_bytes_to_use": HOST_BYTES, "lazy_offload": False},
    }
    cli = (
        "import sys, agentinfer; "
        "from pathlib import Path; "
        f"assert Path(agentinfer.__file__).resolve().is_relative_to({str(WORKTREE)!r}), agentinfer.__file__; "
        "from agentinfer.agentcache.entrypoints.cli.main import main; "
        "sys.exit(main(['vllm', *sys.argv[1:]]))"
    )
    cmd = [
        str(PT_ENV / "python"),
        "-c",
        cli,
        "serve",
        MODEL,
        "--host",
        "127.0.0.1",
        "--port",
        str(cell.engine_port),
        "--served-model-name",
        "qwen38",
        "--dtype",
        "bfloat16",
        "--chat-template",
        str(FIG / "chat.jinja"),
        "--max-model-len",
        "131072",
        "--max-num-seqs",
        "128",
        "--gpu-memory-utilization",
        "0.885",
        "--max-num-batched-tokens",
        "8192",
        "--enable-prefix-caching",
        "--no-disable-hybrid-kv-cache-manager",
        "--mamba-cache-mode",
        "align",
        "--mamba-ssm-cache-dtype",
        "float32",
        "--limit-mm-per-prompt",
        '{"image":0,"video":0}',
        "--chat-template-content-format",
        "string",
        "--enable-prompt-tokens-details",
        "--kv-transfer-config",
        json.dumps(connector),
        "--agentinfer",
        "--agentinfer-strategy",
        "clean_joint",
        "--additional-config",
        json.dumps({"agentcache": {"strategy": "clean_joint", "stage_b": "v3"}}),
    ]
    expected_slots = EXPECTED_USABLE_SLOTS["qwen38-64x32"]
    write_json(
        dest / "contract.json",
        {
            "probe": "qwen38-dual-branch-host-restore",
            "arm": "clean_joint",
            "agentcache_cfg": {"strategy": "clean_joint", "stage_b": "v3"},
            "model": MODEL,
            "gpu": cell.gpu,
            "engine_url": cell.engine_url,
            "host_cache_bytes": HOST_BYTES,
            "expected_usable_slots": expected_slots,
            "worktree": str(WORKTREE),
            "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=WORKTREE, text=True).strip(),
        },
    )
    try:
        engine = cell.spawn("engine", cmd, {"PYTHONPATH": str(WORKTREE)})
        cell.wait_ready(engine, cell.engine_url + "/health")
        ready_metrics = fetch_metrics(cell.engine_url)
        (dest / "ready.metrics").write_text(ready_metrics)
        num_gpu_blocks, usable_gpu_slots = extract_usable_gpu_slots(ready_metrics)
        assert usable_gpu_slots == expected_slots, (
            f"Expected usable_gpu_slots={expected_slots}, got {usable_gpu_slots} (num_gpu_blocks={num_gpu_blocks})"
        )
        print(f"num_gpu_blocks={num_gpu_blocks} usable_gpu_slots={usable_gpu_slots}", flush=True)
        cell.capture("ready")
        probe = cell.spawn(
            "generation-host",
            [sys.executable, "-B", str(QWEN_OLD / "check_host_branches.py"), cell.engine_url, str(dest)],
        )
        rc = probe.wait(timeout=1800)
        receipt_path = dest / "generation-host.json"
        if not receipt_path.exists():
            raise RuntimeError(f"check_host_branches.py exited {rc} without writing {receipt_path}")
        receipt = json.loads(receipt_path.read_text())
        print(json.dumps(receipt, indent=2), flush=True)
        failed_gates = {name: receipt.get(name) for name in GATES if receipt.get(name) is not True}
        assert not failed_gates, f"Dual-branch gates failed: {failed_gates}; checker exit={rc}"
        if rc != 0:
            raise RuntimeError(f"check_host_branches.py exited {rc}")
        cell.capture("completed")
    finally:
        try:
            if (dest / "health.jsonl").exists():
                capture(cell, dest, qwen_receipt=locals().get("receipt"))
        finally:
            cell.close()


if __name__ == "__main__":
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, interrupted)
    main()
