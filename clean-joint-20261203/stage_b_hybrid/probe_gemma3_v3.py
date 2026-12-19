#!/usr/bin/env python3
"""Self-contained Gemma 3 12B IT forced host-restore correctness probe for Stage B v3."""

from __future__ import annotations

import json
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

from v30_dual_tools.diagnostics import capture

import httpx

OUT = Path(__file__).resolve().parent
RESULTS = OUT.parents[1]
ROOT = OUT.parents[2]
WORKTREE = ROOT / ".worktrees/clean-joint-stage-b-v2"
FIG = RESULTS / "mori-figure5-l20x-20261120"
GEMMA_OLD = RESULTS / "mori-hybrid-gemma3-20261201"
sys.path.insert(0, str(FIG))
from run_cell import PT_ENV, Cell, interrupted, write_json  # noqa: E402

MODEL = "/data/models/gemma-3-12b-it"
TEMPLATE = GEMMA_OLD / "gemma3.jinja"
GPU_KV_BYTES = 629_145_600  # 600 MiB
CPU_KV_BYTES = 6_442_450_944  # 6 GiB


def parse_counters(metrics_text: str) -> dict[str, float]:
    keys = (
        "simple_kv_offload_load_blocks_total",
        "external_prefix_cache_hits_total",
        "prefix_cache_hits_total",
    )
    out = dict.fromkeys(keys, 0.0)
    for line in metrics_text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        for key in keys:
            if re.search(rf"(?:^|:){key}(?:\{{|\s)", line):
                try:
                    out[key] += float(line.rsplit(None, 1)[-1])
                except ValueError:
                    pass
    return out


def build_prompt(seed_word: str, repeats: int = 316) -> str:
    return f"Repeat carefully ({seed_word}): " + " ".join(f"{seed_word}{i % 37}" for i in range(repeats))


def run_arm(arm: str, base_dir: Path) -> dict:
    dest = base_dir / arm
    cell = Cell(SimpleNamespace(directory=dest, arm=arm))
    tmpdir = tempfile.mkdtemp(prefix=f"ag-gemma-v2-{arm}-", dir="/tmp")
    triton_dir = tempfile.mkdtemp(prefix=f"ag-triton-v2-{arm}-", dir="/tmp")
    cell.env.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        TMPDIR=tmpdir,
        TRITON_CACHE_DIR=triton_dir,
    )
    connector = {
        "kv_connector": "SimpleCPUOffloadConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {"cpu_bytes_to_use": CPU_KV_BYTES, "lazy_offload": False},
    }
    common = [
        "serve",
        MODEL,
        "--host",
        "127.0.0.1",
        "--port",
        str(cell.engine_port),
        "--served-model-name",
        "gemma",
        "--dtype",
        "bfloat16",
        "--chat-template",
        str(TEMPLATE),
        "--max-model-len",
        "1536",
        "--max-num-seqs",
        "1",
        "--max-num-batched-tokens",
        "512",
        "--kv-cache-memory-bytes",
        str(GPU_KV_BYTES),
        "--enable-prefix-caching",
        "--enable-prompt-tokens-details",
        "--block-size",
        "16",
        "--no-disable-hybrid-kv-cache-manager",
        "--limit-mm-per-prompt",
        '{"image":0}',
        "--kv-transfer-config",
        json.dumps(connector),
    ]
    if arm == "clean_joint":
        cli = (
            "import sys, agentinfer; "
            "assert '/.worktrees/clean-joint-stage-b-v2/' in agentinfer.__file__, agentinfer.__file__; "
            "from agentinfer.agentcache.entrypoints.cli.main import main; "
            "sys.exit(main(['vllm', *sys.argv[1:]]))"
        )
        cmd = [
            str(PT_ENV / "python"),
            "-c",
            cli,
            *common,
            "--agentinfer",
            "--agentinfer-strategy",
            "clean_joint",
            "--additional-config",
            json.dumps({"agentcache": {"strategy": "clean_joint", "stage_b": "v3"}}),
        ]
        env = {"PYTHONPATH": str(WORKTREE)}
    else:
        cmd = [str(PT_ENV / "vllm"), *common]
        env = {}

    write_json(
        dest / "contract.json",
        {
            "probe": "gemma3-v3-forced-restore",
            "arm": arm,
            "worktree": str(WORKTREE),
            "model": MODEL,
            "gpu": cell.gpu,
            "gpu_kv_bytes": GPU_KV_BYTES,
            "cpu_kv_bytes": CPU_KV_BYTES,
            "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=WORKTREE, text=True).strip(),
        },
    )

    try:
        proc = cell.spawn("engine", cmd, env)
        cell.wait_ready(proc, cell.engine_url + "/health")
        cell.capture("ready")

        target_prompt = build_prompt("alpha", 460)
        fillers = [build_prompt(f"filler{i}", 340) for i in range(1, 7)]

        def ask(name: str, text: str, program_id: str | None = None) -> dict:
            body: dict = {
                "model": "gemma",
                "messages": [{"role": "user", "content": text}],
                "temperature": 0,
                "max_tokens": 32,
                "ignore_eos": True,
                "return_token_ids": True,
            }
            if arm == "clean_joint" and program_id:
                body["program_id"] = program_id
            resp = httpx.post(cell.engine_url + "/v1/chat/completions", json=body, timeout=300)
            resp.raise_for_status()
            payload = resp.json()
            write_json(dest / f"{name}.json", payload)
            if arm == "clean_joint" and program_id:
                rel = httpx.post(cell.engine_url + "/programs/release", json={"program_id": program_id}, timeout=30)
                rel.raise_for_status()
                write_json(dest / f"{name}.release.json", rel.json())
            return payload

        cold = ask("cold", target_prompt, "probe-cold")
        hot = ask("hbm", target_prompt, "probe-hbm")

        for idx, text in enumerate(fillers, 1):
            ask(f"filler-{idx}", text, f"probe-filler-{idx}")

        time.sleep(3)
        before_text = httpx.get(cell.engine_url + "/metrics", timeout=30).text
        (dest / "before-restore.metrics").write_text(before_text)
        before = parse_counters(before_text)

        restored = ask("restored", target_prompt, "probe-restored")

        after = before
        for _ in range(15):
            after_text = httpx.get(cell.engine_url + "/metrics", timeout=30).text
            (dest / "after-restore.metrics").write_text(after_text)
            after = parse_counters(after_text)
            if (
                after["simple_kv_offload_load_blocks_total"] > before["simple_kv_offload_load_blocks_total"]
                and after["external_prefix_cache_hits_total"] > before["external_prefix_cache_hits_total"]
            ):
                break
            time.sleep(1)

        cell.capture("completed")
        cold_ids = cold["choices"][0]["token_ids"]
        hbm_ids = hot["choices"][0]["token_ids"]
        restored_ids = restored["choices"][0]["token_ids"]
        result = {
            "arm": arm,
            "cold_usage": cold["usage"],
            "hbm_usage": hot["usage"],
            "restored_usage": restored["usage"],
            "cold_ids": cold_ids,
            "hbm_ids": hbm_ids,
            "restored_ids": restored_ids,
            "equal_hbm_and_restored_ids": hbm_ids == restored_ids,
            "equal_cold_and_restored_ids": cold_ids == restored_ids,
            "before": before,
            "after": after,
            "loaded_blocks": after["simple_kv_offload_load_blocks_total"]
            - before["simple_kv_offload_load_blocks_total"],
            "external_hits": after["external_prefix_cache_hits_total"] - before["external_prefix_cache_hits_total"],
        }
        write_json(dest / "result.json", result)
        assert len(cold_ids) == 32 and len(hbm_ids) == 32 and len(restored_ids) == 32
        assert result["equal_hbm_and_restored_ids"], f"{arm}: hbm != restored"
        assert result["loaded_blocks"] > 0, f"{arm}: loaded_blocks == 0"
        assert result["external_hits"] >= 1024, f"{arm}: external_hits={result['external_hits']}"
        return result
    finally:
        try:
            if arm == "clean_joint" and (dest / "health.jsonl").exists():
                capture(cell, dest)
        finally:
            cell.close()


def main() -> None:
    attempt = sys.argv[1] if len(sys.argv) > 1 else "01"
    base_dir = OUT / f"probe-v3-gemma3-{attempt}"
    base_dir.mkdir(parents=True, exist_ok=False)
    vanilla = run_arm("vanilla", base_dir)
    cj = run_arm("clean_joint", base_dir)
    comparison = {
        "cold_parity": cj["cold_ids"] == vanilla["cold_ids"],
        "hbm_parity": cj["hbm_ids"] == vanilla["hbm_ids"],
        "restored_parity": cj["restored_ids"] == vanilla["restored_ids"],
        "clean_joint_loaded_blocks": cj["loaded_blocks"],
        "clean_joint_external_hits": cj["external_hits"],
        "vanilla_loaded_blocks": vanilla["loaded_blocks"],
        "vanilla_external_hits": vanilla["external_hits"],
    }
    write_json(base_dir / "comparison.json", comparison)
    print(json.dumps(comparison, indent=2))
    assert comparison["cold_parity"] and comparison["hbm_parity"] and comparison["restored_parity"], comparison


if __name__ == "__main__":
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, interrupted)
    main()
