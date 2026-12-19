#!/usr/bin/env python3
"""Self-contained AgentX benchmark runner for Clean-Slate Stage B v3 (from Stage A)."""

from __future__ import annotations

import argparse
import json
import re
import signal
import statistics
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path
from types import SimpleNamespace

from v30_dual_tools.diagnostics import capture

OUT = Path(__file__).resolve().parent
RESULTS = OUT.parents[1]
ROOT = OUT.parents[2]
WORKTREE = ROOT / ".worktrees/clean-joint-stage-b-v2"
FIG = RESULTS / "mori-figure5-l20x-20261120"
GEMMA_OLD = RESULTS / "mori-hybrid-gemma3-traces-20261201"
QWEN_OLD = RESULTS / "qwen38-agentx64-mori-20261201"
sys.path.insert(0, str(FIG))
from run_cell import PT_ENV, REPLAY_SOURCE, Cell, interrupted, write_json  # noqa: E402

HOST_BYTES = 111_247_360_000
EXPECTED_USABLE_SLOTS = {
    "gemma3-40x20-cellB": 49_151,
    "qwen38-64x32": 1_483,
}


def parse_metrics(text: str) -> dict[str, float]:
    keys = (
        "num_preemptions_total",
        "prefix_cache_hits_total",
        "prefix_cache_queries_total",
        "external_prefix_cache_hits_total",
        "external_prefix_cache_queries_total",
        "simple_kv_offload_load_blocks_total",
        "simple_kv_offload_store_blocks_total",
        "kv_cache_usage_perc",
    )
    out: dict[str, float] = {}
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        for key in keys:
            if re.search(rf"(?:^|:){key}(?:\{{|\s)", line):
                try:
                    val = float(line.rsplit(None, 1)[-1])
                    out[key] = out.get(key, 0.0) + val
                except ValueError:
                    pass
    return out


def extract_usable_gpu_slots(ready_metrics: str) -> tuple[int | None, int | None]:
    match = re.search(r'vllm:cache_config_info\{[^}]*\bnum_gpu_blocks="(\d+)"', ready_metrics)
    if not match:
        return None, None
    num_gpu_blocks = int(match.group(1))
    return num_gpu_blocks, max(0, num_gpu_blocks - 1)


def fetch_metrics(url: str) -> str:
    try:
        with urllib.request.urlopen(url + "/metrics", timeout=10) as resp:
            return resp.read().decode()
    except Exception:
        return ""


def summarize(dest: Path, contract: dict) -> dict:
    events = [json.loads(line) for line in (dest / "events.jsonl").open()]
    rows = [r for r in events if r["event"] == "response"]
    sent = [r for r in events if r["event"] == "send"]
    assert {r["request"] for r in sent} == {r["request"] for r in rows}
    n = len(rows)
    assert len({r["request"] for r in rows}) == n == contract["requests"]
    assert all(r["token_match"] and r["status"] == 200 and r["done"] and not r["error"] for r in rows)
    starts = {r["task"]: r["window_s"] for r in events if r["event"] == "slot_admit"}
    ends = [r for r in events if r["event"] == "slot_finish"]
    assert len(ends) == contract["programs"] and all(r["status"] == "completed" and not r["failures"] for r in ends)
    if contract["arm"] in ("mori", "clean_joint"):
        releases = [r for r in events if r["event"] == "release"]
        assert len(releases) == sum(bool(r["terminal"]) for r in sent)
        assert all(r["status"] == 200 and r["released"] for r in releases)
    jcts = [r["window_s"] - starts[r["task"]] for r in ends]
    ttfts = sorted(r["ttft_s"] for r in rows)
    wall = next(r["window_s"] for r in events if r["event"] == "window_end") - events[0]["window_s"]
    q100 = statistics.quantiles(ttfts, n=100)
    samples = [json.loads(line) for line in (dest / "health.jsonl").open()]
    assert not any(s["other_gpu_pids"] for s in samples), "GPU ownership violation"
    physical = [int(s["gpu"].split(",")[5].split()[0]) for s in samples if s["gpu"]]
    ready_metrics = (dest / "ready.metrics").read_text() if (dest / "ready.metrics").exists() else ""
    num_gpu_blocks, usable_gpu_slots = extract_usable_gpu_slots(ready_metrics)
    terminal_metrics = (dest / "terminal.metrics").read_text() if (dest / "terminal.metrics").exists() else ""
    summary = {
        "cell": contract["cell"],
        "arm": contract["arm"],
        "requests": n,
        "programs": len(jcts),
        "num_gpu_blocks": num_gpu_blocks,
        "usable_gpu_slots": usable_gpu_slots,
        "makespan_s": wall,
        "mean_jct_s": statistics.mean(jcts),
        "ttft_p50_s": statistics.median(ttfts),
        "ttft_p95_s": q100[94],
        "ttft_p99_s": q100[98],
        "ttft_max_s": ttfts[-1],
        "gpu_sample_peak_MiB": max(physical) if physical else None,
        "terminal_metrics": parse_metrics(terminal_metrics),
    }
    write_json(dest / "summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("cell", choices=("qwen38-64x32", "gemma3-40x20-cellA", "gemma3-40x20-cellB"))
    parser.add_argument("arm", choices=("vanilla", "pt", "mori", "clean_joint"))
    parser.add_argument("attempt")
    parser.add_argument("--kv-bytes", type=int, default=51_539_607_552)  # 48 GiB default for cellB
    parser.add_argument("--extra-config-json", default="{}")
    parser.add_argument("--no-strict-slots", action="store_true")
    args = parser.parse_args()

    assert WORKTREE.is_dir(), f"Missing Stage B v3 worktree: {WORKTREE}"
    dest = OUT / f"{args.cell}-v3-{args.arm}-{args.attempt}"
    lock = OUT / f"{dest.name}.started"
    lock.touch(exist_ok=False)
    cell = Cell(SimpleNamespace(directory=dest, arm=args.arm))
    tmpdir = tempfile.mkdtemp(prefix=f"ag-v2-{args.cell}-{args.arm}-", dir="/tmp")
    triton_dir = tempfile.mkdtemp(prefix=f"ag-triton-v2-{args.cell}-{args.arm}-", dir="/tmp")
    cell.env.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        TMPDIR=tmpdir,
        TRITON_CACHE_DIR=triton_dir,
    )
    cell.default_timeout = 2400

    is_qwen = args.cell == "qwen38-64x32"
    model = "/data/models/Qwen3.8-27B" if is_qwen else "/data/models/gemma-3-12b-it"
    served_name = "qwen38" if is_qwen else "gemma"
    programs, concurrency, requests = (64, 32, 2151) if is_qwen else (40, 20, 1402)

    connector = {
        "kv_connector": "SimpleCPUOffloadConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {"cpu_bytes_to_use": HOST_BYTES, "lazy_offload": False},
    }
    cli = (
        "import sys, agentinfer; "
        "assert '/.worktrees/clean-joint-stage-b-v2/' in agentinfer.__file__, agentinfer.__file__; "
        "from agentinfer.agentcache.entrypoints.cli.main import main; "
        "sys.exit(main(['vllm', *sys.argv[1:]]))"
    )
    cmd = [str(PT_ENV / "vllm")] if args.arm == "vanilla" else [str(PT_ENV / "python"), "-c", cli]
    cmd += [
        "serve",
        model,
        "--host",
        "127.0.0.1",
        "--port",
        str(cell.engine_port),
        "--served-model-name",
        served_name,
        "--dtype",
        "bfloat16",
        "--chat-template",
        str(FIG / "chat.jinja"),
        "--max-model-len",
        "131072",
        "--max-num-seqs",
        "128",
        "--max-num-batched-tokens",
        "8192",
        "--enable-prefix-caching",
        "--no-disable-hybrid-kv-cache-manager",
        "--chat-template-content-format",
        "string",
        "--enable-prompt-tokens-details",
        "--kv-transfer-config",
        json.dumps(connector),
    ]
    if is_qwen:
        cmd += [
            "--gpu-memory-utilization",
            "0.885",
            "--mamba-cache-mode",
            "align",
            "--mamba-ssm-cache-dtype",
            "float32",
            "--limit-mm-per-prompt",
            '{"image":0,"video":0}',
        ]
    else:
        cmd += ["--block-size", "16", "--limit-mm-per-prompt", '{"image":0}']
        if args.cell == "gemma3-40x20-cellA":
            cmd += ["--gpu-memory-utilization", "0.92"]
        else:
            cmd += ["--kv-cache-memory-bytes", str(args.kv_bytes)]

    env: dict[str, str] = {}
    agentcache_cfg: dict | None = None
    if args.arm == "pt":
        cmd += ["--agentinfer", "--agentinfer-strategy", "progress_ttl"]
        env["PYTHONPATH"] = str(WORKTREE)
    elif args.arm in ("mori", "clean_joint"):
        extra_cfg = json.loads(args.extra_config_json)
        if args.arm == "clean_joint":
            agentcache_cfg = {"strategy": "clean_joint", "stage_b": "v3", **extra_cfg}
            cmd += [
                "--agentinfer",
                "--agentinfer-strategy",
                "clean_joint",
                "--additional-config",
                json.dumps({"agentcache": agentcache_cfg}),
            ]
        else:
            agentcache_cfg = extra_cfg
            cmd += ["--agentinfer", "--agentinfer-strategy", "mori"]
            if agentcache_cfg:
                cmd += ["--additional-config", json.dumps({"agentcache": agentcache_cfg})]
        env["PYTHONPATH"] = str(WORKTREE)

    contract = {
        "cell": args.cell,
        "arm": args.arm,
        "worktree": str(WORKTREE),
        "agentcache_cfg": agentcache_cfg,
        "model": model,
        "programs": programs,
        "concurrency": concurrency,
        "requests": requests,
        "context": 131072,
        "host_cache_bytes": HOST_BYTES,
        "kv_bytes": args.kv_bytes if args.cell == "gemma3-40x20-cellB" else None,
        "expected_usable_slots": EXPECTED_USABLE_SLOTS.get(args.cell),
        "gpu": cell.gpu,
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=WORKTREE, text=True).strip(),
    }
    write_json(dest / "contract.json", contract)

    try:
        cell.observe("start")
        engine = cell.spawn("engine", cmd, env)
        cell.spawn("observer", [sys.executable, "-B", str(QWEN_OLD / "observe.py"), str(dest)])
        cell.wait_ready(engine, cell.engine_url + "/health")
        cell.capture("ready")
        ready_metrics = fetch_metrics(cell.engine_url)
        (dest / "ready.metrics").write_text(ready_metrics)
        num_gpu_blocks, usable_gpu_slots = extract_usable_gpu_slots(ready_metrics)
        expected_slots = EXPECTED_USABLE_SLOTS.get(args.cell)
        if not args.no_strict_slots and expected_slots is not None and usable_gpu_slots != expected_slots:
            raise RuntimeError(
                f"Expected usable_gpu_slots={expected_slots} for {args.cell}, got {usable_gpu_slots} "
                f"(num_gpu_blocks={num_gpu_blocks})"
            )

        client_arm = "candidate" if args.arm in ("mori", "clean_joint") else ("pt" if args.arm == "pt" else "vllm")
        if is_qwen:
            client_cmd = [sys.executable, "-B", str(QWEN_OLD / "client.py"), client_arm, cell.base_url, str(dest)]
        else:
            client_cmd = [
                sys.executable,
                "-B",
                str(GEMMA_OLD / "client.py"),
                "finish40",
                "vanilla" if args.arm == "vanilla" else client_arm,
                cell.base_url,
                cell.engine_url,
                str(dest),
            ]
        client = cell.spawn("client", client_cmd, {"PYTHONPATH": str(REPLAY_SOURCE)})
        metrics_log = (dest / "metrics.jsonl").open("a", buffering=1)
        checked_offset = 0
        try:
            while client.poll() is None:
                try:
                    client.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    cell.observe("replay")
                    m = parse_metrics(fetch_metrics(cell.engine_url))
                    if m:
                        metrics_log.write(json.dumps(m) + "\n")
                    if engine.poll() is not None:
                        raise RuntimeError("engine exited during replay") from None
                    events_path = dest / "events.jsonl"
                    if events_path.exists():
                        with events_path.open("rb") as stream:
                            stream.seek(checked_offset)
                            for raw in stream:
                                if not raw.endswith(b"\n"):
                                    break
                                checked_offset += len(raw)
                                ev = json.loads(raw)
                                if ev["event"] == "response" and (ev["error"] or not ev["token_match"]):
                                    raise RuntimeError(f"Invalid trace response {ev['request']}") from None
        finally:
            metrics_log.close()

        cell.observe("terminal")
        (dest / "terminal.metrics").write_text(fetch_metrics(cell.engine_url))
        if client.returncode:
            raise RuntimeError(f"client exited {client.returncode}")
        if args.arm in ("mori", "clean_joint"):
            with urllib.request.urlopen(cell.base_url + "/programs", timeout=30) as reply:
                write_json(dest / "programs-terminal.json", json.load(reply))
        summary = summarize(dest, contract)
        print(json.dumps(summary, indent=2))
    finally:
        try:
            if args.arm == "clean_joint" and (dest / "health.jsonl").exists():
                capture(cell, dest)
        finally:
            cell.close()


if __name__ == "__main__":
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, interrupted)
    main()
