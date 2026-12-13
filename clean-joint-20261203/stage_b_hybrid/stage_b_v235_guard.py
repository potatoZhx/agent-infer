"""Run and audit a single Stage B v2.3.5 reservation from outside the worktree."""
import argparse
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

import pynvml as nv

import stage_b_v234_guard as prior
import stage_b_v234_probe_audit as parity

OUT, TREE = prior.OUT, prior.TREE
HEAD = "58f3a326661052f775b1ddefb7c727a8bfff52ef"
PYTHON = "/data/zx-envs/agentinfer-vllm-0.31.0/bin/python"
ENV = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", TZ="Asia/Shanghai")
DEVICES = (7, 6, 5, 4)
MODELS = {"gemma3": ("14", "20m", "gemma3-40x20-cellB", "12", "2h"),
          "qwen38": ("03", "30m", "qwen38-64x32", "03", "3h")}


def checked_cst(gpu=None):
    stamp = subprocess.check_output(["date", "+%Y-%m-%dT%H:%M:%S.%N%:z %Z"], env=ENV, text=True).strip()
    hour = int(stamp[11:13])
    permitted = range(4, 8) if hour >= 23 or hour < 5 else range(8)
    if gpu is not None and gpu not in permitted:
        raise ValueError(f"Physical GPU {gpu} is forbidden at {stamp}")
    return stamp


def workload(model, mode):
    probe, probe_limit, cell, attempt, limit = MODELS[model]
    if mode == "probe":
        return OUT / f"probe-v2-{model}-{probe}", probe_limit, [str(OUT / f"probe_{model}_v2.py"), probe]
    return (OUT / f"{cell}-v2-clean_joint-{attempt}", limit,
            [str(OUT / "run_stage_b_v2.py"), cell, "clean_joint", attempt])


def required_gate(model, mode):
    if model == "qwen38":
        gate = OUT / "gemma3-40x20-cellB-v2-clean_joint-12.verdict.log"
        if not gate.is_file() or "Phase A PASS. Phase B authorized." not in gate.read_text():
            raise SystemExit("Phase A has not authorized Phase B")
    if mode == "replay":
        probe, _, _ = workload(model, "probe")
        gate = probe.with_suffix(".parity-audit.log")
        if not gate.is_file() or "Parity gate PASS." not in gate.read_text().splitlines():
            raise SystemExit("A passing probe audit is required")


def gpu_sample(gpu):
    checked_cst(gpu)
    handle = nv.nvmlDeviceGetHandleByIndex(gpu)
    row = dict(prior.gpu_pids(handle), gpu=gpu, uuid=nv.nvmlDeviceGetUUID(handle),
               name=nv.nvmlDeviceGetName(handle), sm_pct=nv.nvmlDeviceGetUtilizationRates(handle).gpu,
               used_mib=nv.nvmlDeviceGetMemoryInfo(handle).used / 2**20)
    return handle, row


def preflight(dest, limit, args):
    state = prior.tree_state()
    if state != {"head": HEAD, "status_porcelain": ""}:
        raise SystemExit(f"Unexpected worktree state {state}")
    samples = []
    for gpu in DEVICES:
        handle, row = gpu_sample(gpu)
        samples.append(row)
        if not (row["compute_pids"] or row["graphics_pids"] or row["sm_pct"]):
            break
    else:
        return None, samples
    cmd = ["/usr/bin/gpu", "run", "-G", str(gpu), "-t", limit, "--", PYTHON, *args]
    hashes = subprocess.check_output(
        ["sha256sum", args[0], __file__, prior.__file__], text=True
    )
    with dest.with_suffix(".preflight.log").open("x", buffering=1) as log:
        print(f"CST {checked_cst(gpu)}", file=log)
        print(f"worktree_HEAD={state['head']}\nworktree_status_porcelain={state['status_porcelain']}", file=log)
        print(json.dumps(row), file=log)
        print("command=" + shlex.join(cmd), file=log)
        print(hashes, end="", file=log)
        print(f"selection_samples={json.dumps(samples)}", file=log)
    return (gpu, handle, row["uuid"], cmd), samples


def ownership(dest, gpu, handle, model, mode):
    checked_cst(gpu)
    if mode == "replay" or model == "qwen38":
        return prior.owned_processes(dest, handle)
    sessions = {}
    for arm in ("vanilla", "clean_joint"):
        sessions.update({pid: f"{arm}/{role}" for pid, role in
                         prior.recorded_sessions(dest / arm).items()})
    pids = prior.gpu_pids(handle)
    owned, foreign, unresolved = [], [], []
    for pid in sorted(set(pids["compute_pids"]) | set(pids["graphics_pids"])):
        try:
            (owned if os.getsid(pid) in sessions else foreign).append(pid)
        except (ProcessLookupError, PermissionError):
            unresolved.append(pid)
    return dict(pids, sessions=sessions, owned_gpu_pids=owned, foreign_gpu_pids=foreign,
                unresolved_gpu_pids=unresolved)


def terminal_audit(dest, row):
    with dest.with_suffix(".terminal-audit.log").open("x") as log:
        print(f"CST {row['cst']}\ngpu_run_exit={row['gpu_run_exit']}", file=log)
        print(json.dumps(row), file=log)
        print(json.dumps(prior.tree_state()), file=log)
        exits = dest / "process-exits.json"
        print(f"process_exits={exits.read_text().strip() if exits.exists() else 'see probe arm artifacts'}", file=log)


def run(dest, gpu, handle, uuid, cmd, model, mode):
    state = prior.tree_state()
    if state != {"head": HEAD, "status_porcelain": ""}:
        raise SystemExit(f"Unexpected worktree state before submission {state}")
    progress = prior.Progress(dest)
    with dest.with_suffix(".launch.log").open("x", buffering=1) as launch, \
         dest.with_suffix(".checkpoints.jsonl").open("x", buffering=1) as checkpoints:
        print(f"CST {checked_cst(gpu)}\ncommand={shlex.join(cmd)}", file=launch)
        print(json.dumps({"action": "start", "cst": prior.stamp(), "mode": "read-only",
                          "gpu": gpu, "gpu_uuid": uuid, "guard_pid": os.getpid(),
                          "poll_interval_s": prior.INTERVAL, "threshold_s": prior.STALL}), file=checkpoints)
        checked_cst(gpu)
        job = subprocess.Popen(cmd, stdout=launch, stderr=subprocess.STDOUT, cwd=TREE, env=ENV)
        previous = None
        while True:
            tick = time.monotonic()
            status = job.poll()
            row = {"action": "checkpoint" if status is None else "terminal",
                   "cst": prior.stamp(), "time": time.time(), "scheduler_pid": job.pid,
                   "poll_interval_s": None if previous is None else tick - previous}
            try:
                if mode == "replay":
                    row.update(progress.snapshot())
                row.update(ownership(dest, gpu, handle, model, mode))
                checked_cst(gpu)
                row["nvml_sm_pct"] = nv.nvmlDeviceGetUtilizationRates(handle).gpu
            except (OSError, ValueError, KeyError, nv.NVMLError) as exc:
                row["monitor_error"] = f"{type(exc).__name__}: {exc}"
            if status is not None:
                row["gpu_run_exit"] = status
            print(json.dumps(row), file=checkpoints)
            if status is not None:
                print(f"gpu run exit status: {status}\nCST {prior.stamp()}", file=launch)
                terminal_audit(dest, row)
                return status
            previous = tick
            try:
                job.wait(timeout=max(0, prior.INTERVAL - (time.monotonic() - tick)))
            except subprocess.TimeoutExpired:
                pass


def audit_probe(dest, gpu, model, status):
    parity.HEAD = HEAD
    launch = dest.with_suffix(".launch.log")
    checkpoint = dest.with_suffix(".checkpoints.jsonl")
    rows = [json.loads(line) for line in checkpoint.read_text().splitlines()[1:]]
    last = rows[-1]
    if model == "gemma3":
        report, passed = parity.gemma(dest, gpu, status, launch.read_text())
    else:
        report, passed = parity.qwen(dest, gpu, status)
    release = last.get("compute_pids") == last.get("graphics_pids") == []
    clean = prior.tree_state() == {"head": HEAD, "status_porcelain": ""}
    guard_errors = sum("monitor_error" in row for row in rows)
    foreign = sorted({pid for row in rows for pid in row.get("foreign_gpu_pids", [])})
    unresolved = sorted({pid for row in rows for pid in row.get("unresolved_gpu_pids", [])})
    with dest.with_suffix(".parity-audit.log").open("x") as log:
        print(f"Physical GPU {gpu}. Scheduler exit={status}. {parity.ref(launch)}", file=log)
        print(*report, sep="\n", file=log)
        print(f"Guard polls={len(rows)}, errors={guard_errors}, foreign={foreign}, "
              f"unresolved={unresolved}. {parity.ref(checkpoint)}", file=log)
        print(f"Terminal release={release}; clean worktree={clean}. "
              f"{parity.ref(dest.with_suffix('.terminal-audit.log'))}", file=log)
        print(f"Parity gate {'PASS' if passed else 'FAIL'}.", file=log)
    return 0 if passed else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("mode", choices=("probe", "replay"))
    opt = parser.parse_args()
    required_gate(opt.model, opt.mode)
    dest, limit, args = workload(opt.model, opt.mode)
    if dest.exists() or any(dest.parent.glob(f"{dest.name}.*")):
        raise SystemExit(f"Existing artifacts for {dest}")
    checked_cst()
    nv.nvmlInit()
    try:
        while True:
            selected, samples = preflight(dest, limit, args)
            if selected:
                break
            print(f"{checked_cst()} waiting for a free GPU {json.dumps(samples)}", flush=True)
            time.sleep(60)
        gpu, handle, uuid, cmd = selected
        print(f"{checked_cst(gpu)} selected physical GPU {gpu} for {dest.name}", flush=True)
        status = run(dest, gpu, handle, uuid, cmd, opt.model, opt.mode)
        try:
            _, release = gpu_sample(gpu)
            with dest.with_suffix(".post-release-gpu.log").open("x") as log:
                print(f"CST {checked_cst(gpu)}", file=log)
                print(json.dumps(release), file=log)
        except (OSError, ValueError, nv.NVMLError) as exc:
            print(f"Follow-up GPU release query failed: {exc}", flush=True)
        if opt.mode == "probe":
            return audit_probe(dest, gpu, opt.model, status)
        return status
    finally:
        nv.nvmlShutdown()


if __name__ == "__main__":
    sys.exit(main())
