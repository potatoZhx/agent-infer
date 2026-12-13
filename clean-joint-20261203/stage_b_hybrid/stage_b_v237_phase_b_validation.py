"""Run the Stage B v2.3.7 reservations with the Attempt 03 read-only guard."""

from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import time

import stage_b_v236_phase_b_guard as run


OUT, TREE = run.OUT, run.TREE
HEAD = "21e26082afcafd729cf2967ebb2155d0406622af"
PROBE = OUT / "probe-v2-qwen38-05"
REPLAY = OUT / "qwen38-64x32-v2-clean_joint-04"
REPORT = OUT / "QWEN38_64X32_V2_ATTEMPT04_REPORT.md"
run.HEAD, run.PROBE, run.REPLAY = HEAD, PROBE, REPLAY


def checked_window(gpu, budget):
    stamp = run.guard.checked_cst(gpu)
    now = datetime.fromisoformat(stamp.split()[0])
    if gpu < 4 and now + budget >= now.replace(hour=23, minute=0, second=0, microsecond=0):
        raise ValueError(f"GPU {gpu} reservation would reach the 23:00 CST ban: {stamp}, budget={budget}")
    return stamp


def scheduler_status():
    stamp = run.guard.checked_cst()
    raw = subprocess.check_output(["/usr/bin/gpu", "status"], text=True, env=run.guard.ENV)
    status = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", raw)
    available = {int(gpu) for gpu in re.findall(r"^\s*(\d+)\s*│[^│]*\bAVAILABLE\b[^│]*│", status, re.M)}
    return stamp, status, available


def idle_l20x(row):
    return row["name"] == "NVIDIA L20X" and run.available(row)


def select(budget, preferred=None):
    devices = (3, 7, 6, 5, 4, 0, 1, 2) if preferred is None else (preferred,)
    while True:
        stamp, status, available = scheduler_status()
        for gpu in devices:
            if gpu not in available:
                continue
            try:
                checked_window(gpu, budget)
            except ValueError:
                continue
            sample = run.sample(gpu)
            if idle_l20x(sample):
                return sample, stamp, status
        print(f"CST {stamp} waiting for an eligible idle L20X (same GPU required: {preferred})", flush=True)
        time.sleep(60)


def ownership(dest, row):
    sessions = run.prior.recorded_sessions(dest)
    result = dict(sessions=sessions, compute_pids=row["compute_pids"], graphics_pids=row["graphics_pids"],
                  owned_gpu_pids=[], foreign_gpu_pids=[], unresolved_gpu_pids=[], gpu_pid_sessions={})
    for pid in sorted(set(row["compute_pids"]) | set(row["graphics_pids"])):
        try:
            sid = os.getsid(pid)
        except (ProcessLookupError, PermissionError):
            result["unresolved_gpu_pids"].append(pid)
        else:
            result["gpu_pid_sessions"][pid] = sid
            key = "owned_gpu_pids" if sid in sessions else "foreign_gpu_pids"
            result[key].append(pid)
    return result


def release_sample(dest, gpu, suffix):
    with dest.with_suffix(suffix).open("x") as log:
        print(f"CST {run.guard.checked_cst(gpu)}", file=log)
        try:
            row = run.sample(gpu)
        except (OSError, ValueError, run.guard.nv.NVMLError) as exc:
            row = {"gpu": gpu, "monitor_error": repr(exc)}
        print(json.dumps(row), file=log)
    return row


def launch(dest, timeout, budget, args, expected=None):
    state = run.tree()
    selected, scheduler_stamp, status_text = select(budget, expected["gpu"] if expected else None)
    gpu, uuid = selected["gpu"], selected["uuid"]
    if expected and uuid != expected["uuid"]:
        raise RuntimeError(f"Same-GPU gate failed: {uuid} != {expected['uuid']}")
    command = ["/usr/bin/gpu", "run", "-G", str(gpu), "-t", timeout, "--", run.guard.PYTHON, *map(str, args)]
    inputs = [Path(__file__), OUT / "probe_qwen38_v2.py", OUT / "run_stage_b_v2.py", Path(run.__file__),
              Path(run.guard.__file__), Path(run.prior.__file__), OUT / "stage_b_v234_probe_audit.py",
              OUT / "stage_b_v234_replay_audit.py", OUT / "stage_b_phase_b03_audit.py",
              OUT.parents[1] / "qwen38-agentx64-mori-20261201/check_host_branches.py",
              OUT.parents[1] / "qwen38-agentx64-mori-20261201/client.py",
              OUT.parents[1] / "qwen38-agentx64-mori-20261201/observe.py",
              OUT.parents[1] / "mori-figure5-l20x-20261120/run_cell.py"]
    hashes = subprocess.check_output(["sha256sum", *inputs], text=True)
    confirmed = run.sample(gpu)
    if confirmed["uuid"] != uuid or not idle_l20x(confirmed):
        raise RuntimeError(f"GPU {gpu} changed after scheduler selection: {confirmed}")
    with dest.with_suffix(".preflight.log").open("x") as log:
        print(f"CST {checked_window(gpu, budget)}", file=log)
        print(f"worktree_HEAD={state['head']}\nworktree_status_porcelain={state['status_porcelain']}", file=log)
        print(f"selected={json.dumps(confirmed)}\ncommand={shlex.join(command)}\nwindow_budget={budget}", file=log)
        print(hashes, end="", file=log)
        print(f"scheduler_status_CST={scheduler_stamp}\n{status_text}", file=log)
    checked_window(gpu, budget)
    exit_code, terminal = run.execute(dest, gpu, uuid, command)
    independent = release_sample(dest, gpu, ".terminal-gpu-verification.log")
    time.sleep(run.prior.INTERVAL)
    followup = release_sample(dest, gpu, ".post-release-gpu.log")
    verified = all(run.released(row) and row.get("uuid") == uuid for row in (independent, followup))
    return selected, exit_code, terminal, followup if verified else {}


def main():
    for dest in (PROBE, REPLAY):
        if dest.exists() or any(OUT.glob(f"{dest.name}.*")):
            raise FileExistsError(f"Existing artifacts for {dest}")
    if REPORT.exists():
        raise FileExistsError(REPORT)
    run.tree()
    run.ownership = ownership
    run.guard.checked_cst()
    run.guard.nv.nvmlInit()
    try:
        selected, status, terminal, followup = launch(PROBE, "30m", timedelta(hours=3, minutes=31),
                                                     [OUT / "probe_qwen38_v2.py", "05"])
        passed = run.parity_audit(selected["gpu"], status, terminal, followup)
        print(f"Probe 05 {'PASS' if passed else 'FAIL'}. {PROBE.with_suffix('.parity-audit.log')}", flush=True)
        if not passed:
            return 1
        _, status, _, followup = launch(REPLAY, "3h", timedelta(hours=3, minutes=1),
                                        [OUT / "run_stage_b_v2.py", "qwen38-64x32", "clean_joint", "04"], selected)
        print(f"Attempt 04 scheduler exit={status}; verified GPU release={bool(followup)}", flush=True)
        return status if followup else status or 1
    finally:
        run.guard.checked_cst()
        run.guard.nv.nvmlShutdown()


if __name__ == "__main__":
    raise SystemExit(main())
