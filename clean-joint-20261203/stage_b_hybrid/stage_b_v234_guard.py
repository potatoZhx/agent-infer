"""Launch one authorized scheduler command and observe its replay without signaling it."""
import argparse
import json
import os
from collections import Counter
from datetime import datetime
from pathlib import Path
import shlex
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

import pynvml as nv

OUT = Path(__file__).resolve().parent
TREE = OUT.parents[2] / ".worktrees/clean-joint-stage-b-v2"
HEAD = "ee113fca118ec0f7b9c251d0c98ca6f267d89202"
CST = ZoneInfo("Asia/Shanghai")
INTERVAL = 5.0
STALL = 180.0
ATTEMPTS = {
    "gemma3-40x20-cellB": ("11", "2h"),
    "qwen38-64x32": ("03", "3h"),
}


def stamp():
    return datetime.now(CST).isoformat(timespec="milliseconds")


def tree_state():
    git_env = dict(os.environ, GIT_OPTIONAL_LOCKS="0")
    return {
        "head": subprocess.check_output(["git", "-C", TREE, "rev-parse", "HEAD"], text=True).strip(),
        "status_porcelain": subprocess.check_output(
            ["git", "-C", TREE, "status", "--porcelain"], env=git_env, text=True
        ).rstrip(),
    }


def gpu_pids(handle):
    return {
        "compute_pids": sorted(p.pid for p in nv.nvmlDeviceGetComputeRunningProcesses(handle)),
        "graphics_pids": sorted(p.pid for p in nv.nvmlDeviceGetGraphicsRunningProcesses(handle)),
    }


def recorded_sessions(dest):
    sessions = {}
    for role in ("engine", "client", "observer"):
        try:
            pid = int((dest / f"{role}.pid").read_text())
            if os.getsid(pid) == pid:
                sessions[pid] = role
        except (FileNotFoundError, ProcessLookupError, ValueError):
            pass
    return sessions


def owned_processes(dest, handle):
    procs = gpu_pids(handle)
    sessions = recorded_sessions(dest)
    owned, foreign, unresolved = [], [], []
    for pid in sorted(set(procs["compute_pids"]) | set(procs["graphics_pids"])):
        try:
            role = sessions.get(os.getsid(pid))
        except (ProcessLookupError, PermissionError):
            unresolved.append(pid)
        else:
            (owned if role else foreign).append(pid)
    return dict(procs, sessions=sessions, owned_gpu_pids=owned, foreign_gpu_pids=foreign,
                unresolved_gpu_pids=unresolved)


def complete_lines(path, offset):
    if not path.exists():
        return
    with path.open("rb") as stream:
        stream.seek(offset)
        while (raw := stream.readline()).endswith(b"\n"):
            yield stream.tell(), raw


class Progress:
    def __init__(self, dest):
        self.dest = dest
        self.counts = Counter()
        self.stalls = Counter()
        self.in_flight = set()
        self.offset = self.physical_offset = 0
        self.trace_lines = self.physical_lines = 0
        self.started = self.ended = self.last_progress = self.last_event = None
        self.last_physical = self.zero_start = None
        self.max_event_gap = self.max_trace_gap = self.max_zero_span = self.max_nvml_interval = 0.0
        self.event_stalled = self.trace_stalled = self.zero_stalled = False

    def trace(self):
        for offset, raw in complete_lines(self.dest / "events.jsonl", self.offset):
            row = json.loads(raw)
            self.offset = offset
            self.trace_lines += 1
            event, ts = row["event"], row["unix_s"]
            self.counts[event] += 1
            if self.last_event is not None and self.ended is None:
                gap = ts - self.last_event
                self.max_trace_gap = max(self.max_trace_gap, gap)
                if gap >= STALL and not self.trace_stalled:
                    self.stalls["trace_silence"] += 1
                    self.trace_stalled = True
            self.last_event = ts
            if event == "window_start":
                self.started = ts
            if self.in_flight and self.last_progress is not None and self.ended is None:
                self.event_gap(ts)
            if event == "send":
                if not self.in_flight:
                    self.last_progress = ts
                self.in_flight.add(row["request"])
            elif event in ("first_token", "response"):
                self.last_progress = ts
                self.event_stalled = False
                if event == "response":
                    self.in_flight.discard(row["request"])
                    if row["status"] != 200 or not row["done"] or not row["token_match"] or row["error"]:
                        self.counts["invalid_responses"] += 1
            elif event == "window_end":
                self.ended = ts
            self.trace_stalled = False

    def event_gap(self, ts):
        gap = ts - self.last_progress
        self.max_event_gap = max(self.max_event_gap, gap)
        if gap >= STALL and not self.event_stalled:
            self.stalls["in_flight_no_first_token_or_response"] += 1
            self.event_stalled = True

    def physical(self):
        # Keep unclassified observations until the trace brackets them. This also
        # excludes an NVML row written just after replay ends but before the poll.
        if self.started is None or self.last_event is None:
            return
        for offset, raw in complete_lines(self.dest / "physical.tsv", self.physical_offset):
            if raw.startswith(b"unix_s"):
                self.physical_offset = offset
                self.physical_lines += 1
                continue
            ts, _, _, sm = raw.split()
            ts, sm = float(ts), int(sm)
            if self.ended is None and ts > self.last_event:
                break
            self.physical_offset = offset
            self.physical_lines += 1
            if ts < self.started or (self.ended is not None and ts > self.ended):
                continue
            self.counts["replay_nvml_samples"] += 1
            if self.last_physical is not None:
                self.max_nvml_interval = max(self.max_nvml_interval, ts - self.last_physical)
            self.last_physical = ts
            if sm == 0:
                if self.zero_start is None:
                    self.zero_start = ts
                span = ts - self.zero_start
                self.max_zero_span = max(self.max_zero_span, span)
                if span >= STALL and not self.zero_stalled:
                    self.stalls["consecutive_zero_sm"] += 1
                    self.zero_stalled = True
            else:
                self.zero_start = None
                self.zero_stalled = False

    def snapshot(self):
        self.trace()
        self.physical()
        now = time.time()
        if self.started is not None and self.ended is None:
            if self.in_flight:
                self.event_gap(now)
            gap = now - self.last_event
            self.max_trace_gap = max(self.max_trace_gap, gap)
            if gap >= STALL and not self.trace_stalled:
                self.stalls["trace_silence"] += 1
                self.trace_stalled = True
        return {
            "time": now, "cst": stamp(), "counts": dict(self.counts), "in_flight": len(self.in_flight),
            "trace_lines": self.trace_lines, "physical_lines": self.physical_lines,
            "replay_started": self.started, "replay_ended": self.ended,
            "max_event_gap_s": self.max_event_gap, "max_trace_gap_s": self.max_trace_gap,
            "max_nvml_interval_s": self.max_nvml_interval, "max_zero_sm_span_s": self.max_zero_span,
            "stall_counts": dict(self.stalls),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cell", choices=ATTEMPTS)
    parser.add_argument("gpu", type=int, choices=range(4, 8))
    args = parser.parse_args()
    attempt, limit = ATTEMPTS[args.cell]
    dest = OUT / f"{args.cell}-v2-clean_joint-{attempt}"
    assert not dest.exists() and not dest.with_suffix(".started").exists(), f"Existing output for {dest}"
    nv.nvmlInit()
    try:
        handle = nv.nvmlDeviceGetHandleByIndex(args.gpu)
        command = ["/usr/bin/gpu", "run", "-G", str(args.gpu), "-t", limit, "--", sys.executable,
                   str(OUT / "run_stage_b_v2.py"), args.cell, "clean_joint", attempt]
        with dest.with_suffix(".preflight.log").open("x", buffering=1) as log:
            print(f"CST {stamp()}", file=log)
            state = tree_state()
            print(f"worktree_HEAD={state['head']}\nworktree_status_porcelain={state['status_porcelain']}", file=log)
            assert state == {"head": HEAD, "status_porcelain": ""}, state
            gpu = dict(gpu_pids(handle), gpu=args.gpu, uuid=nv.nvmlDeviceGetUUID(handle),
                       name=nv.nvmlDeviceGetName(handle), sm_pct=nv.nvmlDeviceGetUtilizationRates(handle).gpu,
                       used_mib=nv.nvmlDeviceGetMemoryInfo(handle).used / 2**20)
            print(json.dumps(gpu), file=log)
            assert not gpu["compute_pids"] and not gpu["graphics_pids"], gpu
            print("command=" + shlex.join(command), file=log)
            hashes = subprocess.check_output(
                ["sha256sum", OUT / "run_stage_b_v2.py", Path(__file__).resolve()], text=True
            )
            print(hashes, end="", file=log)
        run(dest, handle, command)
    finally:
        nv.nvmlShutdown()


def run(dest, handle, command):
    progress = Progress(dest)
    with dest.with_suffix(".launch.log").open("x", buffering=1) as launch, \
         dest.with_suffix(".checkpoints.jsonl").open("x", buffering=1) as checkpoints:
        print(f"CST {stamp()}\ncommand={shlex.join(command)}", file=launch)
        print(json.dumps({"action": "start", "cst": stamp(), "mode": "read-only", "guard_pid": os.getpid(),
                          "gpu_uuid": nv.nvmlDeviceGetUUID(handle), "poll_interval_s": INTERVAL,
                          "threshold_s": STALL}), file=checkpoints)
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", TZ="Asia/Shanghai")
        job = subprocess.Popen(command, stdout=launch, stderr=subprocess.STDOUT, cwd=TREE, env=env)
        previous = None
        while True:
            tick = time.monotonic()
            status = job.poll()
            phase = "terminal" if status is not None else "checkpoint"
            row = {"action": phase, "cst": stamp(), "time": time.time(), "scheduler_pid": job.pid}
            try:
                row.update(progress.snapshot())
                row.update(owned_processes(dest, handle))
                row["nvml_sm_pct"] = nv.nvmlDeviceGetUtilizationRates(handle).gpu
            except (OSError, ValueError, KeyError, nv.NVMLError) as exc:
                row["monitor_error"] = f"{type(exc).__name__}: {exc}"
            row["poll_interval_s"] = None if previous is None else tick - previous
            if status is not None:
                row["gpu_run_exit"] = status
            print(json.dumps(row), file=checkpoints)
            if status is not None:
                print(f"gpu run exit status: {status}\nCST {stamp()}", file=launch)
                with dest.with_suffix(".terminal-audit.log").open("x", buffering=1) as audit:
                    print(f"CST {stamp()}\ngpu_run_exit={status}", file=audit)
                    print(json.dumps(row), file=audit)
                    print(json.dumps(tree_state()), file=audit)
                    exit_path = dest / "process-exits.json"
                    print(f"process_exits={exit_path.read_text().strip() if exit_path.exists() else 'missing'}",
                          file=audit)
                return
            previous = tick
            try:
                job.wait(timeout=max(0, INTERVAL - (time.monotonic() - tick)))
            except subprocess.TimeoutExpired:
                pass


if __name__ == "__main__":
    main()
