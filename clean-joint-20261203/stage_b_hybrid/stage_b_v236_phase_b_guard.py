"""Schedule Probe 04 and its gated replay with read-only GPU and trace monitoring."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import time

import stage_b_v235_guard as guard
import stage_b_v234_guard as prior

OUT, TREE = guard.OUT, guard.TREE
HEAD = "85026fe660624272eff3c714dad2ee047dfacd72"
PROBE = OUT / "probe-v2-qwen38-04"
REPLAY = OUT / "qwen38-64x32-v2-clean_joint-03"
GATES = ("external_restore_observed", "both_full_boundaries_external",
         "identical_continuation", "distinct_cold_outputs")


def tree():
    state = prior.tree_state()
    if state != {"head": HEAD, "status_porcelain": ""}:
        raise RuntimeError(f"Unexpected worktree state {state}")
    return state


def sample(gpu):
    def query(method, *args):
        guard.checked_cst(gpu)
        return method(*args)

    nv = guard.nv
    handle = query(nv.nvmlDeviceGetHandleByIndex, gpu)
    return dict(gpu=gpu, uuid=query(nv.nvmlDeviceGetUUID, handle),
                name=query(nv.nvmlDeviceGetName, handle),
                sm_pct=query(nv.nvmlDeviceGetUtilizationRates, handle).gpu,
                used_mib=query(nv.nvmlDeviceGetMemoryInfo, handle).used / 2**20,
                compute_pids=sorted(p.pid for p in query(nv.nvmlDeviceGetComputeRunningProcesses, handle)),
                graphics_pids=sorted(p.pid for p in query(nv.nvmlDeviceGetGraphicsRunningProcesses, handle)))


def released(row):
    return row.get("compute_pids") == row.get("graphics_pids") == []


def available(row):
    return released(row) and row["sm_pct"] == 0


def select(preferred):
    while True:
        hour = int(guard.checked_cst()[11:13])
        eligible = range(4, 8) if hour >= 23 or hour < 5 else range(8)
        rows = []
        for gpu in eligible:
            if preferred is not None and gpu != preferred:
                continue
            try:
                rows.append(sample(gpu))
            except (ValueError, guard.nv.NVMLError) as exc:
                print(f"GPU {gpu} preflight sample unavailable: {exc}", flush=True)
        clean = [row for row in rows if available(row)]
        if clean:
            choice = min(clean, key=lambda row: (row["used_mib"], -row["gpu"]))
            confirmed = sample(choice["gpu"])
            if available(confirmed) and confirmed["uuid"] == choice["uuid"]:
                return confirmed, rows
        print(f"CST {guard.checked_cst()} waiting for a clean GPU (preferred={preferred})", flush=True)
        time.sleep(60)


def ownership(dest, row):
    sessions = prior.recorded_sessions(dest)
    result = dict(sessions=sessions, owned_gpu_pids=[], foreign_gpu_pids=[], unresolved_gpu_pids=[])
    for pid in sorted(set(row["compute_pids"]) | set(row["graphics_pids"])):
        try:
            key = "owned_gpu_pids" if os.getsid(pid) in sessions else "foreign_gpu_pids"
        except (ProcessLookupError, PermissionError):
            key = "unresolved_gpu_pids"
        result[key].append(pid)
    return result


class ProbeProgress:
    def __init__(self, dest):
        self.paths = [dest / name for name in ("engine.log", "ready.metrics", "generation-host.json",
                                               "generation-host.log", "engine.metrics", "process-exits.json")]
        self.sizes = {}
        self.last_change = None
        self.max_gap = 0.0
        self.stalls = 0
        self.in_stall = False

    def snapshot(self):
        sizes = {}
        for path in self.paths:
            try:
                sizes[path.name] = path.stat().st_size
            except FileNotFoundError:
                pass
        now = time.monotonic()
        if self.last_change is not None:
            self.max_gap = max(self.max_gap, now - self.last_change)
            if now - self.last_change >= prior.STALL and not self.in_stall:
                self.stalls += 1
                self.in_stall = True
        if sizes != self.sizes:
            self.last_change, self.sizes, self.in_stall = now, sizes, False
        return {"probe_artifact_bytes": sizes, "max_probe_activity_gap_s": self.max_gap,
                "stall_counts": {"probe_artifact_silence": self.stalls} if self.stalls else {}}


def execute(dest, gpu, uuid, cmd):
    progress = ProbeProgress(dest) if dest == PROBE else prior.Progress(dest)
    with dest.with_suffix(".launch.log").open("x", buffering=1) as launch, \
         dest.with_suffix(".checkpoints.jsonl").open("x", buffering=1) as checkpoints:
        print(f"CST {guard.checked_cst(gpu)}\ncommand={shlex.join(cmd)}", file=launch)
        print(json.dumps({"action": "start", "cst": prior.stamp(), "mode": "read-only",
                          "gpu": gpu, "gpu_uuid": uuid, "guard_pid": os.getpid(),
                          "poll_interval_s": prior.INTERVAL, "threshold_s": prior.STALL}), file=checkpoints)
        tree()
        guard.checked_cst(gpu)
        job = subprocess.Popen(cmd, stdout=launch, stderr=subprocess.STDOUT, cwd=TREE, env=guard.ENV)
        print(f"{dest.name} submitted on physical GPU {gpu}. Scheduler PID {job.pid}.", flush=True)
        previous = None
        while True:
            tick = time.monotonic()
            status = job.poll()
            row = {"action": "checkpoint" if status is None else "terminal",
                   "cst": prior.stamp(), "time": time.time(), "scheduler_pid": job.pid,
                   "poll_interval_s": None if previous is None else tick - previous}
            try:
                row.update(progress.snapshot())
            except (OSError, ValueError, KeyError) as exc:
                row["monitor_error"] = f"progress: {exc!r}"
            try:
                gpu_row = sample(gpu)
                if gpu_row["uuid"] != uuid:
                    raise ValueError("Physical GPU UUID changed")
                row.update(ownership(dest, gpu_row), nvml_sm_pct=gpu_row["sm_pct"])
            except (OSError, ValueError, guard.nv.NVMLError) as exc:
                row["monitor_error"] = f'{row.get("monitor_error", "")} NVML: {exc!r}'.strip()
            if status is not None:
                row["gpu_run_exit"] = status
            print(json.dumps(row), file=checkpoints)
            if status is not None:
                print(f"gpu run exit status: {status}\nCST {prior.stamp()}", file=launch)
                guard.terminal_audit(dest, row)
                return status, row
            previous = tick
            try:
                job.wait(timeout=max(0, prior.INTERVAL - (time.monotonic() - tick)))
            except subprocess.TimeoutExpired:
                pass


def launch(dest, limit, args, preferred=None):
    tree()
    selected, samples = select(preferred)
    gpu = selected["gpu"]
    command = ["/usr/bin/gpu", "run", "-G", str(gpu), "-t", limit, "--", guard.PYTHON, *map(str, args)]
    hashes = subprocess.check_output(
        ["sha256sum", args[0], __file__, guard.__file__, prior.__file__, OUT / "run_stage_b_v2.py"],
        text=True,
    )
    state = tree()
    with dest.with_suffix(".preflight.log").open("x") as log:
        print(f"CST {guard.checked_cst(gpu)}", file=log)
        print(f"worktree_HEAD={state['head']}\nworktree_status_porcelain={state['status_porcelain']}", file=log)
        print(f"selected={json.dumps(selected)}\ncommand={shlex.join(command)}", file=log)
        print(hashes, end="", file=log)
        for row in samples:
            print(f"selection_sample={json.dumps(row)}", file=log)
    status, last = execute(dest, gpu, selected["uuid"], command)
    time.sleep(prior.INTERVAL)
    with dest.with_suffix(".post-release-gpu.log").open("x") as log:
        print(f"CST {prior.stamp()}", file=log)
        try:
            followup = sample(gpu)
        except (OSError, ValueError, guard.nv.NVMLError) as exc:
            followup = {"gpu": gpu, "monitor_error": repr(exc)}
        print(json.dumps(followup), file=log)
    return gpu, status, last, followup


def parity_audit(gpu, status, terminal, followup):
    ref = guard.parity.ref
    receipt_path, contract_path = PROBE / "generation-host.json", PROBE / "contract.json"
    receipt, contract = (guard.parity.read(path) for path in (receipt_path, contract_path))
    ready = PROBE / "ready.metrics"
    slots = None
    slot_ref = ref(ready)
    if ready.exists():
        for i, line in enumerate(ready.read_text().splitlines(), 1):
            if line.startswith("vllm:cache_config_info{"):
                slots = int(line.split('num_gpu_blocks="', 1)[1].split('"', 1)[0]) - 1
                slot_ref = ref(ready, i, i)
                break
    gates = [(key, receipt.get(key) is True, receipt.get(key), ref(receipt_path)) for key in GATES]
    gates.append(("usable_gpu_slots", slots == 1483, slots, slot_ref))
    checkpoints = PROBE.with_suffix(".checkpoints.jsonl")
    rows = [json.loads(line) for line in checkpoints.read_text().splitlines()[1:]]
    guard_errors = sum("monitor_error" in row for row in rows)
    foreign = sorted({pid for row in rows for pid in row.get("foreign_gpu_pids", [])})
    unresolved = sorted({pid for row in rows for pid in row.get("unresolved_gpu_pids", [])})
    stalls = sum(terminal.get("stall_counts", {}).values())
    state = prior.tree_state()
    clean_tree = state == {"head": HEAD, "status_porcelain": ""}
    verified_contract = contract.get("revision") == HEAD and str(contract.get("gpu")) in (str(gpu), followup.get("uuid"))
    exits_path = PROBE / "process-exits.json"
    exits = guard.parity.read(exits_path)
    clean_exits = exits.get("generation-host") == exits.get("engine") == 0
    count = sum(ok for _, ok, _, _ in gates)
    passed = (status == 0 and count == 5 and verified_contract and clean_tree and clean_exits
              and released(terminal) and released(followup) and not (guard_errors or stalls or foreign or unresolved))
    with PROBE.with_suffix(".parity-audit.log").open("x") as log:
        print(f"Physical GPU {gpu}. Scheduler exit={status}. {ref(PROBE.with_suffix('.launch.log'))}", file=log)
        for name, ok, value, evidence in gates:
            print(f"{name}={'PASS' if ok else 'FAIL'} ({value}). {evidence}", file=log)
        print(f"Checks passed={count}/5. Probe contract verified={verified_contract}. {ref(contract_path)}", file=log)
        print(f"Guard polls={len(rows)}, errors={guard_errors}, stalls at 180s={stalls}, "
              f"foreign={foreign}, unresolved={unresolved}. {ref(checkpoints)}", file=log)
        print(f"Terminal release={released(terminal)}. Clean worktree={clean_tree}. "
              f"{ref(PROBE.with_suffix('.terminal-audit.log'))}", file=log)
        print(f"Follow-up release={released(followup)}. {ref(PROBE.with_suffix('.post-release-gpu.log'))}", file=log)
        print(f"Child exits={json.dumps(exits)}. {ref(exits_path)}", file=log)
        print(f"Parity gate {'PASS' if passed else 'FAIL'}.", file=log)
    return passed


def main():
    for dest in (PROBE, REPLAY):
        existing = {p for p in OUT.glob(f"{dest.name}.*") if p.name != f"{REPLAY.name}.guard.py"}
        if dest.exists() or existing:
            raise FileExistsError(f"Existing artifacts for {dest}: {sorted(existing)}")
    tree()
    guard.checked_cst()
    guard.nv.nvmlInit()
    try:
        gpu, status, terminal, followup = launch(PROBE, "30m", [OUT / "probe_qwen38_v2.py", "04"])
        passed = parity_audit(gpu, status, terminal, followup)
        print(f"Probe 04 {'PASS' if passed else 'FAIL'}. {PROBE.with_suffix('.parity-audit.log')}", flush=True)
        if not passed:
            return 1
        _, status, _, _ = launch(REPLAY, "3h", [OUT / "run_stage_b_v2.py", "qwen38-64x32", "clean_joint", "03"], gpu)
        print(f"Attempt 03 scheduler exit={status}. {REPLAY.with_suffix('.terminal-audit.log')}", flush=True)
        return status
    finally:
        guard.checked_cst()
        guard.nv.nvmlShutdown()


if __name__ == "__main__":
    raise SystemExit(main())
