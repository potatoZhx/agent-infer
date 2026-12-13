"""Record external checkpoints for Cell B Attempt 06 without controlling the job."""

import argparse
import json
import os
import runpy
import subprocess
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

CST = ZoneInfo("Asia/Shanghai")
DEST = Path(__file__).resolve().parent / "gemma3-40x20-cellB-v2-clean_joint-06"
RESULTS = DEST.parent
SCHEDULER_LOG = RESULTS / f"{DEST.name}.gpu-run.log"
CHECKPOINTS = RESULTS / f"{DEST.name}.checkpoints.jsonl"
PRIOR_GUARD = RESULTS / "qwen38-64x32-v2-clean_joint-02.guard.py"


def recorded_sessions(dest):
    sessions = {}
    for role in ("engine", "client", "observer"):
        path = dest / f"{role}.pid"
        try:
            pid = int(path.read_text())
            if os.getsid(pid) == pid:
                sessions[pid] = role
        except (FileNotFoundError, ProcessLookupError, ValueError):
            continue
    return sessions


def observe_gpu(gpu_id):
    sessions = recorded_sessions(DEST)
    gpu = subprocess.run(
        ["nvidia-smi", "-i", gpu_id,
         "--query-gpu=uuid,utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=8,
    )
    procs = subprocess.run(
        ["nvidia-smi", "-i", gpu_id,
         "--query-compute-apps=pid,process_name,used_gpu_memory", "--format=csv,noheader"],
        capture_output=True, text=True, timeout=8,
    )
    if gpu.returncode or procs.returncode:
        raise RuntimeError(f"nvidia-smi GPU={gpu.returncode}, compute={procs.returncode}: "
                           f"{gpu.stderr.strip()} {procs.stderr.strip()}")
    uuid, utilization, used_mib = gpu.stdout.strip().split(", ")
    owned, other, unresolved = [], [], []
    for row in procs.stdout.splitlines():
        pid = int(row.split(",")[0])
        try:
            session = os.getsid(pid)
        except (ProcessLookupError, PermissionError):
            unresolved.append(pid)
            continue
        (owned if session in sessions else other).append(pid)
    return {
        "physical_gpu": int(gpu_id),
        "gpu_uuid": uuid,
        "gpu_util_pct": int(utilization),
        "gpu_used_mib": int(used_mib),
        "owned_sessions": sessions,
        "gpu_process_rows": procs.stdout.splitlines(),
        "owned_gpu_pids": owned,
        "other_gpu_pids": other,
        "unresolved_gpu_pids": unresolved,
        "loadavg": Path("/proc/loadavg").read_text().strip(),
    }


def read_scheduler_exit():
    if SCHEDULER_LOG.exists():
        for line in SCHEDULER_LOG.read_text().splitlines(keepends=True):
            if line.startswith("gpu run exit status: ") and line.endswith("\n"):
                return int(line.split()[-1])
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gpu_id", choices=tuple(map(str, range(8))))
    parser.add_argument("launcher_pid", type=int)
    args = parser.parse_args()
    monitor = runpy.run_path(str(PRIOR_GUARD))["Monitor"](DEST)
    with CHECKPOINTS.open("x", buffering=1) as log:
        def write(row):
            print(json.dumps(row), file=log)

        write({
            "time": datetime.now(CST).isoformat(),
            "guard_pid": os.getpid(),
            "launcher_pid": args.launcher_pid,
            "scheduler_log": str(SCHEDULER_LOG),
            "mode": "read-only",
            "checkpoint_interval_s": 60,
            "stall_check_interval_s": 15,
        })
        next_checkpoint = 0.0
        stall_seen = False
        while True:
            try:
                status = read_scheduler_exit()
                record = monitor.snapshot()
                new_stall = record["stall_confirmed"] and not stall_seen
                if new_stall or time.monotonic() >= next_checkpoint or status is not None:
                    record.update(observe_gpu(args.gpu_id))
                    if status is not None:
                        record["gpu_run_exit"] = status
                    write(record)
                    next_checkpoint = time.monotonic() + 60
                stall_seen = record["stall_confirmed"]
                if status is not None:
                    return
                if not Path(f"/proc/{args.launcher_pid}").exists():
                    raise RuntimeError("Launcher exited without a scheduler exit receipt")
            except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
                write({"time": datetime.now(CST).isoformat(), "monitor_error": str(exc)})
                if not Path(f"/proc/{args.launcher_pid}").exists():
                    raise
                if read_scheduler_exit() is not None:
                    raise
            time.sleep(15)


if __name__ == "__main__":
    main()
