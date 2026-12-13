"""Record lightweight progress evidence from the latest completed guard rows."""
import json
from pathlib import Path
import re
import sys

from stage_b_v25_closeout import process
from stage_b_v25_dual_worker import BASE, TRACKS, cst, prior, workload

FATAL = re.compile(r"(?:\\bERROR\\b|\\bFATAL\\b|CUDA error|AssertionError|HTTP/1\\.1[\\x22']? [45]\\d\\d)")

def health(model):
    for mode in ("replay", "probe"):
        dest, _, _, _ = workload(model, mode)
        path = dest.with_suffix(".checkpoints.jsonl")
        if path.is_file():
            break
    else:
        return {"model": model, "status": "not submitted"}
    with path.open("rb") as stream:
        lines = [line for line in stream if line.endswith(b"\n")]
    start, row = json.loads(lines[0]), json.loads(lines[-1])
    processes = {role: int(pid) for pid, role in row.get("sessions", {}).items()}
    issues = []
    for target in (dest, dest / "vanilla", dest / "clean_joint"):
        for name in ("engine.log", "client.log", "observer.log", "generation-host.log"):
            log = target / name
            if log.is_file():
                with log.open("rb") as stream:
                    recent = list(enumerate(stream, 1))[-80:]
                issues.extend(f"{log}:{n}-{n}" for n, raw in recent
                              if FATAL.search(raw.decode(errors="replace")))
    return {
        "model": model, "mode": mode, "gpu": start["gpu"], "gpu_uuid": start["gpu_uuid"],
        "sample_cst": row["cst"], "status": row["action"],
        "worker_alive": bool(process(start["guard_pid"])),
        "scheduler_alive": bool(row.get("scheduler_pid") and process(row["scheduler_pid"])),
        "roles_alive": {role: bool(process(pid)) for role, pid in processes.items()},
        "progress": row.get("counts", row.get("probe_artifact_bytes", {})),
        "in_flight": row.get("in_flight"),
        "owned_gpu_pids": row.get("owned_gpu_pids", []), "nvml_sm_pct": row.get("nvml_sm_pct"),
        "foreign_gpu_pids": row.get("foreign_gpu_pids", []),
        "unresolved_gpu_pids": row.get("unresolved_gpu_pids", []),
        "monitor_error": row.get("monitor_error"), "stall_counts": row.get("stall_counts", {}),
        "recent_error_lines": issues, "evidence": f"{path}:{len(lines)}-{len(lines)}",
    }

def main():
    entry = {"cst": cst(), "milestone": sys.argv[1], "tracks": [health(model) for model in TRACKS]}
    with BASE.with_suffix(".health.log").open("a") as log:
        print(json.dumps(entry), file=log)
    print(json.dumps(entry))

if __name__ == "__main__":
    main()
