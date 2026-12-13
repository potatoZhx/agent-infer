"""Audit each finished worker, then confirm final worktree and GPU release."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
import select
from pathlib import Path
import shlex
import subprocess
import time

import stage_b_v25_dual_worker as run
from stage_b_v25_audit_common import gpu_identity, ref

OUT, PYTHON = run.OUT, run.PYTHON
SCRIPTS = {"gemma3": "stage_b_v25_gemma_audit.py", "qwen38": "stage_b_v25_qwen_audit.py"}


def process(pid):
    try:
        _, stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)
    except FileNotFoundError:
        return None
    fields = stat.split()
    if fields[0] in ("Z", "X"):
        return None
    return fields[19]


def live_sessions(sessions):
    observed = set()
    for row in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = row.read_text().rsplit(")", 1)[1].split()
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        sid = int(fields[3])
        if sid in sessions and fields[0] not in ("Z", "X"):
            observed.add((int(row.parent.name), sid))
    return sorted(observed)


def audits(model, pid, identity):
    if identity is not None and process(pid) == identity:
        try:
            fd = os.pidfd_open(pid)
        except ProcessLookupError:
            pass
        else:
            try:
                poller = select.poll()
                poller.register(fd, select.POLLIN)
                if process(pid) == identity:
                    poller.poll()
            finally:
                os.close(fd)
    dest, _, _, _ = run.workload(model, "replay")
    name = OUT / f"stage-b-v25-{model}-audit.log"
    script = OUT / SCRIPTS[model]
    command = [PYTHON, "-B", str(script)]
    with name.open("x", buffering=1) as log:
        print(f"CST {run.cst()} Worker PID {pid} has exited", file=log)
        print("command=" + shlex.join(command), file=log)
        sources = [script, Path(__file__).resolve(), OUT / "stage_b_v25_audit_common.py",
                   OUT / "stage_b_v234_replay_audit.py", OUT / "stage_b_phase_b03_audit.py"]
        print(subprocess.check_output(["sha256sum", *sources], text=True), end="", file=log)
        outcome = subprocess.run(command, cwd=OUT, env=run.guard.ENV, stdout=log,
                                 stderr=subprocess.STDOUT, check=False)
        print(f"audit_exit={outcome.returncode}\nCST {run.cst()}", file=log)
        for suffix in (".terminal-audit.log", ".terminal-gpu-verification.log", ".post-release-gpu.log"):
            print(ref(dest.with_suffix(suffix)), file=log)
        metrics = dest.with_suffix(".audit-metrics.json")
        if model == "gemma3" and metrics.is_file():
            data = json.loads(metrics.read_text())
            print(f"replay_valid={data['replay_valid']} phase_a_pass={data['phase_a_pass']}", file=log)
            return 0 if data["replay_valid"] else 1
    print(f"{run.cst()} {model} audit_exit={outcome.returncode}. {ref(name)}", flush=True)
    return outcome.returncode


def final_check(models, statuses, log):
    stamp, status, available = run.scheduler_status()
    print(f"CST {stamp}\n{status}", file=log)
    print("audit_exits=" + json.dumps(dict(zip(models, statuses, strict=True))), file=log)
    all_released = True
    for model in models:
        probe = run.workload(model, "probe")[0]
        replay = run.workload(model, "replay")[0]
        gpu, uuid = gpu_identity(probe)
        observed = run.sample(gpu)
        sessions = set()
        scheduler_pids = set()
        for dest in (probe, replay):
            for candidate in (*dest.glob("*.pid"), *dest.glob("*/*.pid")):
                sessions.add(int(candidate.read_text()))
            for checkpoint in run.prior.complete_lines(dest.with_suffix(".checkpoints.jsonl"), 0):
                row = json.loads(checkpoint[1])
                if "scheduler_pid" in row:
                    scheduler_pids.add(row["scheduler_pid"])
        children = live_sessions(sessions)
        schedulers = [pid for pid in sorted(scheduler_pids) if process(pid)]
        idle = run.idle(observed) and observed["uuid"] == uuid and gpu in available
        all_released = all_released and idle and not (children or schedulers)
        print(json.dumps({"model": model, "sample": observed, "scheduler_available": gpu in available,
                          "owned_sessions_checked": sorted(sessions), "live_owned_session_members": children,
                          "live_scheduler_pids": schedulers}), file=log)
    print("final_worktree=" + json.dumps(run.tree()), file=log)
    print(f"branch={run.BRANCH}\nall_released={all_released}", file=log)
    return all_released


def main():
    models = tuple(SCRIPTS)
    workers = {}
    for model in models:
        probe = run.workload(model, "probe")[0]
        checkpoint = probe.with_suffix(".checkpoints.jsonl")
        if not checkpoint.is_file():
            raise RuntimeError(f"Expected started probe: {checkpoint}")
        with checkpoint.open() as log:
            pid = json.loads(log.readline())["guard_pid"]
        workers[model] = pid, process(pid)
    with ThreadPoolExecutor(max_workers=len(models)) as pool:
        futures = [pool.submit(audits, model, *workers[model]) for model in models]
        statuses = [future.result() for future in futures]
    path = OUT / "stage-b-v25-dual.final-release.log"
    run.cst()
    run.nv.nvmlInit()
    try:
        with path.open("x", buffering=1) as log:
            print("selection_evidence=" + ref(run.BASE.with_suffix(".selection.log")), file=log)
            for model, (pid, identity) in workers.items():
                print(json.dumps({"model": model, "worker_pid": pid, "worker_starttime": identity,
                                  "worker_alive": identity is not None and process(pid) == identity}), file=log)
            identities = [gpu_identity(run.workload(model, "probe")[0]) for model in models]
            distinct = len({gpu for gpu, _ in identities}) == len({uuid for _, uuid in identities}) == len(models)
            print(f"distinct_gpus={distinct}", file=log)
            released = final_check(models, statuses, log)
            if not released:
                time.sleep(run.prior.INTERVAL)
                released = final_check(models, statuses, log)
    finally:
        run.nv.nvmlShutdown()
    print(f"{run.cst()} Final released={released}. {ref(path)}", flush=True)
    return int(any(statuses) or not (released and distinct))


if __name__ == "__main__":
    raise SystemExit(main())
