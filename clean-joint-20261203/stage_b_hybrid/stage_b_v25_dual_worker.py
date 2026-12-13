"""Run the two pinned v2.5 validation tracks and retain scheduler and NVML evidence."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

import stage_b_v235_guard as guard
from stage_b_v236_phase_b_guard import ProbeProgress

OUT, TREE, PYTHON = guard.OUT, guard.TREE, guard.PYTHON
HEAD = "fb3b998783fcede3302b3cd778d95d83f7fb3a18"
BRANCH = "local/clean-joint-stage-b-v2"
EXPECTED = {"head": HEAD, "status_porcelain": ""}
guard.HEAD = guard.parity.HEAD = HEAD
prior, nv = guard.prior, guard.nv
TRACKS = {
    "gemma3": ("17", "20m", 20, "gemma3-40x20-cellB", "15", "2h", 120),
    "qwen38": ("08", "30m", 30, "qwen38-64x32", "07", "3h", 180),
}
BASE = OUT / "stage-b-v25-dual"
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
QWEN_GATES = ("external_restore_observed", "both_full_boundaries_external",
              "identical_continuation", "distinct_cold_outputs")


def cst():
    return subprocess.check_output(
        ["date", "+%Y-%m-%dT%H:%M:%S.%N%:z %Z"], text=True, env=guard.ENV
    ).strip()


def allowed(gpu, minutes, stamp):
    if gpu >= 4:
        return True
    now = datetime.fromisoformat(stamp.split()[0])
    return now.hour >= 5 and now + timedelta(minutes=minutes + 10) < now.replace(
        hour=22, minute=30, second=0, microsecond=0
    )


def scheduler_status():
    stamp = cst()
    status = ANSI.sub("", subprocess.check_output(["/usr/bin/gpu", "status"], env=guard.ENV, text=True))
    available = {int(gpu) for gpu in re.findall(r"^\s*(\d+)\s*│[^│]*\bAVAILABLE\b[^│]*│", status, re.M)}
    return stamp, status, available


def tree():
    state = prior.tree_state()
    branch = subprocess.check_output(["git", "-C", TREE, "branch", "--show-current"], text=True).strip()
    if state != EXPECTED or branch != BRANCH:
        raise RuntimeError(f"Unexpected worktree: {state}, branch={branch}")
    return state


def sample(gpu):
    handle = nv.nvmlDeviceGetHandleByIndex(gpu)
    return dict(prior.gpu_pids(handle), gpu=gpu, uuid=nv.nvmlDeviceGetUUID(handle),
                name=nv.nvmlDeviceGetName(handle), sm_pct=nv.nvmlDeviceGetUtilizationRates(handle).gpu,
                used_mib=nv.nvmlDeviceGetMemoryInfo(handle).used / 2**20)


def idle(row):
    return (row.get("name") == "NVIDIA L20X"
            and row.get("compute_pids") == row.get("graphics_pids") == []
            and row.get("sm_pct") == 0)


def selection(log, excluded=(), minutes=211):
    stamp, status, available = scheduler_status()
    print(f"CST {stamp}\n{status}", file=log)
    rows = []
    for gpu in (7, 6, 5, 4, 3, 2, 1, 0):
        if gpu not in available or not allowed(gpu, minutes, stamp) or gpu in excluded:
            continue
        row = sample(gpu)
        print("selection_sample=" + json.dumps(row), file=log)
        if idle(row):
            rows.append(row)
    return rows


def fresh(dest):
    if dest.exists() or any(OUT.glob(f"{dest.name}.*")):
        raise FileExistsError(f"Existing artifacts for {dest}")


def workload(model, mode):
    probe, probe_limit, probe_minutes, cell, attempt, limit, minutes = TRACKS[model]
    if mode == "probe":
        return OUT / f"probe-v2-{model}-{probe}", probe_limit, probe_minutes, [OUT / f"probe_{model}_v2.py", probe]
    return OUT / f"{cell}-v2-clean_joint-{attempt}", limit, minutes, [OUT / "run_stage_b_v2.py", cell, "clean_joint", attempt]


def preflight(dest, gpu, uuid, limit, minutes, args, worker):
    fresh(dest)
    while True:
        stamp, status, available = scheduler_status()
        if not allowed(gpu, minutes, stamp):
            raise RuntimeError(f"Unsafe reservation horizon for GPU {gpu} at {stamp} ({minutes} minutes)")
        selected = sample(gpu)
        if selected["uuid"] != uuid or selected["name"] != "NVIDIA L20X":
            raise RuntimeError(f"Physical GPU identity changed: {selected}")
        if gpu in available and idle(selected):
            confirmed = sample(gpu)
            if idle(confirmed) and confirmed["uuid"] == uuid:
                break
        print(f"CST {stamp} {dest.name}: waiting for scheduler-available GPU {gpu}, NVML {selected}", file=worker)
        time.sleep(30)
    state = tree()
    command = ["/usr/bin/gpu", "run", "-G", str(gpu), "-t", limit]
    # Cap the queue only on the GPUs subject to the nightly exclusion.
    if gpu < 4:
        command += ["-w", "30s"]
    command += ["--", PYTHON, *map(str, args)]
    paths = [Path(__file__).resolve(), args[0], OUT / "run_stage_b_v2.py",
             OUT / "stage_b_v234_guard.py", OUT / "stage_b_v234_probe_audit.py",
             OUT / "stage_b_v234_replay_audit.py", OUT / "stage_b_phase_b03_audit.py",
             OUT / "stage_b_v235_guard.py", OUT / "stage_b_v236_phase_b_guard.py",
             OUT.parents[1] / "mori-figure5-l20x-20261120" / "run_cell.py",
             OUT.parents[1] / "mori-figure5-l20x-20261120" / "chat.jinja",
             OUT.parents[1] / "qwen38-agentx64-mori-20261201" / "observe.py"]
    if "qwen38" in dest.name:
        paths += [OUT.parents[1] / "qwen38-agentx64-mori-20261201" / name
                  for name in ("check_host_branches.py", "client.py")]
    else:
        paths += [OUT.parents[1] / "mori-hybrid-gemma3-traces-20261201" / "client.py",
                  OUT.parents[1] / "mori-hybrid-gemma3-20261201" / "gemma3.jinja"]
    hashes = subprocess.check_output(["sha256sum", *dict.fromkeys(paths)], text=True)
    with dest.with_suffix(".preflight.log").open("x") as log:
        print(f"CST {cst()}\nworktree_HEAD={state['head']}\nworktree_status_porcelain={state['status_porcelain']}", file=log)
        print(json.dumps(confirmed), file=log)
        print("selected=" + json.dumps(confirmed), file=log)
        print(f"branch={BRANCH}\ncommand={shlex.join(command)}\nreservation_minutes={minutes}", file=log)
        print(hashes, end="", file=log)
        print("selection_samples=" + json.dumps([selected, confirmed]), file=log)
        print(f"gpu_status_cst={stamp}\n{status}", file=log)
    return command


def run(dest, model, mode, gpu, uuid, minutes, command, worker):
    progress = prior.Progress(dest) if mode == "replay" else ProbeProgress(dest)
    handle = nv.nvmlDeviceGetHandleByIndex(gpu)
    with dest.with_suffix(".launch.log").open("x", buffering=1) as launch, \
         dest.with_suffix(".checkpoints.jsonl").open("x", buffering=1) as checkpoints:
        tree()
        stamp = cst()
        if not allowed(gpu, minutes, stamp):
            raise RuntimeError(f"Unsafe reservation horizon for GPU {gpu} at {stamp}")
        print(f"CST {stamp}\ncommand={shlex.join(command)}", file=launch)
        print(json.dumps({"action": "start", "cst": prior.stamp(), "mode": "read-only", "gpu": gpu,
                          "gpu_uuid": uuid, "guard_pid": os.getpid(), "poll_interval_s": prior.INTERVAL,
                          "threshold_s": prior.STALL}), file=checkpoints)
        if not allowed(gpu, minutes, cst()):
            raise RuntimeError(f"Unsafe reservation horizon immediately before submission on GPU {gpu}")
        with subprocess.Popen(command, stdout=launch, stderr=subprocess.STDOUT, cwd=TREE, env=guard.ENV) as job:
            print(f"CST {stamp} Submitted {dest.name} on GPU {gpu} ({uuid}), scheduler_pid={job.pid}", file=worker)
            previous = None
            while True:
                tick = time.monotonic()
                status = job.poll()
                row = {"action": "checkpoint" if status is None else "terminal", "cst": prior.stamp(),
                       "time": time.time(), "scheduler_pid": job.pid,
                       "poll_interval_s": None if previous is None else tick - previous}
                try:
                    row.update(progress.snapshot())
                    row.update(guard.ownership(dest, gpu, handle, model, mode))
                    row["nvml_sm_pct"] = nv.nvmlDeviceGetUtilizationRates(handle).gpu
                except (OSError, ValueError, KeyError, nv.NVMLError) as exc:
                    row["monitor_error"] = repr(exc)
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


def release(dest, suffix, gpu, uuid, settle=False):
    transient = []
    deadline = time.monotonic() + (10 if settle else 0)
    while True:
        stamp = cst()
        try:
            observed = sample(gpu)
        except (OSError, ValueError, nv.NVMLError) as exc:
            observed = {"gpu": gpu, "monitor_error": repr(exc)}
        okay = idle(observed) and observed["uuid"] == uuid
        if okay or time.monotonic() >= deadline:
            break
        transient.append({"cst": stamp, **observed})
        time.sleep(1)
    with dest.with_suffix(suffix).open("x") as log:
        print(f"CST {stamp}\n{json.dumps(observed)}", file=log)
        for row in transient:
            print("settling_sample=" + json.dumps(row), file=log)
    return okay


def probe_audit(dest, model, gpu, uuid, status, row, terminal_idle, followup_idle, clean):
    ref, read = guard.parity.ref, guard.parity.read
    chk, launch = dest.with_suffix(".checkpoints.jsonl"), dest.with_suffix(".launch.log")
    start, *polls = [json.loads(line) for line in chk.read_text().splitlines()]
    gaps = [p["poll_interval_s"] for p in polls if p.get("poll_interval_s") is not None]
    errors = [p for p in polls if "monitor_error" in p]
    foreign = sorted({pid for p in polls for pid in p.get("foreign_gpu_pids", [])})
    unresolved = sorted({pid for p in polls for pid in p.get("unresolved_gpu_pids", [])})
    active = sum(bool(p.get("owned_gpu_pids")) for p in polls)
    stalls = sum(row.get("stall_counts", {}).values())
    coverage = (start["gpu"] == gpu and start["gpu_uuid"] == uuid and start["poll_interval_s"] == 5.0
                and max(gaps, default=float("inf")) < 6 and active > 0
                and sum(p["action"] == "terminal" for p in polls) == 1
                and all(set(p.get("compute_pids", [])) | set(p.get("graphics_pids", []))
                        == set(p.get("owned_gpu_pids", [])) for p in polls))
    checks = {
        "zero_scheduler_exit": status == 0,
        "five_second_guard": coverage and not (errors or foreign or unresolved or stalls),
        "terminal_release": (row.get("compute_pids") == row.get("graphics_pids") == []
                             and row.get("sessions") == {} and terminal_idle and followup_idle),
        "clean_tree": clean,
    }
    with dest.with_suffix(".parity-audit.log").open("x", buffering=1) as log:
        print(f"Physical GPU {gpu} ({uuid}). Scheduler exit={status}. {ref(launch)}", file=log)
        try:
            if model == "gemma3":
                details, checks["historical_parity"] = guard.parity.gemma(dest, gpu, status, launch.read_text())
                print(*details, sep="\n", file=log)
                for arm in ("vanilla", "clean_joint"):
                    arm_dir = dest / arm
                    data = read(arm_dir / "result.json")
                    before, after = data["before"], data["after"]
                    external, h2d, hbm = [after[key] - before[key] for key in (
                        "external_prefix_cache_hits_total", "simple_kv_offload_load_blocks_total",
                        "prefix_cache_hits_total")]
                    cached = data["restored_usage"]["prompt_tokens_details"]["cached_tokens"]
                    checks[f"{arm}_exact_restore"] = (external == data["external_hits"] == cached == 1248
                                                       and h2d == data["loaded_blocks"] == 398 and hbm == 0)
                    exits = read(arm_dir / "process-exits.json")
                    checks[f"{arm}_engine_exit"] = exits == {"engine": 0}
                    print(f"{arm} engine exits={json.dumps(exits)}. {ref(arm_dir / 'process-exits.json')}", file=log)
            else:
                receipt_path, contract_path = dest / "generation-host.json", dest / "contract.json"
                receipt, contract = read(receipt_path), read(contract_path)
                gates = [(key, receipt.get(key) is True, receipt.get(key), ref(receipt_path)) for key in QWEN_GATES]
                ready = dest / "ready.metrics"
                slots = None
                slot_ref = ref(ready)
                if ready.is_file():
                    for number, line in enumerate(ready.read_text().splitlines(), 1):
                        match = re.search(r'\bnum_gpu_blocks="(\d+)"', line) if line.startswith("vllm:cache_config_info{") else None
                        if match:
                            slots, slot_ref = int(match[1]) - 1, ref(ready, number, number)
                            break
                gates.append(("usable_gpu_slots", slots == 1483, slots, slot_ref))
                for name, okay, value, evidence in gates:
                    print(f"{name}={'PASS' if okay else 'FAIL'} ({value}). {evidence}", file=log)
                count = sum(okay for _, okay, _, _ in gates)
                checks["exact_gates"] = count == 5
                checks["contract"] = contract.get("revision") == HEAD and str(contract.get("gpu")) in (str(gpu), uuid)
                print(f"Checks passed={count}/5. Probe contract verified={checks['contract']}. {ref(contract_path)}", file=log)
                exits_path = dest / "process-exits.json"
                exits = read(exits_path)
                checks["child_exits"] = exits == {"engine": 0, "generation-host": 0}
                print(f"Child exits={json.dumps(exits)}. {ref(exits_path)}", file=log)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            checks["artifact_parse"] = False
            print(f"Probe audit could not read required artifacts: {exc!r}", file=log)
        print(f"Guard polls={len(polls)}, owned polls={active}, max interval={max(gaps, default=0):.6f}s, "
              f"errors={len(errors)}, stalls={stalls}, foreign={foreign}, unresolved={unresolved}. {ref(chk)}", file=log)
        print("Terminal and follow-up verification. " + " ".join(ref(dest.with_suffix(s)) for s in (
            ".terminal-audit.log", ".terminal-gpu-verification.log", ".post-release-gpu.log")), file=log)
        print(f"Exact and operational checks {json.dumps(checks)}.", file=log)
        passed = all(checks.values())
        print(f"Parity gate {'PASS' if passed else 'FAIL'}.", file=log)
    return passed


def track(model, gpu, uuid):
    with OUT.joinpath(f"stage-b-v25-{model}-worker.log").open("x", buffering=1) as worker:
        for mode in ("probe", "replay"):
            dest, limit, minutes, args = workload(model, mode)
            command = preflight(dest, gpu, uuid, limit, minutes, args, worker)
            status, row = run(dest, model, mode, gpu, uuid, minutes, command, worker)
            terminal_idle = release(dest, ".terminal-gpu-verification.log", gpu, uuid, settle=True)
            time.sleep(prior.INTERVAL)
            followup_idle = release(dest, ".post-release-gpu.log", gpu, uuid)
            try:
                clean = tree() == EXPECTED
            except RuntimeError as exc:
                clean = False
                print(str(exc), file=worker)
            print(f"CST {cst()} Completed {dest.name}: scheduler_exit={status}, terminal_idle={terminal_idle}, "
                  f"followup_idle={followup_idle}, clean_worktree={clean}", file=worker)
            if mode == "probe":
                passed = probe_audit(dest, model, gpu, uuid, status, row, terminal_idle, followup_idle, clean)
                print(f"CST {cst()} {dest.name}: parity={'PASS' if passed else 'FAIL'}.", file=worker)
                if not passed:
                    print("Replay skipped after the probe gate failed.", file=worker)
                    return 1
            else:
                return 0 if status == 0 and terminal_idle and followup_idle and clean else 1


def run_track(row, model):
    return subprocess.run([PYTHON, "-B", str(Path(__file__).resolve()), model, str(row["gpu"]), row["uuid"]],
                          env=guard.ENV, check=False).returncode


def main():
    cst()
    nv.nvmlInit()
    try:
        if len(sys.argv) > 1:
            return track(sys.argv[1], int(sys.argv[2]), sys.argv[3])
        for model in TRACKS:
            for mode in ("probe", "replay"):
                fresh(workload(model, mode)[0])
        with BASE.with_suffix(".selection.log").open("x", buffering=1) as log:
            print(json.dumps(tree()), file=log)
            print(f"branch={BRANCH}", file=log)
            rows = selection(log)
            if not rows:
                print("No safely schedulable idle L20X GPU. Neither track submitted.", file=log)
                return 2
            first = rows[0]
            if len(rows) >= 2:
                second = rows[1]
                assignment = f"Concurrent assignment: GPU_A={first['gpu']} GPU_B={second['gpu']}"
                print(assignment, file=log)
                print(assignment, flush=True)
                with ThreadPoolExecutor(max_workers=2) as pool:
                    gemma = pool.submit(run_track, first, "gemma3")
                    qwen = pool.submit(run_track, second, "qwen38")
                    exits = (gemma.result(), qwen.result())
            else:
                print(f"Sequential assignment: GPU_A={first['gpu']}, Qwen follows Gemma.", file=log)
                gemma_exit = run_track(first, "gemma3")
                candidates = selection(log, excluded=(first["gpu"],))
                if not candidates:
                    print("No distinct, safely schedulable idle L20X for Qwen after Gemma.", file=log)
                    print(json.dumps(tree()), file=log)
                    return 2
                second = candidates[0]
                print(f"Sequential GPU_B={second['gpu']}", file=log)
                exits = (gemma_exit, run_track(second, "qwen38"))
            print(f"CST {cst()} Worker exits: Gemma={exits[0]} Qwen={exits[1]}", file=log)
            print(json.dumps(tree()), file=log)
            return int(any(exits))
    finally:
        nv.nvmlShutdown()


if __name__ == "__main__":
    sys.exit(main())
