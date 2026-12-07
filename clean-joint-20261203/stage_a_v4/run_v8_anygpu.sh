#!/usr/bin/env bash
set -euo pipefail

aegis_script=$(realpath -- "${BASH_SOURCE[0]}")
aegis_audit=$(dirname -- "$aegis_script")
aegis_root=/data/zx/agent-kvc
aegis_worktree="$aegis_root/.worktrees/clean-joint-v8-20261207"
aegis_archive="$aegis_root/results/mori-design-parity-20261128/pass-2/runs"
aegis_python=/data/zx-envs/agentinfer-vllm-0.31.0/bin/python
aegis_mode=dry
aegis_experiment=stage-a
aegis_workload=all
aegis_replica=false
aegis_port=43171
aegis_repeats=4
aegis_gpu_id=
aegis_note=clean-joint-stage-a

usage() {
    printf '%s\n' "Usage: $0 [--dry-run | --execute] [--mode stage-a] --gpu-id 4|5|6|7 [--note STR] [--workload all|swe|agentx64] [--replica-first] [--port N] [--repeats N]"
}
while (($#)); do
    case "$1" in
        --dry-run) aegis_mode=dry; shift ;;
        --execute) aegis_mode=submit; shift ;;
        --gpu-worker) aegis_mode=worker; shift ;;
        --gpu-id) aegis_gpu_id="${2-}"; [[ "$aegis_gpu_id" =~ ^([0-7]|auto)$ ]] || exit 2; shift 2 ;;
        --note) aegis_note="${2:?missing note}"; shift 2 ;;
        --mode) aegis_experiment="${2:?missing experiment mode}"; shift 2 ;;
        --workload) aegis_workload="${2:?missing workload}"; shift 2 ;;
        --port) aegis_port="${2:?missing port}"; shift 2 ;;
        --repeats) aegis_repeats="${2:?missing repeats}"; shift 2 ;;
        --replica-first) aegis_replica=true; shift ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
done
case "$aegis_workload" in all|swe|agentx64) ;; *) usage >&2; exit 2 ;; esac
[[ "$aegis_port" =~ ^[0-9]{1,5}$ ]] && ((10#$aegis_port >= 1024 && 10#$aegis_port < 65536)) || exit 2
[[ "$aegis_repeats" =~ ^[1-9][0-9]?$ ]] || exit 2
case "$aegis_experiment" in
    stage-a)
        if [[ "$aegis_replica" != false || "$aegis_repeats" -lt 1 ]]; then
            printf '%s\n' 'Stage A uses four balanced crossover pairs with Replica-First off.' >&2
            exit 2
        fi ;;
    *) usage >&2; exit 2 ;;
esac
if [[ "$aegis_mode" == worker ]]; then
    if [[ ! "${CUDA_VISIBLE_DEVICES:-}" =~ ^[0-7]$ || ( -n "$aegis_gpu_id" && "$aegis_gpu_id" != "auto" && "$aegis_gpu_id" != "$CUDA_VISIBLE_DEVICES" ) ]]; then
        printf '%s\n' 'Worker requires a single GPU in 0–7 matching --gpu-id.' >&2
        exit 2
    fi
    aegis_gpu_id="$CUDA_VISIBLE_DEVICES"
fi
if [[ ! "$aegis_gpu_id" =~ ^([0-7]|auto)$ ]]; then
    printf '%s\n' '--gpu-id must be one of 0..7.' >&2
    exit 2
fi

if [[ "$aegis_gpu_id" == auto ]]; then
    aegis_gpu=(gpu run --gpus 1 -n "$aegis_note" -- "$aegis_script" --gpu-worker
               --gpu-id auto --workload "$aegis_workload" --port "$aegis_port" --repeats "$aegis_repeats")
else
    aegis_gpu=(gpu run --gpu-ids "$aegis_gpu_id" -n "$aegis_note" -- "$aegis_script" --gpu-worker
               --gpu-id "$aegis_gpu_id" --workload "$aegis_workload" --port "$aegis_port" --repeats "$aegis_repeats")
fi
if [[ "$aegis_experiment" != ab ]]; then
    aegis_gpu+=(--mode "$aegis_experiment")
fi
if [[ "$aegis_replica" == true ]]; then
    aegis_gpu+=(--replica-first)
fi
if [[ "$aegis_mode" != worker ]]; then
    aegis_cpu=(env CUDA_VISIBLE_DEVICES= taskset -c 96-111)
else
    aegis_cpu=()
fi

"${aegis_cpu[@]}" "$aegis_python" -B - "$aegis_mode" "$aegis_workload" "$aegis_port" "$aegis_replica" "$aegis_repeats" "$aegis_audit" "$aegis_worktree" "$aegis_archive" "$aegis_gpu_id" "$aegis_experiment" <<'PY'
import csv
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from threading import Event, Thread
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

mode, workload, port, replica, repeats, audit, worktree, archive, gpu_id, experiment_mode = sys.argv[1:]
audit, worktree, archive = map(Path, (audit, worktree, archive))
sys.path.insert(0, str(audit))
from extract_gpu_ab import ARMS_BY_MODE, crossover_orders

arms = ARMS_BY_MODE[experiment_mode]
orders = [["clean_joint"]] * int(repeats)
cells = {"swe": "swebench-01", "agentx64": "finish64-01"}
chosen = tuple(cells) if workload == "all" else (workload,)
url = f"http://127.0.0.1:{int(port)}"

def command(directory, name):
    return shlex.split((directory / name).read_text())

def option(argv, flag):
    return argv[argv.index(flag) + 1]

def set_option(argv, flag, value):
    argv[argv.index(flag) + 1] = value

def digest(path):
    with path.open("rb") as data:
        return hashlib.file_digest(data, "sha256").hexdigest()

def ready_plan():
    jobs = {}
    for name in chosen:
        source = archive / cells[name]
        engine = command(source, "engine.command")
        client = command(source, "client.command")
        assert Path(engine[0]).is_file() and Path(client[0]).is_file()
        assert Path(option(engine, "serve")).is_dir()
        assert option(engine, "--tensor-parallel-size") == "1"
        assert option(engine, "--agentinfer-strategy") == "mori"
        kv = json.loads(option(engine, "--kv-transfer-config"))
        contract = json.loads((source / "capacity.json").read_bytes())
        assert (int(option(engine, "--num-gpu-blocks-override")) - 1) * int(option(engine, "--block-size")) == contract["total_tokens_capacity"]
        inputs = [source / file for file in ("engine.command", "client.command", "capacity.json", "engine-environment.json")]
        if name == "swe":
            inputs.extend([Path(client[1]), Path(client[2]) / "manifest.json", Path(client[2]) / "replay-plan.json"])
            client[3:6] = [url, url, "{cell_output}/replay"]
            if experiment_mode in ("aging-ablation", "aging-60s-confirm", "stage-a"):
                wrapper = worktree.parent.parent / "results/joint-sched-kvc-local-20261201/stage0_audit/swe_trace_client.py"
                inputs.append(wrapper)
                client.insert(1, str(wrapper))
        else:
            frozen = json.loads((source / "contract.json").read_bytes())
            for key, hash_key in (("plan", "plan_sha256"), ("recipes", "recipe_sha256")):
                path = Path(frozen[key])
                assert digest(path) == frozen[hash_key]
                inputs.append(path)
            inputs.append(Path(client[2]))
            client[4:6] = [url, "{cell_output}"]
        set_option(engine, "--port", str(int(port)))
        profiles = {}
        for arm in arms:
            strategy = {"mori_safe_relief": "mori_safe", "clean_joint": "clean_joint"}[arm]
            argv = engine.copy()
            set_option(argv, "--agentinfer-strategy", strategy)
            extra = json.loads(option(argv, "--additional-config"))
            if strategy == "mori_safe":
                options = {"prefer_backed_hbm_eviction": replica == "true"}
                if experiment_mode in ("aging-ablation", "aging-60s-confirm", "stage-a"):
                    options["aging_threshold_s"] = None if arm == "mori_safe_relief" else (60.0 if arm == "mori_safe_60s" else 30.0)
                extra["agentcache"]["mori_safe"] = options
            if strategy == "clean_joint":
                extra["agentcache"]["clean_joint"] = {"version": "v8"}
            set_option(argv, "--additional-config", json.dumps(extra, separators=(",", ":")))
            profiles[arm] = argv
        jobs[name] = {
            "profiles": profiles, "client": client, "client_reference": str(source),
            "expected_requests": 2435 if name == "swe" else 2151,
            "expected_tasks": 32 if name == "swe" else 64,
            "hbm_tokens": contract["total_tokens_capacity"],
            "dram_tokens": contract["cpu_total_tokens_capacity"],
            "dram_budget_bytes": kv["kv_connector_extra_config"]["cpu_bytes_to_use"],
            "input_sha256": {str(path): digest(path) for path in inputs},
            "server_env": json.loads((source / "engine-environment.json").read_bytes()),
        }
        if name == "swe" and experiment_mode == "stage-a":
            jobs[name]["require_task_timing"] = True
    return jobs

def wait_health(server):
    for _ in range(600):
        if server.poll() is not None:
            raise RuntimeError(f"engine exited during initialization: {server.returncode}")
        try:
            with urlopen(f"{url}/health", timeout=2) as response:
                if response.status == 200:
                    return
        except (OSError, URLError):
            pass
        time.sleep(2)
    raise TimeoutError("engine did not become healthy")

def stop(server):
    try:
        os.killpg(server.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        server.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(server.pid, signal.SIGKILL)
        server.wait()

def smi(query, kind="gpu"):
    result = subprocess.run(["nvidia-smi", f"--id={gpu_id}", f"--query-{kind}={query}",
                             "--format=csv,noheader"], text=True, capture_output=True, check=True, timeout=12)
    return [[field.strip() for field in row] for row in csv.reader(result.stdout.splitlines()) if row and row[0] != "No running processes found"]

def allocation():
    (index, uuid, name, memory), = smi("index,uuid,name,memory.total")
    if index != gpu_id or not re.fullmatch(r"GPU-[0-9a-fA-F-]{36}", uuid):
        raise RuntimeError(f"Physical GPU identity mismatch: {index}, {uuid}")
    return {"index": int(index), "uuid": uuid, "name": name, "memory_total": memory}

def save_endpoint(path, endpoint):
    with urlopen(f"{url}/{endpoint}", timeout=15) as response:
        path.write_bytes(response.read())

def sample(destination, stop_event, server_pid, uuid):
    sample_gpu_at = sample_prom_at = 0.0
    with (destination / "gpu-telemetry.jsonl").open("a", buffering=1) as telemetry, (
        destination / "metrics-timeline.prom"
    ).open("a", buffering=1) as metrics:
        while not stop_event.is_set():
            now = time.monotonic()
            if now >= sample_gpu_at:
                sample_gpu_at = now + 5
                row = {"t_ns": time.monotonic_ns(), "wall_time_ns": time.time_ns(), "gpu_uuid": uuid}
                try:
                    timestamp, util, memory, clock, throttle = smi(
                        "timestamp,utilization.gpu,memory.used,clocks.sm,clocks_throttle_reasons.active"
                    )[0]
                    processes = []
                    for device, pid, name, memory_used in smi(
                        "gpu_uuid,pid,process_name,used_memory", kind="compute-apps"
                    ):
                        if device != uuid:
                            raise RuntimeError(f"Unexpected process GPU UUID: {device}")
                        pid = int(pid)
                        try:
                            owner = os.getpgid(pid) == server_pid
                        except ProcessLookupError:
                            owner = None
                        processes.append({"pid": pid, "name": name, "memory": memory_used, "in_cell": owner})
                    row.update(timestamp=timestamp, utilization=util, memory=memory, sm_clock=clock,
                               throttle=throttle, processes=processes,
                               competing_pids=[proc["pid"] for proc in processes if proc["in_cell"] is False])
                except (ValueError, IndexError, OSError, subprocess.SubprocessError, RuntimeError) as exc:
                    row["error"] = str(exc)
                telemetry.write(json.dumps(row, separators=(",", ":")) + "\n")
            if now >= sample_prom_at:
                sample_prom_at = now + 15
                metrics.write(f"\n# scrape_monotonic_ns {time.monotonic_ns()}\n")
                try:
                    with urlopen(f"{url}/metrics", timeout=5) as response:
                        metrics.write(response.read().decode("utf-8") + "\n")
                except OSError as exc:
                    metrics.write(f"# scrape_error {exc!s}\n")
            clog = destination / "client.log"
            if clog.exists():
                txt = clog.read_text(errors="ignore")
                if "_DependencyFailed" in txt or "ReadTimeout" in txt or "ConnectTimeout" in txt:
                    (destination / "watchdog_abort.txt").write_text("Aborted by watchdog: client failure/timeout detected\n")
                    try:
                        os.killpg(server_pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    stop_event.set()
                    break
            stop_event.wait(max(0.0, min(sample_gpu_at, sample_prom_at) - time.monotonic()))

def run_cell(job, strategy, destination, pair_gpu):
    destination.mkdir(parents=True)
    device = allocation()
    (destination / "gpu-allocation.json").write_text(json.dumps(
        {**device, "worker_cuda_visible_devices": gpu_id, "engine_cuda_visible_devices": device["uuid"]}, indent=2
    ) + "\n")
    if device != pair_gpu:
        raise RuntimeError("GPU allocation changed within a pair")
    engine_source = worktree if strategy == "clean_joint" else worktree.with_name("joint-sched-kvc-20261201")
    env = dict(os.environ, PYTHONPATH=str(engine_source), PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", PYTHONSAFEPATH="1",
               AGENTINFER_POLICY_TRACE_PATH=str(destination / "policy-events.jsonl"),
               AGENTINFER_REPLAY_TRACE_REQUEST_IDS="1")
    for key, value in job["server_env"].items():
        if key in {"CUDA_DEVICE_ORDER", "VLLM_USE_V2_MODEL_RUNNER", "VLLM_USE_FLASHINFER_SAMPLER",
                   "VLLM_SERVER_DEV_MODE", "VLLM_HTTP_TIMEOUT_KEEP_ALIVE"} and value is not None:
            env[key] = str(value)
    # CUDA's ordinal enumeration can differ from nvidia-smi's physical indices.
    server_env = {**env, "CUDA_VISIBLE_DEVICES": device["uuid"]}
    env["CUDA_VISIBLE_DEVICES"] = ""
    # Replay clients expect the frozen pass-2 replay_source agentinfer package (matches pass-2/run.py).
    env["PYTHONPATH"] = "/data/zx/agent-kvc/.worktrees/mori-v2-alignment-fix-20261120" 
    env.pop("PYTHONSAFEPATH", None)
    if experiment_mode in ("aging-ablation", "aging-60s-confirm", "stage-a"):
        server_env["AGENTINFER_POLICY_TRACE_VERSION"] = "2"
        env["AGENTINFER_SWE_TASK_TIMING_PATH"] = str(destination / "replay/task-timing.json")
    for key, suffix in (("VLLM_CACHE_ROOT", "vllm"), ("FLASHINFER_WORKSPACE_BASE", "flashinfer"),
                        ("TRITON_CACHE_DIR", "triton"), ("XDG_CACHE_HOME", "xdg")):
        path = destination / "cache" / suffix
        path.mkdir(parents=True)
        env[key] = server_env[key] = str(path)
    # ZMQ IPC sockets require a short (<107 B) path on a local filesystem supporting AF_UNIX.
    short_tmp = Path(tempfile.mkdtemp(prefix="ag-", dir="/tmp"))
    env["TMPDIR"] = server_env["TMPDIR"] = str(short_tmp)
    argv = job["profiles"][strategy]
    with socket.socket() as check_port:
        check_port.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        check_port.bind(("127.0.0.1", int(port)))
    # Format only the deliberate output placeholder. JSON in archived arguments is literal.
    client = [arg.replace("{cell_output}", str(destination)) for arg in job["client"]]
    (destination / "engine.command").write_text(shlex.join(argv) + "\n")
    (destination / "client.command").write_text(shlex.join(client) + "\n")
    with (destination / "engine.log").open("w") as engine_log:
        server = subprocess.Popen(argv, cwd=engine_source, env=server_env, stdout=engine_log, stderr=subprocess.STDOUT,
                                  start_new_session=True)
        stop_event = Event()
        sampler = None
        cell = {"status": "incomplete", "server_pgid": server.pid}
        try:
            wait_health(server)
            endpoint = "agentinfer/mori"
            save_endpoint(destination / "resolved-capacity.json", f"{endpoint}/metrics")
            capacities = json.loads((destination / "resolved-capacity.json").read_bytes())["backends"]
            cache, = (backend["cache_config"] for backend in capacities.values())
            if (cache["total_tokens_capacity"], cache["cpu_total_tokens_capacity"]) != (job["hbm_tokens"], job["dram_tokens"]):
                raise RuntimeError(f"Resolved capacity mismatch: {cache}")
            save_endpoint(destination / "policy-before.json", f"{endpoint}/policy")
            save_endpoint(destination / "metrics-before.prom", "metrics")
            sampler = Thread(target=sample, args=(destination, stop_event, server.pid, device["uuid"]), daemon=True)
            sampler.start()
            cell["client_start_ns"] = time.monotonic_ns()
            cell["client_start_wall_ns"] = time.time_ns()
            with (destination / "client.log").open("w") as client_log:
                subprocess.run(client, cwd=destination, env=env, stdout=client_log, stderr=subprocess.STDOUT, check=True)
            cell["client_end_ns"] = time.monotonic_ns()
            settled = destination / "policy-after.json"
            deadline = time.monotonic() + 30
            while True:
                save_endpoint(settled, f"{endpoint}/policy")
                pending = json.loads(settled.read_bytes())
                if not (pending["pending_h2d"] or pending["pending_d2h"] or pending["gpu_inflight"]):
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError("Native forwards or DMA did not settle after client completion")
                time.sleep(0.25)
            save_endpoint(destination / "metrics-after.prom", "metrics")
            if allocation() != device:
                raise RuntimeError("GPU allocation changed during cell")
            cell["status"] = "complete"
        finally:
            stop_event.set()
            try:
                if sampler is not None:
                    sampler.join()
            finally:
                stop(server)
                shutil.rmtree(short_tmp, ignore_errors=True)
                (destination / "cell.json").write_text(json.dumps(cell, indent=2) + "\n")

jobs = ready_plan()
if mode != "worker":
    plan = {"type": "frozen-cohort-single-card-ab", "repeats": int(repeats), "jobs": jobs}
    if experiment_mode in ("aging-ablation", "aging-60s-confirm", "stage-a"):
        plan.update(mode=experiment_mode, orders=orders)
    print(json.dumps(plan, indent=2))
    sys.exit(0)

def terminate(signum, frame):
    raise KeyboardInterrupt

signal.signal(signal.SIGTERM, terminate)
if gpu_id not in {"0", "1", "2", "3", "4", "5", "6", "7"} or os.environ.get("CUDA_VISIBLE_DEVICES") != gpu_id:
    sys.exit(2)
stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
out = audit / f"gpu_ab_{stamp}_{os.getpid()}"
out.mkdir()
(out / "frozen.json").write_text(json.dumps(jobs, indent=2) + "\n")
manifest = {"repeats": int(repeats), "gpu_id": int(gpu_id), "replica_first": replica == "true",
            "arms": list(arms), "warmup": "fresh-engine-no-client-warmup"}
if experiment_mode in ("aging-ablation", "aging-60s-confirm", "stage-a"):
    manifest.update(mode=experiment_mode, orders=orders)
(out / "experiment.json").write_text(json.dumps(manifest, indent=2) + "\n")
for index, order in enumerate(orders):
    pair_gpu = allocation()
    for name, job in jobs.items():
        for strategy in order:
            if any(digest(Path(path)) != checksum for path, checksum in job["input_sha256"].items()):
                raise RuntimeError("frozen input changed between paired arms")
            run_cell(job, strategy, out / f"pair-{index + 1:02d}" / name / strategy, pair_gpu)
PY

if [[ "$aegis_mode" == submit ]]; then
    exec "${aegis_gpu[@]}"
fi
if [[ "$aegis_mode" == dry ]]; then
    printf '\nBroker command (dry):'
    printf ' %q' "${aegis_gpu[@]}"
    printf '\n'
fi
