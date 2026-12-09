# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Launch the two D3 cells and preserve fail-fast observations."""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from time import monotonic, sleep, time
from urllib.request import urlopen

CELLS = {
    "swe": (7, 43871, 2420.83, 2396.86, 0.80),
    "agentx64": (6, 43872, 2228.08, 2206.02, 0.90),
}
CHECKPOINT_INTERVAL_S = 15
QUOTA_RETRY_S = 60
QUOTA_LIMIT_S = 30 * 60


def read_json(path):
    return json.loads(path.read_bytes())


def tail(path, limit=32768):
    if not path.is_file():
        return ""
    with path.open("rb") as stream:
        stream.seek(max(0, path.stat().st_size - limit))
        return stream.read().decode(errors="replace")


def write_json(path, row):
    path.write_text(json.dumps(row, indent=2) + "\n")


@dataclass
class Cell:
    name: str
    output: Path
    commit: str
    input_tokens: int
    gpu_id: int
    proc: subprocess.Popen
    attempt: int
    folder: Path | None = None
    retry_at: float | None = None
    offset: int = 0
    requests: set = field(default_factory=set)
    prompt_tokens: int = 0
    hit_tokens: int = 0
    anomaly: bool = False

    def discover(self):
        if self.folder is not None:
            return
        candidates = re.findall(r"^D3 cell: (.+)$", tail(self.output / "broker.log"), re.MULTILINE)
        if not candidates:
            return
        candidate = Path(candidates[-1])
        manifest = read_json(candidate.parents[2] / "experiment.json")
        if manifest["git_commit"] != self.commit or manifest["gpu_id"] != self.gpu_id:
            raise RuntimeError(f"Unexpected cell identity in {candidate}")
        self.folder = candidate

    def telemetry(self):
        folder = self.folder
        path = folder / "policy-events.jsonl"
        if not path.is_file():
            return
        with path.open("rb") as stream:
            stream.seek(self.offset)
            while line := stream.readline():
                if not line.endswith(b"\n"):
                    break
                self.offset = stream.tell()
                if b'"event":"native_first_step"' not in line:
                    continue
                row = json.loads(line)
                if row["attempt"] not in self.requests:
                    self.requests.add(row["attempt"])
                    self.prompt_tokens += row["prompt_tokens"]
                    self.hit_tokens += row["hbm_hit_tokens"] + row["dram_hit_tokens"]

    def terminate_engine(self, reason, row):
        trace = os.fsencode(self.folder / "policy-events.jsonl")
        # Authorize the signal with the exact trace destination and the engine
        # command written by this runner. Never identify ownership by a name.
        field = b"AGENTINFER_POLICY_TRACE_PATH=" + trace
        engine = (self.folder / "engine.command").read_text()
        groups = set()
        for process in row.get("gpu", {}).get("processes", ()):
            if not process.get("in_cell"):
                continue
            pid = process["pid"]
            try:
                if field in Path(f"/proc/{pid}/environ").read_bytes().split(b"\0"):
                    groups.add(os.getpgid(pid))
            except OSError:
                continue
        if len(groups) != 1 or f"--port {CELLS[self.name][1]}" not in engine:
            return False
        pgid = groups.pop()
        try:
            marker = self.folder / "watchdog_abort.txt"
            marker.write_text(reason + "\n")
            os.killpg(pgid, signal.SIGTERM)
        except ProcessLookupError:
            return False
        write_json(
            self.output / "anomaly.json",
            {
                **row,
                "reason": reason,
                "server_pgid": pgid,
                "engine_tail": tail(self.folder / "engine.log"),
                "client_tail": tail(self.folder / "client.log"),
            },
        )
        self.anomaly = True
        return True

    def observe(self):
        self.discover()
        row = {"wall_time_s": time(), "broker_status": self.proc.poll(), "cell": str(self.folder)}
        if self.folder is None:
            return row
        status_path = self.folder / "cell.json"
        if status_path.is_file():
            row.update(read_json(status_path))
            return row
        _, port, limit, _, minimum_reuse = CELLS[self.name]
        row["expected_gpu"] = self.gpu_id
        gpu_rows = tail(self.folder / "gpu-telemetry.jsonl").splitlines()
        if gpu_rows and gpu_rows[-1].startswith("{"):
            row["gpu"] = json.loads(gpu_rows[-1])
        if not (self.folder / "client.log").exists():
            return row
        self.telemetry()
        row["requests_with_first_step"] = len(self.requests)
        row["input_tokens_so_far"] = self.prompt_tokens
        row["hit_tokens_so_far"] = self.hit_tokens
        row["reuse"] = self.hit_tokens / max(1, self.prompt_tokens)
        row["final_reuse_upper_bound"] = 1 - (self.prompt_tokens - self.hit_tokens) / self.input_tokens
        events = self.folder / ("replay/requests.jsonl" if self.name == "swe" else "events.jsonl")
        if events.is_file() and events.stat().st_size:
            with events.open() as stream:
                try:
                    first = json.loads(stream.readline())
                except ValueError:
                    first = {}
            for line in reversed(tail(events).splitlines()):
                try:
                    last = json.loads(line)
                    if self.name == "swe":
                        lower = datetime.fromisoformat(last["finished_at"]) - datetime.fromisoformat(
                            first["started_at"]
                        )
                        row["live_makespan_lower_bound_s"] = lower.total_seconds()
                        break
                    if first["event"] == "window_start" and last["event"] == "response":
                        row["live_makespan_lower_bound_s"] = last["unix_s"] - first["unix_s"]
                        break
                except (ValueError, KeyError):
                    continue
        try:
            with urlopen(f"http://127.0.0.1:{port}/agentinfer/mori/policy", timeout=5) as response:
                policy = json.load(response)
            v9 = policy.get("v9", {})
            row["preemptions"] = policy.get("stats", {}).get("preempted_requests", 0)
            row["future_oracle_reads"] = v9.get("future_oracle_reads", policy.get("future_oracle_reads"))
            row["sched_cpu_ns"] = v9.get("sched_cpu_ns")
            row["native_quote_ns"] = v9.get("quote_ns", v9.get("native_quote_ns"))
            row["budget_stops"] = v9.get("anytime_budget_stops")
        except (OSError, ValueError) as exc:
            row["policy_error"] = str(exc)

        preemption = row.get("preemptions") or (self.folder / "watchdog_preemption.txt").is_file()
        reason = None
        if preemption:
            reason = "native preemption"
        elif row.get("future_oracle_reads", 0):
            reason = "future oracle read"
        elif row.get("live_makespan_lower_bound_s", 0) > limit:
            reason = "makespan lower bound exceeded guard"
        elif row["final_reuse_upper_bound"] < minimum_reuse:
            reason = "reuse floor became unattainable"
        if reason and not self.anomaly:
            row["abort"] = reason
            row["signal_delivered"] = self.terminate_engine(reason, row)
        return row


def submit(name, directory, contract, attempt):
    output = directory / name / f"attempt-{attempt:02d}"
    output.mkdir(parents=True)
    with (output / "broker.log").open("w") as log:
        proc = subprocess.Popen(contract["command"], stdout=log, stderr=subprocess.STDOUT)
    return Cell(name, output, contract["commit"], contract["input_tokens"], contract["gpu_id"], proc, attempt)


def quota_rejected(cell):
    return (
        cell.folder is None
        and cell.proc.poll() not in (None, 0)
        and ("Error: task limit reached for " in tail(cell.output / "broker.log"))
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workload", choices=("all", *CELLS), default="all")
    parser.add_argument("--gpu-id", type=int, choices=(6, 7), help="Override the GPU for a single workload")
    args = parser.parse_args()
    if args.workload == "all" and args.gpu_id is not None:
        parser.error("--gpu-id requires a single --workload")
    args.output.mkdir(parents=True, exist_ok=False)
    args.output = args.output.resolve()
    runner = args.results / "stage_a_v4/run_v9_anygpu.sh"
    sys.path.insert(0, str(args.results / "b0_diagnostics/d3"))
    from reduce import client, reduce

    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if subprocess.check_output(["git", "status", "--porcelain"], text=True):
        raise RuntimeError("D3 requires a clean candidate")
    contracts = {}
    for name, (gpu, port, guard, parity, reuse) in CELLS.items():
        if args.workload not in ("all", name):
            continue
        gpu = args.gpu_id if args.gpu_id is not None else gpu
        base = [
            str(runner),
            "--gpu-id",
            str(gpu),
            "--workload",
            name,
            "--mode",
            "stage-a",
            "--port",
            str(port),
            "--note",
            f"clean-joint-v91-d3-{name}-{commit[:8]}",
        ]
        dry = subprocess.check_output([*base, "--dry-run"], text=True)
        contract, _ = json.JSONDecoder().raw_decode(dry)
        source = Path(contract["jobs"][name]["client_reference"])
        tokens = client(source, name)["input_tokens"]
        contracts[name] = {
            "command": [*base, "--execute"],
            "commit": commit,
            "gpu_id": gpu,
            "input_tokens": tokens,
            "makespan_guard_s": guard,
            "parity_s": parity,
            "reuse_floor": reuse,
            "frozen": contract,
        }
    write_json(args.output / "contracts.json", contracts)
    cells = {name: submit(name, args.output, contract, 1) for name, contract in contracts.items()}
    quota_since = {}
    quota_blocked = set()
    checkpoint_at = monotonic()
    with (args.output / "checkpoints.jsonl").open("a", buffering=1) as stream:
        while True:
            pending = False
            for name, cell in cells.items():
                try:
                    observation = cell.observe()
                except (OSError, ValueError) as exc:
                    observation = {"wall_time_s": time(), "monitor_error": str(exc)}
                if quota_rejected(cell):
                    now = monotonic()
                    started = quota_since.setdefault(name, now)
                    if cell.retry_at is None:
                        cell.retry_at = now + QUOTA_RETRY_S
                    observation["quota_wait_s"] = round(now - started, 1)
                    observation["status"] = "waiting_for_broker_quota"
                    if now - started >= QUOTA_LIMIT_S:
                        observation["status"] = "broker_quota_blocked"
                        quota_blocked.add(name)
                    else:
                        pending = True
                        if now >= cell.retry_at:
                            cells[name] = submit(name, args.output, contracts[name], cell.attempt + 1)
                elif cell.proc.poll() is None:
                    pending = True
                stream.write(json.dumps({"workload": name, "attempt": cell.attempt, **observation}) + "\n")
            if not pending:
                break
            checkpoint_at += CHECKPOINT_INTERVAL_S
            sleep(max(0, checkpoint_at - monotonic()))
    if quota_blocked:
        for command in ("status", "queue"):
            with (args.output / f"broker-final-{command}.log").open("w") as log:
                subprocess.run(["gpu", command], stdout=log, stderr=subprocess.STDOUT, check=False, timeout=30)
    verdicts = {}
    for cell in cells.values():
        result = {
            "broker_exit": cell.proc.returncode,
            "cell": str(cell.folder),
            "attempt": cell.attempt,
            "monitor_artifacts": str(cell.output),
        }
        terminal = cell.folder / "cell.json" if cell.folder is not None else None
        if terminal and terminal.is_file():
            result.update(read_json(terminal))
            if result["status"] == "complete":
                try:
                    metrics = reduce(cell.folder, cell.name)
                    write_json(cell.output / "metrics.json", metrics)
                    _, _, guard, parity, reuse = CELLS[cell.name]
                    result["gates"] = {
                        "makespan": metrics["mk_s"] <= guard,
                        "parity": metrics["mk_s"] <= parity,
                        "reuse": metrics["hits_pct"]["total"] >= reuse * 100,
                        "zero_preemptions": not (metrics["preemptions"] or metrics["prom_preemptions"]),
                        "zero_oracle_reads": metrics["v9"]["future_oracle_reads"] == 0,
                        "cpu_p95": metrics["v9"]["sched_cpu_ns"]["p95"] < 500_000,
                        "cpu_p99": metrics["v9"]["sched_cpu_ns"]["p99"] < 8_000_000,
                        "gpu_isolation": metrics["validation"]["gpu_samples_with_no_competitors_or_unknown_gaps"],
                        "prometheus_counters": metrics["validation"]["no_prometheus_counter_resets"],
                    }
                except (OSError, ValueError, RuntimeError, KeyError, AssertionError) as exc:
                    result["reduction_failure"] = str(exc)
        if cell.name in quota_blocked:
            result["status"] = "broker_quota_blocked"
        elif (anomaly := cell.output / "anomaly.json").is_file():
            result["status"] = "aborted"
            result["abort_reason"] = read_json(anomaly)["reason"]
            result["anomaly"] = str(anomaly)
        verdicts[cell.name] = result
    write_json(args.output / "verdicts.json", verdicts)
    print(json.dumps(verdicts, indent=2), flush=True)
    return int(
        any(
            not outcome.get("gates") or not all(passed for key, passed in outcome["gates"].items() if key != "parity")
            for outcome in verdicts.values()
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
