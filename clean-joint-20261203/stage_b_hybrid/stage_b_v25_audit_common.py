"""Recompute common Stage B evidence only from saved artifacts."""
from datetime import datetime
import json
import re
import shlex

import stage_b_v234_replay_audit as prior
from stage_b_v25_dual_worker import BRANCH, EXPECTED, HEAD, OUT, PYTHON, allowed, idle, tree, workload

ref = prior.ref


def lf_lines(path):
    if not path.is_file():
        return []
    with path.open("rb") as stream:
        return [line.rstrip(b"\n").decode(errors="replace") for line in stream]


def read_row(path, index):
    rows = prior.lines(path)
    return json.loads(rows[index]) if len(rows) > index else {}


def gpu_identity(dest):
    row = read_row(dest.with_suffix(".checkpoints.jsonl"), 0)
    return row.get("gpu"), row.get("gpu_uuid")


def operational(model):
    probe, _, _, _ = workload(model, "probe")
    replay, _, _, _ = workload(model, "replay")
    gpu, uuid = gpu_identity(replay)
    checks = []
    for mode in ("probe", "replay"):
        dest, limit, minutes, args = workload(model, mode)
        pre_path = dest.with_suffix(".preflight.log")
        pre = prior.lines(pre_path)
        selected = read_row(pre_path, 3)
        launch_path = dest.with_suffix(".launch.log")
        launch = prior.lines(launch_path)
        term_audit = dest.with_suffix(".terminal-audit.log")
        terminal = read_row(term_audit, 2)
        expected = ["/usr/bin/gpu", "run", "-G", str(gpu), "-t", limit]
        if gpu < 4:
            expected += ["-w", "30s"]
        expected += ["--", PYTHON, *map(str, args)]
        command = "command=" + shlex.join(expected)
        available = any(line.split("│")[0].strip() == str(gpu)
                        and re.search(r"\bAVAILABLE\b", line.split("│")[1])
                        for line in pre if "│" in line)
        window_ok = bool(launch and launch[0].startswith("CST ") and allowed(gpu, minutes, launch[0][4:]))
        checks.append((f"{mode.capitalize()} exact blocking command and reservation window",
                       available and window_ok and command in pre and command in launch
                       and selected.get("gpu") == gpu and selected.get("uuid") == uuid and idle(selected),
                       f"GPU {gpu}, {uuid}, wall-clock timeout {limit}", f"{ref(pre_path)} {ref(launch_path)}"))
        checks.append((f"{mode.capitalize()} clean revision before launch and at terminal",
                       f"worktree_HEAD={HEAD}" in pre and "worktree_status_porcelain=" in pre
                       and f"branch={BRANCH}" in pre and read_row(term_audit, 3) == EXPECTED,
                       f"Expected {HEAD}, porcelain empty", f"{ref(pre_path, 1, 6)} {ref(term_audit, 1, 4)}"))
        chk_path = dest.with_suffix(".checkpoints.jsonl")
        start, *rows = prior.json_rows(chk_path)
        gaps = [row["poll_interval_s"] for row in rows if row.get("poll_interval_s") is not None]
        active = sum(bool(row.get("owned_gpu_pids")) for row in rows)
        pids_ok = all("compute_pids" in row and "graphics_pids" in row and "owned_gpu_pids" in row
                      and (set(row["compute_pids"]) | set(row["graphics_pids"])) == set(row["owned_gpu_pids"])
                      and (not row["owned_gpu_pids"] or row["sessions"])
                      and not any(row.get(key) for key in ("foreign_gpu_pids", "unresolved_gpu_pids", "monitor_error"))
                      for row in rows)
        max_gap = max(gaps, default=float("inf"))
        cadence_ok = max_gap < 6
        observed = f"{len(rows):,} polls, {active:,} with owned PIDs, maximum {max_gap:.6f} s"
        coverage_evidence = ref(chk_path)
        if model == "qwen38" and mode == "replay":
            # The historical Phase B audit brackets replay and bounds the full reservation at 180 s.
            active_gaps = [right["poll_interval_s"] for left, right in zip(rows, rows[1:])
                           if left.get("owned_gpu_pids") or right.get("owned_gpu_pids")]
            active_max = max(active_gaps, default=float("inf"))
            cadence_ok = max_gap < start.get("threshold_s", 0)
            observed += f", maximum with an owned GPU PID at either endpoint {active_max:.6f} s"
            slowest = max(range(1, len(rows)), key=lambda i: rows[i]["poll_interval_s"])
            left, right = rows[slowest - 1:slowest + 1]
            if (left["time"] >= terminal.get("replay_ended", float("inf"))
                    and left.get("compute_pids") == left.get("graphics_pids") == []
                    and right.get("compute_pids") == right.get("graphics_pids") == []):
                observed += ", full maximum after replay with empty GPU PID lists"
            coverage_evidence += (f" {ref(chk_path, slowest + 1, slowest + 2)}"
                                  f" {ref(OUT / 'stage_b_phase_b03_audit.py', 170, 178)}")
        checks.append((f"{mode.capitalize()} 5 s guard and session ownership",
                       start.get("gpu") == gpu and start.get("gpu_uuid") == uuid
                       and start.get("poll_interval_s") == 5 and start.get("threshold_s") == 180
                       and cadence_ok and active > 0 and pids_ok and rows[-1] == terminal
                       and sum(row["action"] == "terminal" for row in rows) == 1,
                       observed, coverage_evidence))
        terminal_verify = dest.with_suffix(".terminal-gpu-verification.log")
        followup = dest.with_suffix(".post-release-gpu.log")
        samples = [read_row(path, 1) for path in (terminal_verify, followup)]
        stamps = [prior.lines(path)[0].split()[1] for path in (terminal_verify, followup) if path.is_file()]
        sequence = bool(terminal.get("time") and len(stamps) == 2)
        if sequence:
            first, second = (datetime.fromisoformat(stamp).timestamp() for stamp in stamps)
            sequence = terminal["time"] <= first <= second and second - first >= 4.99
        checks.append((f"{mode.capitalize()} terminal and follow-up NVML release",
                       terminal.get("compute_pids") == terminal.get("graphics_pids") == []
                       and terminal.get("sessions") == {} and sequence
                       and all(row.get("gpu") == gpu and row.get("uuid") == uuid and idle(row) for row in samples),
                       ", ".join(f"compute {row.get('compute_pids')}, graphics {row.get('graphics_pids')}, "
                                 f"SM {row.get('sm_pct')}%" for row in samples),
                       f"{ref(term_audit)} {ref(terminal_verify)} {ref(followup)}"))
    return checks


def stopped_report(model, report):
    probe, _, _, _ = workload(model, "probe")
    replay, _, _, _ = workload(model, "replay")
    worker = OUT / f"stage-b-v25-{model}-worker.log"
    audit = probe.with_suffix(".parity-audit.log")
    launch = probe.with_suffix(".launch.log")
    preflight = probe.with_suffix(".preflight.log")
    parity_rows = prior.lines(audit)
    probe_passed = "Parity gate PASS." in parity_rows
    reason = ("The replay ended before its terminal audit was written." if replay.with_suffix(".launch.log").exists() else
              "The probe passed and the worker stopped before replay submission." if probe_passed else
              "The worker stopped at or before the required probe gate.")
    title = ("Gemma 3 12B Cell B Attempt 15" if model == "gemma3" else "Qwen3.8-27B AgentX 64/32 Attempt 07")
    lines = [f"# CleanJoint Stage B v2.5 · {title}", "",
             f"**Replay metrics unavailable.** {reason} {ref(worker)} {ref(audit)}", "",
             "## Probe and GPU evidence", "", *[row + "  " for row in parity_rows], "",
             f"{ref(preflight)} {ref(launch)}",
             " ".join(ref(probe.with_suffix(suffix)) for suffix in (
                 ".terminal-audit.log", ".terminal-gpu-verification.log", ".post-release-gpu.log")), "",
             "## Scheduler and process diagnostics", ""]
    diagnostics = [
        launch, replay.with_suffix(".launch.log"), replay.with_suffix(".terminal-audit.log"),
        probe / "engine.log", probe / "generation-host.log", probe / "generation-host.json",
        probe / "vanilla" / "engine.log", probe / "clean_joint" / "engine.log",
    ]
    for path in diagnostics:
        if not path.is_file() or not path.stat().st_size:
            continue
        lines.append(f"- {ref(path)}")
        for n, line in enumerate(lf_lines(path), 1):
            if line.startswith(("AssertionError:", "RuntimeError:", "gpu run exit status:", "gpu_run_exit=")):
                lines.append(f"  - `{line}` {ref(path, n, n)}")
    with report.open("x") as stream:
        stream.write("\n".join(lines) + "\n")
    return 2


def audit_tree(checks, state):
    checks.append(("Final independent worktree verification", state == EXPECTED,
                   f"{state['head']}, porcelain={state['status_porcelain']!r}",
                   ref(OUT / "stage-b-v25-dual.selection.log")))
