"""Build Stage B comparison reports from trace, Prometheus and NVML artifacts."""
import argparse
import csv
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import mean, median, quantiles

from stage_b_v234_guard import CST, HEAD, OUT
from stage_b_v234_probe_audit import ref

SAFE = OUT.parents[1] / "mori-hybrid-safe-20261207"
QWEN = OUT.parents[1] / "qwen38-agentx64-mori-20261201"
ATTEMPTS = {
    "gemma3": {
        "cell": "gemma3-40x20-cellB", "probe": "13", "attempt": "11", "phase": "A",
        "report": "GEMMA3_CELLB_V2_ATTEMPT11_REPORT.md", "counts": (1402, 40, 49151),
        "baselines": [
            ("CleanJoint Att05", OUT / "gemma3-40x20-cellB-v2-clean_joint-05", 2939.05),
            ("MORI 11", SAFE / "gemma3-40x20-cellB-p0-11", 3005.33),
            ("Vanilla", SAFE / "gemma3-40x20-cellB-vanilla-01", 3038.60),
            ("PT", SAFE / "gemma3-40x20-cellB-pt-01", 3114.32),
            ("CleanJoint Att09", OUT / "gemma3-40x20-cellB-v2-clean_joint-09", 5252.37),
            ("CleanJoint Att10", OUT / "gemma3-40x20-cellB-v2-clean_joint-10", 6970.51),
        ],
    },
    "qwen38": {
        "cell": "qwen38-64x32", "probe": "03", "attempt": "03", "phase": "B",
        "report": "QWEN38_64X32_V2_ATTEMPT03_REPORT.md", "counts": (2151, 64, 1483),
        "baselines": [
            ("MORI 11", SAFE / "qwen38-64x32-p0-11", 5314.82),
            ("CleanJoint Att02", OUT / "qwen38-64x32-v2-clean_joint-02", 6103.79),
            ("MORI 04", SAFE / "qwen38-64x32-p0-04", 6306.90),
            ("PT", QWEN / "pt-04", 6845.13),
            ("Vanilla", QWEN / "vllm-03", 12535.68),
        ],
    },
}
METRIC = re.compile(r"^vllm:(\w+)(?:\{[^}]*\})?\s+(\S+)$")
METRICS = {
    "queries": "prefix_cache_queries_total", "hbm": "prefix_cache_hits_total",
    "external": "external_prefix_cache_hits_total", "h2d": "simple_kv_offload_load_blocks_total",
    "preemptions": "num_preemptions_total",
}
THROUGHPUT = re.compile(
    r"(\d\d-\d\d \d\d:\d\d:\d\d).*Avg prompt throughput: (\d+(?:\.\d+)?) tokens/s, "
    r"Avg generation throughput: (\d+(?:\.\d+)?) tokens/s"
)
FATAL = re.compile(r"\b(?:ERROR|FATAL)\b|CUDA error|Traceback \(most recent call last\):|HTTP/1\.1[\x22']? [45]\d\d")
PAIR = ("source_key", "request", "prompt_sha256", "input_target", "output_target")


def lines(path):
    return path.read_text(errors="replace").splitlines() if path.exists() else []


def json_file(path):
    return json.loads(path.read_text()) if path.exists() else {}


def json_rows(path):
    return [json.loads(line) for line in lines(path)]


def avg(values):
    return mean(values) if values else None


def fmt(value, digits=2, signed=False):
    return "—" if value is None else format(value, f"{'+' if signed else ''},.{digits}f")


def group(*values, digits=2):
    return " / ".join(fmt(value, digits) for value in values)


def physical(dest, start, end):
    path = dest / "physical.tsv"
    points = []
    if path.exists() and start is not None:
        with path.open() as f:
            for i, row in enumerate(csv.DictReader(f, delimiter="\t"), 2):
                if start <= float(row["unix_s"]) <= end:
                    points.append((i, int(row["sm_pct"]), float(row["used_MiB"])))
    sm = [point[1] for point in points]
    bins = [sum(v == 0 for v in sm), sum(1 <= v < 90 for v in sm), sum(v >= 90 for v in sm)]
    return {"sm_mean": avg(sm), "sm_count": len(sm), "sm_bins": bins,
            "peak_mib": max((p[2] for p in points), default=None),
            "physical_evidence": ref(path, points[0][0], points[-1][0]) if points else ref(path)}


def metrics(dest):
    path = dest / "terminal.metrics"
    if not path.exists():
        path = dest / "engine.metrics"
    raw = lines(path)
    start = 0
    if path.name == "engine.metrics":
        start = max((j for j, line in enumerate(raw) if line.startswith("# ") and line.endswith(" terminal")),
                    default=len(raw))
    counts = Counter()
    location = {}
    for i, line in enumerate(raw[start:], start + 1):
        match = METRIC.match(line)
        if match and match[1] in METRICS.values():
            counts[match[1]] += int(float(match[2]))
            location.setdefault(match[1], []).append(i)
    out = {short: counts.get(key) for short, key in METRICS.items()}
    if out["queries"] and out["hbm"] is not None and out["external"] is not None:
        out.update(hbm_pct=100 * out["hbm"] / out["queries"], external_pct=100 * out["external"] / out["queries"],
                   total_pct=100 * (out["hbm"] + out["external"]) / out["queries"])
    all_locations = [i for matches in location.values() for i in matches]
    out["metric_evidence"] = ref(path, min(all_locations), max(all_locations)) if all_locations else ref(path)
    return out


def throughput(dest, start, end):
    path = dest / "engine.log"
    samples = []
    if start is not None:
        year = datetime.fromtimestamp(start, CST).year
        for i, line in enumerate(lines(path), 1):
            match = THROUGHPUT.search(line)
            if not match:
                continue
            for candidate in (year, year + 1):
                epoch = datetime.strptime(f"{candidate}-{match[1]}", "%Y-%m-%d %H:%M:%S").replace(tzinfo=CST).timestamp()
                if start <= epoch <= end:
                    samples.append((i, float(match[2]), float(match[3])))
                    break
    return {
        "throughput_count": len(samples), "prompt_tps": avg([s[1] for s in samples]),
        "generation_tps": avg([s[2] for s in samples]),
        "throughput_evidence": ref(path, samples[0][0], samples[-1][0]) if samples else ref(path),
    }


def replay(dest):
    path = dest / "events.jsonl"
    events = json_rows(path)
    kinds = Counter(row["event"] for row in events)
    started = next((r for r in events if r["event"] == "window_start"), {})
    ended = next((r for r in events if r["event"] == "window_end"), {})
    send = [r for r in events if r["event"] == "send"]
    responses = [r for r in events if r["event"] == "response"]
    admits = {r["task"]: r["window_s"] for r in events if r["event"] == "slot_admit"}
    finishes = [r for r in events if r["event"] == "slot_finish"]
    releases = [r for r in events if r["event"] == "release"]
    invalid = [r for r in responses if r["status"] != 200 or not r["done"] or not r["token_match"] or r["error"]]
    failed_progs = [r for r in finishes if r["status"] != "completed" or r["failures"] or r.get("error")]
    failed_releases = [r for r in releases if r["status"] != 200 or not r["released"]]
    ttft = [r["ttft_s"] for r in responses if r not in invalid and r["ttft_s"] is not None]
    tpot = [1000 * (r["latency_s"] - r["ttft_s"]) / (r["output_tokens"] - 1)
            for r in responses if r not in invalid and r["output_tokens"] > 1 and r["ttft_s"] is not None]
    jct = [r["window_s"] - admits[r["task"]] for r in finishes if r["task"] in admits]
    start, end = (started["unix_s"], ended["unix_s"]) if started and ended else (None, None)
    pairs = {tuple(r.get(key) for key in PAIR) for r in send}
    response_ids = {r["request"] for r in responses}
    trace_errors = sum(kinds[k] for k in ("cutoff", "error")) + len(invalid) + len(failed_progs) + len(failed_releases)
    paired = {r["request"] for r in send} == response_ids and len(response_ids) == len(send) == len(responses)
    result = {
        "trace_evidence": ref(path, 1, len(events)) if events else ref(path), "events": len(events), "kinds": kinds,
        "requests": len(responses), "programs": len(finishes), "sends": len(send), "releases": len(releases),
        "invalid_responses": len(invalid), "completed_programs": len(finishes) - len(failed_progs),
        "trace_errors": trace_errors, "response_ids_match": paired,
        "clean_joint_releases_complete": len(releases) == sum(bool(r.get("terminal")) for r in send) and not failed_releases,
        "window_complete": kinds["window_start"] == kinds["window_end"] == 1 and not ended.get("inflight")
        and ended.get("slots_alive") == 0,
        "replay_started": start, "replay_ended": end,
        "makespan": ended["window_s"] - started["window_s"] if start is not None else None,
        "jct": avg(jct), "ttft_p50": median(ttft) if ttft else None,
        "ttft_p95": quantiles(ttft, n=100)[94] if len(ttft) > 1 else None, "ttft_max": max(ttft, default=None),
        "tpot_p50": median(tpot) if tpot else None,
        "tpot_p95": quantiles(tpot, n=100, method="inclusive")[94] if len(tpot) > 1 else None,
        "cohort_sha256": started.get("cohort_sha256"), "plan_fingerprint": started.get("plan_fingerprint"),
    }
    result.update(physical(dest, start, end))
    result.update(metrics(dest))
    result.update(throughput(dest, start, end))
    return result, pairs


def error_lines(dest, end, exits):
    errors, expected = [], []
    for role in ("engine", "client", "observer"):
        path = dest / f"{role}.log"
        raw = lines(path)
        clean_observer_sigint = role == "observer" and end and exits.get("observer") == -2 and raw and (
            raw[-1] == "KeyboardInterrupt" and any("time.sleep(2)" in line for line in raw)
        )
        for i, line in enumerate(raw, 1):
            if not FATAL.search(line):
                continue
            if clean_observer_sigint and line == "Traceback (most recent call last):":
                expected.append(ref(path, i, len(raw)))
            elif re.search(r"\]:W\d{4} .*torch/_inductor/triton_bundler\.py:", line):
                expected.append(ref(path, i, i))
            else:
                errors.append(ref(path, i, i))
    return errors, expected


def validate(dest, model, result):
    summary_path = dest / "summary.json"
    summary = json_file(summary_path)
    ready_path = dest / "ready.metrics"
    ready_rows = [(i, re.search(r'\bnum_gpu_blocks="(\d+)"', line))
                  for i, line in enumerate(lines(ready_path), 1) if line.startswith("vllm:cache_config_info")]
    ready_slots = [(i, int(match[1]) - 1) for i, match in ready_rows if match]
    slots = ready_slots[0][1] if len(ready_slots) == 1 else None
    result["usable_slots"] = slots
    ready_evidence = ref(ready_path, ready_slots[0][0], ready_slots[0][0]) if ready_slots else ref(ready_path)
    trace_evidence = result["trace_evidence"]
    summary_evidence = ref(summary_path)
    checkpoint_path = dest.with_suffix(".checkpoints.jsonl")
    checkpoint_evidence = ref(checkpoint_path)
    checkpoints = json_rows(checkpoint_path)
    terminal = next((r for r in reversed(checkpoints) if r["action"] == "terminal"), {})
    coverage = [r for r in checkpoints if r["action"] in ("checkpoint", "terminal")]
    polls = [r["poll_interval_s"] for r in coverage if r.get("poll_interval_s") is not None]
    max_poll = max(polls, default=None)
    audit_path = dest.with_suffix(".terminal-audit.log")
    audit_lines = lines(audit_path)
    last_tree = json.loads(audit_lines[3]) if len(audit_lines) >= 4 else {}
    preflight = dest.with_suffix(".preflight.log")
    contract_path = dest / "contract.json"
    contract = json_file(contract_path)
    preflight_rows = lines(preflight)
    selected = json.loads(preflight_rows[3]) if len(preflight_rows) > 3 else {}
    exit_path = dest / "process-exits.json"
    exits = json_file(exit_path)
    launch = dest.with_suffix(".launch.log")
    health_path = dest / "health.jsonl"
    health = json_rows(health_path)
    foreign = {pid for r in coverage for pid in r.get("foreign_gpu_pids", [])}
    foreign.update(pid for r in health for pid in r.get("other_gpu_pids", []))
    unresolved = {pid for r in coverage for pid in r.get("unresolved_gpu_pids", [])}
    monitor_errors = [r for r in coverage if "monitor_error" in r]
    runner_monitor_errors = lines(dest / "monitor-error.log")
    log_errors, log_expected = error_lines(dest, result["replay_ended"], exits)
    req, progs, expected_slots = model["counts"]
    stalls = terminal.get("stall_counts", {})
    audit_evidence = ref(audit_path)
    exit_evidence = ref(exit_path)
    checks = [
        ("Request count", result["requests"] == summary.get("requests") == req,
         f"{result['requests']:,} / {req:,}", f"{trace_evidence} {summary_evidence}"),
        ("Completed programs", result["completed_programs"] == summary.get("programs") == progs,
         f"{result['completed_programs']:,} / {progs:,}", f"{trace_evidence} {summary_evidence}"),
        ("Usable GPU slots", slots == summary.get("usable_gpu_slots") == expected_slots,
         f"{fmt(slots, 0)} / {expected_slots:,}", f"{ready_evidence} {summary_evidence}"),
        ("Replay trace and releases", result["window_complete"] and result["response_ids_match"]
         and result["clean_joint_releases_complete"], f"{result['sends']:,} sends, {result['releases']:,} releases",
         trace_evidence),
        ("Zero errors", not (result["trace_errors"] or monitor_errors or log_errors or runner_monitor_errors),
         f"{result['trace_errors']} trace, {len(log_errors)} process log, "
         f"{len(monitor_errors)} guard, {len(runner_monitor_errors)} runner monitor",
         f"{trace_evidence} {checkpoint_evidence} " + " ".join(
             ref(dest / f"{role}.log") for role in ("engine", "client", "observer"))),
        ("Guard coverage", bool(terminal and coverage and max_poll is not None and max_poll < 180
          and terminal.get("replay_ended") and terminal.get("trace_lines") == result["events"]
          and result["sm_count"] > 1 and terminal.get("counts", {}).get("replay_nvml_samples") == result["sm_count"]
          and terminal.get("max_nvml_interval_s", 180) < 180 and not monitor_errors),
         f"{len(coverage):,} ownership polls, max {fmt(max_poll, 3)} s between polls",
         f"{checkpoint_evidence} {result['physical_evidence']}"),
        ("Zero stalls at 180 s", bool(terminal) and not stalls,
         f"{sum(stalls.values())} detected",
         f"{checkpoint_evidence} {trace_evidence} {result['physical_evidence']}"),
        ("Zero foreign or unresolved GPU PIDs", bool(coverage and health) and not (foreign or unresolved),
         f"{len(foreign)} foreign, {len(unresolved)} unresolved", f"{checkpoint_evidence} {ref(health_path)}"),
        ("Clean GPU release and exits", terminal.get("compute_pids") == terminal.get("graphics_pids") == []
         and terminal.get("sessions") == {} and terminal.get("gpu_run_exit") == 0
         and exits.get("engine") == exits.get("client") == 0 and exits.get("observer") in (0, -2),
         f"compute {terminal.get('compute_pids')}, graphics {terminal.get('graphics_pids')}, "
         f"scheduler exit {terminal.get('gpu_run_exit')}, children {json.dumps(exits)}",
         f"{audit_evidence} {exit_evidence} {ref(launch)}"),
        ("Revision and physical GPU", contract.get("revision") == HEAD
         and last_tree == {"head": HEAD, "status_porcelain": ""} and selected.get("gpu") in range(4, 8)
         and str(contract.get("gpu")) in (str(selected.get("gpu")), selected.get("uuid")),
         f"GPU {selected.get('gpu')}, worktree {contract.get('revision')}",
         f"{ref(preflight)} {ref(contract_path)} {audit_evidence}"),
    ]
    if model["phase"] == "A":
        checks.extend((
            ("Makespan ≤3,000.0 s", result["makespan"] is not None and result["makespan"] <= 3000.0,
             f"{fmt(result['makespan'])} s", f"{summary_evidence} {trace_evidence}"),
            ("Replay NVML mean SM ≥85.0%", result["sm_mean"] is not None and result["sm_mean"] >= 85.0,
             f"{fmt(result['sm_mean'])}%", result["physical_evidence"]),
        ))
    result["audit"] = {
        "gpu": selected.get("gpu"), "ownership_polls": len(coverage), "runner_health_samples": len(health),
        "max_poll_interval_s": max_poll, "stall_counts": stalls, "known_log_diagnostics": log_expected,
        "max_event_gap_s": terminal.get("max_event_gap_s"), "max_trace_gap_s": terminal.get("max_trace_gap_s"),
        "max_nvml_interval_s": terminal.get("max_nvml_interval_s"),
        "max_zero_sm_span_s": terminal.get("max_zero_sm_span_s"), "foreign_pids": sorted(foreign),
        "unresolved_pids": sorted(unresolved), "compute_pids_terminal": terminal.get("compute_pids"),
        "graphics_pids_terminal": terminal.get("graphics_pids"), "gpu_run_exit": terminal.get("gpu_run_exit"),
        "process_exits": exits, "log_errors": log_errors, "guard_monitor_errors": monitor_errors,
    }
    return checks


def table(headers, rows):
    return ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |",
            *("| " + " | ".join(map(str, r)) + " |" for r in rows)]


def comparisons(attempt, baselines):
    all_rows = [attempt, *baselines]
    main, latency, gpu, deltas = [], [], [], []
    candidate = attempt[1]
    for label, r in all_rows:
        main.append([label, fmt(r["makespan"]), fmt(r["jct"]),
                     group(r.get("hbm_pct"), r.get("external_pct"), r.get("total_pct")),
                     fmt(r["h2d"], 0), fmt(r["preemptions"], 0), fmt(r["sm_mean"]),
                     f"{r['trace_evidence']} {r['metric_evidence']} {r['physical_evidence']}"])
        latency.append([label, group(r["ttft_p50"], r["ttft_p95"], r["ttft_max"]),
                        group(r["tpot_p50"], r["tpot_p95"], digits=3), r["trace_evidence"]])
        gpu.append([label, fmt(r["sm_count"], 0), group(*r["sm_bins"], digits=0),
                    fmt(r["peak_mib"]), fmt(r["throughput_count"], 0), fmt(r["prompt_tps"]),
                    fmt(r["generation_tps"]), f"{r['physical_evidence']} {r['throughput_evidence']}"])
        if label != attempt[0]:
            change = candidate["makespan"] - r["makespan"] if candidate["makespan"] is not None else None
            deltas.append([label, fmt(change, signed=True),
                           fmt(100 * change / r["makespan"], signed=True) if change is not None else "—",
                           f"{candidate['trace_evidence']} {r['trace_evidence']}"])
    return [
        "## Replay comparison", "",
        "HBM and external hit rates share the prefix-query token denominator. H2D counts completed "
        "restore blocks. Mean SM uses physical NVML observations inside the replay window. "
        f"{ref(OUT / 'run_stage_b_v2.py', 35, 57)} {ref(QWEN / 'observe.py', 19, 33)}", "",
        *table(("Arm", "Makespan (s)", "Mean replay JCT (s)", "HBM / external / total hit (%)",
                "H2D blocks", "Preemptions", "Mean SM (%)", "Evidence"), main), "",
        "TTFT P95 uses exclusive interpolation. TPOT uses (response latency − TTFT) / (output tokens − 1) "
        "for multi-token responses and inclusive interpolation for P95. "
        f"{ref(OUT / 'run_stage_b_v2.py', 84, 115)} {ref(OUT / 'GEMMA3_CELLB_V2_ATTEMPT05_REPORT.md', 62, 73)}", "",
        *table(("Arm", "TTFT P50 / P95 / max (s)", "TPOT P50 / P95 (ms)", "Evidence"), latency), "",
        "Throughputs are arithmetic means over engine log samples whose logged timestamp falls in the replay window. "
        f"{ref(Path(__file__), 102, 117)}", "",
        *table(("Arm", "NVML samples", "0% / 1–89% / ≥90% SM", "Peak MiB", "Engine samples",
                "Prompt tokens/s", "Generation tokens/s", "Evidence"), gpu), "",
        *table(("Reference", "Makespan Δ (s)", "Makespan Δ (%)", "Evidence"), deltas), "",
    ]


def generate(model_name):
    model = ATTEMPTS[model_name]
    phase, attempt = model["phase"], model["attempt"]
    dest = OUT / f"{model['cell']}-v2-clean_joint-{attempt}"
    probe = OUT / f"probe-v2-{model_name}-{model['probe']}"
    probe_audit = probe.with_suffix(".parity-audit.log")
    result, pairs = replay(dest)
    checks = validate(dest, model, result)
    probe_pass = "Parity gate PASS." in lines(probe_audit)
    checks.insert(0, (f"Probe {model['probe']} parity", probe_pass,
                      "PASS" if probe_pass else "FAIL", ref(probe_audit)))
    passed = all(check[1] for check in checks)
    status = "PASS" if passed else "STOP"
    result["verdict"] = status
    result["checks"] = [{"name": name, "passed": okay, "observed": observed, "evidence": evidence}
                        for name, okay, observed, evidence in checks]
    baseline_rows, pairing = [], []
    for label, bdest, target in model["baselines"]:
        bm, bpairs = replay(bdest)
        assert round(bm["makespan"], 2) == target, (label, bm["makespan"], target)
        baseline_rows.append((label, bm))
        pairing.append([label, "PASS" if len(pairs) == len(bpairs) > 0 and pairs == bpairs else "FAIL",
                        "PASS" if pairs and result["cohort_sha256"] == bm["cohort_sha256"]
                        and result["plan_fingerprint"] == bm["plan_fingerprint"] else "FAIL",
                        f"{result['trace_evidence']} {bm['trace_evidence']}"])
    title = "Gemma 3 Cell B" if phase == "A" else "Qwen3.8 27B AgentX 64/32"
    phase_b = "Phase B authorized by the Phase A gate." if passed else "Phase B gated off."
    verdict = dest.with_suffix(".verdict.log")
    with verdict.open("x") as out:
        print(f"Phase {phase} gate {status}.", file=out)
        if phase == "A":
            print(phase_b, file=out)
        for name, okay, observed, evidence in checks:
            print(f"{name} = {'PASS' if okay else 'FAIL'} | {observed} | {evidence}", file=out)
    audit = result["audit"]
    launch_paths = [probe.with_suffix(".launch.log"), dest.with_suffix(".launch.log")]
    commands = [line.removeprefix("command=").rstrip() for path in launch_paths for line in lines(path)
                if line.startswith("command=")]
    report = [
        f"# CleanJoint Stage B v2.3.4 · {title} Attempt {attempt}", "",
        f"**Phase {phase} {status}.** Physical GPU {audit['gpu']} completed {result['requests']:,} responses and "
        f"{result['completed_programs']:,} programs with {fmt(result['usable_slots'], 0)} usable GPU slots. "
        f"Replay makespan was {fmt(result['makespan'])} s and replay NVML mean SM was {fmt(result['sm_mean'])}%. "
        f"{result['trace_evidence']} {result['physical_evidence']}", "",
    ]
    if phase == "A":
        report.extend([f"**{phase_b}** {ref(verdict)}", ""])
    report.extend([
        "## Run contract and terminal checks", "",
        f"Worktree revision `{HEAD}`. Probe and attempt preflights and launch receipts record the physical GPU. "
        f"{ref(probe.with_suffix('.preflight.log'))} {ref(dest.with_suffix('.preflight.log'))} "
        f"{ref(dest / 'contract.json')}", "",
        "```bash", *commands, "```", "", " ".join(ref(p) for p in launch_paths), "",
        *table(("Gate", "Verdict", "Observed", "Evidence"),
               ([name, "PASS" if okay else "FAIL", observed, evidence] for name, okay, observed, evidence in checks)),
        "",
        f"The five-second guard recorded {audit['ownership_polls']:,} ownership polls. The longest interval "
        f"with requests in flight and no first token or response was {fmt(audit['max_event_gap_s'], 3)} s. "
        f"The longest replay trace gap was {fmt(audit['max_trace_gap_s'], 3)} s. The longest observed "
        f"consecutive 0% SM span was {fmt(audit['max_zero_sm_span_s'], 3)} s. The maximum replay NVML interval "
        f"was {fmt(audit['max_nvml_interval_s'], 3)} s. "
        f"{ref(dest.with_suffix('.checkpoints.jsonl'))} {ref(OUT / 'stage_b_v234_guard.py')} "
        f"{result['physical_evidence']}", "",
    ])
    if audit["known_log_diagnostics"]:
        report.extend([
            "The log audit classified Triton-bundler warning tracebacks and the observer's final SIGINT "
            "KeyboardInterrupt as expected diagnostics. "
            + " ".join(audit["known_log_diagnostics"] + [ref(dest / "process-exits.json")]), "",
        ])
    if audit["log_errors"]:
        report.extend(["Process log errors were observed. " + " ".join(audit["log_errors"]), ""])
    report.extend([
        f"The terminal scrape counted {fmt(result['hbm'], 0)} HBM hits and {fmt(result['external'], 0)} "
        f"external hits over {fmt(result['queries'], 0)} prefix-query tokens. {result['metric_evidence']}", "",
        *comparisons((f"CleanJoint Att{attempt}", result), baseline_rows),
        "## Replay input pairing", "",
        *table(("Reference", "Request IDs, prompt hashes and token targets",
                "Cohort and plan fingerprints", "Evidence"), pairing), "",
    ])
    with (OUT / model["report"]).open("x") as out:
        out.write("\n".join(report))
    with dest.with_suffix(".audit-metrics.json").open("x") as out:
        json.dump({"candidate": result, "baselines": dict(baseline_rows)}, out, indent=2)
        out.write("\n")
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=ATTEMPTS)
    args = parser.parse_args()
    raise SystemExit(0 if generate(args.model) else 1)
