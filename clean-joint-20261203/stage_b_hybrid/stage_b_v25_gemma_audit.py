"""Recompute the Gemma v2.5 replay with the v2.3.8 Attempt 13 audit method."""

import bisect
from collections import Counter
import csv
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
from statistics import mean, median, quantiles
import sys

sys.path.insert(0, os.getcwd())
import stage_b_v234_replay_audit as prior
from stage_b_v234_guard import tree_state
import stage_b_v25_audit_common as common

OUT = prior.OUT
PROBE = OUT / "probe-v2-gemma3-17"
DEST = OUT / "gemma3-40x20-cellB-v2-clean_joint-15"
REPORT = OUT / "GEMMA3_CELLB_V2_ATTEMPT15_REPORT.md"
WORKER = OUT / "stage-b-v25-gemma3-worker.log"
HEAD = common.HEAD
GPU, UUID = common.gpu_identity(DEST)
BASELINES = [
    ("CleanJoint Att14", OUT / "gemma3-40x20-cellB-v2-clean_joint-14", 2912.07),
    ("CleanJoint Att13", OUT / "gemma3-40x20-cellB-v2-clean_joint-13", 2882.66),
    ("CleanJoint Att12", OUT / "gemma3-40x20-cellB-v2-clean_joint-12", 2814.46),
    ("CleanJoint Att11", OUT / "gemma3-40x20-cellB-v2-clean_joint-11", 3044.56),
    *prior.ATTEMPTS["gemma3"]["baselines"][:4],
]
fmt, table = prior.fmt, prior.table


def ref(path, first=1, last=None):
    if not path.is_file():
        return f"Missing artifact `{path}`"
    if path.stat().st_size == 0:
        return f"Empty artifact `{path}`"
    return f"`{path}:{first}-{last if last is not None else len(common.lf_lines(path))}`"


def sample_groups(dest, result, send, responses):
    path = dest / "physical.tsv"
    points = []
    if path.exists() and result["window_complete"]:
        with path.open() as log:
            for line_no, row in enumerate(csv.DictReader(log, delimiter="\t"), 2):
                epoch = float(row["unix_s"])
                if result["replay_started"] <= epoch <= result["replay_ended"]:
                    points.append((epoch, int(row["sm_pct"]), float(row["used_MiB"]), line_no))
    starts = sorted(row["unix_s"] for row in send.values())
    ends = sorted(row["unix_s"] for row in responses.values())
    groups = {"full_replay": points,
              "request_span": [p for p in points if starts and ends and starts[0] <= p[0] <= ends[-1]],
              "in_flight": [p for p in points if bisect.bisect_right(starts, p[0]) > bisect.bisect_left(ends, p[0])],
              "nonzero_replay": [p for p in points if p[1] > 0]}
    return {key: {"samples": len(rows), "mean_sm": mean(p[1] for p in rows) if rows else None,
                  "zero_sm_samples": sum(p[1] == 0 for p in rows),
                  "peak_mib": max((p[2] for p in rows), default=None),
                  "evidence": ref(path, rows[0][3], rows[-1][3]) if rows else ref(path)}
            for key, rows in groups.items()}


def analyze(dest):
    result, pairs = prior.replay(dest)
    events = prior.json_rows(dest / "events.jsonl")
    by_kind = {}
    for event in events:
        by_kind.setdefault(event["event"], []).append(event)
    sends = by_kind.get("send", [])
    responses = by_kind.get("response", [])
    firsts = by_kind.get("first_token", [])
    releases = by_kind.get("release", [])
    admits = by_kind.get("slot_admit", [])
    finishes = by_kind.get("slot_finish", [])
    send = {r["request"]: r for r in sends}
    resp = {r["request"]: r for r in responses}
    first = {r["request"]: r for r in firsts}
    good = [r for r in responses if r["status"] == 200 and r["done"] and r["token_match"] and not r["error"]]
    ttft = [r["ttft_s"] for r in good if r["ttft_s"] is not None]
    terminal_programs = {r["program"]: r["request"] for r in sends if r["terminal"]}
    audit = {
        "one_first_token_per_request": send.keys() == first.keys() == resp.keys() and len(first) == len(firsts) == 1402,
        "request_metadata_and_order": all(
            r in first and r in resp and row["unix_s"] <= first[r]["unix_s"] <= resp[r]["unix_s"]
            and all(row[k] == first[r][k] == resp[r][k] for k in ("source_key", "program", "actor", "role", "terminal"))
            and row["output_target"] == resp[r]["output_tokens"]
            and re.fullmatch("[a-f0-9]{64}", row["prompt_sha256"]) is not None
            for r, row in send.items()),
        "one_slot_finish_per_admit": len(admits) == len(finishes) == 40
        and len({r["task"] for r in admits}) == 40
        and {(r["task"], r["slot"]) for r in admits} == {(r["task"], r["slot"]) for r in finishes},
        "exact_program_releases": len(terminal_programs) == len(releases) == 92
        and Counter(r["program"] for r in sends if r["terminal"]) == Counter(r["program"] for r in releases)
        and all(terminal_programs.get(r["program"]) in resp
                and r["unix_s"] >= resp[terminal_programs[r["program"]]]["unix_s"]
                and r["status"] == 200 and r["released"] is True for r in releases),
        "window_boundaries": bool(events) and events[0]["event"] == "window_start"
        and events[-1]["event"] == "window_end" and events[0]["concurrency"] == 20 and events[0]["programs"] == 40
        and all(a["unix_s"] <= b["unix_s"] for a, b in zip(events, events[1:])),
    }
    result.update(
        ttft_p99=quantiles(ttft, n=100)[98] if len(ttft) > 1 else None,
        tpot_responses=sum(r["output_tokens"] > 1 and r["ttft_s"] is not None for r in good),
        input_tokens=sum(r["input_tokens"] for r in good),
        output_tokens=sum(r["output_tokens"] for r in good),
        response_cached_tokens=sum(r["cached_tokens"] for r in good),
        request_pairs_sha256=hashlib.sha256(
            json.dumps(sorted(pairs), separators=(",", ":")).encode()).hexdigest() if pairs else None,
        active_windows=sample_groups(dest, result, send, resp),
        trace_check_details=audit,
    )
    if result["makespan"]:
        result["requests_per_s"] = len(good) / result["makespan"]
        result["replay_output_tps"] = result["output_tokens"] / result["makespan"]
    return result, pairs


def same_float(lhs, rhs):
    return lhs is not None and rhs is not None and math.isclose(lhs, rhs, rel_tol=1e-12, abs_tol=1e-9)


def read_release(path):
    rows = prior.lines(path)
    return json.loads(rows[1]) if len(rows) >= 2 else {}


def release_pass(row):
    return (row.get("compute_pids") == row.get("graphics_pids") == [] and row.get("sm_pct") == 0
            and row.get("gpu") == GPU and row.get("uuid") == UUID and row.get("name") == "NVIDIA L20X")


def supplemental_checks(result):
    summary_path, events_path = DEST / "summary.json", DEST / "events.jsonl"
    summary = prior.json_file(summary_path)
    historical_summary = {
        "makespan_s": "makespan", "mean_jct_s": "jct", "ttft_p50_s": "ttft_p50",
        "ttft_p95_s": "ttft_p95", "ttft_p99_s": "ttft_p99", "ttft_max_s": "ttft_max",
    }
    timing_checks = {key: same_float(summary.get(key), result.get(metric))
                     for key, metric in historical_summary.items()}
    scrape = summary.get("terminal_metrics", {})
    metric_checks = {key: result.get(short) is not None and scrape.get(key) == result.get(short)
                     for short, key in prior.METRICS.items()}
    full = result["active_windows"]["full_replay"]
    sm_ok = same_float(full["mean_sm"], result["sm_mean"]) and full["samples"] == result["sm_count"]
    result["independent_checks"] = {"runner_timings": timing_checks, "runner_counters": metric_checks,
                                    "recomputed_nvml": sm_ok}
    checkpoints_path = DEST.with_suffix(".checkpoints.jsonl")
    rows = prior.json_rows(checkpoints_path)
    start = rows[0] if rows else {}
    terminal = rows[-1] if rows else {}
    poll_gaps = [r["poll_interval_s"] for r in rows[1:] if r.get("poll_interval_s") is not None]
    largest = max(poll_gaps, default=None)
    poll_pass = (start.get("action") == "start" and start.get("poll_interval_s") == 5.0
                 and start.get("threshold_s") == 180.0 and start.get("gpu") == GPU
                 and start.get("gpu_uuid") == UUID and terminal.get("action") == "terminal"
                 and sum(r.get("action") == "terminal" for r in rows) == 1
                 and largest is not None and largest < 6.0 and len(rows) > 2
                 and result["window_complete"] and rows[1]["time"] <= result["replay_started"]
                 and result["replay_ended"] <= terminal["time"])
    term_verify = DEST.with_suffix(".terminal-gpu-verification.log")
    followup = DEST.with_suffix(".post-release-gpu.log")
    terminal_row, following_row = read_release(term_verify), read_release(followup)
    probe_start = prior.json_rows(PROBE.with_suffix(".checkpoints.jsonl"))[0]
    same_gpu = probe_start.get("gpu") == start.get("gpu") == GPU and probe_start.get("gpu_uuid") == start.get("gpu_uuid") == UUID
    preflight = DEST.with_suffix(".preflight.log")
    pre = prior.lines(preflight)
    selected = json.loads(pre[3]) if len(pre) >= 5 else {}
    after = tree_state()
    result["post_audit_tree"] = after
    contract_path = DEST / "contract.json"
    contract = prior.json_file(contract_path)
    baseline_contract_path = BASELINES[0][1] / "contract.json"
    baseline_contract = prior.json_file(baseline_contract_path)
    config_keys = ("cell", "arm", "worktree", "agentcache_cfg", "model", "programs", "concurrency", "requests",
                   "context", "host_cache_bytes", "kv_bytes", "expected_usable_slots")
    config_match = bool(contract) and all(contract.get(k) == baseline_contract.get(k) for k in config_keys)
    first_last = (result.get("replay_started"), result.get("replay_ended"))
    terminal_time = terminal.get("time")
    followup_newer = False
    if following_row and terminal_row and terminal_time is not None:
        term_ts = datetime.fromisoformat(prior.lines(term_verify)[0].split()[1]).timestamp()
        followup_ts = datetime.fromisoformat(prior.lines(followup)[0].split()[1]).timestamp()
        followup_newer = terminal_time <= term_ts <= followup_ts
    trace = result["trace_check_details"]
    parity = PROBE.with_suffix(".parity-audit.log")
    probes_ok = "Parity gate PASS." in prior.lines(parity)
    count = int(result["throughput_count"])
    return [
        ("Probe 17 parity and release", probes_ok, "All exact probe gates", ref(parity)),
        ("Replay trace integrity", all(trace.values()), ", ".join(f"{k}={v}" for k, v in trace.items()), ref(events_path)),
        ("Nominal 5 s guard cadence", poll_pass, f"{len(rows)-1} polls, maximum interval {fmt(largest, 6)} s",
         ref(checkpoints_path)),
        ("Independent raw-artifact metric recomputation", all(timing_checks.values()) and all(metric_checks.values())
         and sm_ok and count > 0 and result["tpot_responses"] > 0,
         f"{sum(timing_checks.values())}/6 timing fields, {sum(metric_checks.values())}/5 scrape counters, "
         f"NVML agreement={sm_ok}, engine samples={count}, TPOT responses={result['tpot_responses']}",
         " ".join((ref(summary_path), ref(events_path), result["metric_evidence"], result["physical_evidence"],
                   result["throughput_evidence"]))),
        ("Same GPU as Probe 17", same_gpu, f"Physical GPU {GPU}, {UUID}",
         f"{ref(PROBE.with_suffix('.checkpoints.jsonl'), 1, 1)} {ref(checkpoints_path, 1, 1)}"),
        ("Terminal NVML verification", release_pass(terminal_row),
         f"Compute {terminal_row.get('compute_pids')}, graphics {terminal_row.get('graphics_pids')}, SM {terminal_row.get('sm_pct')}%",
         ref(term_verify)),
        ("Follow-up NVML verification", release_pass(following_row) and followup_newer,
         f"Compute {following_row.get('compute_pids')}, graphics {following_row.get('graphics_pids')}, "
         f"SM {following_row.get('sm_pct')}%, sequence verified={followup_newer}", ref(followup)),
        ("Preflight and post-audit clean revision", len(pre) >= 5 and pre[1] == f"worktree_HEAD={HEAD}"
         and pre[2] == "worktree_status_porcelain=" and release_pass(selected)
         and after == {"head": HEAD, "status_porcelain": ""},
         f"Post-audit HEAD {after['head']}, porcelain={after['status_porcelain']!r}",
         f"{ref(preflight, 1, 5)} `{DEST.with_suffix('.verdict.log')}:3-3`"),
        ("Cell B configuration matches Attempt 14", config_match, f"{len(config_keys)} config fields",
         f"{ref(contract_path)} {ref(baseline_contract_path)}"),
    ]


def calculate_delta(candidate, baseline):
    fields = (
        "makespan", "jct", "hbm_pct", "external_pct", "total_pct", "h2d", "preemptions", "sm_mean",
        "ttft_p50", "ttft_p95", "ttft_p99", "ttft_max", "tpot_p50", "tpot_p95", "sm_count", "peak_mib",
        "throughput_count", "prompt_tps", "generation_tps", "requests_per_s", "replay_output_tps",
        "input_tokens", "output_tokens", "response_cached_tokens", "queries", "hbm", "external",
    )
    out = {key: candidate[key] - baseline[key] for key in fields
           if candidate.get(key) is not None and baseline.get(key) is not None}
    for key in ("makespan", "jct", "h2d", "prompt_tps", "generation_tps"):
        if key in out and baseline[key]:
            out[f"{key}_relative_pct"] = 100 * out[key] / baseline[key]
    for key in ("request_span", "in_flight", "nonzero_replay"):
        a = candidate["active_windows"][key]["mean_sm"]
        b = baseline["active_windows"][key]["mean_sm"]
        if a is not None and b is not None:
            out[f"{key}_sm_pp"] = a - b
    out["sm_bins"] = [a - b for a, b in zip(candidate["sm_bins"], baseline["sm_bins"])]
    return out


def pairing_record(result, pairs, baseline, baseline_pairs):
    return {
        "paired_requests": len(pairs & baseline_pairs),
        "candidate_only": len(pairs - baseline_pairs),
        "baseline_only": len(baseline_pairs - pairs),
        "request_data_match": len(pairs) == len(baseline_pairs) == 1402 and pairs == baseline_pairs,
        "cohort_match": bool(result["cohort_sha256"]) and result["cohort_sha256"] == baseline["cohort_sha256"],
        "plan_match": bool(result["plan_fingerprint"]) and result["plan_fingerprint"] == baseline["plan_fingerprint"],
        "evidence": f"{result['trace_evidence']} {baseline['trace_evidence']}",
    }


def dg(data, *fields, digits=2):
    return " / ".join(fmt(data.get(f), digits, signed=True) for f in fields)


def write_report(result, baselines, pairing, deltas, checks, valid, passed, report):
    ver = DEST.with_suffix(".verdict.log")
    candidate = ("CleanJoint Att15", result)
    all_arms = [candidate, *baselines]
    failed = [name for name, ok, _, _ in checks if not ok]
    hdr = [
        "# CleanJoint Stage B v2.5 · Gemma 3 12B Cell B Attempt 15", "",
        f"**Phase A {'PASS' if passed else 'STOP'}.** Replay validation {'passed' if valid else 'failed'}. "
        f"Physical GPU {GPU} recorded {result['requests']:,} responses, {result['completed_programs']:,} completed "
        f"programs, and {fmt(result['usable_slots'], 0)} usable GPU slots. Replay makespan was "
        f"{fmt(result['makespan'])} s and replay-window NVML mean SM was {fmt(result['sm_mean'])}%. "
        f"{result['trace_evidence']} {result['physical_evidence']} {ref(ver, 1, 3)}", "",
    ]
    if result["makespan"] is not None and result["sm_mean"] is not None:
        hdr.extend([f"The signed margins against the Phase A gates were "
                    f"{result['sm_mean'] - 85:+.6f} percentage points for mean replay SM and "
                    f"{3000 - result['makespan']:+.6f} s of makespan headroom. {ref(ver)}", ""])
    if failed:
        hdr.extend(["Failed gates are " + ", ".join(failed) + f". {ref(ver)}", ""])
    commands = [line.removeprefix("command=") for dest in (PROBE, DEST)
                for line in prior.lines(dest.with_suffix(".launch.log")) if line.startswith("command=")]
    aud = result["audit"]
    hdr.extend([
        "## Launch and contract", "",
        f"Both reservations used blocking scheduler commands on L20X GPU {GPU} ({UUID}). "
        f"The preflights record CST, scheduler availability, script hashes, and clean revision `{HEAD}`. "
        f"{ref(PROBE.with_suffix('.preflight.log'))} {ref(DEST.with_suffix('.preflight.log'))} "
        f"{ref(DEST / 'contract.json')} {ref(WORKER)}", "",
        "```bash", *commands, "```", "",
        f"{ref(PROBE.with_suffix('.launch.log'))} {ref(DEST.with_suffix('.launch.log'))}", "",
        *table(("Gate", "Verdict", "Observed", "Evidence"),
               ([name, "PASS" if ok else "FAIL", observed, evidence] for name, ok, observed, evidence in checks)), "",
        f"The longest interval with work in flight and no first token or response was "
        f"{fmt(aud['max_event_gap_s'], 3)} s. The longest observed trace silence was "
        f"{fmt(aud['max_trace_gap_s'], 3)} s, and the longest consecutive 0% SM span was "
        f"{fmt(aud['max_zero_sm_span_s'], 3)} s. Replay NVML samples were at most "
        f"{fmt(aud['max_nvml_interval_s'], 3)} s apart. "
        f"{ref(DEST.with_suffix('.checkpoints.jsonl'))} {ref(OUT / 'stage_b_v234_guard.py', 85, 191)} "
        f"{result['physical_evidence']}", "",
    ])
    expected = aud["known_log_diagnostics"]
    if expected:
        hdr.extend(["Expected diagnostics matched the historical allowlist for Triton bundler warnings and observer shutdown. "
                    + " ".join(expected) + f" {ref(OUT / 'stage_b_v234_replay_audit.py', 185, 202)}", ""])
    if aud["log_errors"]:
        hdr.extend(["Process log error evidence follows. " + " ".join(aud["log_errors"]), ""])
    hdr.extend([
        "## Probe 17", "", *prior.lines(PROBE.with_suffix(".parity-audit.log")), "",
        "## Replay input pairing", "",
        f"The candidate replay used cohort `{result['cohort_sha256']}` and plan "
        f"`{result['plan_fingerprint']}`. The sorted request tuples cover source key, request ID, prompt SHA-256, "
        f"input target, and output target. Their SHA-256 is `{result['request_pairs_sha256']}`. "
        f"{ref(DEST / 'events.jsonl', 1, 1)} {ref(OUT / 'stage_b_v234_replay_audit.py', 140, 182)}", "",
        *table(("Reference", "Paired requests", "Candidate / reference only", "Cohort / plan match", "Evidence"), [
            [label, p["paired_requests"], f"{p['candidate_only']} / {p['baseline_only']}",
             f"{p['cohort_match']} / {p['plan_match']}", p["evidence"]] for label, p in pairing.items()
        ]), "",
        "## Replay metrics", "",
        f"Raw trace events determine makespan, JCT, TTFT and TPOT. TTFT uses exclusive quantiles and TPOT "
        f"uses inclusive P95 over multi-token responses. Cache rates share the terminal prefix-query denominator. "
        f"Throughput averages the timestamped engine samples in the replay window. "
        f"{ref(OUT / 'run_stage_b_v2.py', 35, 57)} {ref(OUT / 'run_stage_b_v2.py', 76, 118)} "
        f"{ref(OUT / 'stage_b_v234_replay_audit.py', 79, 182)}", "",
        *table(("Arm", "Makespan (s)", "Mean JCT (s)", "HBM / external / total hit (%)", "H2D blocks",
                "Preemptions", "Replay SM (%)", "Evidence"), [
            [label, fmt(r["makespan"]), fmt(r["jct"]), prior.group(r.get("hbm_pct"), r.get("external_pct"), r.get("total_pct")),
             fmt(r["h2d"], 0), fmt(r["preemptions"], 0), fmt(r["sm_mean"]),
             f"{r['trace_evidence']} {r['metric_evidence']} {r['physical_evidence']}"] for label, r in all_arms
        ]), "",
        *table(("Arm", "TTFT P50 / P95 / P99 / max (s)", "TPOT P50 / P95 (ms)", "Evidence"), [
            [label, prior.group(r["ttft_p50"], r["ttft_p95"], r["ttft_p99"], r["ttft_max"]),
             prior.group(r["tpot_p50"], r["tpot_p95"], digits=3), r["trace_evidence"]] for label, r in all_arms
        ]), "",
        *table(("Arm", "Prefix queries", "HBM hits", "External hits", "Input tokens", "Output tokens", "Evidence"), [
            [label, *(fmt(r.get(key), 0) for key in ("queries", "hbm", "external", "input_tokens", "output_tokens")),
             f"{r['metric_evidence']} {r['trace_evidence']}"] for label, r in all_arms
        ]), "",
        *table(("Arm", "Replay NVML samples", "0% / 1–89% / ≥90% SM", "Peak MiB", "Engine samples",
                "Prompt tokens/s", "Generation tokens/s", "Evidence"), [
            [label, fmt(r["sm_count"], 0), prior.group(*r["sm_bins"], digits=0), fmt(r["peak_mib"]),
             fmt(r["throughput_count"], 0), fmt(r["prompt_tps"]), fmt(r["generation_tps"]),
             f"{r['physical_evidence']} {r['throughput_evidence']}"] for label, r in all_arms
        ]), "",
        "### Active-window SM", "",
        f"The request span runs from the first send through the last response. The in-flight window uses samples with "
        f"at least one outstanding request and includes 0% observations. Positive-only SM describes samples above 0% "
        f"in the full replay. The historical 85% gate uses every replay sample. "
        f"{ref(OUT / 'stage_b_v234_replay_audit.py', 79, 91)} {ref(OUT / 'GEMMA3_CELLB_V2_ATTEMPT12_REPORT.md', 29, 36)}", "",
        *table(("Arm", "Request span mean / samples", "In-flight mean / samples / zeros", "Positive-only mean / samples", "Evidence"), [
            [label,
             f"{fmt(r['active_windows']['request_span']['mean_sm'])}% / {r['active_windows']['request_span']['samples']:,}",
             f"{fmt(r['active_windows']['in_flight']['mean_sm'])}% / {r['active_windows']['in_flight']['samples']:,} "
             f"/ {r['active_windows']['in_flight']['zero_sm_samples']:,}",
             f"{fmt(r['active_windows']['nonzero_replay']['mean_sm'])}% / {r['active_windows']['nonzero_replay']['samples']:,}",
             f"{r['trace_evidence']} {r['physical_evidence']}"] for label, r in all_arms
        ]), "",
        "### Comparison deltas", "",
        f"Each delta is Attempt 15 minus the reference. Percentage changes divide by the reference value. "
        f"Percentage points are used for hit rates and SM. "
        f"{ref(DEST.with_suffix('.audit-metrics.json'))}", "",
        *table(("Reference", "Makespan Δ s / %", "Mean JCT Δ s / %", "HBM / external / total Δ pp",
                "H2D Δ", "Preemptions Δ", "Replay / in-flight SM Δ pp", "Evidence"), [
            [label, dg(d, "makespan", "makespan_relative_pct"), dg(d, "jct", "jct_relative_pct"),
             dg(d, "hbm_pct", "external_pct", "total_pct"), dg(d, "h2d", digits=0), dg(d, "preemptions", digits=0),
             dg(d, "sm_mean", "in_flight_sm_pp"),
             f"{pairing[label]['evidence']} {r['metric_evidence']} {r['physical_evidence']}"]
            for label, r in baselines for d in (deltas[label],)
        ]), "",
        *table(("Reference", "TTFT P50 / P95 / P99 / max Δ s", "TPOT P50 / P95 Δ ms", "Evidence"), [
            [label, dg(d, "ttft_p50", "ttft_p95", "ttft_p99", "ttft_max"), dg(d, "tpot_p50", "tpot_p95", digits=3),
             pairing[label]["evidence"]] for label, d in deltas.items()
        ]), "",
        *table(("Reference", "Prompt / generation Δ tokens/s", "Peak GPU memory Δ MiB",
                "Replay NVML / engine sample Δ", "0% / 1–89% / ≥90% sample Δ", "Evidence"), [
            [label, dg(d, "prompt_tps", "generation_tps"), dg(d, "peak_mib"),
             dg(d, "sm_count", "throughput_count", digits=0), " / ".join(fmt(x, 0, True) for x in d["sm_bins"]),
             f"{result['physical_evidence']} {r['physical_evidence']} {result['throughput_evidence']} {r['throughput_evidence']}"]
            for label, r in baselines for d in (deltas[label],)
        ]), "",
    ])
    with report.open("x") as log:
        log.write("\n".join(hdr) + "\n")


def main(output_dir=OUT):
    report = output_dir / REPORT.name
    if not DEST.with_suffix(".terminal-audit.log").is_file():
        return common.stopped_report("gemma3", report)
    prior.HEAD = HEAD
    prior.ref = ref
    prior.lines = common.lf_lines
    metrics = output_dir / DEST.with_suffix(".audit-metrics.json").name
    verdict = output_dir / DEST.with_suffix(".verdict.log").name
    for path in (report, metrics, verdict):
        if path.exists():
            raise FileExistsError(path)
    result, pairs = analyze(DEST)
    checks = prior.validate(DEST, prior.ATTEMPTS["gemma3"], result)
    checks.extend(supplemental_checks(result))
    checks.extend(common.operational("gemma3"))
    lifecycle = DEST / "programs-terminal.json"
    checks.append(("Terminal program lifecycle empty",
                   lifecycle.is_file() and prior.json_file(lifecycle) == {},
                   "Terminal /programs snapshot", ref(lifecycle)))
    baselines, pairing, deltas = [], {}, {}
    for label, path, expected in BASELINES:
        baseline, baseline_pairs = analyze(path)
        if round(baseline["makespan"], 2) != expected:
            raise RuntimeError(f"{label} makespan {baseline['makespan']} differs from {expected}")
        baselines.append((label, baseline))
        paired = pairing_record(result, pairs, baseline, baseline_pairs)
        pairing[label] = paired
        deltas[label] = calculate_delta(result, baseline)
        checks.append((f"Input pairing with {label}",
                       paired["request_data_match"] and paired["cohort_match"] and paired["plan_match"],
                       f"{paired['paired_requests']:,}/1,402 matched request tuples, "
                       f"cohort={paired['cohort_match']}, plan={paired['plan_match']}", paired["evidence"]))
    performance = {"Makespan ≤3,000.0 s", "Replay NVML mean SM ≥85.0%"}
    valid = all(ok for name, ok, _, _ in checks if name not in performance)
    passed = all(ok for _, ok, _, _ in checks)
    with verdict.open("x") as log:
        print("Phase A gate " + ("PASS" if passed else "STOP") + ".", file=log)
        print("Replay validation " + ("passed" if valid else "failed") + ".", file=log)
        print(json.dumps(result["post_audit_tree"]), file=log)
        for name, ok, observed, evidence in checks:
            print(f"{name} = {'PASS' if ok else 'FAIL'} | {observed} | {evidence}", file=log)
    result["checks"] = [{"name": name, "pass": ok, "observed": observed, "evidence": evidence}
                        for name, ok, observed, evidence in checks]
    with metrics.open("x") as log:
        json.dump({"phase_a_pass": passed, "replay_valid": valid, "candidate": result, "baselines": dict(baselines), "pairing": pairing, "deltas": deltas},
                  log, indent=2, allow_nan=False)
        log.write("\n")
    write_report(result, baselines, pairing, deltas, checks, valid, passed, report)
    print(f"Replay validation {'PASS' if valid else 'FAIL'}. Phase A {'PASS' if passed else 'STOP'}. {report}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
