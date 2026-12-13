"""Generate the Attempt 04 terminal audit from saved artifacts, without GPU queries."""

from collections import Counter
from datetime import datetime, timedelta
import json
import sys

import stage_b_phase_b03_audit as audit
from stage_b_v237_phase_b_validation import HEAD, OUT, PROBE, REPLAY, REPORT


prior, evidence, table = audit.prior, audit.evidence, audit.table
LABEL = "CleanJoint Att04"
ATT03 = OUT / "qwen38-64x32-v2-clean_joint-03"
WORKER = OUT / "stage-b-v237-qwen38-worker.log"
audit.HEAD, audit.PROBE, audit.RUN, audit.LABEL = HEAD, PROBE, REPLAY, LABEL


def historical_runs():
    latest = audit.compute(ATT03)
    assert round(latest[0]["makespan_s"], 2) == 8914.35, ATT03
    assert len(latest[2]) == 2151, ATT03
    return {"CleanJoint Att03": latest, **audit.historical_runs()}


def log_json(path, line_index):
    rows = prior.lines(path)
    return json.loads(rows[line_index]) if len(rows) > line_index else {}


def owned_nvml(dest):
    rows = prior.json_rows(dest.with_suffix(".checkpoints.jsonl"))[1:]
    fields = ("compute_pids", "graphics_pids", "owned_gpu_pids", "foreign_gpu_pids", "unresolved_gpu_pids")

    def valid(row):
        if not all(field in row for field in fields):
            return False
        raw = set(row["compute_pids"]) | set(row["graphics_pids"])
        attribution = row.get("gpu_pid_sessions", {})
        return (raw == set(row["owned_gpu_pids"]) == set(map(int, attribution))
                and not row["foreign_gpu_pids"] and not row["unresolved_gpu_pids"]
                and all(str(sid) in row["sessions"] for sid in attribution.values()))

    invalid = [n for n, row in enumerate(rows, 2) if not valid(row)]
    active = sum(bool(row.get("owned_gpu_pids")) for row in rows)
    return rows, active, invalid


def window_safe(dest, budget):
    preflight = prior.lines(dest.with_suffix(".preflight.log"))
    launch = prior.lines(dest.with_suffix(".launch.log"))
    if not preflight or not launch:
        return False
    now = datetime.fromisoformat(launch[0].split()[1])
    gpu = json.loads(preflight[3].removeprefix("selected="))["gpu"]
    return gpu >= 4 or (5 <= now.hour and now + budget < now.replace(hour=23, minute=0, second=0, microsecond=0))


def release_check(dest):
    start = log_json(dest.with_suffix(".checkpoints.jsonl"), 0)
    corroboration = log_json(dest.with_suffix(".terminal-gpu-verification.log"), 1)
    followup = log_json(dest.with_suffix(".post-release-gpu.log"), 1)
    return all(row.get("compute_pids") == row.get("graphics_pids") == []
               and row.get("gpu") == start.get("gpu")
               and row.get("uuid") == start.get("gpu_uuid") for row in (corroboration, followup))


def comprehensive_audit(candidate, pairing):
    result = audit.run_audit(REPLAY, candidate)
    checks = [("Probe 05 parity" if label == "Probe 03 parity" else label, ok, value, ref)
              for label, ok, value, ref in result["checks"]]
    trace = result["replay_trace"]
    terminal = result["terminal"]
    events_file = REPLAY / "events.jsonl"
    events = audit.history.load_events(events_file) if events_file.is_file() else {}
    group = {kind: [row for _, row in rows] for kind, rows in events.items()}
    sent_ids = Counter(row["request"] for row in group.get("send", []))
    token_ids = Counter(row["request"] for row in group.get("first_token", []))
    terminal_programs = Counter(row["program"] for row in group.get("send", []) if row.get("terminal"))
    released_programs = Counter(row["program"] for row in group.get("release", []))
    admitted = Counter(row["task"] for row in group.get("slot_admit", []))
    finished = Counter(row["task"] for row in group.get("slot_finish", []))
    checks.append(("Replay event identity", len(sent_ids) == 2151 and sent_ids == token_ids
                   and len(admitted) == 64 and admitted == finished
                   and sum(released_programs.values()) == 137 and terminal_programs == released_programs,
                   f"{len(token_ids):,} unique first-token IDs, {len(finished)} program IDs, "
                   f"{sum(released_programs.values())} release events",
                   evidence(events_file)))
    probe_rows, probe_active, probe_invalid = owned_nvml(PROBE)
    rows, active, invalid = owned_nvml(REPLAY)
    result["invalid_nvml_poll_lines"] = {"probe": probe_invalid, "replay": invalid}
    checks.append(("NVML PID attribution at every guard poll", bool(rows and probe_rows and active and probe_active)
                   and not (invalid or probe_invalid), f"probe {len(probe_rows):,} polls ({probe_active:,} active), "
                   f"replay {len(rows):,} polls ({active:,} active), invalid polls {len(probe_invalid)} / {len(invalid)}",
                   f"{evidence(PROBE.with_suffix('.checkpoints.jsonl'))} {evidence(REPLAY.with_suffix('.checkpoints.jsonl'))}"))
    in_replay = [(n, row["poll_interval_s"]) for n, row in enumerate(rows, 2)
                 if row.get("poll_interval_s") is not None and trace["replay_started"] is not None
                 and trace["replay_ended"] is not None
                 and trace["replay_started"] <= row["time"] <= trace["replay_ended"]]
    max_line, max_replay_poll = max(in_replay, key=lambda item: item[1], default=(None, None))
    result["replay_poll_timing"] = dict(samples=len(in_replay), max_gap_s=max_replay_poll, max_gap_ending_line=max_line)
    checks.append(("Guard brackets replay window", bool(in_replay) and rows[0]["time"] <= trace["replay_started"]
                   <= trace["replay_ended"] <= rows[-1]["time"],
                   f"{len(in_replay):,} in-window polls, maximum {prior.fmt(max_replay_poll, 3)} s",
                   evidence(REPLAY.with_suffix(".checkpoints.jsonl"))))
    checks.append(("Independent terminal and delayed GPU observations", release_check(PROBE) and release_check(REPLAY),
                   "Compute and graphics PID lists checked by NVML on the reserved UUID",
                   " ".join(evidence(dest.with_suffix(suffix)) for dest in (PROBE, REPLAY)
                            for suffix in (".terminal-gpu-verification.log", ".post-release-gpu.log"))))
    checks.append(("CST reservation windows", window_safe(PROBE, timedelta(minutes=30))
                   and window_safe(REPLAY, timedelta(hours=3)), "30m and 3h reservation horizons",
                   f"{evidence(PROBE.with_suffix('.launch.log'))} {evidence(REPLAY.with_suffix('.launch.log'))}"))
    contract = prior.json_file(REPLAY / "contract.json")
    expected = dict(cell="qwen38-64x32", arm="clean_joint", model="/data/models/Qwen3.8-27B",
                    programs=64, concurrency=32, requests=2151, context=131072,
                    host_cache_bytes=111247360000, expected_usable_slots=1483,
                    agentcache_cfg={"clean_joint": {"version": "v9"}})
    mismatched = [key for key, value in expected.items() if contract.get(key) != value]
    checks.append(("Replay model and configuration", not mismatched,
                   "64 programs, concurrency 32, Qwen3.8-27B, CleanJoint v9" if not mismatched else str(mismatched),
                   evidence(REPLAY / "contract.json")))
    counts = terminal.get("counts", {})
    recomputed = bool(candidate) and terminal.get("in_flight") == 0 and all(
        counts.get(key) == n for key, n in candidate["event_counts"].items()
    ) and trace["sm_bins"] == candidate["nvml"]["bin_counts"] and trace["sm_mean"] == candidate["nvml"]["mean_sm_pct"]
    summary = prior.json_file(REPLAY / "summary.json")
    recomputed = (recomputed and summary.get("num_gpu_blocks") == candidate["cache"]["num_gpu_blocks"]
                  and summary.get("gpu_sample_peak_MiB") == candidate["health"]["peak_health_mib"])
    checks.append(("Independent trace, NVML and summary counters", recomputed,
                   "Event counts, SM mean and bins, total GPU blocks and health peak compared",
                   f"{evidence(events_file)} {trace['physical_evidence']} {evidence(REPLAY / 'summary.json')} "
                   f"{evidence(REPLAY.with_suffix('.terminal-audit.log'))}"))
    full_pairs = sum(bool(row.get("cache") and row["cache"]["paired"] == 2151) for row in pairing.values())
    checks.append(("Replay pairing against nine baselines", full_pairs == 9,
                   f"{full_pairs}/9 plan, cohort, request-key and response-key matches",
                   f"{evidence(events_file)} {evidence(ATT03 / 'events.jsonl')} `stage_b_phase_b03_audit.py:273-287`"))
    result.update(checks=checks, passed=all(ok for _, ok, _, _ in checks))
    return result


def comparison_deltas(candidate, baseline):
    sections = {
        "": ("makespan_s", "mean_jct_s"),
        "cache": ("hbm_hit_pct", "external_hit_pct", "total_hit_pct", "h2d_blocks", "preemptions", "engine_sum_decode_s"),
        "nvml": ("samples", "mean_sm_pct", "bin_counts", "bin_pcts", "peak_replay_mib"),
        "engine_throughput": ("samples", "prompt_tps_mean", "generation_tps_mean"),
        "latency": ("ttft_p50_s", "ttft_p95_s", "ttft_p99_s", "ttft_max_s", "tpot_p50_ms", "tpot_p95_ms", "sum_decode_s"),
        "queue_and_kv": ("waiting_mean", "waiting_peak", "deferred_mean", "deferred_peak", "running_mean",
                         "running_peak", "kv_mean_pct", "kv_peak_pct", "queue_time_mean_s"),
    }
    result = {}
    for section, keys in sections.items():
        current = candidate[section] if section else candidate
        previous = baseline[section] if section else baseline
        values = {}
        for key in keys:
            a, b = current[key], previous[key]
            values[key] = [x - y for x, y in zip(a, b, strict=True)] if isinstance(a, list) else a - b
        if section:
            result[section] = values
        else:
            result.update(values)
    result["mean_jct_pct"] = 100 * result["mean_jct_s"] / baseline["mean_jct_s"]
    return result


def probe_section(lines):
    parity = PROBE.with_suffix(".parity-audit.log")
    recorded = prior.lines(parity)
    lines.extend(["", "## Probe 05 parity", "", *[line + "  " for line in recorded], ""])
    if not recorded:
        lines.append(f"The worker produced no terminal parity verdict. {evidence(WORKER)}.")
    receipt_path = PROBE / "generation-host.json"
    receipt = prior.json_file(receipt_path)
    branches = []
    for index, branch in enumerate(receipt.get("branches", []), 1):
        cold, warm = (branch[key]["usage"] for key in ("cold", "after_pressure"))
        delta = branch["counter_delta"]
        branches.append((index, cold["prompt_tokens"], cold["completion_tokens"], branch["pressure_requests"],
                         f"{cold['prompt_tokens_details']['cached_tokens']:,} / "
                         f"{warm['prompt_tokens_details']['cached_tokens']:,}",
                         f"{int(delta['external_prefix_cache_hits_total']):,}",
                         f"{int(delta['simple_kv_offload_load_blocks_total']):,}"))
    if branches:
        table(lines, ["Branch", "Prompt tokens", "Continuation tokens", "Pressure requests",
                      "Cold / post-pressure cached tokens", "External hit tokens", "H2D blocks"], branches)
        lines.extend(["", f"Shared boundary measured {receipt['shared_boundary_tokens']:,} tokens. {evidence(receipt_path)}."])
    lines.extend(["", "GPU release evidence " + " ".join(evidence(PROBE.with_suffix(suffix)) for suffix in
                  (".terminal-audit.log", ".terminal-gpu-verification.log", ".post-release-gpu.log")) + "."])


def render_deltas(lines, deltas, runs, paths):
    lines.extend(["", "## Performance deltas", "",
                  "Deltas are Attempt 04 minus the baseline. Rate and utilization deltas are in percentage points.", ""])
    table(lines, ["Baseline", "Mean JCT Δ (s / %)", "HBM / external / total Δ (pp)", "H2D / preemption Δ",
                  "Mean SM Δ (pp)", "Prompt / generation Δ (tok/s)", "Evidence"], [
        (label, f"{row['mean_jct_s']:+,.2f} / {row['mean_jct_pct']:+.2f}%",
         " / ".join(f"{row['cache'][key]:+.2f}" for key in ("hbm_hit_pct", "external_hit_pct", "total_hit_pct")),
         f"{row['cache']['h2d_blocks']:+,} / {row['cache']['preemptions']:+,}", f"{row['nvml']['mean_sm_pct']:+.2f}",
         " / ".join(f"{row['engine_throughput'][key]:+,.2f}" for key in ("prompt_tps_mean", "generation_tps_mean")),
         f"{audit.event_cite(paths[LABEL], runs[LABEL])} {audit.event_cite(paths[label], runs[label])} "
         f"{audit.cite(paths[label], 'physical.tsv', *runs[label]['nvml']['lines'])} "
         f"{audit.cite(paths[label], 'engine.log', *runs[label]['engine_throughput']['sample_lines'])}")
        for label, row in deltas.items()
    ])


def write_report():
    title = "# Qwen3.8-27B AgentX 64/32 · CleanJoint Stage B v2.3.7 Attempt 04"
    lines = [title, ""]
    if not REPLAY.with_suffix(".launch.log").is_file():
        parity_file = PROBE.with_suffix(".parity-audit.log")
        parity = "Parity gate PASS." in prior.lines(parity_file)
        reason = "Replay preflight or submission did not finish." if parity else "Probe 05 did not pass the required gates."
        lines.extend([f"**Attempt 04 not run.** {reason} {evidence(parity_file)} {evidence(WORKER)}.", ""])
        preflight = PROBE.with_suffix(".preflight.log")
        commands = [line.removeprefix("command=") for line in prior.lines(preflight) if line.startswith("command=")]
        if commands:
            lines.extend(["## Run contract", "", "```bash", *commands, "```", "", evidence(preflight)])
        probe_section(lines)
        launch_file = PROBE.with_suffix(".launch.log")
        failure = [(n, line) for n, line in enumerate(prior.lines(launch_file), 1)
                   if line.startswith("AssertionError: Dual-branch gates failed:")]
        if failure:
            n, _ = failure[-1]
            lines.extend(["", "## Failure evidence", "",
                          "The branch checker exited 0 and wrote the parity receipt. The probe wrapper asserted on "
                          "the two false aggregate gates and `gpu run` returned 1. "
                          f"{audit.cite(OUT, launch_file.name, n - 3, n + 2)} `probe_qwen38_v2.py:142-151`. "])
        receipt = PROBE / "generation-host.json"
        previous = OUT / "probe-v2-qwen38-04" / "generation-host.json"
        current_branches = prior.json_file(receipt).get("branches", [])
        previous_branches = prior.json_file(previous).get("branches", [])
        if len(current_branches) == len(previous_branches) == 2:
            source_ranges = [(61, 82), (141, 162)]
            rows = []
            for num, (current, old) in enumerate(zip(current_branches, previous_branches, strict=True), 1):
                cn, on = current["counter_delta"], old["counter_delta"]
                hit, load = "external_prefix_cache_hits_total", "simple_kv_offload_load_blocks_total"
                detail = current["after_pressure"]["usage"]["prompt_tokens_details"]
                first, last = source_ranges[num - 1]
                rows.append((num, f"{detail['cached_tokens']:,}", f"{cn[hit]:,.0f} / {on[hit]:,.0f}",
                             f"{cn[load]:,.0f} / {on[load]:,.0f}",
                             f"{cn[hit] - on[hit]:+,.0f} / {cn[load] - on[load]:+,.0f}",
                             f"{audit.cite(PROBE, receipt.name, first, last)} "
                             f"{audit.cite(previous.parent, previous.name, first, last)}"))
            lines.extend(["", "### Comparison with passing Probe 04", ""])
            table(lines, ["Branch", "Probe 05 cached tokens after pressure", "External hit tokens 05 / 04",
                          "H2D blocks 05 / 04", "External hit tokens / H2D blocks Δ", "Evidence"], rows)
            lines.extend(["", "Branch 2 returned zero cached tokens and created 12,544 cache tokens. Its continuation "
                          "matched the cold control. Both external restore counters stayed flat, so the branch "
                          "failed the external-restore and full-boundary checks. "
                          f"{audit.cite(PROBE, receipt.name, 141, 165)} "
                          "`../../qwen38-agentx64-mori-20261201/check_host_branches.py:65-82`."])
        lines.extend(["", "## Replay validation", "",
                      "Replay metrics, trace, and pairing deltas against Att03, Att02, Att01, MORI 11, MORI 04, "
                      "MORI 05, MORI 08, PT, and Vanilla are unavailable because Attempt 04 was gated on a passing probe. "
                      f"{evidence(parity_file)} {evidence(WORKER)}."])
        with REPORT.open("x") as stream:
            stream.write("\n".join(lines) + "\n")
        return False

    baselines = historical_runs()
    candidate, parse_error = None, None
    try:
        candidate = audit.compute(REPLAY)
    except (AssertionError, FileNotFoundError, KeyError, ValueError, IndexError) as exc:
        parse_error = f"{type(exc).__name__}: {exc}"
    pairing, pairing_errors = {}, {}
    if candidate:
        for label, baseline in baselines.items():
            try:
                pairing.update(audit.compare(candidate, {label: baseline}))
            except (AssertionError, KeyError, ValueError) as exc:
                pairing_errors[label] = f"{type(exc).__name__}: {exc}"
    checks = comprehensive_audit(candidate[0] if candidate else None, pairing)
    trace, terminal = checks["replay_trace"], checks["terminal"]
    verdict = "PASS" if checks["passed"] else "FAIL"
    paths = {LABEL: REPLAY, "CleanJoint Att03": ATT03, **audit.BASELINES}
    runs = {label: data for label, (data, _, _) in baselines.items()}
    deltas = {}
    if candidate:
        deltas = {label: comparison_deltas(candidate[0], baseline) for label, baseline in runs.items()}
        runs = {LABEL: candidate[0], **runs}
    lines.extend([
        f"**Phase B {verdict}.** Physical GPU {checks['gpu']} recorded {trace['requests']:,} responses across "
        f"{trace['completed_programs']} completed programs. Replay makespan was {prior.fmt(trace['makespan'])} s. "
        f"{trace['trace_evidence']} {evidence(REPLAY / 'summary.json')}.", "", "## Run contract and terminal audit", "",
        "```bash", *[line.removeprefix("command=") for dest in (PROBE, REPLAY)
                      for line in prior.lines(dest.with_suffix(".preflight.log")) if line.startswith("command=")], "```", "",
        f"{evidence(PROBE.with_suffix('.preflight.log'))} {evidence(REPLAY.with_suffix('.preflight.log'))} "
        f"{evidence(REPLAY / 'contract.json')}", "",
    ])
    table(lines, ["Gate", "Verdict", "Observed", "Evidence"], [
        (name, "PASS" if passed else "FAIL", value, ref) for name, passed, value, ref in checks["checks"]
    ])
    gaps = [prior.fmt(terminal.get(key), 3) for key in ("max_event_gap_s", "max_trace_gap_s", "max_zero_sm_span_s",
                                                      "max_nvml_interval_s")]
    lines.extend(["", f"The longest in-flight first-token or response gap was {gaps[0]} s. The longest trace gap "
                  f"was {gaps[1]} s. The longest consecutive 0% SM span was {gaps[2]} s. The maximum NVML interval "
                  f"was {gaps[3]} s. {evidence(REPLAY.with_suffix('.checkpoints.jsonl'))} {trace['physical_evidence']}."])
    timing = checks["replay_poll_timing"]
    if timing["max_gap_ending_line"]:
        end = timing["max_gap_ending_line"]
        lines.extend(["", f"The longest guard interval ending inside replay was {timing['max_gap_s']:.3f} s. "
                      f"The maximum across the full reservation was {checks['max_poll_s']:.3f} s. "
                      f"{audit.cite(OUT, REPLAY.with_suffix('.checkpoints.jsonl').name, end - 1, end)} "
                      f"{evidence(REPLAY.with_suffix('.terminal-audit.log'))}."])
    probe_section(lines)
    mori11 = audit.BASELINES["MORI 11"]
    lines.extend(["", "## Performance and cache", "",
                  "HBM and external hit rates use the same prefix-query token denominator. Total hit rate sums "
                  "the two numerators. H2D counts completed restores. `QWEN38_64X32_V2_ATTEMPT02_REPORT.md:27-29`.", "",
                  "Attempt 01 includes 15 runner health samples with foreign GPU PIDs. MORI 11 recorded one "
                  "periodic nvidia-smi health-query timeout. Its independent NVML series supplies its SM and memory figures. "
                  "`QWEN38_64X32_V2_ATTEMPT01_REPORT.md:3-5` "
                  f"{evidence(mori11 / 'monitor-error.log')} "
                  f"{audit.cite(mori11, 'physical.tsv', *runs['MORI 11']['nvml']['lines'])}."])
    if parse_error:
        lines.extend(["", f"Attempt 04 metrics were unavailable ({parse_error}). {trace['trace_evidence']}."])
    elif not checks["passed"]:
        lines.extend(["", f"Attempt 04 metrics are descriptive following failed validation. {trace['trace_evidence']}."])
    audit.render_metrics(lines, runs, paths)
    audit.render_pairing(lines, pairing, runs, paths, checks["passed"])
    if pairing_errors:
        lines.extend(["", f"Pairing errors {json.dumps(pairing_errors)}. {trace['trace_evidence']}."])
    if deltas and checks["passed"]:
        render_deltas(lines, deltas, runs, paths)
    lines.extend(["", "## Engine and terminal diagnostics", ""])
    if candidate:
        engine = candidate[0]["engine_log"]
        lines.append(f"The engine recorded {len(engine['warning_lines'])} warning-level lines, "
                     f"{len(engine['cubin_warning_lines'])} TorchInductor missing-cubin messages, "
                     f"{len(engine['traceback_lines'])} traceback headers, and "
                     f"{len(engine['failed_http_lines'])} HTTP 4xx/5xx lines. {evidence(REPLAY / 'engine.log')}.")
    for label, key in (("Expected process diagnostics", "expected_diagnostics"), ("Process log errors", "process_log_errors")):
        if checks[key]:
            lines.extend(["", label + " " + " ".join(checks[key]) + "."])
    metrics = REPLAY.with_suffix(".audit-metrics.json")
    verdict_path = REPLAY.with_suffix(".verdict.log")
    data = json.dumps(dict(verdict=verdict, audit=checks, candidate_parse_error=parse_error, runs=runs,
                           pairing=pairing, pairing_errors=pairing_errors, comparison_deltas=deltas), indent=2) + "\n"
    lines.extend(["", "Full-precision metrics, comparison deltas and source line numbers "
                  f"{audit.cite(OUT, metrics.name, 1, data.count(chr(10)))}."])
    for path in (REPORT, metrics, verdict_path):
        if path.exists():
            raise FileExistsError(path)
    with metrics.open("x") as stream:
        stream.write(data)
    with verdict_path.open("x") as stream:
        print(f"Phase B {verdict}.", file=stream)
        for name, ok, observed, source in checks["checks"]:
            print(f"{name} = {'PASS' if ok else 'FAIL'} | {observed} | {source}", file=stream)
    with REPORT.open("x") as stream:
        stream.write("\n".join(lines) + "\n")
    return checks["passed"]


if __name__ == "__main__":
    sys.exit(0 if write_report() else 1)
