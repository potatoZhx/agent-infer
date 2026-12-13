"""Recompute the Qwen v2.5 replay with the v2.3.8 Attempt 05 audit method."""

import argparse
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import stage_b_v237_phase_b_audit as previous
import stage_b_v25_audit_common as common
from stage_b_v25_gemma_audit import sample_groups

audit = previous.audit
prior, evidence, table, OUT, HEAD = audit.prior, audit.evidence, audit.table, common.OUT, common.HEAD
PROBE, _, _, _ = common.workload("qwen38", "probe")
REPLAY, _, _, _ = common.workload("qwen38", "replay")
REPORT = OUT / "QWEN38_64X32_V2_ATTEMPT07_REPORT.md"
WORKER = OUT / "stage-b-v25-qwen38-worker.log"
ATT05 = OUT / "qwen38-64x32-v2-clean_joint-05"
TITLE = "# Qwen3.8-27B AgentX 64/32 · CleanJoint Stage B v2.5 Attempt 07"

previous.HEAD = audit.HEAD = HEAD
previous.PROBE = audit.PROBE = PROBE
previous.REPLAY = audit.RUN = REPLAY
previous.LABEL = audit.LABEL = "CleanJoint Att07"
previous.WORKER = WORKER
ATT06 = OUT / "qwen38-64x32-v2-clean_joint-06"
PATHS = {"CleanJoint Att06": ATT06, "CleanJoint Att05": ATT05, "CleanJoint Att03": previous.ATT03, **audit.BASELINES}
EXPECTED_MAKESPANS = (5648.65, 5351.12, 8914.35, *audit.EXPECTED)
audit.BASELINES.update({"CleanJoint Att06": ATT06, "CleanJoint Att05": ATT05})

base_probe_section = previous.probe_section
base_comprehensive_audit = previous.comprehensive_audit
base_render_deltas = previous.render_deltas
base_comparison_deltas = previous.comparison_deltas
base_render_metrics = audit.render_metrics
base_compute = audit.compute


def refs(*paths):
    return " ".join(evidence(path) for path in paths)


def compute(dest):
    data, responses, keys = base_compute(dest)
    trace, _ = prior.replay(dest)
    events = audit.history.load_events(dest / "events.jsonl")
    sent = {row["request"]: row for _, row in events["send"]}
    received = {row["request"]: row for _, row in events["response"]}
    data["active_windows"] = sample_groups(dest, trace, sent, received)
    return data, responses, keys


def historical_runs():
    result = {}
    for (label, path), expected in zip(PATHS.items(), EXPECTED_MAKESPANS, strict=True):
        data, responses, keys = compute(path)
        assert round(data["makespan_s"], 2) == expected and len(keys) == 2151, (path, data["makespan_s"], expected)
        result[label] = data, responses, keys
    counters = result["MORI 11"][0]["cache"]
    assert (counters["h2d_blocks"], counters["preemptions"]) == (33751, 0)
    assert [round(counters[f"{key}_hit_pct"], 2) for key in ("hbm", "external", "total")] == [70.72, 18.37, 89.09]
    return result


def owned_nvml(dest):
    # The worker classifies each NVML PID by os.getsid against recorded roles.
    rows = prior.json_rows(dest.with_suffix(".checkpoints.jsonl"))[1:]
    invalid = []
    for n, row in enumerate(rows, 2):
        raw = set(row.get("compute_pids", [])) | set(row.get("graphics_pids", []))
        if ("compute_pids" not in row or "graphics_pids" not in row or "owned_gpu_pids" not in row
                or raw != set(row["owned_gpu_pids"]) or (raw and not row.get("sessions"))
                or any(row.get(key) for key in ("foreign_gpu_pids", "unresolved_gpu_pids", "monitor_error"))):
            invalid.append(n)
    return rows, sum(bool(row.get("owned_gpu_pids")) for row in rows), invalid


def window_safe(dest, budget):
    launch = prior.lines(dest.with_suffix(".launch.log"))
    gpu, _ = common.gpu_identity(dest)
    return bool(launch and gpu is not None and common.allowed(gpu, budget.total_seconds() // 60, launch[0][4:]))


def comprehensive_audit(candidate, pairing):
    result = base_comprehensive_audit(candidate, pairing)
    checks = [("Probe 08 parity" if name == "Probe 05 parity" else name, ok, obs, source)
              for name, ok, obs, source in result["checks"] if name != "Replay pairing against nine baselines"]
    checks.extend(common.operational("qwen38"))
    inputs = OUT / "stage-b-v24-qwen38-inputs.log"
    digests = {line for line in prior.lines(inputs) if re.match(r"^[0-9a-f]{64}  ", line)}
    receipts = [dest.with_suffix(".preflight.log") for dest in (PROBE, REPLAY)]
    checks.append(("Historical runner helper hashes", len(digests) == 4
                   and all(digests <= set(prior.lines(path)) for path in receipts),
                   f"{len(digests)} helper script hashes checked in both preflights", refs(inputs, *receipts)))
    complete = sum(bool(row.get("cache") and row["cache"]["paired"] == 2151) for row in pairing.values())
    total = len(PATHS)
    checks.append((f"Replay pairing against {total} baselines", complete == total,
                   f"{complete}/{total} full request and response pairs, plans and cohorts",
                   refs(REPLAY / "events.jsonl", *(path / "events.jsonl" for path in PATHS.values()))))
    windows = candidate["active_windows"] if candidate else {}
    full = windows.get("full_replay", {})
    in_flight = windows.get("in_flight", {})
    checks.append(("Independent in-flight and full-window NVML recomputation",
                   bool(candidate and in_flight.get("samples")) and full.get("mean_sm") == candidate["nvml"]["mean_sm_pct"]
                   and full.get("samples") == candidate["nvml"]["samples"],
                   f"Full-window samples {full.get('samples')}, in-flight samples {in_flight.get('samples')}",
                   refs(REPLAY / "events.jsonl", REPLAY / "physical.tsv")))
    state = common.tree()
    common.audit_tree(checks, state)
    result.update(checks=checks, passed=all(ok for _, ok, _, _ in checks), post_audit_tree=state)
    return result


def comparison_deltas(candidate, baseline):
    result = base_comparison_deltas(candidate, baseline)
    result["sm_activity_pp"] = {name: group["mean_sm"] - baseline["active_windows"][name]["mean_sm"]
                                for name, group in candidate["active_windows"].items()}
    return result


def render_metrics(lines, runs, paths):
    base_render_metrics(lines, runs, paths)
    lines.extend(["", "## Active-window SM", "",
                  "In-flight samples include 0% readings while at least one request is outstanding. "
                  "The request span covers the first send through the last response. "
                  "`stage_b_v25_gemma_audit.py:45-64`.", ""])
    table(lines, ["Arm", "Request span mean / samples", "In-flight mean / samples / zeros",
                  "Positive-only mean / samples", "Evidence"], [
        (label, f"{w['request_span']['mean_sm']:.2f}% / {w['request_span']['samples']:,}",
         f"{w['in_flight']['mean_sm']:.2f}% / {w['in_flight']['samples']:,} / {w['in_flight']['zero_sm_samples']:,}",
         f"{w['nonzero_replay']['mean_sm']:.2f}% / {w['nonzero_replay']['samples']:,}",
         f"{audit.event_cite(paths[label], row)} {w['full_replay']['evidence']}")
        for label, row in runs.items() for w in (row["active_windows"],)
    ])


def branch_receipt(path):
    receipt = prior.json_file(path)
    result = []
    for branch in receipt.get("branches", []):
        usage = branch.get("after_pressure", {}).get("usage", {})
        delta = branch.get("counter_delta", {})
        result.append((usage.get("prompt_tokens_details", {}).get("cached_tokens"),
                       delta.get("external_prefix_cache_hits_total"), delta.get("simple_kv_offload_load_blocks_total")))
    return result


def probe_section(lines):
    current = PROBE / "generation-host.json"
    receipt = prior.json_file(current)
    data = branch_receipt(current)
    if data and all(all(value is not None for value in row) for row in data):
        base_probe_section(lines)
        lines[:] = [line.replace("## Probe 05 parity", "## Probe 08 parity") for line in lines]
    else:
        parity = PROBE.with_suffix(".parity-audit.log")
        lines.extend(["", "## Probe 08 parity", "", *prior.lines(parity), "", evidence(parity)])
    rows, active, invalid = previous.owned_nvml(PROBE)
    intervals = [(n, row["poll_interval_s"]) for n, row in enumerate(rows, 2)
                 if row.get("poll_interval_s") is not None]
    if intervals:
        n, max_gap = max(intervals, key=lambda item: item[1])
        checks = PROBE.with_suffix(".checkpoints.jsonl")
        lines.extend(["", f"The 5 s guard recorded {len(rows):,} ownership polls, including {active:,} with "
                      f"an owned GPU PID. Maximum observed interval {max_gap:.3f} s. "
                      f"Invalid PID attributions {len(invalid)}. "
                      f"{evidence(checks)} {audit.cite(OUT, checks.name, n - 1, n)}."])
    comparisons = []
    for previous_id in ("07", "06", "05", "04"):
        baseline = OUT / f"probe-v2-qwen38-{previous_id}" / current.name
        for i, (a, b) in enumerate(zip(data, branch_receipt(baseline)), 1):
            if None not in (*a, *b):
                comparisons.append((previous_id, i, *(f"{x-y:+,.0f}" for x, y in zip(a, b)),
                                    refs(current, baseline)))
    if comparisons:
        lines.extend(["", "### Probe comparison deltas", "",
                      "Each delta is Probe 08 minus the named probe."])
        table(lines, ["Baseline", "Branch", "Post-pressure cached tokens Δ", "External hit tokens Δ",
                      "H2D blocks Δ", "Evidence"], comparisons)



def render_deltas(lines, deltas, runs, paths):
    base_render_deltas(lines, deltas, runs, paths)

    def change(row, section, keys, digits=2):
        return " / ".join(prior.fmt(row[section][k], digits, signed=True) for k in keys)

    def render(title, headers, rows):
        lines.extend(["", "### " + title, ""])
        table(lines, ["Baseline", *headers, "Evidence"], rows)

    candidate_label = previous.LABEL
    render("Latency, decode and GPU memory deltas", [
        "TTFT P50 / P95 / P99 / max Δ (s)", "TPOT P50 / P95 Δ (ms)",
        "Client / engine decode sum Δ (s)", "Peak replay memory Δ (MiB)",
    ], [
        (label, change(row, "latency", ("ttft_p50_s", "ttft_p95_s", "ttft_p99_s", "ttft_max_s")),
         change(row, "latency", ("tpot_p50_ms", "tpot_p95_ms"), digits=3),
         prior.fmt(row["latency"]["sum_decode_s"], signed=True) + " / "
         + prior.fmt(row["cache"]["engine_sum_decode_s"], signed=True),
         prior.fmt(row["nvml"]["peak_replay_mib"], signed=True),
         " ".join(f"{audit.event_cite(paths[l], runs[l])} "
                  f"{audit.counter_cite(paths[l], runs[l], 'request_decode_time_seconds_sum')} "
                  f"{audit.cite(paths[l], 'physical.tsv', *runs[l]['nvml']['lines'])}"
                  for l in (candidate_label, label)))
        for label, row in deltas.items()
    ])
    render("Queue, KV utilization and SM distribution deltas", [
        "Waiting mean / peak Δ", "Deferred mean / peak Δ", "Running mean / peak Δ",
        "KV usage mean / peak Δ (pp)", "Mean queue time Δ (s)",
        "SM bin count Δ (0% / 1–89% / ≥90%)", "SM bin share Δ (pp)", "NVML / engine sample count Δ",
    ], [
        (label, change(row, "queue_and_kv", ("waiting_mean", "waiting_peak")),
         change(row, "queue_and_kv", ("deferred_mean", "deferred_peak")),
         change(row, "queue_and_kv", ("running_mean", "running_peak")),
         change(row, "queue_and_kv", ("kv_mean_pct", "kv_peak_pct")),
         prior.fmt(row["queue_and_kv"]["queue_time_mean_s"], signed=True),
         " / ".join(prior.fmt(n, 0, signed=True) for n in row["nvml"]["bin_counts"]),
         " / ".join(prior.fmt(n, signed=True) for n in row["nvml"]["bin_pcts"]),
         f"{row['nvml']['samples']:+,} / {row['engine_throughput']['samples']:+,}",
         " ".join(f"{audit.cite(paths[l], 'engine.log', *runs[l]['engine_throughput']['sample_lines'])} "
                  f"{audit.cite(paths[l], 'physical.tsv', *runs[l]['nvml']['lines'])} "
                  f"{audit.cite(paths[l], runs[l]['queue_and_kv']['queue_source'], *runs[l]['queue_and_kv']['queue_lines'])}"
                  for l in (candidate_label, label)))
        for label, row in deltas.items()
    ])
    render("SM deltas by request activity", ["Replay / request span / in-flight / positive-only Δ (pp)"], [
        (label, change(row, "sm_activity_pp", ("full_replay", "request_span", "in_flight", "nonzero_replay")),
         " ".join(runs[key]["active_windows"]["full_replay"]["evidence"] for key in (candidate_label, label)))
        for label, row in deltas.items()
    ])


def record_failed_replay(lines):
    data = prior.json_file(REPLAY.with_suffix(".audit-metrics.json"))
    incident = REPLAY.with_suffix(".ownership-incident.log")
    if incident.is_file():
        checkpoints = REPLAY.with_suffix(".checkpoints.jsonl")
        foreign = [(n, row) for n, row in enumerate(prior.json_rows(checkpoints), 1)
                   if row.get("foreign_gpu_pids")]
        if foreign:
            first, first_row = foreign[0]
            last, last_row = foreign[-1]
            lines.extend([
                "", "### GPU ownership incident", "",
                f"The guard classified compute PID(s) {data['audit']['foreign_gpu_pids']} as foreign "
                f"on {len(foreign)} polls. The first was at {first_row['cst']} and the last at {last_row['cst']}. "
                f"{audit.cite(OUT, checkpoints.name, first, last)} {evidence(incident)}",
                "",
                f"The runner checks ownership before writing its summary. See the scheduler exit and "
                f"runner traceback in {evidence(REPLAY.with_suffix('.launch.log'))} "
                "`run_stage_b_v2.py:76-117`.",
            ])
    deltas = data["comparison_deltas"]
    if deltas:
        runs = data["runs"]
        paths = {previous.LABEL: REPLAY, **PATHS}
        lines.extend(["", "### Descriptive makespan comparisons", "",
                      "These differences use the completed raw replay trace. This attempt failed validation.", ""])
        table(lines, ["Baseline", "Makespan Δ (s / %)", "Evidence"], [
            (label, f"{row['makespan_delta_s']:+,.2f} / {row['makespan_delta_pct']:+.2f}%",
             f"{audit.event_cite(REPLAY, runs[previous.LABEL])} {audit.event_cite(PATHS[label], runs[label])}")
            for label, row in data["pairing"].items()
        ])
        render_deltas(lines, deltas, runs, paths)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baselines", action="store_true")
    args = parser.parse_args()
    prior.lines = common.lf_lines
    if args.baselines:
        for label, (row, _, keys) in historical_runs().items():
            print(label, row["makespan_s"], row["nvml"]["mean_sm_pct"], row["active_windows"]["in_flight"]["mean_sm"], len(keys))
        return 0
    if not REPLAY.with_suffix(".terminal-audit.log").is_file():
        return common.stopped_report("qwen38", REPORT)
    if REPORT.exists():
        raise FileExistsError(REPORT)
    audit.compute, audit.render_metrics = compute, render_metrics
    previous.historical_runs, previous.owned_nvml, previous.window_safe = historical_runs, owned_nvml, window_safe
    previous.comprehensive_audit, previous.probe_section = comprehensive_audit, probe_section
    previous.render_deltas, previous.comparison_deltas = render_deltas, comparison_deltas
    with TemporaryDirectory(prefix="clean-joint-v25-qwen-report-") as folder:
        previous.REPORT = Path(folder) / "report.md"
        passed = previous.write_report()
        source = previous.REPORT.read_text().splitlines()
    source[0] = TITLE
    if not passed:
        record_failed_replay(source)
    with REPORT.open("x") as stream:
        stream.write("\n".join(line.replace("Attempt 04", "Attempt 07") for line in source) + "\n")
    print(f"{'PASS' if passed else 'FAIL'} {REPORT}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
