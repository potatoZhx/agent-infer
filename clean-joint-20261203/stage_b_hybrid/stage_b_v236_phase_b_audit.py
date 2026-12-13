"""Audit Stage B v2.3.6 Attempt 03 using the established Qwen comparison parser."""
import json
from pathlib import Path
import sys
import time

import stage_b_phase_b03_audit as audit
from stage_b_v236_phase_b_guard import HEAD, OUT, PROBE, REPLAY

audit.HEAD, audit.PROBE = HEAD, PROBE
REPORT = audit.REPORT
evidence, table = audit.evidence, audit.table


def await_terminal():
    probe = PROBE.with_suffix(".parity-audit.log")
    corroboration = PROBE.with_suffix(".initial-parity-audit.log")
    terminal = REPLAY.with_suffix(".post-release-gpu.log")
    while True:
        if len(audit.prior.lines(terminal)) >= 2:
            return True
        lines = audit.prior.lines(probe)
        if corroboration.exists() and lines and lines[-1] == "Parity gate FAIL.":
            return False
        time.sleep(10)


def replay_audit(parsed):
    result = audit.run_audit(REPLAY, parsed)
    checks = [("Probe 04 parity" if label == "Probe 03 parity" else label, state, value, source)
              for label, state, value, source in result["checks"]]
    checkpoints = REPLAY.with_suffix(".checkpoints.jsonl")
    polls = audit.prior.json_rows(checkpoints)[1:]
    full_partition = bool(polls) and all(
        set(row.get("compute_pids", [])) | set(row.get("graphics_pids", []))
        == set(row.get("owned_gpu_pids", []))
        and all(role in row for role in ("compute_pids", "graphics_pids", "owned_gpu_pids"))
        for row in polls
    )
    checks.append(("NVML PID attribution at every guard poll", full_partition,
                   f"{len(polls):,} raw NVML compute and graphics PID samples", evidence(checkpoints)))
    result["checks"] = checks
    result["passed"] = all(check[1] for check in checks)
    return result


def probe_section(lines):
    parity = PROBE.with_suffix(".parity-audit.log")
    receipt_path = PROBE / "generation-host.json"
    receipt = audit.prior.json_file(receipt_path)
    lines.extend(["", "## Probe 04 parity", "", *[line + "  " for line in audit.prior.lines(parity)], "",
                  "The initial probe monitor logged the partition of NVML PIDs into owned, foreign, and "
                  "unresolved classes. At scheduler exit all three lists were empty. A separate NVML query "
                  "and the delayed follow-up both directly recorded empty compute and graphics PID lists. "
                  f"{evidence(PROBE.with_suffix('.terminal-audit.log'))} "
                  f"{evidence(PROBE.with_suffix('.terminal-gpu-verification.log'))} "
                  f"{evidence(PROBE.with_suffix('.post-release-gpu.log'))}.", ""])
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
                      "Cold / restored cached tokens", "External hit tokens", "H2D blocks"], branches)
        lines.extend(["", f"Shared boundary measured {receipt['shared_boundary_tokens']:,} tokens. "
                      f"{evidence(receipt_path)}."])


def write_report():
    baselines = audit.historical_runs()
    candidate, parse_error = None, None
    try:
        candidate = audit.compute(REPLAY)
    except (AssertionError, FileNotFoundError, KeyError, ValueError, IndexError) as exc:
        parse_error = f"{type(exc).__name__}: {exc}"
    checks = replay_audit(candidate[0] if candidate else None)
    verdict = "PASS" if checks["passed"] else "FAIL"
    trace, terminal = checks["replay_trace"], checks["terminal"]
    paired = audit.compare(candidate, baselines) if candidate else {}
    paths = {audit.LABEL: REPLAY, **audit.BASELINES}
    all_runs = {label: data for label, (data, _, _) in baselines.items()}
    if candidate:
        all_runs = {audit.LABEL: candidate[0], **all_runs}
    commands = [next(line.removeprefix("command=") for line in audit.prior.lines(dest.with_suffix(".preflight.log"))
                     if line.startswith("command=")) for dest in (PROBE, REPLAY)]
    lines = [
        "# Qwen3.8-27B AgentX 64/32 · CleanJoint Stage B v2.3.6 Attempt 03", "",
        f"**Phase B {verdict}.** Physical GPU {checks['gpu']} recorded {trace['requests']:,} responses across "
        f"{trace['completed_programs']} completed programs. Replay makespan was "
        f"{audit.prior.fmt(trace['makespan'])} s. {trace['trace_evidence']} {evidence(REPLAY / 'summary.json')}.", "",
        "## Run contract and terminal audit", "", "```bash", *commands, "```", "",
        f"{evidence(PROBE.with_suffix('.preflight.log'))} {evidence(REPLAY.with_suffix('.preflight.log'))} "
        f"{evidence(REPLAY / 'contract.json')}.",
    ]
    table(lines, ["Gate", "Verdict", "Observed", "Evidence"], [
        (label, "PASS" if state else "FAIL", value, source)
        for label, state, value, source in checks["checks"]
    ])
    gap = [audit.prior.fmt(terminal.get(key), 3) for key in ("max_event_gap_s", "max_trace_gap_s",
                                                           "max_zero_sm_span_s", "max_nvml_interval_s")]
    lines.extend(["", f"The longest in-flight first-token or response gap was {gap[0]} s. "
                  f"The longest trace gap was {gap[1]} s. The longest consecutive 0% SM span was {gap[2]} s. "
                  f"The longest NVML sampling interval was {gap[3]} s. "
                  f"{evidence(REPLAY.with_suffix('.checkpoints.jsonl'))} {trace['physical_evidence']}."])
    probe_section(lines)
    mori11 = audit.BASELINES["MORI 11"]
    lines.extend(["", "## Performance and cache", "",
                  "HBM and external hit rates use the same prefix-query token denominator. Total hit rate "
                  "uses their summed numerators. H2D counts completed restores. "
                  "`QWEN38_64X32_V2_ATTEMPT02_REPORT.md:27-29`.", "",
                  "Attempt 01 includes 15 runner health samples with foreign GPU PIDs. "
                  "MORI 11 recorded one periodic nvidia-smi health-query timeout. Its independent NVML series "
                  "supplies the utilization table. "
                  "`QWEN38_64X32_V2_ATTEMPT01_REPORT.md:3-5` "
                  f"{evidence(mori11 / 'monitor-error.log')} "
                  f"{audit.cite(mori11, 'physical.tsv', *all_runs['MORI 11']['nvml']['lines'])}."])
    if parse_error:
        lines.extend(["", f"Attempt 03 full metrics were unavailable ({parse_error}). {trace['trace_evidence']}."])
    elif not checks["passed"]:
        lines.extend(["", "Attempt 03 measurements are descriptive following failed validation. "
                      f"{evidence(REPLAY.with_suffix('.verdict.log'))}."])
    audit.render_metrics(lines, all_runs, paths)
    audit.render_pairing(lines, paired, all_runs, paths, checks["passed"])
    lines.extend(["", "## Engine and terminal diagnostics", ""])
    if candidate:
        log = candidate[0]["engine_log"]
        lines.append(f"The engine recorded {len(log['warning_lines'])} warning-level lines, "
                     f"{len(log['cubin_warning_lines'])} TorchInductor missing-cubin messages, "
                     f"{len(log['traceback_lines'])} traceback headers, and "
                     f"{len(log['failed_http_lines'])} HTTP 4xx/5xx lines. {evidence(REPLAY / 'engine.log')}.")
    for label, key in (("Expected process diagnostics", "expected_diagnostics"),
                       ("Process log errors", "process_log_errors")):
        if checks[key]:
            lines.extend(["", label + " " + " ".join(checks[key]) + "."])
    metrics_path = REPLAY.with_suffix(".audit-metrics.json")
    verdict_path = REPLAY.with_suffix(".verdict.log")
    data = json.dumps(dict(verdict=verdict, audit=checks, candidate_parse_error=parse_error,
                           runs=all_runs, pairing=paired), indent=2) + "\n"
    lines.extend(["", "Full-precision metrics and source line numbers "
                  f"{audit.cite(OUT, metrics_path.name, 1, data.count(chr(10)))}."])
    for path in (REPORT, metrics_path, verdict_path):
        if path.exists():
            raise FileExistsError(path)
    with verdict_path.open("x") as out:
        print(f"Phase B {verdict}.", file=out)
        for label, state, value, source in checks["checks"]:
            print(f"{label} = {'PASS' if state else 'FAIL'} | {value} | {source}", file=out)
    with metrics_path.open("x") as out:
        out.write(data)
    with REPORT.open("x") as out:
        out.write("\n".join(lines) + "\n")
    print(f"{verdict} {REPORT}", flush=True)
    return checks["passed"]


if __name__ == "__main__":
    sys.exit(0 if await_terminal() and write_report() else 1)
