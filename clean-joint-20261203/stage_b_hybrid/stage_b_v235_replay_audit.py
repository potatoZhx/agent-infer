"""Generate Stage B v2.3.5 terminal reports using the v2.3.4 replay metrics."""
import argparse
import json

import stage_b_v234_replay_audit as prior
from stage_b_v234_probe_audit import ref
from stage_b_v235_guard import HEAD, OUT, workload

GEMMA = "gemma3-40x20-cellB-v2-clean_joint"
ATTEMPTS = {
    "gemma3": {
        **prior.ATTEMPTS["gemma3"],
        "probe": "14",
        "attempt": "12",
        "report": "GEMMA3_CELLB_V2_ATTEMPT12_REPORT.md",
        "baselines": [
            *prior.ATTEMPTS["gemma3"]["baselines"][:4],
            ("CleanJoint Att11", OUT / f"{GEMMA}-11", 3044.56),
            *reversed(prior.ATTEMPTS["gemma3"]["baselines"][4:]),
        ],
    },
    "qwen38": prior.ATTEMPTS["qwen38"],
}


def write_report(model_name):
    prior.HEAD = HEAD
    model = ATTEMPTS[model_name]
    phase, attempt = model["phase"], model["attempt"]
    dest, _, _ = workload(model_name, "replay")
    probe, _, _ = workload(model_name, "probe")
    parity = probe.with_suffix(".parity-audit.log")
    probe_pass = "Parity gate PASS." in prior.lines(parity)
    result, pairs = prior.replay(dest)
    checks = prior.validate(dest, model, result)
    checks.insert(0, (f"Probe {model['probe']} parity", probe_pass,
                      "PASS" if probe_pass else "FAIL", ref(parity)))
    post_release = dest.with_suffix(".post-release-gpu.log")
    followup_rows = prior.lines(post_release)
    followup = json.loads(followup_rows[1]) if len(followup_rows) >= 2 else {}
    followup_clean = followup.get("compute_pids") == followup.get("graphics_pids") == []
    followup_observed = f"compute {followup.get('compute_pids')}, graphics {followup.get('graphics_pids')}"
    passed = all(okay for _, okay, _, _ in checks)
    status = "PASS" if passed else "STOP"
    result["verdict"] = status
    if any(not okay for name, okay, _, _ in checks
           if name not in ("Makespan ≤3,000.0 s", "Replay NVML mean SM ≥85.0%")):
        validity = "Incomplete replay" if not result["window_complete"] else "Replay validation failed"
    else:
        validity = "Replay validation passed"
    result["validity"] = validity
    result["checks"] = [{"name": name, "passed": okay, "observed": observed, "evidence": evidence}
                        for name, okay, observed, evidence in checks]

    baselines, pairing = [], []
    for label, bdest, target in model["baselines"]:
        baseline, baseline_pairs = prior.replay(bdest)
        if baseline["makespan"] is None or round(baseline["makespan"], 2) != target:
            raise ValueError(f"{label} baseline does not match {target}: {baseline['makespan']}")
        baselines.append((label, baseline))
        pairing.append([label, "PASS" if pairs and pairs == baseline_pairs else "FAIL",
                        "PASS" if pairs and result["cohort_sha256"] == baseline["cohort_sha256"]
                        and result["plan_fingerprint"] == baseline["plan_fingerprint"] else "FAIL",
                        f"{result['trace_evidence']} {baseline['trace_evidence']}"])

    verdict_path = dest.with_suffix(".verdict.log")
    phase_b = "Phase A PASS. Phase B authorized." if passed else "Phase B gated off."
    audit = result["audit"]
    launch_paths = [probe.with_suffix(".launch.log"), dest.with_suffix(".launch.log")]
    preflight_paths = [probe.with_suffix(".preflight.log"), dest.with_suffix(".preflight.log")]
    launch_commands = [line.removeprefix("command=") for path in launch_paths
                       for line in prior.lines(path) if line.startswith("command=")]
    title = "Gemma 3 12B Cell B" if phase == "A" else "Qwen3.8 27B AgentX 64/32"
    fmt = prior.fmt
    report = [
        f"# CleanJoint Stage B v2.3.5 · {title} Attempt {attempt}", "",
        f"**Phase {phase} {status}.** {validity}. Physical GPU {audit['gpu'] if audit['gpu'] is not None else '—'} "
        f"recorded {result['requests']:,} responses, {result['completed_programs']:,} completed programs, "
        f"and {fmt(result['usable_slots'], 0)} usable GPU slots. Replay makespan was {fmt(result['makespan'])} s "
        f"and replay NVML mean SM was {fmt(result['sm_mean'])}%. "
        f"{result['trace_evidence']} {result['physical_evidence']}", "",
    ]
    if phase == "A":
        report.extend([f"**{phase_b}** `{verdict_path}:2-2`", ""])
    else:
        phase_a = OUT / f"{GEMMA}-12.verdict.log"
        report.extend([f"Phase A authorized the Qwen probe and replay. {ref(phase_a, 1, 2)}", ""])
    report.extend([
        "## Run contract and terminal checks", "",
        f"Requested worktree revision `{HEAD}`. The preflight receipts record the observed HEAD, worktree status, "
        f"script hashes, selected physical GPU, and CST time. "
        f"{' '.join(map(ref, preflight_paths))} {ref(dest / 'contract.json')}", "",
        *([] if not launch_commands else
          ["```bash", *launch_commands, "```", "", " ".join(ref(p) for p in launch_paths), ""]),
        *prior.table(("Gate", "Verdict", "Observed", "Evidence"),
                     ([name, "PASS" if okay else "FAIL", observed, evidence]
                      for name, okay, observed, evidence in checks)), "",
        f"The guard recorded {audit['ownership_polls']:,} ownership polls. The longest gap with work in flight "
        f"and no first token or response was {fmt(audit['max_event_gap_s'], 3)} s. The longest replay trace "
        f"gap was {fmt(audit['max_trace_gap_s'], 3)} s. The longest observed consecutive 0% SM span was "
        f"{fmt(audit['max_zero_sm_span_s'], 3)} s. The maximum replay NVML interval was "
        f"{fmt(audit['max_nvml_interval_s'], 3)} s. {ref(dest.with_suffix('.checkpoints.jsonl'))} "
        f"{ref(OUT / 'stage_b_v235_guard.py')} {ref(OUT / 'stage_b_v234_guard.py', 85, 191)} "
        f"{result['physical_evidence']}", "",
        f"Follow-up NVML release sample {'was clear' if followup_clean else 'recorded incomplete or occupied state'} "
        f"with {followup_observed}. {ref(post_release)}", "",
    ])
    if not probe_pass:
        report.extend([f"The probe gate failed. The replay was skipped. {ref(parity)}", ""])
    if audit["known_log_diagnostics"]:
        report.extend(["Expected diagnostics included Triton-bundler warnings or the observer's terminal "
                       "SIGINT. " + " ".join(audit["known_log_diagnostics"] + [ref(dest / "process-exits.json")]), ""])
    if audit["log_errors"]:
        report.extend(["Process log errors were observed. " + " ".join(audit["log_errors"]), ""])
    if result["queries"] is not None:
        report.extend([f"The terminal scrape counted {fmt(result['hbm'], 0)} HBM hits and "
                       f"{fmt(result['external'], 0)} external hits over {fmt(result['queries'], 0)} "
                       f"prefix-query tokens. {result['metric_evidence']}", ""])
    comparison_candidate = dict(result)
    if validity != "Replay validation passed":
        comparison_candidate["makespan"] = None
        report.extend([f"The candidate's observed counters are descriptive. Failed validation checks are "
                       f"listed above. {ref(dest.with_suffix('.terminal-audit.log'))}", ""])
    comparison = prior.comparisons((f"CleanJoint Att{attempt}", comparison_candidate), baselines)
    comparison = [line.replace(":102-117`", ":119-137`") for line in comparison]
    report.extend([
        *comparison, "## Replay input pairing", "",
        *prior.table(("Reference", "Request IDs, prompt hashes and token targets",
                      "Cohort and plan fingerprints", "Evidence"), pairing), "",
        "## Probe audit", "",
        *prior.lines(parity), "",
    ])
    report_path = OUT / model["report"]
    metrics_path = dest.with_suffix(".audit-metrics.json")
    for path in (report_path, metrics_path, verdict_path):
        if path.exists():
            raise FileExistsError(path)
    with report_path.open("x") as stream:
        stream.write("\n".join(report))
    with metrics_path.open("x") as stream:
        json.dump({"candidate": result, "baselines": dict(baselines)}, stream, indent=2)
        stream.write("\n")
    with verdict_path.open("x") as stream:
        print(f"Phase {phase} gate {status}.", file=stream)
        if phase == "A":
            print(phase_b, file=stream)
        for name, okay, observed, evidence in checks:
            print(f"{name} = {'PASS' if okay else 'FAIL'} | {observed} | {evidence}", file=stream)
    print(f"{status} {report_path} {verdict_path}", flush=True)
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=ATTEMPTS)
    args = parser.parse_args()
    raise SystemExit(0 if write_report(args.model) else 1)
