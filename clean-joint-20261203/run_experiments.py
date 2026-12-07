"""Run and record the Round 5 CPU-only diagnostic matrix."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
from statistics import mean

from clean_joint_core import FULL, GEMMA, QWEN
from sim_engine import ARMS, Replay, Roofline, jsonl, load_plan, percentile, read_json


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
AUDIT = ROOT / "results/joint-sched-kvc-local-20261201/stage0_audit"
ROUND5 = AUDIT / "gpu_ab_20261202T091107Z_1422217"
SWE = ROUND5 / "pair-01/swe/mori_safe_relief"
AGENT = AUDIT / "gpu_ab_20261201T193954Z_1062117/pair-01/agentx64/mori_safe"
SNAP = ROOT / "results/mori-figure5-l20x-20261120/concurrency-20/agentx-short64-20261122"
LAYOUTS = {layout.name: layout for layout in (FULL, GEMMA, QWEN)}
FIT_HBM, FIT_DRAM = 122192, 349504


def dump(path, value):
    with path.open("w") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def assert_cpu():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or not os.sched_getaffinity(0) <= set(range(56, 96)):
        raise RuntimeError("Use CUDA_VISIBLE_DEVICES='' taskset -c 56-95 python -B run_experiments.py")


def target_data():
    summary = read_json(SWE / "replay/summary.json")
    stats = read_json(SWE / "policy-after.json")
    stamp = read_json(SWE / "replay/task-timing.json")
    ex = read_json(SWE / "replay/replay-execution.json")
    by_request = {r["request_id"]: r for r in jsonl(SWE / "replay/requests.jsonl")}
    attempts, native, dma = {}, {}, {"h2d": [], "d2h": []}
    for row in jsonl(SWE / "policy-events.jsonl"):
        event = row["event"]
        if event == "attempt_start":
            attempts[row["attempt"]] = row["t_ns"]
        elif event == "native_first_step":
            native[row["client_request_id"]] = row
        elif event == "dma_ack":
            dma[row["direction"]].append((row["bytes"], row["cuda_ms"] / 1e3))
    def finish(k):
        return (stamp["finished_ns"][k] - stamp["origin_ns"]) / 1e9

    jct = {row["task_id"]: row["duration_seconds"] for row in ex["tasks"]}
    cache = summary["requests"]
    counters = summary["vllm"]["counters"]
    target = {
        "makespan_s": summary["run_wall_time_seconds"],
        "three_run_frozen_makespan_mean_s": mean((2386.432, 2514.807, 2383.116)),
        "slot_jct_mean_s": summary["tasks"]["duration_seconds"]["mean"],
        "common_jct_mean_s": mean(finish(k) for k in jct),
        "ttft_p50_s": cache["ttft_seconds"]["p50"],
        "ttft_p99_s": cache["ttft_seconds"]["p99"],
        "hbm_hit_pct": 100 * counters["vllm:prefix_cache_hits_total"] / cache["input_tokens"],
        "dram_hit_pct": 100 * (cache["cached_input_tokens"] - counters["vllm:prefix_cache_hits_total"])
        / cache["input_tokens"],
        "local_compute_mtok": (cache["input_tokens"] - cache["cached_input_tokens"]) / 1e6,
        "ac25e5fe_start_s": finish("replay-000024") - jct["replay-000024"],
        "cc31c2e5_finish_s": finish("replay-000015"),
        "h2d_gb": stats["stats"]["h2d_bytes"] / 1e9,
        "d2h_gb": stats["stats"]["d2h_bytes"] / 1e9,
        "preemptions": stats["stats"]["preempted_requests"],
        "gpu_steps": stats["stats"]["forward_batches"],
    }
    assert set(native) == set(by_request)
    return target, by_request, native, attempts, dma, stats


def fit_roofline(raw):
    target, requests, native, attempts, dma, ledger = raw
    # Low-quantile decode TPOT mitigates batching/queue interruptions. Fit its
    # affine slope against context bytes using binned Round 5 requests.
    decode = []
    for low, high in [(8000, 24000), (24000, 50000), (50000, 80000), (80000, 110000)]:
        rows = [r for r in requests.values()
                if low <= r["input_tokens"] < high and r["output_tokens"] > 15]
        tpot = percentile([(r["latency_seconds"] - r["ttft_seconds"]) / (r["output_tokens"] - 1)
                           for r in rows], .05)
        decode.append((mean(r["input_tokens"] for r in rows), tpot, len(rows)))
    xavg, yavg = mean(x for x, _, _ in decode), mean(y for _, y, _ in decode)
    slope = sum((x - xavg) * (y - yavg) for x, y, _ in decode) / sum(
        (x - xavg) ** 2 for x, _, _ in decode)
    bytes_per_unit = ledger["page_bytes"] // ledger["native"]["page_tokens"]
    overhead = yavg - xavg * slope

    # Low-queue, low-quantile observations of post-dispatch first-token work.
    # Fit positive linear/quadratic terms on normalized prefill features.
    buckets = {}
    for key, row in requests.items():
        match = native[key]
        wait = (match["t_ns"] - attempts[match["attempt"]]) / 1e9
        prefix = row["cached_tokens"]
        new = row["input_tokens"] - prefix
        service = row["ttft_seconds"] - wait
        if wait > .1 or new < 128 or service <= 0 or match["dram_hit_tokens"]:
            continue
        ident = (new.bit_length(), (prefix + 1).bit_length() // 3)
        pairs = new * (prefix + (new + 1) / 2)
        buckets.setdefault(ident, []).append((new, pairs, service))
    prefill = []
    for bucket in buckets.values():
        if len(bucket) < 12:
            continue
        new, pairs, service = sorted(bucket, key=lambda row: row[2])[len(bucket)//5]
        prefill.append((new / 1000, pairs / 1e8, max(0., service - overhead), len(bucket)))
    if not prefill or slope <= 0 or overhead <= 0:
        raise ValueError("round-5 observations do not identify a positive decode/prefill envelope")
    # Relative loss prevents large prefills from drowning the short buckets.
    def loss(beta, alpha):
        return mean(((beta * x + alpha * y - t) / (.02 + t)) ** 2 for x, y, t, _ in prefill)

    _, beta, alpha = min((loss(b/1000, a/1000), b/1000, a/1000)
                         for b in range(6, 151, 2) for a in range(1, 201, 2))
    rates = {key: sum(b for b, _ in rows) / sum(t for _, t in rows) / 1e9
             for key, rows in dma.items()}
    roof = Roofline(beta=beta / 1000, alpha=alpha / 1e8, overhead=overhead,
                    decode_bandwidth_gbs=bytes_per_unit / slope / 1e9,
                    bytes_per_unit=bytes_per_unit)
    return roof, {"decode_p05_bins_tokens_seconds_n": decode,
                  "prefill_p20_buckets_ktoken_100m_pairs_seconds_n": prefill,
                  "dma_observed_gbs": rates, "dma_sample_counts": {k: len(v) for k, v in dma.items()},
                  "base_model": asdict(roof), "targets": target}


TRACES = {}


def replay(job):
    tag, trace, arm, layout, h, d, roof, q, save = job
    data = Replay(TRACES[trace], ARMS[arm], LAYOUTS[layout], h, d, roof, q).run()
    data["config"] = dict(trace=trace, fingerprint=TRACES[trace].fingerprint, arm=arm, layout=layout,
                          hbm=h, dram=d, roof=asdict(roof), decode_quantum=q)
    if save:
        dump(HERE / f"{tag}.json", data)
    return tag, data["metrics"], data["counters"], data["tasks"]


def print_cell(x):
    tag, m, c, _ = x
    print(f"{tag:48} MK={m['makespan_s']:9.2f} JCT={m['slot_jct_mean_s']:8.2f} "
          f"P99={m['ttft_p99_s']:8.2f} H/R={m['hbm_hit_pct']:5.1f}/{m['dram_hit_pct']:5.1f} "
          f"compute={m['local_compute_mtok']:6.2f} "
          f"steps={c['gpu_steps']} cpu={m['cpu_runtime_s']:.2f}s", flush=True)


def run_jobs(jobs, workers):
    # Fork shares the frozen, read-only trace with child workers. Each child
    # writes only its own file under HERE. The parent writes the index.
    with ProcessPoolExecutor(workers, mp_context=get_context("fork")) as pool:
        for item in pool.map(replay, jobs):
            print_cell(item)
            yield item


def with_landmarks(result):
    _, m, counters, tasks = result
    index = {row["session"].split("-")[0]: row for row in tasks}
    return dict(m, ac25e5fe_start_s=index["ac25e5fe"]["start_s"],
                cc31c2e5_finish_s=index["cc31c2e5"]["finish_s"], gpu_steps=counters["gpu_steps"])


def calibration(roof, fit, workers, quantum):
    keys = ("makespan_s", "slot_jct_mean_s", "hbm_hit_pct", "dram_hit_pct",
            "local_compute_mtok", "ttft_p99_s", "ac25e5fe_start_s", "cc31c2e5_finish_s",
            "gpu_steps", "h2d_gb", "d2h_gb")
    # Fixed weights emphasize task timing and prefix attribution. Fit only
    # against Round 5 relief, before any other arm is simulated.
    weights = dict.fromkeys(keys, 1.)
    weights.update(makespan_s=3., slot_jct_mean_s=3., hbm_hit_pct=2., local_compute_mtok=2.)
    targets = fit["targets"]
    variants = [replace(roof, time_scale=scale, reference_grace_s=grace, reference_cold_wait_s=cold)
                for scale in (.3, .375, .45, .525, .6, .75, .9, 1.)
                for grace in (0., 6., 9., 12., 15., 18.)
                for cold in (0., 45., 80., 90.)]
    jobs = [(f"cal_fit_{i:02}", "swe", "mori_safe_relief", "full", FIT_HBM, FIT_DRAM,
             cfg, quantum, False) for i, cfg in enumerate(variants)]
    trials = []
    for variant, result in zip(variants, run_jobs(jobs, workers)):
        values = with_landmarks(result)
        score = mean(weights[k] * ((values[k] - targets[k]) / targets[k]) ** 2 for k in keys)
        trials.append(dict(config=asdict(variant), loss=score, values=values))
    best = min(trials, key=lambda trial: trial["loss"])
    chosen = Roofline(**best["config"])
    metrics = best["values"]
    errors = {}
    for key, target in targets.items():
        sim = metrics.get(key, metrics["makespan_s"] if key == "three_run_frozen_makespan_mean_s" else None)
        if sim is not None:
            errors[key] = dict(observed=target, simulated=sim, delta=sim-target,
                               relative_pct=100*(sim-target)/target if target else None)
    dump(HERE / "calibration.json", dict(fit, weights=weights, trials=trials,
                                          chosen=best["config"], errors=errors))
    return chosen


def collect(trace, tag, arm, layout, hbm, dram, roof, quantum):
    return (tag, trace, arm, layout, hbm, dram, roof, quantum, True)


def comparison(candidate, reference, keys):
    return {key: 100 * (candidate[key] / reference[key] - 1) for key in keys}


def main():
    assert_cpu()
    args = ArgumentParser(description=__doc__)
    args.add_argument("--probe", action="store_true")
    args.add_argument("--workers", type=int, default=8)
    args.add_argument("--quantum", type=int, default=16)
    parsed = args.parse_args()
    if parsed.quantum < 1:
        args.error("--quantum must be positive")
    TRACES["swe"] = load_plan(SWE / "replay/replay-plan.json", 16, "swe")
    TRACES["agentx"] = load_plan(SNAP / "replay-plan.json", 32, "agentx",
                                 SNAP / "replay-ir/requests.jsonl", AGENT)
    roof, fit = fit_roofline(target_data())
    if parsed.probe:
        print(json.dumps(fit, sort_keys=True), flush=True)
        print_cell(replay(("calibration_probe", "swe", "mori_safe_relief", "full", FIT_HBM,
                          FIT_DRAM, roof, parsed.quantum, True)))
        return
    roof = calibration(roof, fit, parsed.workers, parsed.quantum)
    jobs = []
    exp1 = ("vanilla_vllm", "mori_safe_relief", "factor_req_only", "factor_kv_only", "clean_joint_a")
    for arm in exp1:
        jobs.append(collect("swe", f"e1_{arm}", arm, "full", FIT_HBM, FIT_DRAM, roof, parsed.quantum))
    mem = read_json(AGENT / "resolved-capacity.json")["backends"]["vllm-local"]["cache_config"]
    agent_ledger = read_json(AGENT / "policy-after.json")
    agent_roof = replace(roof, bytes_per_unit=agent_ledger["page_bytes"] //
                         agent_ledger["native"]["page_tokens"])
    for arm in ("mori_safe_relief", "clean_joint_a"):
        jobs.append(collect("agentx", f"e2_{arm}", arm, "full", mem["total_tokens_capacity"],
                            mem["cpu_total_tokens_capacity"], agent_roof, parsed.quantum))
    for layout in LAYOUTS:
        for hbm in (30000, 60000, 122000, 250000):
            for arm in ("vanilla_vllm", "mori_safe_relief", "clean_joint_b"):
                jobs.append(collect("swe", f"e3_{layout}_{hbm}_{arm}", arm, layout, hbm,
                                    FIT_DRAM, roof, parsed.quantum))
    index = {}
    for name, metrics, counters, _ in run_jobs(jobs, parsed.workers):
        index[name] = {"file": name + ".json", "metrics": metrics, "counters": counters}
    assert len(index) == 43
    assert all(data["metrics"]["future_oracle_reads"] == 0 for data in index.values())
    def m(name):
        return index[name]["metrics"]
    keys = ("makespan_s", "slot_jct_mean_s", "common_jct_mean_s", "ttft_p99_s")
    stage_a = m("e1_clean_joint_a")
    exp1_compare = {arm: comparison(stage_a, m(f"e1_{arm}"), keys) for arm in exp1[:-1]}
    stage_a_pass = all(exp1_compare[arm][k] < 0 for arm in exp1[1:-1] for k in keys[:2])
    stage_a_pass = stage_a_pass and exp1_compare["mori_safe_relief"]["ttft_p99_s"] <= 0
    interaction = {key: stage_a[key] - m("e1_factor_req_only")[key] - m("e1_factor_kv_only")[key]
                   + m("e1_mori_safe_relief")[key] for key in keys}
    exp2_compare = comparison(m("e2_clean_joint_a"), m("e2_mori_safe_relief"), keys)
    observed_agent = list(jsonl(AGENT / "events.jsonl"))
    agent_start = {e["task"]: e["window_s"] for e in observed_agent if e["event"] == "slot_admit"}
    agent_finish = {e["task"]: e["window_s"] for e in observed_agent if e["event"] == "slot_finish"}
    agent_reference = {
        "makespan_s": max(agent_finish.values()),
        "slot_jct_mean_s": mean(agent_finish[t] - agent_start[t] for t in agent_finish),
        "ttft_p99_s": percentile([e["ttft_s"] for e in observed_agent if e["event"] == "response"], .99),
    }
    checks = dict(stage_a_vs_percent=exp1_compare, factorial_interaction_seconds=interaction,
                  stage_a_pass=stage_a_pass, agentx_vs_percent=exp2_compare,
                  agentx_pass=all(exp2_compare[k] <= 1 for k in keys[:2]),
                  archived_agentx_mori_safe_observations=agent_reference)
    dump(HERE / "matrix_index.json", {"checks": checks, "runs": index})
    print(json.dumps(checks, sort_keys=True), flush=True)
    sensitivity = {}
    if parsed.quantum != 1:
        for name, metrics, counters, _ in run_jobs(
                [("q1_" + job[0], *job[1:-2], 1, True) for job in jobs[:7]], parsed.workers):
            sensitivity[name] = dict(file=name + ".json", metrics=metrics, counters=counters)
        dump(HERE / "quantum_sensitivity.json", sensitivity)


if __name__ == "__main__":
    main()
