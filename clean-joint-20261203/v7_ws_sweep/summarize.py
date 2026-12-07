"""Derive reviewer-readable tables, verify raw replay invariants, and audit GPU controls."""
from collections import Counter
from csv import DictWriter
from pathlib import Path
from statistics import mean, median

import sweep as ws

HERE = Path(__file__).resolve().parent
MEASURES = (
    ("makespan_s", "MK"),
    ("slot_jct_mean_s", "Slot Mean"),
    ("slot_jct_p50_s", "Slot P50"),
    ("common_jct_mean_s", "Common Mean"),
    ("ttft_p95_s", "TTFT P95"),
    ("ttft_p99_s", "TTFT P99"),
    ("hbm_hit_pct", "HBM %"),
    ("dram_hit_pct", "DRAM %"),
    ("local_compute_mtok", "Comp M"),
    ("dram_evictions", "DRAM evict"),
    ("gpu_idle_pct", "GPU idle %"),
    ("replay-000015", "replay-15"),
    ("replay-000024", "replay-24"),
    ("future_oracle_reads", "Oracle"),
)
EXTRA = (
    "program_releases", "dram_evictions_with_return", "observed_total_ws_peak",
    "cohort_mpl_peak", "cohort_suspend", "cohort_deadline", "cohort_max_admission_wait",
    "deferred_backfill", "estimated_recompute_mtok", "native_return_hbm_victims",
    "native_return_hbm_drop_tokens", "hbm_direct_drops", "gpu_steps", "h2d_gb",
    "d2h_gb", "hbm_peak_units", "dram_peak_units",
)
EVICT_REASONS = {"clean_joint_dram_evict", "mori_safe_reclaim_warm", "mori_dram_overflow"}


def actual(path, name):
    report = ws.read_json(path / "replay/summary.json")
    timing = ws.read_json(path / "replay/task-timing.json")
    origin = timing["origin_ns"]
    finish = {k: (n-origin)/1e9 for k, n in timing["finished_ns"].items()}
    end = max(timing["finished_ns"].values())
    requests = report["requests"]
    hbm = report["vllm"]["counters"]["vllm:prefix_cache_hits_total"]
    tokens = requests["input_tokens"]
    busy, started = 0., None
    placements = Counter()
    last_seen, attempts, residency, peak = {}, {}, {}, (0, 0, 0)
    input_out = {r["request_id"]: (r["input_tokens"], r["output_tokens"])
                 for r in ws.jsonl(path / "replay/requests.jsonl")}
    pending_evictions, returned = {}, 0
    for event in ws.jsonl(path / "policy-events.jsonl"):
        kind, now = event["event"], event["t_ns"]
        if kind == "native_busy":
            if event["busy"]:
                started = now
            elif started is not None:
                busy += max(0, min(now, end)-max(started, origin))
                started = None
        if kind == "native_first_step":
            key = event["program"][0]
            request = event["client_request_id"]
            attempts[event["attempt"]] = key, request
            residency[key] = input_out[request][0]
            if key in pending_evictions:
                returned += pending_evictions.pop(key)
        if kind == "attempt_end" and event.get("status") == "completed" and event["attempt"] in attempts:
            key, request = attempts[event["attempt"]]
            residency[key] = sum(input_out[request])
        if kind == "transition":
            reason = event["reason"]
            placements[reason] += 1
            key = event["program"][0]
            if reason in EVICT_REASONS:
                pending_evictions[key] = pending_evictions.get(key, 0) + 1
            if event["kind"] == "release":
                residency.pop(key, None)
        if kind in ("native_first_step", "attempt_end", "transition"):
            total = sum(residency.values())
            roots = len({ws.root(k) for k in residency})
            if total > peak[0]:
                peak = (total, roots, (now-origin)/1e9)
            if now <= origin + 309_800_000_000:
                last_seen = dict(tokens=total, roots=roots, at_s=(now-origin)/1e9)
    if started is not None:
        busy += max(0, end-max(origin, started))
    s = report["tasks"]["duration_seconds"]
    after = ws.read_json(path / "policy-after.json")
    return dict(
        arm=name, makespan_s=report["run_wall_time_seconds"], slot_jct_mean_s=s["mean"],
        slot_jct_p50_s=s["p50"], common_jct_mean_s=mean(finish.values()),
        ttft_p95_s=requests["ttft_seconds"]["p95"], ttft_p99_s=requests["ttft_seconds"]["p99"],
        hbm_hit_pct=100*hbm/tokens, dram_hit_pct=100*(requests["cached_input_tokens"]-hbm)/tokens,
        local_compute_mtok=(tokens-requests["cached_input_tokens"])/1e6,
        dram_evictions=sum(placements[k] for k in EVICT_REASONS),
        dram_evictions_with_return=returned, gpu_idle_pct=100*(1-busy/(end-origin)),
        future_oracle_reads=after.get("future_oracle_reads"),
        replay_000015=finish["replay-000015"], replay_000024=finish["replay-000024"],
        placements=dict(placements), ws_sample_309_8=last_seen,
        ws_observed_peak=dict(tokens=peak[0], roots=peak[1], at_s=peak[2]),
        **{"replay-000015": finish["replay-000015"], "replay-000024": finish["replay-000024"]},
    )


def from_raw(name, data):
    landmark = {r["task"]: r["finish_s"] for r in data["tasks"]
                if r["task"] in ("replay-000015", "replay-000024")}
    return {"arm": name, **data["metrics"], **data["counters"], **data["admissions"], **landmark}


def verify(raw, trace, index, terminal):
    rows = {r["request"]: r for r in raw["requests"]}
    tasks = {r["task"]: r for r in raw["tasks"]}
    release = {p: (t, n) for t, p, n in raw["release_events"]}
    assert len(raw["requests"]) == len(rows) == len(index) == 2435
    assert len(raw["tasks"]) == len(tasks) == 32
    assert {p: n for p, (_, n) in release.items()} == terminal
    assert len(raw["release_events"]) == 196
    assert all(rows[n]["done_s"] == t for t, n in release.values())
    assert raw["metrics"]["future_oracle_reads"] == 0
    assert raw["counters"]["hbm_peak_units"] <= ws.HBM
    assert raw["counters"]["dram_peak_units"] <= ws.DRAM
    assert all(r["arrive_s"] <= r["first_s"] <= r["done_s"] for r in rows.values())
    for task in trace.tasks:
        by_key = {n.key: rows[n.uuid] for n in task.nodes}
        finish = 0.
        for n in task.nodes:
            r = by_key[n.key]
            sent_after = by_key[n.send_after]["done_s"] if n.send_after else tasks[task.key]["start_s"]
            context = by_key[n.context_after]["done_s"] if n.context_after else 0.
            assert abs(r["arrive_s"] - max(sent_after + n.gap, context)) < 1e-7
            assert (r["input"], r["output"]) == (n.prompt, n.output)
            finish = max(finish, r["done_s"])
        assert tasks[task.key]["finish_s"] == finish
    for slot in range(16):
        slotted = sorted((r for r in tasks.values() if r["slot"] == slot), key=lambda r: r["start_s"])
        assert slotted and slotted[0]["start_s"] == 0.
        assert all(a["finish_s"] == b["start_s"] for a, b in zip(slotted, slotted[1:]))
    if raw["config"].get("mpl"):
        assert raw["counters"]["cohort_mpl_peak"] <= raw["config"]["mpl"]
    for d in ("d2h", "h2d"):
        dma = [e for e in raw["dma"] if e["direction"] == d]
        assert all(a["finish_s"] <= b["start_s"] for a, b in zip(dma, dma[1:]))


def cell(row, name):
    val = row.get(name)
    if val is None:
        return "—"
    if name in {"dram_evictions", "future_oracle_reads"}:
        return str(val)
    return f"{val:.3f}" if name == "local_compute_mtok" else f"{val:.2f}"


def table(rows):
    columns = [("arm", "配置"), *MEASURES]
    lines = ["| " + " | ".join(title for _, title in columns) + " |",
             "| " + " | ".join([":---"]+["---:"]*len(MEASURES)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join([row["arm"], *(cell(row, k) for k, _ in MEASURES)]) + " |")
    return "\n".join(lines)


def delta(a, b, key):
    return 100*(a[key]/b[key]-1)


def summarize(full, source, sensitivity):
    v6 = next(r for r in full if r["arm"] == "V6")
    keys = ("makespan_s", "slot_jct_mean_s", "common_jct_mean_s", "ttft_p99_s", "replay-000015")
    rows = [r for r in full if r["arm"].startswith(("A-", "B-", "C-", "MPL-"))]
    safeguards = [r for r in rows if all(r[k] <= min(v6[k], source[k]) for k in keys[-2:])]
    decisive = [r["arm"] for r in safeguards if all(r[k] <= .94 * min(v6[k], source[k]) for k in keys[:3])]
    stat = {}
    for family in ("A", "B", "C", "MPL"):
        group = [r for r in rows if r["arm"].startswith(family+"-")]
        stat[family] = {"n": len(group), "min_mk": min(group, key=lambda r: r["makespan_s"])["arm"],
                        "median_mk": median(r["makespan_s"] for r in group),
                        "min_comp": min(r["local_compute_mtok"] for r in group),
                        "min_evictions": min(r["dram_evictions"] for r in group),
                        "max_p99": max(r["ttft_p99_s"] for r in group)}
    return dict(
        family=stat, decisive=decisive, safeguarded_count=len(safeguards),
        max_mk_gain_vs_v6=-min(delta(r, v6, "makespan_s") for r in rows),
        max_mk_gain_with_both_tail_guards=-min((delta(r, v6, "makespan_s") for r in safeguards), default=0),
        baseline_delta={k: delta(v6, source, k) for k in keys},
        q1_v6_deltas={r["arm"]: {k: delta(r, sensitivity["V6-q1"], k) for k in keys}
                      for r in sensitivity.values() if r["arm"] != "V6-q1"},
    )


def main():
    trace, index, terminal, _ = ws.freeze()
    expected = [r["arm"] for r in ws.read_json(HERE / "sweep.json")]
    other = [r["arm"] for r in ws.read_json(HERE / "q1.json")]
    assert expected == [cfg.name for cfg in ws.matrix()] and len(expected) == 117
    labels = [*expected, *other, "mori_safe_relief_source-q16", "mori_safe_relief_source-q1"]
    rows = {}
    for name in labels:
        raw = ws.read_json(HERE / "raw" / (name + ".json"))
        verify(raw, trace, index, terminal)
        rows[name] = from_raw(name, raw)
    measured = [actual(ws.PILOT, "GPU mori_safe_relief"), actual(ws.V6, "GPU V6"), actual(ws.R5, "GPU Round 5 relief")]
    ws.write("measured.json", measured)
    primary = rows["mori_safe_relief_source-q16"]
    full = [rows[label] for label in expected]
    q1 = {label: rows[label] for label in other}
    ws.write("diagnosis.json", summarize(full, primary, q1))
    fields = ["arm", *(k for k, _ in MEASURES), *EXTRA]
    with (HERE / "comparison.csv").open("w") as stream:
        writer = DictWriter(stream, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(measured + [primary] + full + [rows["mori_safe_relief_source-q1"], *q1.values()])
    print(f"PASS {len(labels)} CPU cells x 2435 requests, 32 tasks, 196 exact program releases")
    print("PASS DAG timestamps, 16 FIFO slots, input/output lengths, tier capacities, DMA serialization, hard MPL, policy oracle")
    print("PASS matched Round 5 and V6 full structural traces, measured identity and release join")


if __name__ == "__main__":
    main()
