#!/usr/bin/env python3
"""Validate completed paired GPU runs and summarize their client and policy evidence."""

import argparse
import hashlib
import json
import math
import re
import statistics
from collections import Counter, defaultdict, deque
from datetime import datetime
from pathlib import Path

ARMS_BY_MODE = {
    "ab": ("mori", "mori_safe"),
    "stage-a": ("mori_safe_relief", "clean_joint"),
    "aging-ablation": ("mori", "mori_safe_relief", "mori_safe_30s"),
    "aging-60s-confirm": ("mori", "mori_safe_relief", "mori_safe_60s"),
}


def crossover_orders(mode, repeats):
    arms = ARMS_BY_MODE[mode]
    if mode in ("ab", "stage-a"):
        return [arms if index % 2 == 0 else arms[::-1] for index in range(repeats)]
    rotations = [arms[index:] + arms[:index] for index in range(len(arms))]
    if mode == "aging-60s-confirm":
        # Latin-square order for repeats=3 so every arm appears once in positions 1, 2, 3.
        return (rotations + [rotation[::-1] for rotation in rotations])[:repeats]
    return [order for rotation in rotations for order in (rotation, rotation[::-1])][:repeats]


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def quantile(values, p):
    ordered = sorted(values)
    if not ordered:
        return None
    require(
        all(isinstance(val, (float, int)) and math.isfinite(val) and val >= 0 for val in ordered), "invalid latency"
    )
    position = p * (len(ordered) - 1)
    lower, upper = math.floor(position), math.ceil(position)
    return ordered[lower] + (position - lower) * (ordered[upper] - ordered[lower])


def unique(items, key):
    result = {item[key]: item for item in items}
    require(len(result) == len(items), f"duplicate {key}")
    return result


def replay_client(folder):
    summary = read(folder / "summary.json")
    result = read(folder / "replay-execution.json")
    tasks = unique(result["tasks"], "task_id")
    requests = unique(rows(folder / "requests.jsonl"), "request_id")
    require(all(t["status"] == "completed" for t in tasks.values()), "incomplete replay tasks")
    require(
        all(r["status"] == "success" and r["status_code"] == 200 for r in requests.values()), "failed replay request"
    )
    require(
        summary["requests"]["successful_requests"] == len(requests) and summary["tasks"]["completed"] == len(tasks),
        "replay summary and row counts disagree",
    )
    if result["tasks"] and "nodes" in result["tasks"][0]:
        nodes = [node for task in tasks.values() for node in task["nodes"] if node["node_type"] == "request"]
        require(
            not nodes
            or (
                len(nodes) == len(requests)
                and {node["runtime_request_id"] for node in nodes} == requests.keys()
                and all(node["status"] == "success" for node in nodes)
            ),
            "task DAG and request IDs disagree",
        )
    timing = {
        rid: {
            "ttft_s": r["ttft_seconds"],
            "latency_s": r["latency_seconds"],
            "sent_wall_ns": int(datetime.fromisoformat(r["started_at"]).timestamp() * 1e9),
            "finished_wall_ns": int(datetime.fromisoformat(r["finished_at"]).timestamp() * 1e9),
        }
        for rid, r in requests.items()
    }
    common = None
    origin_basis = None
    if (folder / "task-timing.json").is_file():
        observed = read(folder / "task-timing.json")
        require(observed["finished_ns"].keys() == tasks.keys(), "common-origin timing roster mismatch")
        common = [(stamp - observed["origin_ns"]) / 1e9 for stamp in observed["finished_ns"].values()]
        origin_basis = "monotonic cohort executor start to task return"
    elif all("nodes" in task for task in tasks.values()):
        slot_starts = {}
        for task_id, task in tasks.items():
            anchors = [
                timing[node["runtime_request_id"]]["sent_wall_ns"] / 1e9 - node["actual_send_offset_seconds"]
                for node in task["nodes"]
                if node["runtime_request_id"] in timing and node.get("actual_send_offset_seconds") is not None
            ]
            if anchors:
                slot_starts[task_id] = statistics.median(anchors)
        if slot_starts.keys() == tasks.keys():
            origin = min(slot_starts.values())
            common = [slot_starts[task_id] - origin + task["duration_seconds"] for task_id, task in tasks.items()]
            origin_basis = "estimated from archived per-task send offsets and earliest slot origin"
    return client_result(tasks, requests, timing, summary["run_wall_time_seconds"], common, origin_basis)


def agentx_client(folder):
    if not (folder / "events.jsonl").is_file():
        return replay_client(folder / "agentbench")
    events = rows(folder / "events.jsonl")

    def event(name):
        return [row for row in events if row["event"] == name]

    (start,) = event("window_start")
    (finish,) = event("window_end")
    require(not finish["inflight"] and not finish["slots_alive"], "unfinished AgentX window")
    sends = unique(event("send"), "request")
    responses = unique(event("response"), "request")
    first = unique(event("first_token"), "request")
    require(sends.keys() == responses.keys() == first.keys(), "AgentX send, first token and response IDs disagree")
    require(
        all(r["status"] == 200 and r["done"] and r["token_match"] and not r["error"] for r in responses.values()),
        "failed or token-mismatched AgentX response",
    )
    for rid, response in responses.items():
        require(
            (sends[rid]["input_target"], sends[rid]["output_target"])
            == (response["input_tokens"], response["output_tokens"]),
            "AgentX token target mismatch",
        )
    admitted = unique(event("slot_admit"), "task")
    released = unique(event("slot_finish"), "task")
    evidence = read(folder / "task-execution.json")
    tasks = unique(evidence["tasks"], "task_id")
    require(admitted.keys() == released.keys() == tasks.keys(), "AgentX task IDs disagree")
    require(
        all(t["status"] == "completed" for t in tasks.values())
        and all(t["status"] == "completed" and not t["failures"] for t in released.values()),
        "AgentX task failure",
    )
    nodes = unique([r for t in tasks.values() for r in t["nodes"] if r["node_type"] == "request"], "runtime_request_id")
    require(
        nodes.keys() == sends.keys() and all(node["status"] == "success" for node in nodes.values()),
        "AgentX task request roster disagrees",
    )
    timing = {
        rid: {
            "ttft_s": r["ttft_s"],
            "latency_s": r["latency_s"],
            "sent_wall_ns": round(sends[rid]["unix_s"] * 1e9),
            "first_token_wall_ns": round(first[rid]["unix_s"] * 1e9),
            "finished_wall_ns": round(r["unix_s"] * 1e9),
        }
        for rid, r in responses.items()
    }
    common = [row["window_s"] - start["window_s"] for row in released.values()]
    result = client_result(
        tasks, responses, timing, finish["window_s"] - start["window_s"], common, "AgentX window start to slot_finish"
    )
    result["prompt_sha256"] = {rid: row["prompt_sha256"] for rid, row in sends.items()}
    result["cohort_sha256"] = start["cohort_sha256"]
    result["plan_fingerprint"] = start["plan_fingerprint"]
    return result


def client_result(tasks, requests, timing, makespan, common=None, origin_basis=None):
    require(bool(tasks) and bool(requests) and makespan > 0, "empty client run")
    durations = [task["duration_seconds"] for task in tasks.values()]
    require(all(t["ttft_s"] is not None for t in timing.values()), "missing TTFT")
    ttft = [t["ttft_s"] for t in timing.values()]
    return {
        "task_ids": sorted(tasks),
        "request_tokens": {rid: [r["input_tokens"], r["output_tokens"]] for rid, r in sorted(requests.items())},
        "tasks": len(tasks),
        "requests": len(requests),
        "input_tokens": sum(r["input_tokens"] for r in requests.values()),
        "output_tokens": sum(r["output_tokens"] for r in requests.values()),
        "ttft_p50_s": quantile(ttft, 0.5),
        "ttft_p90_s": quantile(ttft, 0.9),
        "ttft_p95_s": quantile(ttft, 0.95),
        "ttft_p99_s": quantile(ttft, 0.99),
        "ttft_gt_30_s": sum(value > 30 for value in ttft),
        "ttft_gt_60_s": sum(value > 60 for value in ttft),
        "jct_p50_s": quantile(durations, 0.5),
        "jct_mean_s": statistics.mean(durations),
        "makespan_s": makespan,
        "run_wall_time_seconds": makespan,
        "slot_origin_jct_p50_s": quantile(durations, 0.5),
        "slot_origin_jct_mean_s": statistics.mean(durations),
        "common_origin_jct_p50_s": quantile(common, 0.5) if common is not None else None,
        "common_origin_jct_mean_s": statistics.mean(common) if common is not None else None,
        "common_origin_jct_basis": origin_basis,
        "ttft_tail": [
            {"request_id": rid, **timing[rid]}
            for rid in sorted(timing, key=lambda key: timing[key]["ttft_s"], reverse=True)[:20]
        ],
    }


def client(folder, workload):
    return replay_client(folder / "replay") if workload == "swe" else agentx_client(folder)


def prom(path):
    result = {}
    series = re.compile(r"^([a-zA-Z_:][\w:]*)(\{.*?\})?\s+(\S+)")
    for line in path.read_text().splitlines():
        if match := series.match(line):
            name, tags, value = match.groups()
            if name.endswith(("_total", "_count", "_sum")):
                result[name, tags] = float(value)
    return result


def prom_delta(folder, cell):
    before, after = (prom(folder / f"metrics-{stage}.prom") for stage in ("before", "after"))
    require(before and after, "empty endpoint Prometheus counters")
    delta = defaultdict(float)
    resets = []
    prompt_sources = defaultdict(float)
    for (name, tags), value in after.items():
        if not math.isfinite(value):
            continue
        change = value - before.get((name, tags), 0)
        if change < 0:
            resets.append([name, tags])
        delta[name] += change
        if name == "vllm:prompt_tokens_by_source_total" and (source := re.search(r'source="([^"]+)"', tags or "")):
            prompt_sources[source[1]] += change
    timeline = (folder / "metrics-timeline.prom").read_text()
    require(
        "# scrape_monotonic_ns " in timeline and "# scrape_error" not in timeline,
        "missing or failed periodic metrics samples",
    )
    scrape_times = [int(value) for value in re.findall(r"^# scrape_monotonic_ns (\d+)$", timeline, re.MULTILINE)]
    start, end = cell["client_start_ns"], cell["client_end_ns"]
    times = sorted({start, end, *(stamp for stamp in scrape_times if start <= stamp <= end)})
    gap = max(b - a for a, b in zip(times, times[1:], strict=False)) / 1e9
    require(gap <= 30, f"Prometheus monitoring gap {gap:.3f}s exceeds 30s")
    return {
        "counters": dict(delta),
        "resets": resets,
        "timeline_scrapes": len(scrape_times),
        "max_scrape_gap_s": gap,
        "prompt_tokens_by_source": dict(prompt_sources),
    }


def gpu_evidence(folder, cell):
    allocation = read(folder / "gpu-allocation.json")
    require(allocation["index"] in (4, 5, 6, 7) and allocation["uuid"].startswith("GPU-"), "disallowed GPU allocation")
    require(
        allocation["worker_cuda_visible_devices"] == str(allocation["index"])
        and allocation["engine_cuda_visible_devices"] == allocation["uuid"],
        "worker/engine GPU binding differs from physical allocation",
    )
    samples = rows(folder / "gpu-telemetry.jsonl")
    require(all(row["gpu_uuid"] == allocation["uuid"] for row in samples), "GPU telemetry UUID mismatch")
    require(
        all(a["t_ns"] < b["t_ns"] for a, b in zip(samples, samples[1:], strict=False)),
        "GPU telemetry clock disorder",
    )
    start, end = cell["client_start_ns"], cell["client_end_ns"]
    require(start < end, "invalid client time window")
    good = []
    failed = []
    observed = set()
    unclassified = 0
    for sample in samples:
        if sample.get("error") or not {"competing_pids", "processes", "utilization", "sm_clock"} <= sample.keys():
            failed.append(sample["t_ns"])
            continue
        observed.update(sample["competing_pids"])
        observed.update(proc["pid"] for proc in sample["processes"] if proc["in_cell"] is False)
        unknown = sum(proc["in_cell"] is None for proc in sample["processes"])
        unclassified += unknown
        if unknown:
            failed.append(sample["t_ns"])
            continue
        good.append(sample)
    gap_limit = 20_000_000_000
    bounds = [(start, None), *((r["t_ns"], r) for r in good if start < r["t_ns"] < end), (end, None)]
    unknown_intervals = []
    busy_ns = 0
    max_gap = 0
    failed_index = 0
    for (lo, earlier), (hi, _) in zip(bounds, bounds[1:], strict=False):
        while failed_index < len(failed) and failed[failed_index] < lo:
            failed_index += 1
        gap = hi - lo
        max_gap = max(max_gap, gap)
        if not good or gap > gap_limit or (failed_index < len(failed) and failed[failed_index] < hi):
            unknown_intervals.append((lo, hi))
        elif earlier is not None and float(earlier["utilization"].split()[0]) > 0:
            busy_ns += gap

    unknown_s = sum(hi - lo for lo, hi in unknown_intervals) / 1e9
    util = [float(row["utilization"].split()[0]) for row in good]
    clocks = [float(row["sm_clock"].split()[0]) for row in good]
    require(all(0 <= value <= 100 for value in util), "invalid GPU utilization")
    return {
        **allocation,
        "samples": len(samples),
        "successful_samples": len(good),
        "failed_samples": len(failed),
        "telemetry_coverage": len(good) / len(samples) if samples else 0,
        "unknown_gap_s": unknown_s,
        "unknown_intervals_ns": unknown_intervals,
        "hardware_isolation_gaps": bool(unknown_intervals),
        "observed_competing_pids": sorted(observed),
        "competing_pids_detected": bool(observed),
        "max_sample_gap_s": max_gap / 1e9,
        "utilization_p50": quantile(util, 0.5),
        "sm_clock_p50_mhz": quantile(clocks, 0.5),
        "sampled_gpu_busy_s": busy_ns / 1e9,
        "throttle_samples": dict(Counter(row.get("throttle", "unknown") for row in good)),
        "unclassified_compute_observations": unclassified,
    }


def reduce_policy(trace, before, after, start, end):
    require(trace and trace[0]["event"] == "start", "policy trace has no start")
    require(all(row["seq"] == index for index, row in enumerate(trace, 1)), "policy JSONL sequence gap")
    require(all(a["t_ns"] <= b["t_ns"] for a, b in zip(trace, trace[1:], strict=False)), "nonmonotonic policy trace")
    first_seq, last_seq = before["last_seq"], after["last_seq"]
    require(0 < first_seq < last_seq <= len(trace), "invalid policy checkpoints")
    require(trace[first_seq - 1]["event"] == trace[last_seq - 1]["event"] == "summary", "missing policy checkpoints")
    for checkpoint in (before, after):
        event = trace[checkpoint["last_seq"] - 1]
        require(all(event[key] == val for key, val in checkpoint.items()), "policy checkpoint differs from JSONL")
    require(trace[first_seq - 1]["t_ns"] <= start <= end <= trace[last_seq - 1]["t_ns"], "client window outside trace")
    safety = Counter()
    regular = Counter()
    episodes = []
    attempt_episode = {}
    h2_seen = set()
    h2_proven = set()
    h2_feasibility = Counter()
    holders = []
    holder = None
    attempts = {}
    native_enqueue = {}
    first_steps = {}
    ended = {}
    preemptions = []
    issued = {}
    acks = {}
    spans = defaultdict(list)
    stall_start = None
    stall_spans = []
    busy_start = None
    busy_spans = []
    wait_reason = defaultdict(list)
    ready, active, busy = False, 0, False
    for row in trace[first_seq:last_seq]:
        timestamp = row["t_ns"]
        event = row["event"]
        if event == "snapshot":
            ready = bool(row["ready"])
            active, busy = row["active_reasoning"], row["gpu_inflight"] > 0
            if row["native"] is None:
                safety["missing_allocator_snapshot"] += 1
            else:
                for tier in ("hbm", "dram"):
                    pool = row["native"][tier]
                    if not (
                        0
                        <= pool["uncached_pages"]
                        <= pool["indexed_ready_pages"]
                        <= pool["free_pages"]
                        <= pool["total_pages"]
                    ):
                        safety[f"{tier}_overcommit_or_index_violation"] += 1
            if row["h2"]:
                eligible = set()
                for target in row["ready"]:
                    attempt = target["attempt"]
                    h2_seen.add(attempt)
                    proof = target["h2_feasibility"] or {}
                    if proof.get("state") == "feasible":
                        eligible.add(attempt)
                        h2_proven.add(attempt)
                    else:
                        h2_feasibility[proof.get("reason", "insufficient_policy_relief")] += 1
                existing = set(attempt_episode) & eligible
                open_episodes = {
                    attempt_episode[attempt]
                    for attempt in existing
                    if episodes[attempt_episode[attempt]]["end_ns"] is None
                }
                if eligible and not open_episodes and eligible - attempt_episode.keys():
                    episodes.append(
                        {"start_ns": timestamp, "eligible": set(), "end_ns": None, "committed_attempt": None}
                    )
                    open_episodes = {len(episodes) - 1}
                if open_episodes:
                    index = min(open_episodes)
                    for attempt in eligible - attempt_episode.keys():
                        attempt_episode[attempt] = index
                        episodes[index]["eligible"].add(attempt)
        elif event == "native_busy":
            busy = row["busy"]
        elif event == "attempt_start":
            attempts[row["attempt"]] = row
        elif event == "native_enqueue":
            native_enqueue.setdefault(row["attempt"], timestamp)
        elif event == "native_blocked":
            wait_reason[row.get("attempt")].append({"t_ns": timestamp, "reason": row["reason"]})
        elif event == "native_first_step":
            require(row["tokens"] > 0, "nonpositive native first step")
            attempt = row["attempt"]
            first_steps.setdefault(attempt, row)
            index = attempt_episode.get(attempt)
            if index is not None:
                episode = episodes[index]
                episode.update(end_ns=timestamp, committed_attempt=attempt)
                for member in episode["eligible"]:
                    del attempt_episode[member]
            if holder is not None and row["holder"] and row["program"] == holder["program"]:
                holder["first_step_ns"] = timestamp
                holder = None
        elif event == "attempt_end":
            ended[row["attempt"]] = (row["status"], timestamp)
        elif event == "preemption":
            preemptions.append(row)
        elif event == "holder":
            holder = None
            if row["program"] is not None:
                holder = {
                    "program": row["program"],
                    "start_ns": timestamp,
                    "queued_s": row["queued_s"],
                    "first_step_ns": None,
                }
                holders.append(holder)
        elif event == "atomic":
            regular[f"atomic_{row['status']}"] += 1
            safety["rollback_residue"] += bool(row["residue"])
        elif event == "transition":
            regular["protected_backfills"] += row["reason"] == "mori_safe_protected_backfill"
            regular["pressure_resumes"] += row["reason"] == "mori_safe_pressure_resume"
            regular["warm_reclaims"] += row["reason"] == "mori_safe_reclaim_warm"
        elif event in ("dma_issue", "dma_ack"):
            direction, copy_id = row["direction"], row["copy_id"]
            key = direction, copy_id
            if event == "dma_issue":
                require(key not in issued, f"duplicate DMA issue {key}")
                issued[key] = row
            else:
                require(key in issued and key not in acks, f"unmatched DMA ACK {key}")
                request = issued[key]
                require(
                    request["pages"] == row["pages"] and request["bytes"] == row["bytes"], "DMA issue/ACK size mismatch"
                )
                acks[key] = row
                spans[direction].append((request["t_ns"], timestamp))
        stall = ready and active == 0 and not busy
        if stall and stall_start is None:
            stall_start = timestamp
        if not stall and stall_start is not None:
            stall_spans.append((stall_start, timestamp))
            stall_start = None
        if busy and busy_start is None:
            busy_start = timestamp
        if not busy and busy_start is not None:
            busy_spans.append((busy_start, timestamp))
            busy_start = None
    if stall_start is not None:
        stall_spans.append((stall_start, end))
    if busy_start is not None:
        busy_spans.append((busy_start, end))
    require(len(after["native"] or {}) > 0, "summary lacks allocator facts")
    stats = {key: value - (before["stats"].get(key) or 0) for key, value in after["stats"].items() if value is not None}
    safety["invalid_transfer_pages"] += stats.get("invalid_transfer_pages", 0)
    safety["native_capacity_violations"] += stats.get("native_capacity_violations", 0)
    require(
        after["page_bytes"] and not before["pending_h2d"] and not before["pending_d2h"],
        "missing DMA layout or dirty baseline",
    )
    require(
        not after["pending_h2d"] and not after["pending_d2h"] and set(issued) == set(acks),
        "unresolved DMA at the end checkpoint",
    )
    require(not after["gpu_inflight"], "unresolved native forwards")
    device_copy_s = {}
    for direction in ("h2d", "d2h"):
        completed = [row for (name, _), row in acks.items() if name == direction]
        pages = sum(row["pages"] for row in completed)
        nbytes = sum(row["bytes"] for row in completed)
        require(
            pages == stats.get(f"{direction}_pages", 0)
            and len(completed) == stats.get(f"{direction}_copies", 0)
            and nbytes == stats.get(f"{direction}_bytes", 0) == pages * after["page_bytes"],
            f"{direction} DMA totals fail reconciliation",
        )
        times = [row["cuda_ms"] for row in completed if row.get("cuda_ms") is not None]
        require(
            all(math.isfinite(ms) and ms >= 0 for ms in times)
            and len(times) == stats.get(f"{direction}_timed_copies", 0),
            f"{direction} timing fails reconciliation",
        )
        device_copy_s[direction] = {
            "timed_copies": len(times),
            "total_copies": len(completed),
            "seconds": sum(times) / 1000 if len(times) == len(completed) else None,
        }

    def elapsed(intervals):
        return sum(max(0, min(end, b) - max(start, a)) for a, b in intervals) / 1e9

    def overlap(intervals):
        other = 0
        total = 0
        for a, b in sorted(intervals):
            while other < len(busy_spans) and busy_spans[other][1] <= a:
                other += 1
            i = other
            while i < len(busy_spans) and busy_spans[i][0] < b:
                lo, hi = busy_spans[i]
                total += max(0, min(end, b, hi) - max(start, a, lo))
                i += 1
        return total / 1e9

    for episode in episodes:
        episode["eligible"] = sorted(episode["eligible"])
        finished = episode["end_ns"]
        episode["first_step_s"] = (finished - episode["start_ns"]) / 1e9 if finished is not None else None
    for mark in holders:
        mark["age_s"] = mark["start_ns"] / 1e9 - mark["queued_s"] if mark["queued_s"] is not None else None
        mark["commit_latency_s"] = (
            (mark["first_step_ns"] - mark["start_ns"]) / 1e9 if mark["first_step_ns"] is not None else None
        )
    safety["unserved_holders"] += sum(mark["first_step_ns"] is None for mark in holders)
    if "preemption_events" in stats:
        require(len(preemptions) == stats["preemption_events"], "preemption diagnostics do not reconcile")
    if "avoidable_d2h_pages" in stats:
        require(
            0 <= stats["avoidable_d2h_pages"] <= stats.get("d2h_pages", 0)
            and stats["avoidable_d2h_bytes"] == stats["avoidable_d2h_pages"] * after["page_bytes"],
            "avoidable D2H counters do not reconcile",
        )
    engine_attempts = {}
    for key, arrival in attempts.items():
        step = first_steps.get(key, {})
        status, completed_ns = ended.get(key, (None, None))
        engine_attempts[key] = {
            "attempt": key,
            "client_request_id": arrival["client_request_id"],
            "first_step_client_id": step.get("client_request_id"),
            "ingress_ns": arrival["ingress_ns"],
            "core_arrival_ns": arrival["core_arrival_ns"],
            "enqueue_ns": native_enqueue.get(key),
            "first_step_ns": step.get("t_ns"),
            "completed_ns": completed_ns,
            "status": status,
            "program": step.get("program"),
            "prompt_tokens": step.get("prompt_tokens"),
            "holder": step.get("holder", False),
            "blockers": wait_reason[key],
        }
    return {
        "strategy": trace[0]["strategy"],
        "trace_schema": trace[0].get("schema", 1),
        "safety": dict(safety),
        "stats": stats,
        **regular,
        "h2_episodes": episodes,
        "h2_resolved": sum(ep["end_ns"] is not None for ep in episodes),
        "h2_unresolved": sum(ep["end_ns"] is None for ep in episodes),
        "h2_observed_attempts": len(h2_seen),
        "h2_unverified_attempts": len(h2_seen - h2_proven),
        "h2_unverified_observations": dict(h2_feasibility),
        "stall_s": elapsed(stall_spans),
        "stall_intervals_ns": stall_spans,
        "holders": holders,
        "native_forward_busy_s": elapsed(busy_spans),
        "dma_issue_to_ack_s": {name: elapsed(spans[name]) for name in ("h2d", "d2h")},
        "dma_forward_overlap_s": {name: overlap(spans[name]) for name in ("h2d", "d2h")},
        "cuda_dma_stream": device_copy_s,
        "dma_overlap_basis": "EngineCore outstanding copy and forward intervals",
        "h2_denominator_basis": "Episodes with a witnessed sufficient first-step resource budget; unverified targets reported separately",
        "native_first_steps": len(first_steps),
        "completed_attempts": sum(status == "completed" for status, _ in ended.values()),
        "preemption_diagnostics": preemptions,
        "joined_first_steps": sum(
            first_steps.get(key, {}).get("client_request_id") == row["client_request_id"]
            for key, row in attempts.items()
            if row["client_request_id"] is not None
        ),
        "hbm_hit_tokens": sum(row["hbm_hit_tokens"] for row in first_steps.values()),
        "dram_hit_tokens": sum(row["dram_hit_tokens"] for row in first_steps.values()),
        "mean_decode_batch": stats.get("decode_sequences", 0) / max(1, stats.get("decode_batches", 0)),
        "engine_attempts": engine_attempts,
        "request_joins": {
            row["client_request_id"]: row for row in engine_attempts.values() if row["client_request_id"] is not None
        },
    }


def replay_owners(plan):
    """Recover the archived ThunderAgent owner of each request from the frozen DAG."""
    result = {}
    independent = {"lead_title", "lead_name"}
    for task in plan["tasks"]:
        nodes = unique(task["requests"], "source_key")
        children = defaultdict(list)
        roots = []
        for node in nodes.values():
            if node["node_type"] != "request":
                continue
            parent = None
            if node["prompt_kind"] not in independent:
                parent = node["context_after"] or node["send_after"]
                while parent is not None:
                    preceding = nodes[parent]
                    if (
                        preceding["node_type"] == "request"
                        and preceding["actor_id"] == node["actor_id"]
                        and preceding["prompt_kind"] not in independent
                    ):
                        break
                    parent = preceding["send_after"]
            if parent is None:
                roots.append(node)
            else:
                children[parent].append(node)
        queue = deque()
        seen_actors = set()
        session = task["runtime_session_id"]
        for root in sorted(roots, key=lambda node: node["prompt_kind"] in independent):
            base = f"{session}:{root['actor_id']}"
            owner = f"{base}:{root['runtime_request_id']}" if root["actor_id"] in seen_actors else base
            queue.append((root, owner))
            seen_actors.add(root["actor_id"])
        while queue:
            node, owner = queue.popleft()
            request_id = node["runtime_request_id"]
            require(request_id not in result, "duplicate plan request ID")
            result[request_id] = owner
            for index, child in enumerate(children[node["source_key"]]):
                child_owner = owner if index == 0 else f"{session}:{child['actor_id']}:{child['runtime_request_id']}"
                queue.append((child, child_owner))
    return result


def result_joins(folder, results, policy, *, retrospective=False):
    attempts = policy.pop("engine_attempts")
    policy.pop("request_joins")
    tokens = results["request_tokens"]
    if retrospective:
        owners = replay_owners(read(folder / "replay/replay-plan.json"))
        expected = {(owners[rid], value[0]): rid for rid, value in tokens.items()}
        observed = {
            (row["program"][0], row["prompt_tokens"]): row
            for row in attempts.values()
            if row["status"] == "completed" and row["program"] is not None
        }
        require(
            len(expected) == len(observed) == len(tokens) == len(attempts) and expected.keys() == observed.keys(),
            "retrospective owner+token keys are not one-to-one",
        )
        return {rid: observed[key] for key, rid in expected.items()}

    joined = {}
    raw_ids = set()
    for row in attempts.values():
        raw = row["client_request_id"]
        require(raw is not None and raw not in raw_ids, "client-to-engine request ID join incomplete or duplicate")
        raw_ids.add(raw)
        logical_id = raw.partition(":")[0]
        require(logical_id in tokens, "unexpected replay request ID in engine trace")
        if row["status"] != "completed":
            continue
        require(
            logical_id not in joined and row["first_step_client_id"] == raw, "nonunique or mismatched first-step ID"
        )
        joined[logical_id] = row
    require(joined.keys() == tokens.keys(), "client-to-engine request ID join incomplete")
    return joined


def measure_cell(folder, workload, strategy, job, reference, gpu_id, *, retrospective=False):
    cell = read(folder / "cell.json")
    require(cell["status"] == "complete", "cell did not complete")
    results = client(folder, workload)
    for key in ("task_ids", "request_tokens", "prompt_sha256", "cohort_sha256", "plan_fingerprint"):
        require(results.get(key) == reference.get(key), f"reference {key} mismatch")
    require(
        (results["requests"], results["tasks"]) == (job["expected_requests"], job["expected_tasks"]),
        "unexpected request/task count",
    )
    gpu = gpu_evidence(folder, cell)
    require(gpu["index"] == gpu_id, "GPU allocation differs from frozen index")
    capacity = read(folder / "resolved-capacity.json")
    (resolved,) = (row["cache_config"] for row in capacity["backends"].values())
    require(
        (resolved["total_tokens_capacity"], resolved["cpu_total_tokens_capacity"])
        == (job["hbm_tokens"], job["dram_tokens"]),
        "resolved memory capacity differs from contract",
    )
    metrics = prom_delta(folder, cell)
    require(not metrics["resets"], "Prometheus counters reset")
    policy = reduce_policy(
        rows(folder / "policy-events.jsonl"),
        read(folder / "policy-before.json"),
        read(folder / "policy-after.json"),
        cell["client_start_ns"],
        cell["client_end_ns"],
    )
    expected_strategy = strategy if strategy in ("mori", "clean_joint") else "mori_safe"
    require(policy["strategy"] == expected_strategy, "policy trace arm mismatch")
    if strategy == "mori_safe_relief":
        require(not policy["holders"], "aging-off arm acquired a holder")
    if job.get("require_task_timing"):
        require(
            policy["trace_schema"] == 2 and "avoidable_d2h_pages" in policy["stats"],
            "aging ablation lacks Round 4 hardware diagnostics",
        )
        require(
            results["common_origin_jct_basis"] == "monotonic cohort executor start to task return",
            "aging ablation lacks exact common-origin task timing",
        )
    require(policy["stats"].get("native_capacity_checks", 0) > 0, "native capacity checks unavailable")
    joins = result_joins(folder, results, policy, retrospective=retrospective)
    require(policy["completed_attempts"] == results["requests"] == len(joins), "completion counts differ")
    require(
        all(
            None not in (r["ingress_ns"], r["core_arrival_ns"], r["enqueue_ns"], r["first_step_ns"], r["completed_ns"])
            and r["ingress_ns"] <= r["core_arrival_ns"] <= r["enqueue_ns"] <= r["first_step_ns"] <= r["completed_ns"]
            for r in joins.values()
        ),
        "incomplete or inconsistent native request chronology",
    )
    policy["join_basis"] = "retrospective owner+prompt tokens" if retrospective else "explicit HTTP trace ID"
    policy["joined_requests"] = len(joins)
    policy["holder_request_ids"] = [rid for rid, row in joins.items() if row["holder"]]
    if retrospective:
        policy["retrospective_request_joins"] = {rid: row["attempt"] for rid, row in joins.items()}
    results["wrapper_elapsed_seconds"] = (cell["client_end_ns"] - cell["client_start_ns"]) / 1e9
    if workload == "swe":
        request_ttft = {row["request_id"]: row["ttft_seconds"] for row in rows(folder / "replay/requests.jsonl")}
        policy["holder_requests_gt_30_s"] = sum(request_ttft[rid] > 30 for rid in policy["holder_request_ids"])
        if retrospective:
            results["retrospective_ttft_by_request"] = request_ttft
    offset = cell["client_start_wall_ns"] - cell["client_start_ns"]
    for tail in results["ttft_tail"]:
        trail = joins[tail["request_id"]]
        tail["chronology"] = trail
        tail["client_send_monotonic_ns"] = tail["sent_wall_ns"] - offset
        tail["client_first_token_ns"] = (
            tail.get("first_token_wall_ns", tail["sent_wall_ns"] + int(tail["ttft_s"] * 1e9)) - offset
        )
    policy["hbm_hit_fraction"] = policy["hbm_hit_tokens"] / results["input_tokens"]
    policy["incremental_dram_hit_fraction"] = policy["dram_hit_tokens"] / results["input_tokens"]
    for key in ("request_tokens", "prompt_sha256", "task_ids"):
        results.pop(key, None)
    return {"client": results, "gpu": gpu, "capacity": resolved, "prometheus": metrics, "policy": policy}


def upper_95(values):
    if len(values) < 2:
        return None
    # Use a conservative upper rounding of the one-sided Student t quantile.
    critical = (6.314, 2.920, 2.354, 2.132, 2.016, 1.944, 1.895, 1.860, 1.834, 1.813)
    multiplier = critical[min(len(values) - 2, len(critical) - 1)]
    return statistics.mean(values) + multiplier * statistics.stdev(values) / math.sqrt(len(values))


def paired_delta(candidate, baseline):
    client_keys = (
        "makespan_s",
        "run_wall_time_seconds",
        "wrapper_elapsed_seconds",
        "jct_mean_s",
        "jct_p50_s",
        "slot_origin_jct_p50_s",
        "slot_origin_jct_mean_s",
        "common_origin_jct_p50_s",
        "common_origin_jct_mean_s",
        "ttft_p50_s",
        "ttft_p90_s",
        "ttft_p95_s",
        "ttft_p99_s",
        "ttft_gt_30_s",
        "ttft_gt_60_s",
    )
    delta = {}
    for key in client_keys:
        left, right = (cell["client"].get(key) for cell in (candidate, baseline))
        delta[key] = left - right if left is not None and right is not None else None
    for key in ("h2d_bytes", "d2h_bytes", "recompute_tokens", "preempted_requests"):
        delta[key] = candidate["policy"]["stats"].get(key, 0) - baseline["policy"]["stats"].get(key, 0)
    for key in ("avoidable_d2h_pages", "avoidable_d2h_bytes"):
        left, right = (cell["policy"]["stats"].get(key) for cell in (candidate, baseline))
        delta[key] = left - right if left is not None and right is not None else None
    left, right = (
        cell.get("prometheus", {}).get("prompt_tokens_by_source", {}).get("local_compute")
        for cell in (candidate, baseline)
    )
    delta["local_prefill_tokens"] = left - right if left is not None and right is not None else None
    delta["stall_s"] = candidate["policy"]["stall_s"] - baseline["policy"]["stall_s"]
    return delta


def extract(root, *, retrospective=False):
    experiment = read(root / "experiment.json")
    frozen = read(root / "frozen.json")
    mode = experiment.get("mode", "ab")
    require(mode in ARMS_BY_MODE and tuple(experiment["arms"]) == ARMS_BY_MODE[mode], "unexpected experimental arms")
    is_three_arm_aging = mode in ("aging-ablation", "aging-60s-confirm")
    max_repeats = 6 if is_three_arm_aging else 99
    require(
        experiment["gpu_id"] in (4, 5, 6, 7) and 1 <= experiment["repeats"] <= max_repeats, "invalid experiment options"
    )
    counts = {"swe": (2435, 32), "agentx64": (2151, 64)}
    require(frozen and frozen.keys() <= counts.keys(), "unknown or empty workload roster")
    orders = crossover_orders(mode, experiment["repeats"])
    arms_by_name = experiment["arms"]
    aged_arm = "mori_safe_60s" if mode == "aging-60s-confirm" else "mori_safe_30s"
    if is_three_arm_aging:
        require(
            set(frozen) == {"swe"} and not experiment["replica_first"],
            "aging ablation must use SWE with Replica-First off",
        )
        require(experiment["orders"] == [list(order) for order in orders], "declared crossover order mismatch")
        for arm, args in frozen["swe"]["profiles"].items():
            strategy = args[args.index("--agentinfer-strategy") + 1]
            require(strategy == ("mori" if arm == "mori" else "mori_safe"), "incorrect frozen strategy")
            if arm != "mori":
                options = json.loads(args[args.index("--additional-config") + 1])["agentcache"]["mori_safe"]
                threshold = None if arm == "mori_safe_relief" else (60.0 if arm == "mori_safe_60s" else 30.0)
                require(
                    options["aging_threshold_s"] == threshold and options["prefer_backed_hbm_eviction"] is False,
                    f"incorrect frozen aging settings for {arm}",
                )
    baseline_name = "mori_safe_relief" if mode == "stage-a" else "mori"
    contrasts = (
        [("mori_safe", "mori")]
        if mode == "ab"
        else [
            ("mori_safe_relief", "mori"),
            (aged_arm, "mori_safe_relief"),
            (aged_arm, "mori"),
        ]
    )
    if mode == "stage-a":
        require(experiment["repeats"] == 4 and not experiment["replica_first"], "incorrect Stage A contract")
        require(experiment["orders"] == [list(order) for order in orders], "declared crossover order mismatch")
        contrasts = [("clean_joint", baseline_name)]
    expected = {f"pair-{index:02d}": order for index, order in enumerate(orders, 1)}
    found = {path.name for path in root.glob("pair-*") if path.is_dir()}
    errors = [f"pair roster mismatch: {sorted(found)}"] if found != expected.keys() else []
    result = {"experiment": experiment, "mode": mode, "retrospective": retrospective, "errors": errors, "workloads": {}}
    pair_uuids = {}
    isolation_gaps = []
    competing = []
    for workload, job in frozen.items():
        require((job["expected_requests"], job["expected_tasks"]) == counts[workload], "changed archive contract")
        for path, expected_digest in job["input_sha256"].items():
            with Path(path).open("rb") as stream:
                require(
                    hashlib.file_digest(stream, "sha256").hexdigest() == expected_digest,
                    f"frozen input changed: {path}",
                )
        reference = client(Path(job["client_reference"]), workload)
        require((reference["requests"], reference["tasks"]) == counts[workload], "incomplete client reference")
        pairs = []
        for pair, order in expected.items():
            arms = {}
            for strategy in arms_by_name:
                tag = f"{pair}/{workload}/{strategy}"
                try:
                    data = measure_cell(
                        root / tag,
                        workload,
                        strategy,
                        job,
                        reference,
                        experiment["gpu_id"],
                        **({"retrospective": True} if retrospective else {}),
                    )
                    gpu = data["gpu"]
                    if pair_uuids.setdefault(pair, gpu["uuid"]) != gpu["uuid"]:
                        errors.append(f"{tag}: GPU UUID mismatch")
                    if gpu.get("hardware_isolation_gaps"):
                        isolation_gaps.append(tag)
                    if gpu.get("competing_pids_detected"):
                        competing.append(tag)
                    arms[strategy] = data
                    violations = {name: n for name, n in data["policy"]["safety"].items() if n}
                    if violations:
                        errors.append(f"{tag}: policy safety violations {violations}")
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    errors.append(f"{tag}: {exc}")
            row = {"pair": pair, "arms": arms, "order": order, "contrasts": {}}
            if len(arms) == len(arms_by_name):
                starts = {arm: read(root / pair / workload / arm / "cell.json")["client_start_ns"] for arm in arms}
                if len(set(starts.values())) != len(starts) or tuple(sorted(starts, key=starts.get)) != order:
                    errors.append(f"{pair}/{workload}: crossover arm order mismatch")
                for candidate, baseline in contrasts:
                    row["contrasts"][f"{candidate} - {baseline}"] = paired_delta(arms[candidate], arms[baseline])
                base, safe = arms[baseline_name], arms[arms_by_name[-1]]
                row["delta"] = row["contrasts"][f"{arms_by_name[-1]} - {baseline_name}"]
                if mode != "stage-a":
                    row["mechanisms"] = {
                        "mori_safe_h2_unresolved": safe["policy"]["h2_unresolved"],
                        "mori_safe_stall_s": safe["policy"]["stall_s"],
                        "mori_has_feasible_h2": bool(base["policy"]["h2_episodes"]),
                        "mori_safe_has_feasible_h2": bool(safe["policy"]["h2_episodes"]),
                        "mori_has_stall": base["policy"]["stall_s"] > 0,
                        "mori_safe_has_stall": safe["policy"]["stall_s"] > 0,
                        "stall_removed": (safe["policy"]["stall_s"] == 0) if base["policy"]["stall_s"] > 0 else None,
                        "all_feasible_h2_resolved": (
                            safe["policy"]["h2_unresolved"] == 0 if safe["policy"]["h2_episodes"] else None
                        ),
                        "replica_followup_opportunities": sum(
                            stats.get("unbacked_with_same_class_backed_alt", stats.get("backed_alternative_selections", 0))
                            for stats in (arm["policy"]["stats"] for arm in arms.values())
                        ),
                    }
                if retrospective:
                    base_ttft = base["client"].pop("retrospective_ttft_by_request")
                    safe_ttft = safe["client"].pop("retrospective_ttft_by_request")
                    holder_tail = [rid for rid in safe["policy"]["holder_request_ids"] if safe_ttft[rid] > 30]
                    row["retrospective_holder_tail"] = {
                        "safe_holder_requests_gt_30_s": len(holder_tail),
                        "mori_same_requests_lt_1_s": sum(base_ttft[rid] < 1 for rid in holder_tail),
                        "safe_p50_ttft_s": quantile([safe_ttft[rid] for rid in holder_tail], 0.5),
                        "mori_same_requests_p50_ttft_s": quantile([base_ttft[rid] for rid in holder_tail], 0.5),
                    }
            pairs.append(row)
        guard_keys = ("jct_mean_s", "jct_p50_s", "makespan_s") if workload == "swe" else ("ttft_p90_s",)
        contrast_summary = {}
        for candidate, baseline in contrasts:
            label = f"{candidate} - {baseline}"
            exact = [row["contrasts"][label] for row in pairs if label in row["contrasts"]]
            intervals = {key: upper_95([row[key] for row in exact]) for key in ("makespan_s", "jct_mean_s")}
            complete = len(exact) == len(expected)
            contrast_summary[label] = {
                "one_sided_95_upper_s": intervals,
                "guardrails": {
                    "metrics": guard_keys,
                    "max_allowed_delta_s_per_pair": 0,
                    "passed": complete and all(delta[key] <= 0 for delta in exact for key in guard_keys),
                },
                "dual_win": complete and all(bound is not None and bound < 0 for bound in intervals.values()),
            }
        primary = contrast_summary[f"{arms_by_name[-1]} - {baseline_name}"]
        result["workloads"][workload] = {"pairs": pairs, "contrast_summary": contrast_summary, **primary}
    result["valid"] = not errors
    result["hardware_isolation_gaps"] = isolation_gaps
    result["competing_pids_detected"] = competing
    result["hardware_isolation_verified"] = not (errors or isolation_gaps or competing)
    if not result["hardware_isolation_verified"] or retrospective:
        for value in result["workloads"].values():
            value["dual_win"] = False
            for contrast in value["contrast_summary"].values():
                contrast["dual_win"] = False
    return result


def report(result):
    retrospective = result.get("retrospective", False)
    json_name = "round3_swe_retrospective_audit.json" if retrospective else "ab_summary.json"
    title = "Round 3 SWE retrospective owner+token audit" if retrospective else "Paired MORI GPU audit"
    lines = [
        f"# {title}",
        "",
        f"Data reconciled **{result['valid']}**.",
        f"Hardware isolation verified **{result.get('hardware_isolation_verified', False)}**.",
        "",
    ]
    if retrospective:
        lines += [
            "The retrospective join uses unique frozen DAG Program owners and input token counts.",
            "Common-origin JCT is estimated from archived per-task send offsets.",
            "The original explicit-header result remains in the [frozen summary](gpu_ab_20261201T155713Z_4098320/ab_summary.md#L9).",
            "",
        ]
    for name, workload in result["workloads"].items():
        lines += [
            f"## {name}",
            "",
            "| Pair | Arm | Joined | TTFT P50 / P90 / P95 / P99 s | >30 / >60 s | Slot JCT P50 / mean s | Common JCT P50 / mean s | Frozen Makespan / wrapper s |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]

        def times(data, keys):
            return " / ".join(f"{data[key]:.3f}" if data.get(key) is not None else "—" for key in keys)

        for pair in workload["pairs"]:
            for arm, data in pair["arms"].items():
                c, policy = data["client"], data["policy"]
                ttft = times(c, ("ttft_p50_s", "ttft_p90_s", "ttft_p95_s", "ttft_p99_s"))
                slot = times(c, ("slot_origin_jct_p50_s", "slot_origin_jct_mean_s"))
                common = times(c, ("common_origin_jct_p50_s", "common_origin_jct_mean_s"))
                wall = times(c, ("run_wall_time_seconds", "wrapper_elapsed_seconds"))
                lines.append(
                    f"| {pair['pair']} | {arm} | {policy['joined_requests']} | {ttft} | "
                    f"{c['ttft_gt_30_s']} / {c['ttft_gt_60_s']} | {slot} | {common} | {wall} |"
                )
        lines += [
            "",
            "| Pair | Arm | Feasible H2 / unresolved | Stall s | Holders | Preemptions | H2D / D2H bytes | Cold leaves / backed / eligible alternative | Avoidable D2H pages / bytes | GPU polls / unknown s / competing PIDs |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for pair in workload["pairs"]:
            for arm, data in pair["arms"].items():
                policy, gpu = data["policy"], data["gpu"]
                stats = policy["stats"]
                leaf_counts = " / ".join(
                    str(stats.get(key, "—"))
                    for key in (
                        "evicted_hbm_cold_leaves",
                        "evicted_already_backed",
                        "unbacked_with_same_class_backed_alt",
                    )
                )
                lines.append(
                    f"| {pair['pair']} | {arm} | {len(policy['h2_episodes'])} / {policy['h2_unresolved']} | "
                    f"{policy['stall_s']:.3f} | {len(policy['holders'])} | {stats.get('preempted_requests', 0)} | "
                    f"{stats.get('h2d_bytes', 0)} / {stats.get('d2h_bytes', 0)} | {leaf_counts} | "
                    f"{stats.get('avoidable_d2h_pages', '—')} / {stats.get('avoidable_d2h_bytes', '—')} | "
                    f"{gpu['successful_samples']}/{gpu['samples']} / {gpu['unknown_gap_s']:.3f} / "
                    f"{gpu['observed_competing_pids']} |"
                )
        lines += [
            "",
            "| Pair | Contrast | Frozen Makespan Δ s | Slot / common mean JCT Δ s | TTFT P90 / P99 Δ s | Stall Δ s | D2H Δ bytes |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for pair in workload["pairs"]:
            for label, delta in pair["contrasts"].items():
                lines.append(
                    f"| {pair['pair']} | {label} | {times(delta, ('makespan_s',))} | "
                    f"{times(delta, ('slot_origin_jct_mean_s', 'common_origin_jct_mean_s'))} | "
                    f"{times(delta, ('ttft_p90_s', 'ttft_p99_s'))} | "
                    f"{delta['stall_s']:.3f} | {delta['d2h_bytes']} |"
                )
        lines.append("")
        for label, contrast in workload["contrast_summary"].items():
            lines.append(
                f"- {label}. Guardrails **{contrast['guardrails']['passed']}**. "
                f"Dual win **{contrast['dual_win']}**. "
                f"One-sided 95% upper bounds (seconds) `{contrast['one_sided_95_upper_s']}`."
            )
        if retrospective:
            for pair in workload["pairs"]:
                if tail := pair.get("retrospective_holder_tail"):
                    lines.append(
                        f"- {pair['pair']} safe holder requests with TTFT >30 s numbered "
                        f"{tail['safe_holder_requests_gt_30_s']}. "
                        f"{tail['mori_same_requests_lt_1_s']} of those same requests were below 1 s in MORI."
                    )
        lines.append("")
    if gaps := result.get("hardware_isolation_gaps"):
        lines += ["Hardware isolation gaps occurred in " + ", ".join(gaps) + ".", ""]
    if competing := result.get("competing_pids_detected"):
        lines += ["Competing GPU PIDs were observed in " + ", ".join(competing) + ".", ""]
    if result["errors"]:
        lines += ["## Evidence errors", "", *(f"- {error}" for error in result["errors"]), ""]
    lines += [f"Full counters, policy chronology and pair deltas are in [{json_name}]({json_name}).", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--retrospective", action="store_true", help="re-audit the frozen Round 3 SWE run")
    args = parser.parse_args()
    if args.retrospective and args.run.name != "gpu_ab_20261201T155713Z_4098320":
        parser.error("--retrospective requires the completed Round 3 SWE directory")
    try:
        result = extract(args.run, retrospective=args.retrospective)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        result = {"valid": False, "workloads": {}, "errors": [str(exc)], "retrospective": args.retrospective}
    output = (args.run.parent / "round3_swe_retrospective_audit") if args.retrospective else args.run / "ab_summary"
    output.with_suffix(".json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    output.with_suffix(".md").write_text(report(result))
    return 0 if result["valid"] and not result.get("competing_pids_detected") else 1


if __name__ == "__main__":
    raise SystemExit(main())
