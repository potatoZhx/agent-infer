# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""CPU scheduler latency with Stage B slot counts and synthetic group tables."""

from __future__ import annotations

import argparse
import csv
import gc
import json
from itertools import count
from math import ceil
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

from vllm.utils.gc_utils import freeze_gc_heap
from vllm.v1.request import RequestStatus

from agentinfer.agentcache.mori.bridge import MoriSyncSchedulerBridge
from agentinfer.agentcache.mori.schedule_batch import ScheduleBatch
from agentinfer.scheduling.clean_joint.v9 import Latency
from tests.agentcache.mori.helpers import _request, backup
from tests.agentcache.mori.test_clean_joint_v8_engine import (
    add_acting_program,
    add_request,
    age_waiter,
    cpu_forward,
    insert_v8,
    install_cpu_writeback,
    make_owner,
)

GEOMETRIES = {"gemma": (106_129, 6, 1 << 20), "qwen38": (1_473, 4, 49 << 20)}


class Samples(Latency):
    def __init__(self):
        super().__init__()
        self.raw = []

    def observe(self, ns):
        super().observe(ns)
        self.raw.append(ns)


def stats(values):
    rows = sorted(values)
    return {
        "ticks": len(rows),
        "p50_ns": rows[ceil(len(rows) * 0.50) - 1],
        "p99_ns": rows[ceil(len(rows) * 0.99) - 1],
        "max_ns": rows[-1],
    }


def measure(name, output, warmup, ticks):
    capacity, groups, page_bytes = GEOMETRIES[name]
    owner = make_owner(MoriSyncSchedulerBridge, capacity, budget=4096, version="v9", host_pages=capacity // 2)
    owner.log_stats = False
    owner.processed_step_seq = owner.sched_step_seq = 0
    tree = owner.tree_cache
    policy = tree.v8.v9
    policy.physical.page_bytes = page_bytes
    controller = install_cpu_writeback(tree)
    controller.inline_eviction_writeback = lambda *_: None

    # The dense CPU allocator uses a single table. Give the native drain
    # projection disjoint group tables over the same physical slots.
    table = owner.kv_cache_manager.coordinator.single_type_managers[0].req_to_blocks
    project_release = owner._v8_project_release
    projections = 0
    managers = [SimpleNamespace(req_to_blocks={}) for _ in range(groups)]
    grouped_ledger = SimpleNamespace(
        manager=SimpleNamespace(coordinator=SimpleNamespace(single_type_managers=managers))
    )

    def project_groups(ledger, blockers, protected):
        nonlocal projections
        projections += 1
        for group, manager in enumerate(managers):
            manager.req_to_blocks = {rid: table[rid][group::groups] for rid in blockers}
        return project_release(grouped_ledger, blockers, protected)

    owner._v8_project_release = project_groups

    owners = [add_acting_program(tree, f"cached-{i}", since=monotonic() - 1 - i / 16, hold_s=0) for i in range(24)]
    for ref in owners[:12]:
        tree.v8.factors.for_program(ref).acting_since = None
    reclaimable_owners = owners[12:]
    resident = _request("resident", (), 48 * groups * owner.block_size, max_tokens=256)
    add_request(owner, resident, "resident", program="resident")
    while resident.num_computed_tokens < resident.num_prompt_tokens:
        result = owner.schedule()
        assert result.num_scheduled_tokens
        policy.forward_steps.clear()
    resident.append_output_token_ids(1)
    keys = count(1)
    occupied = capacity - tree.device.free_uncached()
    for i, start in enumerate(range(occupied, capacity - 96, 48)):
        width = min(48, capacity - 96 - start)
        blocks = insert_v8(tree, [next(keys) for _ in range(width)], owners[i % len(owners)])
        if i % 4 == 0:
            backup(tree, blocks)
    initial_pages = len(tree.device.by_id)

    def restore_cache():
        # Return the physical snapshot to pressure outside the timed tick.
        room = tree.device.free_uncached() - 96
        if room > 0:
            ref = reclaimable_owners[next(keys) % len(reclaimable_owners)]
            insert_v8(tree, [next(keys) for _ in range(room)], ref)

    preemptions = failed_decodes = 0

    def tick(index):
        nonlocal preemptions, failed_decodes
        requested_pressure = index % 5 != 0
        if index % 256 == 0:
            tail = _request(f"tail-{index}", (), (capacity - 2) * owner.block_size, max_tokens=16)
            owner.add_request(tail)
            age_waiter(owner, tail, int(tree.v8.config.swap_wait_s) + 1)
        for candidate in range(6):
            pages = (98 + (index + candidate * 3) % 26) if requested_pressure else (2 + candidate * 2)
            add_request(owner, _request(f"{index}-{candidate}", (), pages * owner.block_size - 1, max_tokens=16))
        result = owner.schedule()
        preemptions += len(result.preempted_req_ids)
        failed_decodes += len(owner.failed_decodes)
        assert not preemptions and not failed_decodes
        policy.forward_steps.clear()
        scheduled = result.num_scheduled_tokens
        resident_tokens = scheduled.get("resident", 0)
        assert scheduled and resident_tokens <= 1
        resident.num_computed_tokens -= resident_tokens
        for request in tuple(owner.waiting):
            owner.waiting.remove_request(request)
            del owner.requests[request.request_id]
            tree.forget_v8_child(request.request_id)
        for request in owner.running[1:]:
            request.status = RequestStatus.FINISHED_ABORTED
            owner.kv_cache_manager.free(request)
            del owner.requests[request.request_id]
            tree.forget_v8_child(request.request_id)
        del owner.running[1:]
        restore_cache()
        return requested_pressure, bool(policy.winner_plans), len(scheduled) - bool(resident_tokens)

    freeze_gc_heap()
    for index in range(warmup):
        tick(index)
    policy.sched_cpu_ns = cpu = Samples()
    policy.native_quote_ns = quotes = Samples()
    policy.inline_dma_ns = dma = Samples()
    start_projections = projections
    signals = [tick(index + warmup) for index in range(ticks)]
    path = output / f"{name}-ticks.csv"
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            (
                "tick",
                "requested_pressure",
                "pressured",
                "admissions",
                "sched_cpu_ns",
                "quote_ns",
                "inline_dma_ns",
            )
        )
        writer.writerows((i, *flags, cpu.raw[i], quotes.raw[i], dma.raw[i]) for i, flags in enumerate(signals))

    assert len(cpu.raw) == len(quotes.raw) == ticks
    assert sum(pressured for _, pressured, _ in signals) >= ticks // 2
    assert projections > start_projections
    assert not policy.loser_plans and policy.max_winner_plans == 1
    pressured = [i for i, flag in enumerate(signals) if flag[1]]
    return {
        "slots": capacity,
        "groups": groups,
        "bytes_per_slot": page_bytes,
        "initial_indexed_device_pages": initial_pages,
        "warmup": warmup,
        "admissions": sum(row[2] for row in signals),
        "pressured_admissions": sum(signals[i][2] for i in pressured),
        "grouped_drain_projections": projections - start_projections,
        "preemptions": preemptions,
        "failed_decodes": failed_decodes,
        "future_oracle_reads": policy.state.future_oracle_reads,
        "loser_plans": policy.loser_plans,
        "max_winner_plans": policy.max_winner_plans,
        "winner_plans_total": policy.total_winner_plans,
        "sched_cpu_ns": stats(cpu.raw),
        "quote_ns": stats(quotes.raw),
        "pressured_sched_cpu_ns": stats(cpu.raw[i] for i in pressured),
        "pressured_quote_ns": stats(quotes.raw[i] for i in pressured),
        "inline_dma_ns": stats(dma.raw),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--warmup", type=int, default=500)
    parser.add_argument("--ticks", type=int, default=10_000)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    ScheduleBatch.finish = cpu_forward
    results = {}
    for name in GEOMETRIES:
        try:
            results[name] = measure(name, args.output, args.warmup, args.ticks)
        finally:
            gc.unfreeze()
        print(json.dumps({name: results[name]}), flush=True)
    (args.output / "geometry-summary.json").write_text(json.dumps(results, indent=2) + "\n")
    return int(
        any(
            results[name][metric]["p99_ns"] >= threshold
            for name in results
            for metric, threshold in (("sched_cpu_ns", 1_000_000), ("quote_ns", 20_000))
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
