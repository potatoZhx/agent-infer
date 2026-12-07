# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Time V8 reclaim on deep CPU-only radix trees. Run as a module."""

import json
from argparse import ArgumentParser
from pathlib import Path
from statistics import mean
from time import perf_counter_ns

from vllm.v1.core.kv_cache_utils import BlockHash, make_block_hash_with_group_id

from agentinfer.agentcache.mori.bridge import MoriSyncSchedulerBridge
from agentinfer.agentcache.mori.hiradix import V8_RECLAIM_BATCH_PAGES, V8Protection
from tests.agentcache.mori.helpers import backup, key
from tests.agentcache.mori.test_clean_joint_v8_engine import (
    add_acting_program,
    insert_v8,
    install_cpu_writeback,
    make_owner,
)


def run(workload: str) -> dict:
    steps, total_pages, agents = 200, 121_250, 32
    depths = [3000 + 1500 * i // (agents - 1) for i in range(agents)]
    extra, remainder = divmod(total_pages - sum(depths), agents - 2)
    for i in range(1, agents - 1):
        depths[i] += extra + int(i <= remainder)
    assert (min(depths), max(depths), sum(depths)) == (3000, 4500, total_pages)

    host_capacity = 512
    tree = make_owner(MoriSyncSchedulerBridge, total_pages, host_pages=host_capacity).tree_cache
    controller = install_cpu_writeback(tree)
    writebacks = []
    controller.inline_eviction_writeback = lambda sources, _: writebacks.append(tuple(sources))
    protect_hot = workload == "SWE"
    if protect_hot:
        cold = add_acting_program(tree, "host-only", since=0, hold_s=1)
        host_only = insert_v8(tree, range(1, host_capacity - agents + 2), cold)
        backup(tree, host_only)
        tree.device.pool.evict_blocks({block.block_id for block in host_only})

    refs = []
    first_key = host_capacity + 1
    for i, depth in enumerate(depths):
        ref = add_acting_program(tree, f"agent-{i}", since=0 if protect_hot else 10, hold_s=5)
        refs.append(ref)
        tree.v8.factors.for_program(ref).turns_observed = 0 if i == 0 else 3
        blocks = insert_v8(tree, range(first_key, first_key + depth), ref)
        first_key += depth
        if i == 0:
            expected_sources = tuple(block.block_id for block in reversed(blocks[-V8_RECLAIM_BATCH_PAGES:]))
        else:
            backup(tree, blocks[-1:])
    running = add_acting_program(tree, "running", since=None, hold_s=0)
    tree.v8.begin(10, {running, refs[-1]})
    initial_host_free = tree.host.free_uncached()
    assert tree.device.free_uncached() == 0
    assert not protect_hot or initial_host_free == 0

    plan_ns = []
    original_plan = tree.plan_v8

    def timed_plan(*args, **kwargs):
        start = perf_counter_ns()
        plan = original_plan(*args, **kwargs)
        plan_ns.append(perf_counter_ns() - start)
        return plan

    tree.plan_v8 = timed_plan
    context = V8Protection(protect_hot=protect_hot)
    parent = None
    step_ns = []
    for step in range(steps):
        start = perf_counter_ns()
        assert tree.plan_v8(1, context) is not None
        if tree.device.free_uncached() == 0:
            assert tree.stage_v8(1, context) == ()
        (block,) = tree.device.pool.get_new_blocks(1)
        page = BlockHash(key(first_key + step))
        tree.device.pool._insert_block_hash(make_block_hash_with_group_id(page, 0), block, (step + 1) * tree.page_size)
        tree.publish(block, page, parent, running)
        parent = page
        step_ns.append(perf_counter_ns() - start)
    mean_plan_ms = mean(plan_ns) / 1e6
    result = {
        "workload": workload,
        "agents": agents,
        "device_pages": total_pages,
        "depth_min": min(depths),
        "depth_max": max(depths),
        "initial_U": 0,
        "initial_host_free": initial_host_free,
        "steps": steps,
        "plan_calls": len(plan_ns),
        "mean_plan_ms": mean_plan_ms,
        "ms_per_step": mean(step_ns) / 1e6,
        "writeback_calls": len(writebacks),
        "writeback_pages": [len(sources) for sources in writebacks],
        "final_U": tree.device.free_uncached(),
    }
    print(json.dumps(result), flush=True)
    assert mean_plan_ms < 1.0
    assert 1 <= len(writebacks) <= 2 and writebacks[0] == expected_sources
    assert all(len(sources) == V8_RECLAIM_BATCH_PAGES for sources in writebacks)
    return {"workload": workload, "plan_ns": plan_ns, "step_ns": step_ns, "writebacks": writebacks}


def released_chain() -> dict:
    depth = 6000
    host_pages = depth // 2
    tree = make_owner(MoriSyncSchedulerBridge, depth, host_pages=host_pages).tree_cache
    install_cpu_writeback(tree)
    ref = add_acting_program(tree, "released", since=0, hold_s=1)
    blocks = insert_v8(tree, range(1, depth + 1), ref)
    copies = backup(tree, blocks[-host_pages:])
    tree.placement.release(ref)
    tree.v8.retire(ref)
    assert tree.device.free_uncached() == tree.host.free_uncached() == 0
    context = V8Protection()

    start = perf_counter_ns()
    plan = tree.plan_v8(depth, context)
    planned = perf_counter_ns()
    pending = tree.stage_v8(depth, context)
    staged = perf_counter_ns()

    assert plan is not None and not plan.stores and pending == ()
    assert plan.discard == [block.block_id for block in reversed(blocks)]
    assert set(plan.host_victims) == {block.block_id for block in copies}
    assert tree.device.free_uncached() == depth and tree.host.free_uncached() == host_pages
    assert not tree.pages
    result = {
        "workload": "released_chain",
        "device_pages": depth,
        "host_pages": host_pages,
        "plan_ns": planned - start,
        "stage_ns": staged - planned,
        "total_ns": staged - start,
    }
    print(json.dumps(result), flush=True)
    assert result["total_ns"] < 50_000_000
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path)
    parser.add_argument("--released-chain", action="store_true")
    args = parser.parse_args()
    samples = [released_chain()] if args.released_chain else [run(name) for name in ("AgentX64", "SWE")]
    if args.samples is not None:
        args.samples.write_text("".join(f"{json.dumps(row)}\n" for row in samples), encoding="utf-8")
