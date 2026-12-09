# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""Replay the frozen SWE dependency graph against the native CPU scheduler."""

import argparse
import gc
import heapq
import json
from collections import Counter, defaultdict, deque
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
from time import thread_time_ns
from types import SimpleNamespace
from unittest.mock import patch

from vllm.utils.gc_utils import freeze_gc_heap
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.request import RequestStatus

from agentinfer.agentcache.mori import admission, bridge, schedule_batch, scheduler
from agentinfer.agentcache.mori.bridge import MoriSyncSchedulerBridge
from agentinfer.agentcache.mori.schedule_batch import ScheduleBatch
from agentinfer.scheduling import program_registry, runtime
from agentinfer.scheduling.clean_joint.core import quadratic_prefill_cost
from tests.agentcache.mori.helpers import _request
from tests.agentcache.mori.test_clean_joint_v8_engine import (
    add_request,
    cpu_forward,
    install_cpu_writeback,
    make_owner,
)

PAGE = 16
PAGE_BYTES = 1_572_864
CAPACITY = 7_637
HOST_PAGES = 21_844
COST = {"t0": 0.008, "cb": 0.001, "s_pf": 10.0, "bw": 25e9}


def read_inputs(source):
    plan = json.loads((source / "replay-plan.json").read_bytes())
    results = {row["request_id"]: row for row in map(json.loads, (source / "requests.jsonl").read_text().splitlines())}
    assert len(plan["tasks"]) == 32 and len(results) == 2435
    return plan["tasks"], results


def new_hashes(prefix, identity, pages):
    hashes = list(prefix[:pages])
    seed = identity.encode()
    for depth in range(len(hashes), pages):
        parent = hashes[-1] if hashes else b""
        hashes.append(BlockHash(sha256(parent + seed + depth.to_bytes(4, "little")).digest()))
    return hashes


def replay(source, output):
    tasks, workload = read_inputs(source)
    owner = make_owner(MoriSyncSchedulerBridge, CAPACITY, budget=8192, version="v9", host_pages=HOST_PAGES)
    owner.log_stats = False
    owner.processed_step_seq = owner.sched_step_seq = owner.prefix_replay_tokens = 0
    tree, manager = owner.tree_cache, owner.kv_cache_manager
    index = tree.v8
    policy = index.v9
    policy.physical.page_bytes = PAGE_BYTES
    connector = install_cpu_writeback(tree)
    manager.mori_batch_loads = connector.mori_batch_loads = tree.share_batch_loads = True
    owner.connector.get_num_new_matched_tokens = connector.get_num_new_matched_tokens
    owner.connector.update_state_after_alloc = connector.update_state_after_alloc
    owner.connector.connector_scheduler = connector

    counts = Counter()
    clock = 100.0
    pending_tasks = deque(tasks)
    futures, dependencies, task_left, owners_left = [], defaultdict(list), Counter(), Counter()
    active, hashes, first_service = {}, {}, {}

    def charge_store(gpu_ids, _):
        counts["d2h_pages"] += len(gpu_ids)

    connector.inline_eviction_writeback = charge_store
    strategy = owner.program_admission.runtime.strategy
    on_arrival = strategy.on_request_arrived
    max_return_age = 0.0

    def check_arrival(factors, event):
        nonlocal max_return_age
        assert event.occurred_at_monotonic_s == clock
        program = factors.for_program(event.program)
        if program is not None and program.acting_since is not None:
            age = event.occurred_at_monotonic_s - program.acting_since
            assert 0 <= age < 10_000, (event.program, age)
            counts["observed_return_ages"] += 1
            max_return_age = max(max_return_age, age)
        on_arrival(factors, event)

    def ack_loads():
        for rid, load in tuple(connector._reqs_to_load.items()):
            request = load.request
            gpu, host = load.transfer_meta.gpu_block_ids, load.transfer_meta.cpu_block_ids
            manager.publish_batch_load(request, gpu, host, set())
            loaded = {}
            tree.collect_restored_host(rid, gpu, host, set(), loaded)
            tree.release_load(rid)
            owner.kv_cache_manager._unpublished_batch_loads.discard(rid)
            connector._release_transfer_refs(load.transfer_meta)
            tree.release_restored_host(loaded, published=True)
            del connector._reqs_to_load[rid]
            counts["h2d_pages"] += len(host)

    def open_task(task):
        task_id = task["task_id"]
        task_left[task_id] = len(task["requests"])
        for node in task["requests"]:
            program = task_id + "/" + node["actor_id"]
            owners_left[program] += 1
            row = (node["runtime_request_id"], node, task_id, program, node["effective_interval_seconds"])
            if parent := node["send_after"]:
                dependencies[task_id, parent].append(row)
            else:
                heapq.heappush(futures, (clock + row[-1], *row))

    def arrive():
        while futures and futures[0][0] <= clock:
            _, rid, node, task_id, program, _ = heapq.heappop(futures)
            row = workload[rid]
            prompt, cap = row["input_tokens"], row["output_tokens"]
            prefix = hashes.get((task_id, node["context_after"]), ())
            if node["context_after"] is None:
                shared = {"lead_title": 296, "lead_name": 105, "lead_main": 18}.get(node["prompt_kind"], 0)
                prefix = new_hashes((), node["prompt_kind"], shared // PAGE)
            request = _request(rid, (), prompt, max_tokens=cap)
            request.block_hashes.extend(new_hashes(prefix, rid, prompt // PAGE))
            active[rid] = node, task_id, program, clock
            add_request(owner, request, rid, program=program)

    def complete(request, log):
        rid = request.request_id
        node, task_id, program, arrived = active.pop(rid)
        ref = request._mori_program_ref
        request.status = RequestStatus.FINISHED_LENGTH_CAPPED
        manager.free(request)
        owner.running.remove(request)
        owner._inflight_prefills.discard(request)
        del owner.requests[rid]
        policy.note_completion(ref, request)
        index.note_native_completion(ref, rid, request.num_tokens, clock)
        owner.program_admission.finish(rid, request.num_tokens, request.num_prompt_tokens, 0)
        hashes[task_id, node["source_key"]] = tuple(request.block_hashes)
        owners_left[program] -= 1
        if owners_left[program] == 0:
            assert owner.program_admission.release(program)
        counts["completed"] += 1
        log.write(
            json.dumps(
                {
                    "request": rid,
                    "start": arrived,
                    "first_service": first_service.pop(rid),
                    "end": clock,
                    "prompt": request.num_prompt_tokens,
                    "output": request.num_output_tokens,
                }
            )
            + "\n"
        )
        for child in dependencies.pop((task_id, node["source_key"]), ()):
            heapq.heappush(futures, (clock + child[-1], *child))
        task_left[task_id] -= 1
        if task_left[task_id] == 0 and pending_tasks:
            open_task(pending_tasks.popleft())

    for _ in range(16):
        open_task(pending_tasks.popleft())
    output.mkdir(parents=True, exist_ok=False)
    with ExitStack() as stack, (output / "requests.jsonl").open("w", buffering=1) as log:
        virtual_time = SimpleNamespace(monotonic=lambda: clock)
        for module in (bridge, scheduler, schedule_batch):
            stack.enter_context(patch.object(module, "monotonic", virtual_time.monotonic))
        for module in (admission, program_registry, runtime):
            stack.enter_context(patch.object(module, "time", virtual_time))
        stack.enter_context(patch.object(strategy, "on_request_arrived", check_arrival))
        stack.enter_context(patch.object(ScheduleBatch, "finish", cpu_forward))
        if gc.isenabled():
            stack.callback(gc.enable)
        gc.disable()
        freeze_gc_heap()
        stack.callback(gc.unfreeze)
        phases = Counter()
        while futures or active:
            if not active:
                phases["idle"] += max(0.0, futures[0][0] - clock)
                clock = max(clock, futures[0][0])
                policy.previous_forward = False
            arrive()
            before = Counter(d2h_pages=counts["d2h_pages"], h2d_pages=counts["h2d_pages"])
            result = owner.schedule()
            tokens = result.num_scheduled_tokens
            counts["preemptions"] += len(result.preempted_req_ids)
            counts["failed_decodes"] += len(owner.failed_decodes)
            assert not result.preempted_req_ids and not owner.failed_decodes, sorted(owner.failed_decodes)
            assert tokens, (clock, len(active), tree.device.free_uncached(), len(owner.running))
            ack_loads()
            prefill, decode = 0.0, 0
            for rid, amount in tokens.items():
                first_service.setdefault(rid, clock)
                request = owner.requests[rid]
                start = request.num_computed_tokens - amount
                end = min(request.num_prompt_tokens, request.num_computed_tokens)
                if start < end:
                    prefill += quadratic_prefill_cost(end) - quadratic_prefill_cost(start)
                else:
                    decode += 1
            dma_pages = counts["d2h_pages"] + counts["h2d_pages"] - sum(before.values())
            base, marginal = COST["t0"], decode * COST["cb"]
            pf, dma = prefill * COST["s_pf"], dma_pages * PAGE_BYTES / COST["bw"]
            phases["prefill" if prefill else "decode"] += base
            phases["decode"] += marginal
            phases["prefill"] += pf
            phases["dma"] += dma
            clock += base + marginal + pf + dma
            policy.completed_forward(result, clock)
            counts["forward_steps"] += 1
            counts["decode_steps"] += bool(decode)
            counts["decode_sequences"] += decode
            for rid in tokens:
                request = owner.requests[rid]
                if not request.num_output_tokens:
                    manager.confirm_hiradix(request, request.num_computed_tokens)
                if request.num_computed_tokens < request.num_tokens:
                    continue
                request.append_output_token_ids(1)
                if request.num_tokens % PAGE == 0:
                    request.block_hashes[:] = new_hashes(request.block_hashes, rid, request.num_tokens // PAGE)
                if request.num_output_tokens == request.max_tokens:
                    complete(request, log)
            if counts["forward_steps"] % 4096 == 0:
                started = thread_time_ns()
                counts["gc_objects_collected"] += gc.collect()
                counts["gc_cpu_ns_outside_schedule"] += thread_time_ns() - started
                counts["gc_collections_outside_schedule"] += 1
            if counts["completed"] and counts["completed"] // 250 > counts["progress"]:
                counts["progress"] += 1
                print(json.dumps(dict(counts)), flush=True)
    report = dict(counts, virtual_makespan_s=clock - 100, **policy.report(PAGE_BYTES))
    report["max_return_age_s"] = max_return_age
    report["survival_returned"] = policy.state.survival.returned
    report["virtual_phases_s"] = dict(phases)
    report["decode_batch_size"] = counts["decode_sequences"] / counts["decode_steps"]
    report["passed"] = (
        counts["completed"] == 2435
        and not counts["preemptions"]
        and not counts["failed_decodes"]
        and not report["future_oracle_reads"]
        and report["loser_plans"] == 0
        and report["winner_plans"] <= 1
        and report["decode_batch_size"] > 1.5
        and report["pos"] > 0
        and report["virtual_makespan_s"] <= 3_164.17
        and report["quote_ns"]["p99"] < 20_000
        and report["sched_cpu_ns"]["p95"] < 500_000
        and report["sched_cpu_ns"]["p99"] < 5_000_000
    )
    report["source"] = str(source)
    report["worker_model"] = COST
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    return not report["passed"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    return replay(args.source, args.output)


if __name__ == "__main__":
    raise SystemExit(main())
