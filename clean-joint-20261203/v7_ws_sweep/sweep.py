"""CPU-only V6 policy adapter and V7 SWE 32/16 matrix."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import hashlib
import itertools
import json
from math import ceil
from multiprocessing import get_context
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = BASE.parent.parent
V6_TREE = ROOT / ".worktrees/clean-joint-v6-20261206"
sys.path[:0] = [str(V6_TREE), str(BASE)]

from cohort import Cohort, Gate, root
from replay_engine import (
    Active, ARMS, FULL, RecoverableState, Replay, Roofline, Work, jsonl, load_plan, read_json,
)
from agentinfer.scheduling.clean_joint.core import build_clean_joint_strategy
from agentinfer.scheduling.domain import ProgramRef, ProgramStatus
from agentinfer.scheduling.events import SchedulingEvent, SchedulingEventKind as Event
from agentinfer.scheduling.snapshot import SchedulingSnapshot
from agentinfer.scheduling.transitions import ProgramPlacement as Place, TransitionKind as Move

HBM, DRAM = 122192, 349504
V6 = BASE / "stage_a_v4/gpu_ab_20261206T115504Z_3749156/pair-01/swe/clean_joint"
PILOT = BASE / "stage_a_pilot/gpu_ab_20261204T021208Z_2340729/pair-01/swe/mori_safe_relief"
R5 = ROOT / ("results/joint-sched-kvc-local-20261201/stage0_audit/"
             "gpu_ab_20261202T091107Z_1422217/pair-01/swe/mori_safe_relief")


def rounded(tokens):
    return ceil(tokens / 16) * 16


def write(name, data):
    (HERE / name).write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


def freeze():
    plan_path = V6 / "replay/replay-plan.json"
    trace = load_plan(plan_path, 16, "swe-v6")
    round5 = load_plan(R5 / "replay/replay-plan.json", 16, trace.name)
    assert trace == round5
    index, terminal = {}, {}
    kinds = {n["runtime_request_id"]: n["prompt_kind"] for t in read_json(plan_path)["tasks"]
             for n in t["requests"]}
    for task in trace.tasks:
        program_by_node = {}
        for n in task.nodes:
            assert n.kind == "request"
            program = (program_by_node[n.context_after] if n.context_after
                       else f"{task.session}:{n.actor}")
            if kinds[n.uuid] in ("lead_title", "lead_name"):
                program += f":{n.uuid}"
            program_by_node[n.key] = program
            index[n.uuid] = program
            terminal[program] = n.uuid
    observed = {r["client_request_id"]: r["program"][0] for r in
                jsonl(V6 / "policy-events.jsonl") if r["event"] == "native_first_step"}
    assert observed == index
    release = {r["program_id"]: r["request_id"] for r in jsonl(V6 / "release.jsonl")
               if r["released"] and r["status"] == 200}
    assert len(index) == 2435 and len(set(index.values())) == len(release) == 196
    assert terminal == release
    turns = Counter(index.values())
    rows = {r["request_id"]: r for r in jsonl(V6 / "replay/requests.jsonl")}
    assert set(rows) == set(index)
    deviations = Counter()
    for task in trace.tasks:
        for n in task.nodes:
            r = rows[n.uuid]
            deviations["prompt"] += n.prompt != r["input_tokens"]
            deviations["output"] += n.output != r["output_tokens"]
    inputs = dict(
        plan=str(plan_path.relative_to(ROOT)), sha256=hashlib.sha256(plan_path.read_bytes()).hexdigest(),
        round5_plan=str((R5 / "replay/replay-plan.json").relative_to(ROOT)),
        fingerprint=trace.fingerprint, slots=trace.slots, tasks=len(trace.tasks),
        requests=len(index), programs=len(release), program_identity_matches=len(observed),
        root_sessions=len({root(p) for p in index.values()}), measured_vs_planned_length_differences=dict(deviations),
        lead_turn_range=[fn(n for p, n in turns.items() if p.endswith(":lead")) for fn in (min, max)],
        calibrated_roof=read_json(BASE / "calibration.json")["chosen"],
        worktree_core_sha256=hashlib.sha256(
            (V6_TREE / "agentinfer/scheduling/clean_joint/core.py").read_bytes()).hexdigest(),
        physical_cpu_set=sorted(os.sched_getaffinity(0)),
    )
    return trace, index, terminal, inputs


class StructuredReplay(Replay):
    """Future DAG and terminal request IDs stay inside the workload driver."""

    def __init__(self, gate, roof, refs, terminal, *, quantum=16):
        super().__init__(TRACE, ARMS["mori_safe_relief"], FULL, HBM, DRAM, roof, quantum=quantum)
        self.gate = gate
        self.exact = gate.name != "mori_safe_relief"
        self.cohort = Cohort(gate, HBM + DRAM) if gate.alpha is not None or gate.mpl else None
        self.keys, self.terminal = refs, terminal
        self.released = set()
        self.backup_ready = {}
        self.release_log, self.eviction_log = [], []
        self.evicted = {}
        self.kinds = Counter()
        self.workset = {}
        self.root_peak = 0
        self.wake = None
        self.event_seq = itertools.count()
        self.parts = build_clean_joint_strategy() if self.exact else None
        self.factors = self.parts.initial_factors if self.parts else None
        self.cv6 = self.parts.strategy if self.parts else None

    def event(self, kind, key, status=None, **fields):
        seq = next(self.event_seq)
        return SchedulingEvent(str(seq), seq, kind, self.now, "replay", program=ProgramRef(key, 0),
                               current_status=status, fields=tuple(fields.items()))

    def arrive(self, task, node):
        key = self.keys[node.uuid]
        assert key not in self.released and key not in self.waiting
        if key in self.evicted:
            self.stats["dram_evictions_with_return"] += 1
            self.evicted.pop(key)
        if node.context_after:
            prior_key, prior = self.completed_state[task, node.context_after]
            assert prior_key == key
            shared = min(prior.prompt + (prior.output if node.context_mode == "append" else 0),
                         node.prompt - 1)
            if node.context_mode == "trim":
                shared -= 512
        else:
            shared = 0
        shared = max(0, shared) // 16 * 16

        state = self.states.get(key, RecoverableState(key))
        self.states[key] = replace(state, acting_since=None, ready=True)
        self.task_keys[task].add(key)
        self.workset[key] = max(self.workset.get(key, 0), rounded(node.prompt))
        if self.cohort:
            self.cohort.observe_ready(key, self.now)
        # Policy budget is fixed independently of the trace generation stop.
        reserve = max(rounded(node.prompt + 4097), self.workset[key])
        assert reserve <= self.hbm
        work = Work(key, self.now, node.prompt, reserve, shared, 0, 0., 0)
        self.waiting[key] = task, node, work, 0, self.hbm
        self.admit_requested = True
        if self.exact:
            self.cv6.on_request_arrived(self.factors, self.event(
                Event.REQUEST_ARRIVED, key, ProgramStatus.REASONING,
                request_id=node.uuid, clean_joint_prefix_tokens=rounded(node.prompt),
                clean_joint_demand_tokens=reserve))

    def node_done(self, task, node):
        key = self.keys[node.uuid]
        if self.terminal[key] == node.uuid:
            ref = ProgramRef(key, 0)
            assert key not in self.waiting and all(a.work.key != key for a in self.active)
            if self.exact:
                self.cv6.on_program_released(self.factors, self.event(Event.PROGRAM_RELEASED, key))
                assert self.factors.for_program(ref) is None
            self.states.pop(key, None)
            self.backup_ready.pop(key, None)
            self.workset.pop(key, None)
            self.released.add(key)
            self.release_log.append((self.now, key, node.uuid))
        if self.cohort and self.completed[task] + 1 == len(self.tasks[task].nodes):
            self.cohort.finish(root(key), self.now)
        super().node_done(task, node)

    def complete(self, request):
        key = request.work.key
        total = request.node.prompt + request.emitted
        self.workset[key] = total
        if self.cohort:
            self.cohort.turns[root(key)] += 1
        if self.exact:
            self.cv6.on_request_finished(self.factors, self.event(
                Event.REQUEST_FINISHED, key, ProgramStatus.ACTING,
                request_id=request.node.uuid, reported_total_tokens=total))
        super().complete(request)

    def make_dram_room(self, needed, exclude=(), peers_only=False):
        before = {k: s.r for k, s in self.states.items() if s.r}
        accepted = super().make_dram_room(needed, exclude, peers_only)
        for k, tokens in before.items():
            if tokens > self.states[k].r:
                self.eviction(k, tokens - self.states[k].r, "relief")
        return accepted

    def eviction(self, key, tokens, reason):
        self.evicted[key] = self.now
        self.eviction_log.append((self.now, key, tokens, reason))

    def snapshot(self):
        return SchedulingSnapshot(self.now, "cpu", self.hbm, (), (), total_dram_kv_tokens=self.dram)

    def schedule(self):
        if not self.admit_requested:
            return
        if self.wake is not None and self.wake <= self.now + 1e-8:
            self.wake = None
        footprints = Counter()
        for key, tokens in self.workset.items():
            footprints[root(key)] += tokens
        self.root_peak = max(self.root_peak, sum(footprints.values()))
        if not self.exact:
            super().schedule()
            return
        self.admit_requested = False
        if not self.waiting:
            return

        ready = list(self.waiting)
        reasoning = {root(a.work.key) for a in self.active}
        if self.cohort:
            ready = self.cohort.select(self.now, ready, reasoning, footprints)
        allowed = set(ready)
        state = self.factors.global_factors
        if self.cohort:
            # A gated return has arrived but has not started reasoning. Its
            # previous HBM footprint can be offloaded by another root.
            for key in self.waiting:
                ref = ProgramRef(key, 0)
                if ref not in state.active:
                    continue
                program = self.factors.for_program(ref)
                if key not in allowed and ref not in state.acting:
                    self.cv6._start_acting(self.factors, ref, program, self.now, completed=False)
                elif key in allowed and ref in state.acting:
                    state.acting.remove(ref)
                    program.acting_since = None
                    state.charge_hbm(ref, max(program.tokens, program.demand_tokens))
        shadow = [ref for ref in state.ready if ref.program_id not in allowed]
        for ref in shadow:
            state.ready.pop(ref)

        for key in ready:
            if key in self.waiting and ProgramRef(key, 0) in state.active:
                old = self.states[key]
                if self.waiting[key][2].reservation - old.h <= HBM - self.h_used():
                    self.launch(key, self.now, "active_return")
        self.cv6.handle_scheduled_check(self.snapshot(), self.factors, self)
        if not self.active:
            self.native_return(ready)
        for key, (_, _, work, _, _) in self.waiting.items():
            ref = ProgramRef(key, 0)
            if ref not in state.active:
                self.factors.for_program(ref).queued_since = work.arrival
                state.ready[ref] = None

        if self.cohort and self.gate.isolate:
            self.backfill()
        self.check()

        if self.waiting:
            deadlines = []
            if self.cohort:
                due = self.cohort.deadline(self.now, self.waiting)
                if due is not None:
                    deadlines.append(due)
            if any(k in self.waiting for k in allowed):
                for ref in state.acting:
                    p = self.factors.for_program(ref)
                    for fraction in (.5, 1.):
                        due = p.acting_since + p.hold_s * fraction
                        if due > self.now + 1e-8:
                            deadlines.append(due)
                for k in allowed & self.waiting.keys():
                    work = self.waiting[k][2]
                    if work.reservation >= .38 * HBM:
                        deadlines.extend(work.arrival + t for t in (60, 280)
                                         if work.arrival + t > self.now + 1e-8)
            if deadlines:
                due = min(deadlines)
                if self.wake is None or due < self.wake - 1e-8:
                    self.wake = due
                    key = next(iter(self.waiting))
                    self.push(due, "policy_wake", key)

    def native_return(self, allowed):
        """An already-admitted return can reclaim idle physical device pages.

        This native fallback leaves the V6 placement ledger intact and never
        changes another program's DRAM residency.
        """
        state = self.factors.global_factors
        for key in allowed:
            if key not in self.waiting or ProgramRef(key, 0) not in state.active:
                continue
            work = self.waiting[key][2]
            deficit = work.reservation - self.states[key].h - (HBM - self.h_used())
            victims = self.native_victims(self.states.values(), deficit, {key}, self.now)
            if victims is None:
                continue
            for victim in victims:
                item = self.states[victim.key]
                self.states[victim.key] = replace(item, h=victim.end)
                self.stats["native_return_hbm_victims"] += 1
                self.stats["native_return_hbm_drop_tokens"] += victim.freed
            self.launch(key, self.now, "native_return")
            return

    def debug_deadlock(self):
        state = self.factors.global_factors if self.exact else None
        print("DEADLOCK", self.gate.name, self.now, self.h_used(), self.d_used(), len(self.active),
              [(k[-12:], w[2].reservation, self.states[k].h) for k,w in self.waiting.items()],
              dict(active=[(k.program_id[-12:], v) for k,v in state.active.items()],
                   acting=[k.program_id[-12:] for k in state.acting],
                   ready=[k.program_id[-12:] for k in state.ready], hbm=state.hbm_tokens, dram=state.dram_tokens)
              if state else {}, flush=True)

    def backfill(self):
        for key in sorted(self.waiting, key=lambda k: (self.cohort.deferred.get(root(k), self.now),
                                                       self.waiting[k][2].arrival, k)):
            if len({root(a.work.key) for a in self.active}) >= 2:
                break
            if root(key) in self.cohort.active or self.states[key].pinned:
                continue
            if self.waiting[key][2].reservation - self.states[key].h <= HBM - self.h_used():
                ref = ProgramRef(key, 0)
                self.factors.global_factors.acting.discard(ref)
                self.cv6.on_program_resumed(self.factors, self.event(Event.PROGRAM_RESUMED, key))
                self.launch(key, self.now, "deferred_backfill")
                assert ref in self.factors.global_factors.active

    def apply_atomic(self, plan):
        """Commit V6's requested placements with physical capacity and DMA checks."""
        *pauses, resume = plan
        candidate = resume.program.program_id
        assert resume.kind is Move.RESUME and candidate in self.waiting
        assert all(req.kind is Move.PAUSE for req in pauses)
        state = self.states[candidate]
        if self.gate.isolate:
            assert root(candidate) in self.cohort.active
            # When the V6 transaction reclaims cohort DRAM, only HBM
            # victims belonging to that cohort can consume the reclaimed space.
            protected_evicts = [p for p in pauses if self.states[p.program.program_id].r
                                and root(p.program.program_id) in self.cohort.active]
            if protected_evicts:
                pauses = [replace(p, placement=Place.INACTIVE)
                          if p.placement is Place.ASYNC and root(p.program.program_id) not in self.cohort.active
                          else p for p in pauses]
                free = DRAM - self.d_used() + state.r
                for p in [p for p in pauses if self.states[p.program.program_id].r
                          and p not in protected_evicts]:
                    free += self.states[p.program.program_id].r
                need = sum(self.states[p.program.program_id].h for p in pauses if p.placement is Place.ASYNC)
                if need <= free:
                    pauses = [p for p in pauses if p not in protected_evicts]
        if state.pinned:
            return False
        work = self.waiting[candidate][2]
        if self.h_used() - state.h - sum(self.states[p.program.program_id].h for p in pauses) + work.reservation > HBM:
            return False
        d = self.d_used() - state.r
        for p in pauses:
            key = p.program.program_id
            item = self.states[key]
            if self.dma_sources[key] or item.pinned or self.backup_ready.get(key, 0) > self.now:
                return False
            d -= item.r
            if p.placement is Place.ASYNC:
                d += item.h
        if d > DRAM:
            return False
        barrier = self.now
        for p in pauses:
            key = p.program.program_id
            item = self.states[key]
            if item.r:
                assert p.placement is Place.INACTIVE
                self.stats["dram_evictions"] += 1
                self.eviction(key, item.r, p.reason)
            if item.h:
                self.stats["hbm_victims"] += 1
            warm = item.h if p.placement is Place.ASYNC else 0
            if warm:
                barrier = max(barrier, self.writeback(key, warm, "v6_demotion"))
            else:
                self.backup_ready.pop(key, None)
                self.stats["hbm_direct_drops"] += bool(item.h)
            self.states[key] = replace(item, h=0, r=warm)
            self.cv6.on_program_paused(self.factors, self.event(
                Event.PROGRAM_PAUSED, key, placement=p.placement.value))
        self.cv6.on_program_resumed(self.factors, self.event(Event.PROGRAM_RESUMED, candidate))
        self.launch(candidate, barrier, resume.reason)
        return True

    def writeback(self, key, tokens, reason):
        end = self.transfer("d2h", tokens, self.now, reason)
        self.backup_ready[key] = end
        return end

    def launch(self, key, barrier, reason):
        task, node, work, _, resident = self.waiting.pop(key)
        state = self.states[key]
        h, r = state.recovery(self.layout, work.shared)
        if r > h:
            barrier = max(barrier, self.backup_ready.pop(key, 0.))
        restore = self.transfer("h2d", r - h, barrier, "restore")
        if restore > self.now:
            self.push(restore, "policy_wake", key)
        self.states[key] = replace(state, h=0, r=0, ready=False, acting_since=None, last_use=self.now)
        self.active.append(Active(task, node, work, restore, r, h_hit=h, r_hit=r-h,
                                  load_units=r-h, resident_limit=resident))
        self.stats["hbm_hits"] += h
        self.stats["dram_hits"] += r-h
        self.stats["recompute"] += work.shared-r
        self.kinds[reason] += 1

    def backup_done(self, key, end, units, proactive, historical):
        super().backup_done(key, end, units, proactive, historical)
        if key in self.released:
            self.states.pop(key, None)

    def result(self, runtime):
        result = super().result(runtime)
        assert len(self.released) == 196 and len(self.rows) == 2435 and len(self.ends) == 32
        assert not self.waiting and not self.active and not self.states
        if self.exact:
            state = self.factors.global_factors
            assert not (state.active or state.warm or state.ready or state.acting)
            result["metrics"]["future_oracle_reads"] = state.future_oracle_reads
            result["counters"]["atomic_rejections"] = state.atomic_rejections
        result["metrics"]["gpu_idle_pct"] = 100 * (1 - self.gpu_busy/max(self.ends.values()))
        result["counters"]["program_releases"] = len(self.released)
        result["counters"]["observed_total_ws_peak"] = self.root_peak
        result["release_events"] = self.release_log
        result["eviction_events"] = self.eviction_log
        result["admissions"] = dict(self.kinds)
        if self.cohort:
            result["cohort_events"] = self.cohort.events
            result["counters"].update(
                cohort_ws_peak=self.cohort.peak_ws, cohort_mpl_peak=self.cohort.peak_mpl,
                cohort_max_admission_wait=self.cohort.max_wait,
                **Counter("cohort_" + row[1] for row in self.cohort.events))
        return result


def matrix():
    pairs = [(.75, .95), (.85, 1.00), (.90, 1.05)]
    yield Gate("mori_safe_relief")
    yield Gate("V6")
    for alpha in (.75, .85, .95):
        yield Gate(f"A-{alpha:.2f}", alpha)
    for (alpha, beta), n, victim in itertools.product(pairs, (6, 8, 10), ("progress", "kv_per_turn", "lifo")):
        label = f"{alpha:.2f}-{beta:.2f}-{n}-{victim}"
        yield Gate("B-" + label, alpha, beta, n, victim)
        for t in (180, 300, None):
            yield Gate("C-" + label + f"-{t or 'inf'}", alpha, beta, n, victim, True, t)
    for limit in (8, 10, 12, 14):
        yield Gate(f"MPL-{limit}", mpl=limit)


def simulate(job):
    gate, quantum = job
    label = gate.name if quantum == 16 else f"{gate.name}-q{quantum}"
    data = StructuredReplay(gate, ROOF, REFS, TERMINAL, quantum=quantum).run()
    data["config"] = asdict(gate) | {"fixed_output_reserve": 4096, "hbm": HBM, "dram": DRAM, "quantum": quantum}
    with (HERE / "raw" / (label + ".json")).open("w") as out:
        json.dump(data, out, separators=(",", ":"), allow_nan=False)
        out.write("\n")
    row = {"arm": label, **data["metrics"], **data["counters"], **data["admissions"]}
    for r in data["tasks"]:
        if r["task"] in ("replay-000015", "replay-000024"):
            row[r["task"]] = r["finish_s"]
    row["dram_evictions"] = data["counters"].get("dram_evictions", 0)
    return row


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["controls", "sweep", "q1"])
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "" and os.sched_getaffinity(0) <= set(range(56,96))
    assert sys.dont_write_bytecode
    global TRACE, REFS, TERMINAL, ROOF
    TRACE, REFS, TERMINAL, inputs = freeze()
    ROOF = Roofline(**inputs["calibrated_roof"])
    write("inputs.json", inputs)
    (HERE / "raw").mkdir(exist_ok=True)
    configs = list(matrix())
    if args.phase == "controls":
        configs = configs[:2]
    if args.phase == "q1":
        configs = [c for c in configs if c.name in {
            "mori_safe_relief", "V6", "A-0.85", "MPL-8", "MPL-10", "MPL-14",
            "B-0.75-0.95-10-progress", "B-0.75-0.95-6-kv_per_turn", "B-0.90-1.05-6-lifo",
            "C-0.90-1.05-10-progress-180", "C-0.90-1.05-6-kv_per_turn-300",
        }]
    rows = {}
    with ProcessPoolExecutor(min(args.workers, len(configs)), mp_context=get_context("fork")) as pool:
        futures = {pool.submit(simulate, (c, 1 if args.phase == "q1" else 16)): c.name for c in configs}
        for f in as_completed(futures):
            label = futures[f]
            try:
                row = f.result()
                print(json.dumps(row, allow_nan=False), flush=True)
                rows[label] = row
            except Exception as exc:
                print(f"{label}: {exc}", file=sys.stderr, flush=True)
                rows[label] = {"arm": label, "failure": repr(exc)}
    write(args.phase + ".json", [rows[c.name] for c in configs])
    if any("failure" in row for row in rows.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
