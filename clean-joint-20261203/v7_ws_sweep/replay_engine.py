"""CPU-only closed-loop structural replay. Only this module owns trace futures."""
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, replace
import heapq
from itertools import count
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

from clean_joint_core import FULL, CleanJoint, Layout, RecoverableState, Reservation, Victim, Work


def read_json(path):
    return json.loads(Path(path).read_text())


def jsonl(path):
    with Path(path).open() as stream:
        for line in stream:
            yield json.loads(line)


def percentile(items, p):
    values = sorted(items)
    if not values:
        return None
    index = p * (len(values) - 1)
    lo = int(index)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (index - lo)


@dataclass(frozen=True, slots=True)
class Node:
    key: str
    uuid: str
    actor: str
    kind: str
    send_after: str | None
    context_after: str | None
    gap: float
    timing_duration: float
    prompt: int
    output: int
    context_mode: str
    hashes: tuple = ()
    block: int = 16


@dataclass(frozen=True, slots=True)
class Task:
    key: str
    session: str
    nodes: tuple


@dataclass(frozen=True, slots=True)
class Trace:
    name: str
    slots: int
    tasks: tuple
    fingerprint: str


def load_plan(path, slots, name, snapshots=None, audit_dir=None):
    plan = read_json(path)
    recipes = {x["request_id"]: x for x in jsonl(snapshots)} if snapshots else {}
    event_tokens = {}
    if audit_dir:
        window = None
        for row in jsonl(audit_dir / "events.jsonl"):
            if row["event"] == "window_start":
                window = row
            if row["event"] == "send":
                event_tokens[row["request"]] = (row["input_target"], row["output_target"])
        if (window["plan_fingerprint"], window["concurrency"], window["programs"]) != (
                plan["workload_fingerprint"], slots, len(plan["tasks"])):
            raise ValueError("AgentX audit and archived plan describe different cohorts")
        executed = {n["runtime_request_id"] for task in
                    read_json(audit_dir / "task-execution.json")["tasks"] for n in task["nodes"]
                    if n["status"] == "success"}
        if executed != set(event_tokens):
            raise ValueError("AgentX successful execution and event join differ")
    tasks = []
    ids = set()
    for raw in plan["tasks"]:
        nodes = []
        for value in raw["requests"]:
            key = value["source_key"]
            recipe = recipes.get(key, {})
            node = Node(key, value["runtime_request_id"], value.get("actor_id") or "lead",
                        value["node_type"], value.get("send_after"), value.get("context_after"),
                        value["effective_interval_seconds"], value.get("effective_duration_seconds") or 0.,
                        value.get("planned_input_tokens") or 0, value.get("planned_output_tokens") or 0,
                        value.get("context_mode", "independent"), tuple(recipe.get("hash_ids", ())),
                        recipe.get("block_size", 16))
            if snapshots and node.kind == "request" and not node.hashes:
                raise ValueError(f"Missing hash snapshot {key}")
            if node.uuid in ids or node.gap < 0 or node.output < 0 or node.prompt < 0:
                raise ValueError(f"Invalid replay node {key}")
            if audit_dir and (node.prompt, node.output) != event_tokens[node.uuid]:
                raise ValueError(f"AgentX token counts differ for {key}")
            ids.add(node.uuid)
            nodes.append(node)
        validate_dag(nodes)
        tasks.append(Task(raw["task_id"], raw["runtime_session_id"], tuple(nodes)))
    if audit_dir and ids != set(event_tokens):
        raise ValueError("AgentX audit has additional requests")
    return Trace(name, slots, tuple(tasks), plan["workload_fingerprint"])


def validate_dag(nodes):
    parents = {node.key: {p for p in (node.send_after, node.context_after) if p}
               for node in nodes}
    if len(parents) != len(nodes) or any(group - parents.keys() for group in parents.values()):
        raise ValueError("Duplicate or missing dependency in replay plan")
    pending = dict(parents)
    while pending:
        roots = {key for key, group in pending.items() if not group}
        if not roots:
            raise ValueError("Cyclic replay plan")
        pending = {key: group - roots for key, group in pending.items() if key not in roots}


@dataclass(frozen=True, slots=True)
class Roofline:
    beta: float = 0.000034
    alpha: float = 0.0000000014
    overhead: float = .0046
    decode_bandwidth_gbs: float = 1500.
    bytes_per_unit: int = 98304
    h2d_gbs: float = 49.
    d2h_gbs: float = 43.
    dma_setup: float = .00025
    time_scale: float = 1.
    reference_grace_s: float = 0.
    reference_cold_wait_s: float = 0.

    def dma(self, direction, units):
        rate = self.h2d_gbs if direction == "h2d" else self.d2h_gbs
        return self.dma_setup + units * self.bytes_per_unit / (rate * 1e9)

    def step(self, layout, prefill, decode, repetitions):
        base = self.beta * sum(end - start for start, end in prefill)
        pairs = self.alpha * sum(layout.attention_pairs(start, end) for start, end in prefill)
        context = sum(layout.units(end + repetitions // 2) for end in decode)
        memory = context * self.bytes_per_unit / (self.decode_bandwidth_gbs * 1e9)
        return self.time_scale * (self.overhead * repetitions + max(base + pairs, memory * repetitions))


@dataclass(frozen=True, slots=True)
class Arm:
    name: str
    clean_req: bool = False
    clean_kv: bool = False
    tier: bool = True
    clean_hybrid: bool = False


ARMS = {a.name: a for a in (
    Arm("vanilla_vllm", tier=False),
    Arm("mori_safe_relief"),
    Arm("factor_req_only", clean_req=True),
    Arm("factor_kv_only", clean_kv=True),
    Arm("clean_joint_a", clean_req=True, clean_kv=True),
    Arm("clean_joint_b", clean_req=True, clean_kv=True, clean_hybrid=True),
)}


@dataclass(slots=True)
class Active:
    task: str
    node: Node
    work: Work
    available: float
    position: int
    emitted: int = 0
    first: float | None = None
    h_hit: int = 0
    r_hit: int = 0
    load_units: int = 0
    spill_units: int = 0
    resident_limit: int = 0


class Replay:
    def __init__(self, trace, arm, layout, hbm, dram, roof, quantum=16):
        self.trace, self.arm, self.layout = trace, arm, layout
        self.hbm, self.dram, self.roof, self.quantum = hbm, dram, roof, quantum
        self.policy = CleanJoint(layout, roof.beta * roof.time_scale,
                                 roof.alpha * roof.time_scale,
                                 roof.bytes_per_unit / (roof.d2h_gbs * 1e9))
        self.now, self.gpu_until = 0., 0.
        self.events, self.serial = [], count()
        self.waiting, self.active, self.states = {}, [], {}
        self.starts, self.ends, self.task_slots = {}, {}, {}
        self.tasks = {task.key: task for task in trace.tasks}
        self.queue = deque(self.tasks)
        self.dependencies, self.children = {}, defaultdict(list)
        self.done, self.completed, self.depth = {}, Counter(), {}
        self.latest = {}
        self.completed_state = {}
        self.task_keys = defaultdict(set)
        self.rows, self.stats = [], Counter()
        self.admit_requested = True
        self.dma_until = dict(h2d=0., d2h=0.)
        self.dram_pending, self.spill_pending = 0, 0
        self.dma_sources = Counter()
        self.cpu_ns = 0.
        self.scheduler_cpu_s = 0.
        self.reference_wakes = set()
        self.ski_attempted = set()
        self.gpu_busy = 0.
        self.pressure_mode = False
        self.dma_log = []

    def push(self, when, kind, value):
        assert when >= self.now - 1e-7
        heapq.heappush(self.events, (when, next(self.serial), kind, value))

    def start_task(self, slot):
        if not self.queue:
            return
        key = self.queue.popleft()
        self.starts[key], self.task_slots[key] = self.now, slot
        for node in self.tasks[key].nodes:
            parents = {p for p in (node.send_after, node.context_after) if p}
            self.dependencies[key, node.key] = len(parents)
            for parent in parents:
                self.children[key, parent].append(node)
            if not parents:
                self.push(self.now + node.gap, "arrive", (key, node))

    def node_done(self, task, node):
        self.done[task, node.key] = self.now
        self.completed[task] += 1
        for child in self.children[task, node.key]:
            index = task, child.key
            self.dependencies[index] -= 1
            if not self.dependencies[index]:
                send = self.done[task, child.send_after] if child.send_after else self.starts[task]
                context = self.done[task, child.context_after] if child.context_after else 0
                self.push(max(self.now, send + child.gap, context), "arrive", (task, child))
        if self.completed[task] == len(self.tasks[task].nodes):
            self.ends[task] = self.now
            for key in self.task_keys[task]:
                if self.arm.clean_kv:
                    self.policy.hazard.end(key, self.now, False)
                self.states.pop(key, None)
            self.start_task(self.task_slots[task])

    def arrive(self, task, node):
        if node.kind == "timing_dependency":
            self.push(self.now + node.timing_duration, "node_done", (task, node))
            return
        parent = node.context_after or node.send_after
        chain = self.depth.get((task, parent), 0) + 1
        self.depth[task, node.key] = chain
        latest = self.latest.get((task, node.actor))
        shared = 0
        if node.hashes and latest:
            key, prior = latest
            blocks = 0
            for left, right in zip(prior.hashes, node.hashes):
                if left != right:
                    break
                blocks += 1
            shared = min(prior.prompt, node.prompt, blocks * node.block)
        elif node.context_after:
            key, prior = self.completed_state[task, node.context_after]
            # Structural SWE has lengths and lineage. Approximate the trim
            # boundary conservatively, and leave one token for logits.
            shared = min(prior.prompt + (prior.output if node.context_mode == "append" else 0),
                         node.prompt - 1)
            if node.context_mode == "trim":
                shared = max(0, shared - 512)
        else:
            key = f"{task}/{node.actor}/{node.key}"
        if key in self.states and (self.states[key].ready or
                                   any(a.work.key == key for a in self.active)):
            key, shared = f"{task}/{node.actor}/{node.key}", 0
        shared = max(0, min(shared, node.prompt - 1)) // 16 * 16
        state = self.states.get(key, RecoverableState(key))
        if self.arm.clean_kv:
            self.policy.hazard.end(key, self.now, True)
        self.states[key] = replace(state, acting_since=None, ready=True)
        self.task_keys[task].add(key)
        reserve = self.layout.units(node.prompt + node.output)
        resident = self.hbm
        if reserve > self.hbm:
            # The tiled counterfactual reserves part of the HBM allocation
            # exclusively for the streamed tile and charges it to overflow.
            resident -= min(256, self.hbm // 8)
        # Replay max_tokens is a current request parameter. It bounds memory,
        # while request ranking sees only the current prompt and observed work.
        work = Work(key, self.now, node.prompt, min(reserve, self.hbm), shared,
                    self.completed[task], self.now - self.starts[task], chain)
        self.waiting[key] = (task, node, work, max(0, reserve - resident), resident)
        self.admit_requested = True

    def h_used(self):
        return (sum(a.work.reservation for a in self.active)
                + sum(self.layout.units(s.h) for s in self.states.values()))

    def d_used(self):
        return (self.dram_pending + self.spill_pending
                + sum(self.layout.units(s.r) + self.layout.units(s.older)
                      for s in self.states.values()))

    def check(self):
        h, d = self.h_used(), self.d_used()
        assert 0 <= h <= self.hbm, (h, self.hbm)
        assert 0 <= d <= self.dram, (d, self.dram)
        self.stats["hbm_peak_units"] = max(self.stats["hbm_peak_units"], h)
        self.stats["dram_peak_units"] = max(self.stats["dram_peak_units"], d)
        self.stats["capacity_checks"] += 1

    def native_victims(self, states, deficit, exclude, now):
        if deficit <= 0:
            return ()
        chosen = []
        for state in sorted((s for s in states if s.h and not s.pinned and s.key not in exclude),
                            key=lambda s: (s.last_use, s.key)):
            units = self.layout.units(state.h)
            cut = (0 if self.layout.atomic else
                   self.layout.upper(max(0, units - deficit), state.h) // 16 * 16)
            freed = units - self.layout.units(cut)
            chosen.append(Victim(state.key, cut, freed, 0.))
            deficit -= freed
            if deficit <= 0:
                return tuple(chosen)
        return None

    def make_dram_room(self, needed, exclude=(), peers_only=False):
        deficit = self.d_used() + needed - self.dram
        if deficit <= 0:
            return True
        eligible = [s for s in self.states.values()
                    if s.key not in exclude and not self.dma_sources[s.key] and (s.r or s.older)]
        if peers_only:
            peer_items = [(s, end) for s in eligible for end in (s.r, s.older)
                          if end and self.layout.usable(s.h, end) == end]
            if sum(self.layout.units(end) for _, end in peer_items) < deficit:
                return False
            order = sorted(peer_items, key=lambda pair: (pair[0].last_use, pair[0].key, pair[1]))
        else:
            if sum(self.layout.units(s.r) + self.layout.units(s.older) for s in eligible) < deficit:
                return False
            if self.arm.clean_kv and self.pressure_mode:
                order = self.policy.dram_order(eligible, self.now)
            else:
                order = sorted(((s, end) for s in eligible for end in (s.r, s.older) if end),
                               key=lambda pair: (pair[0].last_use, pair[0].key, pair[1]))
        for old, end in order:
            state = self.states[old.key]
            field = "r" if end == state.r else "older"
            keep = 0 if self.layout.atomic else self.layout.upper(
                max(0, self.layout.units(end) - deficit), end) // 16 * 16
            self.states[state.key] = replace(state, **{field: keep})
            deficit -= self.layout.units(end) - self.layout.units(keep)
            self.stats["dram_evictions"] += 1
            if self.layout.checkpoint_units:
                self.stats["checkpoint_evictions"] += 1
            if deficit <= 0:
                return True
        raise AssertionError("DRAM transaction could not satisfy reservation")

    def transfer(self, direction, units, earliest, category):
        if not units:
            return earliest
        start = max(earliest, self.dma_until[direction])
        end = start + self.roof.dma(direction, units)
        self.dma_until[direction] = end
        self.stats[direction + "_units"] += units
        self.stats[direction + "_copies"] += 1
        self.dma_log.append((direction, start, end, units, category))
        return end

    def backup(self, state, exclude, proactive=False):
        if state.h <= state.r or state.pinned:
            return self.now
        historical = (self.arm.clean_hybrid and self.layout.checkpoint_units and state.r > 0)
        units = self.layout.read_units(state.r, state.h)
        if not self.make_dram_room(units, exclude, peers_only=proactive):
            return self.now
        state = self.states[state.key]
        self.dram_pending += units
        end = self.transfer("d2h", units, self.now, "ski" if proactive else "eviction")
        self.dma_sources[state.key] += 1
        self.states[state.key] = replace(state, pinned=True)
        if proactive:
            self.stats["ski_backups"] += 1
        self.push(end, "backup_done", (state.key, state.h, units, proactive, historical))
        self.stats["d2h_pinned_peak_units"] = max(self.stats["d2h_pinned_peak_units"],
                                                  self.dram_pending)
        return end

    def backup_done(self, key, end, units, proactive, historical):
        self.dram_pending -= units
        self.dma_sources[key] -= 1
        state = self.states.get(key)
        if state is not None:
            self.states[key] = replace(state, r=max(end, state.r),
                                       older=state.r if historical else state.older,
                                       pinned=False)
        self.admit_requested = True

    def arm_ski(self, state):
        if (state.key not in self.ski_attempted and state.acting_since is not None
                and state.h > state.r and not state.pinned):
            due = state.acting_since + self.policy.tau_d2h(state)
            if due > self.now + 1e-8:
                self.push(due, "ski", state.key)

    def ski(self):
        if (not self.arm.clean_kv or not self.pressure_mode or
                max(self.dma_until.values()) > self.now or
                (not self.waiting and self.policy.passthrough(self.h_used(), 0, self.hbm))):
            return
        for state in self.states.values():
            since = state.acting_since
            if (state.key not in self.ski_attempted and since is not None
                    and not state.pinned and state.h > state.r
                    and self.now - since + 1e-8 >= self.policy.tau_d2h(state)):
                self.ski_attempted.add(state.key)
                if self.backup(state, {state.key}, proactive=True) > self.now:
                    return

    def reference_plan(self, works, free, limit, tier, pick_victims):
        scratch = dict(self.states)
        reserved, plans = set(), []
        if tier:
            def priority(work):
                h, _ = scratch[work.key].recovery(self.layout, work.shared)
                return (-h, work.arrival)

            works = sorted(works, key=priority)
        for work in works:
            if len(plans) == limit:
                break
            state = scratch[work.key]
            if state.pinned:
                continue
            need = work.reservation - self.layout.units(state.h)
            victims = pick_victims(scratch.values(), need - free, reserved | {work.key}, self.now)
            if victims is None:
                continue
            if tier and victims:
                h, _ = state.recovery(self.layout, work.shared)
                wait = 0.
                if (work.reservation >= self.hbm * .55 and h < work.prompt * .2
                        and work.shared > 0):
                    wait = self.roof.reference_cold_wait_s
                grace = self.roof.reference_grace_s
                if any(scratch[v.key].acting_since is not None and
                       self.now - scratch[v.key].acting_since < grace for v in victims):
                    wait = max(wait, grace)
                due = work.arrival + wait
                if due > self.now + 1e-8:
                    if (work.key, due) not in self.reference_wakes:
                        self.reference_wakes.add((work.key, due))
                        self.push(due, "reference_wake", (work.key, due))
                    continue
            for victim in victims:
                scratch[victim.key] = replace(scratch[victim.key], h=victim.end)
            free += sum(v.freed for v in victims) - need
            assert free >= 0
            reserved.add(work.key)
            plans.append(Reservation(work, victims))
        return plans

    def schedule(self):
        if not self.admit_requested:
            return
        self.admit_requested = False
        if not self.waiting:
            self.pressure_mode = not self.policy.passthrough(self.h_used(), 0, self.hbm)
            return
        used = self.h_used()
        works = [entry[2] for entry in self.waiting.values()]
        demand = used + sum(max(0, w.reservation - self.layout.units(self.states[w.key].h))
                            for w in works)
        was_pressured = self.pressure_mode
        self.pressure_mode = not self.policy.passthrough(used, demand, self.hbm)
        if self.arm.clean_kv and self.pressure_mode and not was_pressured:
            for state in self.states.values():
                self.arm_ski(state)
        joint_req = self.arm.clean_req and self.pressure_mode
        joint_kv = self.arm.clean_kv and self.pressure_mode
        ref_request = self.arm.tier and not self.arm.clean_req
        ref_kv = self.arm.tier and not self.arm.clean_kv
        limit = 32 - len(self.active)
        if limit <= 0:
            return
        if joint_req:
            plans = self.policy.co_select(works, self.states, self.hbm - used, self.now,
                                          limit, joint_kv, self.native_victims)
        else:
            picker = self.policy.hbm_victims if joint_kv else self.native_victims
            plans = self.reference_plan(works, self.hbm - used, limit, ref_request, picker)
        self.stats["joint_decisions" if joint_req or joint_kv else "native_decisions"] += 1
        # A baseline eviction copies before reusing its source pages. New
        # reservations claim their capacity immediately, with a DMA barrier.
        # At this point proposals are local to this event and cannot go stale.
        protected = {plan.work.key for plan in plans}
        barrier = self.now
        for plan in plans:
            work = plan.work
            task, node, _, spill, resident = self.waiting[work.key]
            if spill and not self.make_dram_room(spill, protected):
                continue
            self.spill_pending += spill
            for victim in plan.victims:
                source = self.states[victim.key]
                if ref_kv or self.arm.clean_kv:
                    barrier = max(barrier, self.backup(source, protected | {source.key}))
                    source = self.states[victim.key]
                if source.pinned and barrier == self.now:
                    raise AssertionError("Eviction attempted against an unrelated DMA pin")
                self.states[victim.key] = replace(source, h=victim.end)
                self.stats["hbm_victims"] += 1
            state = self.states[work.key]
            usable = self.layout.upper(resident, work.shared)
            h, r = state.recovery(self.layout, usable)
            # A branch can invalidate snapshots beyond the common prefix.
            kept_r = self.layout.usable(state.r, work.shared)
            older = self.layout.usable(state.older, work.shared)
            self.states[work.key] = replace(state, h=0, r=kept_r, older=older, ready=False,
                                            acting_since=None, last_use=self.now)
            load = self.layout.read_units(h, r)
            available = self.transfer("h2d", load, barrier, "restore")
            if load:
                if self.layout.checkpoint_units:
                    self.stats["checkpoint_load_pins"] += 1
                    if older and r == older and kept_r != r:
                        self.stats["older_checkpoint_restores"] += 1
                self.dma_sources[work.key] += 1
                self.push(available, "load_done", work.key)
            request = Active(task, node, work, available, r, h_hit=h, r_hit=r-h,
                             load_units=load, spill_units=spill, resident_limit=resident)
            self.active.append(request)
            del self.waiting[work.key]
            self.stats["hbm_hits"] += h
            self.stats["dram_hits"] += r-h
            self.stats["recompute"] += max(0, work.shared - r)
            self.stats["checkpoint_replay_tokens"] += (
                max(0, work.shared - r) if self.layout.checkpoint_units else 0)
            if spill:
                self.stats["oversize_requests"] += 1
        self.check()

    def forward(self):
        running = [a for a in self.active if a.available <= self.now + 1e-10]
        if not running:
            return False
        prefill, decode = [], []
        for a in running:
            (prefill if a.position < a.node.prompt else decode).append(a)
        q = 1 if prefill else min(self.quantum, *(a.node.output - a.emitted for a in decode))
        budget = max(1, 8192 - len(decode))
        work = []
        for a in prefill:
            end = min(a.node.prompt, a.position + budget)
            if end > a.position:
                work.append((a, end))
                budget -= end - a.position
        prefill_shape = [(a.position, end) for a, end in work]
        decode_shape = [a.node.prompt + a.emitted for a in decode]
        begin = self.now
        # Oversized contexts use an explicit tiled host-spill counterfactual.
        # Reserve all overflow pages before launch and charge every read/write.
        for a, end in work:
            before = max(0, self.layout.units(a.position) - a.resident_limit)
            after = max(0, self.layout.units(end) - a.resident_limit)
            begin = max(begin, self.transfer("h2d", before, self.now, "spill_read"),
                        self.transfer("d2h", after - before, self.now, "spill_write"))
        for a in decode:
            context = self.layout.units(a.node.prompt + a.emitted)
            spill = max(0, context - a.resident_limit)
            if a.spill_units:
                growth = max(0, self.layout.units(a.node.prompt + a.emitted + q)
                             - max(a.resident_limit, context))
                begin = max(begin, self.transfer("h2d", spill * q, self.now, "spill_read"),
                            self.transfer("d2h", growth, self.now, "spill_write"))
        duration = self.roof.step(self.layout, prefill_shape, decode_shape, q)
        self.gpu_until = begin + duration
        self.gpu_busy += duration
        self.stats["gpu_steps"] += q
        self.stats["gpu_dispatches"] += 1
        self.stats["prefill_compute"] += sum(end - start for start, end in prefill_shape)
        self.stats["spill_stall_s"] += begin - self.now
        self.push(self.gpu_until, "forward_done", (work, decode, q, begin, duration))
        return True

    def complete(self, request):
        a = request
        self.active.remove(a)
        self.spill_pending -= a.spill_units
        state = self.states[a.work.key]
        processed = a.node.prompt + max(0, a.node.output - 1)
        # Preserve an actual boundary snapshot during forward. Each hybrid
        # anchor contains the SWA window or the entire recurrent state at
        # that boundary, so it can serve the next request without slicing.
        aligned = processed // 16 * 16
        if self.layout.atomic:
            h = aligned if self.layout.units(aligned) <= a.resident_limit else 0
        else:
            h = self.layout.upper(a.resident_limit, aligned) // 16 * 16
        self.states[state.key] = replace(state, h=h, last_use=self.now, acting_since=self.now)
        if self.arm.clean_kv:
            self.ski_attempted.discard(state.key)
            self.policy.hazard.begin(state.key, self.now)
            if self.pressure_mode and h > state.r:
                self.arm_ski(self.states[state.key])
        prior = self.latest.get((a.task, a.node.actor))
        if a.node.hashes and prior and prior[0] != state.key:
            old = self.states.get(prior[0])
            if old and not old.ready and not old.pinned and old.acting_since is not None:
                if self.arm.clean_kv:
                    self.policy.hazard.end(old.key, self.now, False)
                self.states.pop(old.key)
        self.latest[a.task, a.node.actor] = state.key, a.node
        self.completed_state[a.task, a.node.key] = state.key, a.node
        self.rows.append({
            "request": a.node.uuid, "task": a.task, "arrive_s": a.work.arrival,
            "first_s": a.first, "done_s": self.now, "input": a.node.prompt,
            "output": a.node.output, "hbm_hit": a.h_hit, "dram_hit": a.r_hit,
            "h2d_units": a.load_units, "spill_reserved_units": a.spill_units,
            "estimated_recompute": max(0, a.work.shared - a.h_hit - a.r_hit),
        })
        self.node_done(a.task, a.node)
        self.admit_requested = True

    def advance_forward(self, payload):
        work, decode, q, begin, duration = payload
        self.gpu_until = self.now
        for a, end in work:
            a.position = end
            if end == a.node.prompt:
                if a.node.output:
                    a.first, a.emitted = self.now, 1
                if a.node.output <= 1:
                    self.complete(a)
        for a in decode:
            if a.first is None:
                a.first = begin + duration / q
            a.emitted += q
            if a.emitted == a.node.output:
                self.complete(a)

    def run(self):
        started = perf_counter()
        for slot in range(self.trace.slots):
            self.start_task(slot)
        while len(self.ends) < len(self.tasks):
            entered = perf_counter()
            while self.events and self.events[0][0] <= self.now + 1e-10:
                _, _, event, value = heapq.heappop(self.events)
                self.stats["events"] += 1
                if event == "arrive":
                    self.arrive(*value)
                elif event == "node_done":
                    self.node_done(*value)
                elif event == "forward_done":
                    self.advance_forward(value)
                elif event == "backup_done":
                    self.backup_done(*value)
                elif event == "load_done":
                    self.dma_sources[value] -= 1
                    self.admit_requested = True
                elif event == "policy_wake":
                    self.admit_requested = True
                elif event == "reference_wake":
                    self.reference_wakes.discard(value)
                    if value[0] in self.waiting:
                        self.admit_requested = True
                elif event != "ski":
                    raise AssertionError(event)
            if len(self.ends) == len(self.tasks):
                break
            if self.gpu_until <= self.now:
                policy_start = perf_counter()
                self.schedule()
                self.ski()
                self.scheduler_cpu_s += perf_counter() - policy_start
                self.forward()
            self.cpu_ns += (perf_counter() - entered) * 1e9
            if not self.events:
                if hasattr(self, "debug_deadlock"):
                    self.debug_deadlock()
                raise RuntimeError(f"Replay deadlock at {self.now}, waiting {len(self.waiting)}")
            self.now = max(self.now, self.events[0][0])
        self.check()
        return self.result(perf_counter() - started)

    def result(self, runtime):
        makespan = max(self.ends.values())
        slots = [self.ends[k] - self.starts[k] for k in self.ends]
        common = list(self.ends.values())
        ttft = [a["first_s"] - a["arrive_s"] for a in self.rows if a["first_s"] is not None]
        post_first = [(a["done_s"] - a["first_s"], a["output"] - 1)
                      for a in self.rows if a["output"] > 1]
        inp = sum(a["input"] for a in self.rows)
        out = sum(a["output"] for a in self.rows)
        local = self.stats["prefill_compute"]
        assert local + self.stats["hbm_hits"] + self.stats["dram_hits"] == inp
        metrics = {
            "makespan_s": makespan,
            "slot_jct_p50_s": percentile(slots, .5), "slot_jct_mean_s": mean(slots),
            "common_jct_p50_s": percentile(common, .5), "common_jct_mean_s": mean(common),
            **{f"ttft_p{p}_s": percentile(ttft, p/100) for p in (50, 90, 95, 99)},
            "tpot_mean_ms": 1e3 * mean(t / n for t, n in post_first) if post_first else None,
            "itl_mean_ms": 1e3 * sum(t for t, _ in post_first) / sum(n for _, n in post_first)
            if post_first else None,
            "output_tok_s": out / makespan, "total_tok_s": (inp + out) / makespan,
            "hbm_hit_pct": 100 * self.stats["hbm_hits"] / inp,
            "dram_hit_pct": 100 * self.stats["dram_hits"] / inp,
            "local_compute_mtok": local / 1e6, "total_compute_mtok": (local + out) / 1e6,
            "estimated_recompute_mtok": self.stats["recompute"] / 1e6,
            "h2d_gb": self.stats["h2d_units"] * self.roof.bytes_per_unit / 1e9,
            "d2h_gb": self.stats["d2h_units"] * self.roof.bytes_per_unit / 1e9,
            "preemptions": self.stats["preemptions"],
            "h2d_service_s": sum(end - start for d, start, end, _, _ in self.dma_log if d == "h2d"),
            "d2h_service_s": sum(end - start for d, start, end, _, _ in self.dma_log if d == "d2h"),
            "scheduler_cpu_ms_event": 1e3 * self.scheduler_cpu_s / max(1, self.stats["events"]),
            "scheduler_cpu_pct_sim_wall": 100 * self.scheduler_cpu_s / makespan,
            "scheduler_cpu_pct_replay_wall": 100 * self.scheduler_cpu_s / runtime,
            "event_loop_cpu_ms_event": self.cpu_ns / max(1, self.stats["events"]) / 1e6,
            "future_oracle_reads": 0,
            "gpu_busy_s": self.gpu_busy, "cpu_runtime_s": runtime,
        }
        tasks = [{"task": k, "session": self.tasks[k].session, "slot": self.task_slots[k],
                  "start_s": self.starts[k], "finish_s": self.ends[k]} for k in self.tasks]
        return dict(metrics=metrics, counters=dict(self.stats), requests=self.rows, tasks=tasks,
                    dma=[dict(direction=d, start_s=s, finish_s=e, units=n, kind=k)
                         for d, s, e, n, k in self.dma_log])
