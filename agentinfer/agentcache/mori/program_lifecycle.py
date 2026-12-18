# SPDX-License-Identifier: Apache-2.0
"""One owner-thread registry for native requests, children and tool spells."""

from __future__ import annotations

from bisect import bisect_left
from collections import deque
from dataclasses import dataclass, field
from itertools import count
from time import monotonic

from vllm.v1.request import RequestStatus

from agentinfer.agentcache.mori.admission import InvalidMoriAdmission
from agentinfer.agentcache.mori.ipc import (
    ATTEMPT_ARG,
    CHILD_COUNT_ARG,
    CONTEXT_CHARS_ARG,
    PREFIX_ARG,
    PREPARATION_NS_ARG,
    PROGRAM_ARG,
)
from agentinfer.agentcache.mori.joint_v3 import JointV3
from agentinfer.scheduling.domain import ProgramRef


@dataclass(slots=True)
class Program:
    ref: ProgramRef
    acting_since: float | None = None
    last_restored_at: float | None = None
    turns: int = 0
    running: set = field(default_factory=set)
    active: set = field(default_factory=set)


@dataclass(slots=True)
class Attempt:
    ref: ProgramRef
    expected: int
    metadata: tuple
    children: set = field(default_factory=set)
    progress: int = 0


@dataclass(slots=True)
class Child:
    request: object
    ref: ProgramRef | None
    attempt: str | None
    queued_since: float
    seq: int
    initial: tuple
    before: tuple | None = None
    restored: bool = False
    admitted: bool = False


class ProgramLifecycle:
    uses_periodic_timer = False

    def __init__(self, scheduler, backend_id="vllm-local"):
        self.owner = scheduler
        self.tree = scheduler.tree_cache
        self.backend_id = backend_id
        self.policy = JointV3(scheduler.connector.slot_bytes)
        self.tree.placement.current_ref = self.current_ref
        if self.tree.hybrid is not None:
            self.tree.hybrid.joint = self.policy
            scheduler.kv_cache_manager.enable_resident_tracking()
        self.programs = {}
        self.attempts = {}
        self.children = {}
        self.closed = {}
        self._generation = count()
        self._sequence = count()
        self._aborted = []
        self.history = deque(maxlen=4096)

    def current_ref(self, pid):
        prog = self.programs.get(pid)
        return prog.ref if prog else None

    def program(self, ref):
        prog = self.programs.get(ref.program_id) if ref else None
        return prog if prog and prog.ref == ref else None

    def _close(self, attempt):
        self.attempts.pop(attempt, None)
        self.closed[attempt] = None
        if len(self.closed) > 8192:
            del self.closed[next(iter(self.closed))]

    def _resolve(self, request):
        params = request.sampling_params
        extra = (params.extra_args or {}) if params else {}
        if ATTEMPT_ARG not in extra:
            return None, None
        attempt, pid = extra[ATTEMPT_ARG], extra.get(PROGRAM_ARG)
        n = extra.get(CHILD_COUNT_ARG) or 1
        context, prefix, prep = extra.get(CONTEXT_CHARS_ARG), extra.get(PREFIX_ARG), extra.get(PREPARATION_NS_ARG)
        metadata = context, prefix, prep, extra.get(CHILD_COUNT_ARG)
        group = self.attempts.get(attempt) if isinstance(attempt, str) else None
        if (
            not isinstance(attempt, str)
            or not attempt
            or attempt in self.closed
            or not isinstance(pid, str)
            or not pid
            or type(context) is not int
            or context < 0
            or not isinstance(prefix, str)
            or not prefix
            or (prep is not None and (type(prep) is not int or not 0 <= prep < 1 << 63))
            or (
                extra.get(CHILD_COUNT_ARG) is not None
                and (type(extra[CHILD_COUNT_ARG]) is not int or extra[CHILD_COUNT_ARG] < 1)
            )
            or (
                group
                and (
                    group.ref != self.current_ref(pid)
                    or group.metadata != metadata
                    or group.expected != n
                    or len(group.children) >= n
                    or request.request_id in group.children
                )
            )
        ):
            raise InvalidMoriAdmission("Invalid or duplicate MORI child")
        if pid not in self.programs:
            self.programs[pid] = Program(ProgramRef(pid, next(self._generation)))
        prog = self.programs[pid]
        if group is None:
            group = self.attempts[attempt] = Attempt(prog.ref, n, metadata)
        group.children.add(request.request_id)
        return prog, attempt

    def on_request_add(self, request, queued_at):
        rid = request.request_id
        if rid in self.children or rid in self.owner.requests:
            raise InvalidMoriAdmission("Duplicate native request")
        prog, attempt = self._resolve(request)
        ref = prog.ref if prog else None
        request._mori_program_ref = ref
        request._mori_queued_at = queued_at
        if prog:
            self.tree.placement.register(ref)
        hybrid = self.tree.hybrid
        initial = (0, 0)
        if hybrid is not None:
            prefix = hybrid.lookup(request)
            initial = prefix.L, prefix.T
            if prog:
                hybrid.register_waiting(request, prefix)
        self.children[rid] = Child(request, ref, attempt, queued_at, next(self._sequence), initial)
        if prog:
            prog.active.add(rid)
            if prog.acting_since is not None:
                self.policy.survival.observe(ref, queued_at - prog.acting_since, returned=True)
                prog.acting_since = None
        # Count new context relative to previous observed hashes, independent of placement.
        stride = hybrid.stride if hybrid else 1
        hashes = tuple(request.block_hashes[stride - 1 :: stride])
        old = self.policy.prefixes.get(ref, ())
        common = bisect_left(range(min(len(old), len(hashes))), True, key=lambda i: old[i] != hashes[i])
        if ref:
            self.policy.prefixes[ref] = hashes
        self.policy.physical.new_pages += len(hashes) - common
        self.policy.physical.context_pages += len(hashes) - common

    def on_restore(self, request, now, *, success):
        child = self.children.get(request.request_id)
        if child is None or child.request is not request:
            return
        if self.tree.hybrid:
            self.tree.hybrid.admission_miss = None
        if not success:
            child.before = None
            child.restored = False
            return
        child.restored = True
        if prog := self.program(child.ref):
            prog.last_restored_at = now

    def on_first_step(self, request, now, *, external):
        rid = request.request_id
        child = self.children.get(rid)
        if child is None:
            return
        if self.tree.hybrid:
            self.tree.hybrid.admission_miss = None
            self.tree.hybrid.drop_waiting(rid)
        if prog := self.program(child.ref):
            prog.running.add(rid)
            if external and not child.restored:
                prog.last_restored_at = now
        if child.admitted:
            return
        child.admitted = True
        before = child.before or (request.num_computed_tokens,) * 2
        committed = (min(before[0], request.num_computed_tokens), request.num_computed_tokens)
        self.history.append((rid, child.initial, before, committed))
        l0, t0 = child.initial
        l1, t1 = before
        counters = self.policy.counters
        counters["queued_shrink"] += t0 > t1
        counters["hbm_demotion"] += l0 > l1 and t0 == t1
        counters["orig_cold"] += t0 == 0
        counters["admitted"] += 1

    def _remove(self, rid):
        if self.tree.hybrid:
            self.tree.hybrid.admission_miss = None
            self.tree.hybrid.drop_waiting(rid)
        self.policy.outputs.discard(rid)
        self.policy.last_token.pop(rid, None)
        self.policy.chunk_wait.pop(rid, None)
        child = self.children.pop(rid, None)
        if child and (prog := self.program(child.ref)):
            prog.active.discard(rid)
            prog.running.discard(rid)
            return prog
        return None

    def on_step_completed(self, scheduler_output, model_runner_output, now):
        policy = self.policy
        policy.completed(scheduler_output, now)
        for rid in model_runner_output.req_ids:
            child = self.children.get(rid)
            if child is None:
                continue
            req = child.request
            n = req.num_output_tokens
            if not req.is_finished():
                if n:
                    policy.outputs.update(rid, n)
                    policy.last_token[rid] = now
                continue
            prog = self._remove(rid)
            if req.status not in (RequestStatus.FINISHED_STOPPED, RequestStatus.FINISHED_LENGTH_CAPPED):
                continue
            policy.outputs.update(rid, n, completed=True)
            added = req.num_tokens // self.tree.page_size - req.num_prompt_tokens // self.tree.page_size
            policy.physical.new_pages += added
            policy.physical.context_pages += added
            if prog:
                stride = self.tree.hybrid.stride if self.tree.hybrid else 1
                policy.prefixes[child.ref] = tuple(req.block_hashes[stride - 1 :: stride])
                if not prog.active:
                    prog.turns += 1
                    policy.survival.open[child.ref] = prog.acting_since = now

    def on_request_abort(self, request_ids):
        for rid in request_ids:
            child = self.children.get(rid)
            self._remove(rid)
            if (
                child
                and (group := self.attempts.get(child.attempt))
                and not any(r in self.children for r in group.children)
                and len(group.children) == group.expected
            ):
                self._close(child.attempt)

    def progress(self, attempt, delta):
        if delta <= 0:
            raise ValueError("MORI progress must be positive")
        if group := self.attempts.get(attempt):
            group.progress += delta

    def finish(self, attempt, total, prompt, cached):
        # HTTP delivery can lag EngineCore completion by several turns.
        self._close(attempt)

    def cancel(self, attempt):
        group = self.attempts.get(attempt)
        self._close(attempt)
        if group:
            requests = [
                c.request
                for rid in group.children
                if (c := self.children.get(rid)) and c.attempt == attempt and c.ref == group.ref
            ]
            if requests:
                self.owner.finish_requests([r.request_id for r in requests], RequestStatus.FINISHED_ABORTED)
                self._aborted.extend(requests)

    def take_aborted_requests(self):
        requests, self._aborted = self._aborted, []
        return requests

    def on_program_release(self, program_id):
        prog = self.programs.pop(program_id, None)
        if not prog:
            return False
        ref = prog.ref
        if prog.acting_since is not None:
            self.policy.survival.observe(ref, monotonic() - prog.acting_since, returned=False)
        for attempt, group in list(self.attempts.items()):
            if group.ref == ref:
                self._close(attempt)
        self.policy.survival.means.pop(ref, None)
        self.policy.prefixes.pop(ref, None)
        self.tree.placement.release(ref)
        if self.tree.hybrid:
            self.tree.hybrid.admission_miss = None
            self.tree.hybrid.forget_program(ref)
        return True

    release = on_program_release

    def diagnostics_programs(self):
        return {
            pid: "running"
            if p.running
            else "queued"
            if p.active
            else "acting"
            if p.acting_since is not None
            else "idle"
            for pid, p in self.programs.items()
        }

    def diagnostics_metrics(self):
        page = self.tree.page_size
        config = {
            "total_tokens_capacity": (self.tree.device.pool.num_gpu_blocks - 1) * page,
            "cpu_total_tokens_capacity": (self.tree.host.pool.num_gpu_blocks - 1) * page,
        }
        return {"backends": {self.backend_id: {"cache_config": config}}}

    def diagnostics_cache(self):
        from agentinfer.agentcache.mori.program_cache import cache_snapshot

        return cache_snapshot(self.tree)

    def diagnostics_policy(self):
        return {
            "enabled": True,
            "stage_b": "v3",
            **self.policy.report(getattr(self.tree.cache_controller, "hybrid_completed_d2h_blocks", 0)),
            "prefix_history": list(self.history),
        }
