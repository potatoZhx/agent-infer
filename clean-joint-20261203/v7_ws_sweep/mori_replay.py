"""Run the MORI safety/relief source against the same structural device model."""
import importlib.util
import sys
from types import SimpleNamespace

import sweep as ws
from agentinfer.scheduling.domain import ProgramRef, ProgramState, ProgramStatus, ProgramTokenObservation, ProgramView
from agentinfer.scheduling.transitions import TransitionRequest
from replay_engine import replace

SOURCE = ws.ROOT / ".worktrees/joint-sched-kvc-20261201/agentinfer/scheduling"
import agentinfer.scheduling
agentinfer.scheduling.__path__.append(str(SOURCE))
for package in ("mori", "mori_safe"):
    name = f"agentinfer.scheduling.{package}"
    spec = importlib.util.spec_from_file_location(name, SOURCE / package / "__init__.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)

from agentinfer.scheduling.mori_safe.builder import build_mori_safe_strategy
from agentinfer.scheduling.mori_safe.config import MoriSafeConfig


class MoriReplay(ws.StructuredReplay):
    def __init__(self, roof, refs, terminal, quantum=16):
        super().__init__(ws.Gate("mori_safe_relief"), roof, refs, terminal, quantum=quantum)
        self.mori = build_mori_safe_strategy(MoriSafeConfig(aging_threshold_s=None))
        self.strategy = self.mori.strategy
        self.factors = self.mori.initial_factors
        self.ready_arrivals = []
        self.tick_due = 0.
        self.finish_checks = []

    def arrive(self, task, node):
        super().arrive(task, node)
        key = self.keys[node.uuid]
        self.ready_arrivals.append(key)
        self.strategy.on_request_arrived(self.factors, self.event(
            ws.Event.REQUEST_ARRIVED, key, ProgramStatus.REASONING,
            prompt_tokens=node.prompt, mori_safe_first_step_tokens=self.waiting[key][2].reservation))

    def complete(self, request):
        key = request.work.key
        self.strategy.on_request_finished(self.factors, self.event(
            ws.Event.REQUEST_FINISHED, key, ProgramStatus.ACTING,
            reported_total_tokens=request.node.prompt + request.emitted,
            prompt_tokens=request.node.prompt))
        self.finish_checks.append(key)
        super().complete(request)

    def node_done(self, task, node):
        key = self.keys[node.uuid]
        if self.terminal[key] == node.uuid:
            self.strategy.on_program_released(self.factors, self.event(ws.Event.PROGRAM_RELEASED, key))
        super().node_done(task, node)

    def snapshot(self):
        active = self.factors.global_factors.active
        reasoning = self.waiting.keys() | {a.work.key for a in self.active}
        programs = tuple(ProgramView(ref, ProgramState.ACTIVE if ref in active else ProgramState.PAUSED,
                                     ProgramStatus.REASONING if key in reasoning else ProgramStatus.ACTING,
                                     ProgramTokenObservation(self.factors.for_program(ref).tokens))
                         for key in self.states if (ref := ProgramRef(key, 0)))
        ready = tuple(ProgramRef(k, 0) for k in self.waiting)
        return ws.SchedulingSnapshot(self.now, "cpu", ws.HBM, programs, ready, total_dram_kv_tokens=ws.DRAM)

    def schedule(self):
        if not self.admit_requested:
            return
        self.admit_requested = False
        self.root_peak = max(self.root_peak, sum(self.workset.values()))
        for key in self.ready_arrivals:
            if key in self.waiting:
                self.strategy.handle_admission(self.snapshot(), self.factors, self, ProgramRef(key, 0))
        self.ready_arrivals.clear()
        for key in self.finish_checks:
            if key in self.states:
                self.strategy.handle_request_completion(self.snapshot(), self.factors, self, ProgramRef(key, 0))
        self.finish_checks.clear()
        if self.now > 10000.:
            raise RuntimeError("MORI replay exceeded 10,000 simulated seconds")
        if self.now >= self.tick_due - 1e-8:
            self.strategy.handle_scheduled_check(self.snapshot(), self.factors, self)
            self.tick_due = 5 * (int(self.now / 5) + 1)
            self.push(self.tick_due, "policy_wake", "")
        active = self.factors.global_factors.active
        for key in list(self.waiting):
            if ProgramRef(key, 0) in active:
                if self.waiting[key][2].reservation - self.states[key].h <= ws.HBM - self.h_used():
                    self.launch(key, self.now, "mori_admitted")
        if not self.active:
            self.native_return(list(self.waiting))
        self.check()

    def apply(self, request):
        if not self.apply_atomic((request,)):
            # A non-atomic legacy resume still grants the program its logical
            # placement. The native engine decides when the work fits.
            assert request.kind is ws.Move.RESUME or request.kind is ws.Move.ADMIT
            self.strategy.on_program_admitted(self.factors, self.event(ws.Event.PROGRAM_RESUMED,
                                                                        request.program.program_id))
        return SimpleNamespace(applied=True)

    def apply_atomic(self, requests: tuple[TransitionRequest, ...]):
        changes = []
        barrier = self.now
        d = self.d_used()
        for req in requests:
            key = req.program.program_id
            s = self.states[key]
            if req.kind in (ws.Move.RESUME, ws.Move.ADMIT):
                d -= s.r
            elif req.kind is ws.Move.PAUSE:
                if (len(requests) > 1 and self.backup_ready.get(key, 0) > self.now
                        or any(a.work.key == key for a in self.active)):
                    return False
                d -= s.r
                if req.placement is ws.Place.ASYNC:
                    d += s.h
        if d > ws.DRAM:
            return False
        for req in requests:
            key = req.program.program_id
            state = self.states[key]
            if req.kind is ws.Move.PAUSE:
                warm = state.h if req.placement is ws.Place.ASYNC else 0
                if state.r:
                    self.stats["dram_evictions"] += 1
                    self.eviction(key, state.r, req.reason)
                if warm:
                    barrier = max(barrier, self.writeback(key, warm, "mori_demotion"))
                self.stats["hbm_victims"] += bool(state.h)
                self.states[key] = replace(state, h=0, r=warm)
                self.strategy.on_program_paused(self.factors, self.event(
                    ws.Event.PROGRAM_PAUSED, key, placement=req.placement.value))
            elif req.kind in (ws.Move.RESUME, ws.Move.ADMIT):
                self.strategy.on_program_admitted(self.factors, self.event(ws.Event.PROGRAM_RESUMED, key))
                changes.append(key)
            else:
                assert req.kind in (ws.Move.QUEUE, ws.Move.MARK_FOR_PAUSE, ws.Move.CLEAR_PAUSE_MARK)
        for key in changes:
            if self.waiting[key][2].reservation - self.states[key].h <= ws.HBM - self.h_used():
                self.launch(key, barrier, "mori_resume")
        return True


def main():
    assert ws.os.environ.get("CUDA_VISIBLE_DEVICES") == "" and ws.os.sched_getaffinity(0) <= set(range(56,96))
    assert sys.dont_write_bytecode
    ws.TRACE, refs, terminal, inputs = ws.freeze()
    for quantum in (16, 1):
        mode = f"q{quantum}"
        sim = MoriReplay(ws.Roofline(**inputs["calibrated_roof"]), refs, terminal, quantum)
        data = sim.run()
        data["config"] = {"arm": "mori_safe_relief_source", "fixed_output_reserve": 4096, "hbm": ws.HBM,
                          "dram": ws.DRAM, "quantum": quantum, "policy_source": str(SOURCE.relative_to(ws.ROOT))}
        import json
        with (ws.HERE / "raw" / f"mori_safe_relief_source-{mode}.json").open("w") as f:
            json.dump(data, f, separators=(",", ":"), allow_nan=False)
            f.write("\n")
        print(mode, data["metrics"], data["counters"], flush=True)


if __name__ == "__main__":
    main()
