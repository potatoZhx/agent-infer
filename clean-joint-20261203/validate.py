"""Focused invariant checks and raw replay verification."""
from dataclasses import replace
from pathlib import Path
from unittest import TestCase, main

from clean_joint_core import CleanJoint, EmpiricalHazard, FULL, GEMMA, QWEN, RecoverableState
from run_experiments import AGENT, HERE, SNAP, SWE, assert_cpu
from sim_engine import ARMS, Node, Replay, Roofline, Task, Trace, load_plan, read_json


def node(key, *, gap=0., prompt=1024, parent=None, output=10):
    return Node(key, key, "lead", "request", parent, parent, gap, 0., prompt,
                output, "append" if parent else "independent")


class Capture(Replay):
    """Capture only observed admissions before an observation horizon."""
    def __init__(self, *args):
        super().__init__(*args)
        self.admissions = []

    def schedule(self):
        previous = {a.node.uuid for a in self.active}
        super().schedule()
        self.admissions += [(self.now, a.node.uuid, a.h_hit, a.r_hit)
                            for a in self.active if a.node.uuid not in previous]


class CoreChecks(TestCase):
    def test_exact_peer_precedes_unique_and_suffix_remains_contiguous(self):
        policy = CleanJoint(FULL, 1e-4, 1e-8, 2e-6)
        exact = RecoverableState("exact", 1024, 1024)
        unique = RecoverableState("unique", 0, 800)
        pinned = RecoverableState("pinned", 2048, 2048, pinned=True)
        self.assertEqual(policy.dram_order([unique, pinned, exact], 0)[0], (exact, 1024))
        cuts = policy.hbm_victims([exact, pinned], 130, set(), 0)
        self.assertEqual(len(cuts), 1)
        self.assertEqual(cuts[0].key, "exact")
        self.assertEqual(cuts[0].end % 16, 0)
        self.assertGreaterEqual(cuts[0].freed, 130)
        self.assertIsNone(policy.hbm_victims([exact, pinned], 1025, set(), 0))
        self.assertGreater(policy.marginal(11000, 12000), policy.marginal(1000, 2000))

    def test_heterogeneous_anchors(self):
        state = RecoverableState("recurrent", 8192, 8192, 4096)
        self.assertEqual(state.recovery(QWEN, 8192), (8192, 8192))
        self.assertEqual(state.recovery(QWEN, 8191), (0, 4096))
        self.assertEqual(replace(state, r=0, h=0).recovery(QWEN, 8192), (0, 4096))
        self.assertEqual(replace(state, r=0, h=0, older=0).recovery(QWEN, 8192), (0, 0))
        self.assertEqual(GEMMA.units(600), 600)
        self.assertLess(GEMMA.units(12000), FULL.units(12000))
        self.assertEqual(QWEN.units(16384) - QWEN.units(8192), 2048)

    def test_hazard_counts_only_observed_returns_and_censored_intervals(self):
        hazard = EmpiricalHazard()
        baseline = hazard.rate(.1)
        hazard.begin("a", 0.)
        self.assertEqual(hazard.rate(.1), baseline)
        hazard.end("a", .1, True)
        self.assertEqual(sum(hazard.returns), 1)
        hazard.begin("b", 2.)
        hazard.end("b", 3., False)
        self.assertEqual(sum(hazard.returns), 1)
        self.assertAlmostEqual(sum(hazard.exposure), 1.1)

    def test_future_changes_do_not_change_earlier_policy_decisions(self):
        short = Task("a", "a", (node("a0"), node("a1", parent="a0", gap=10.)))
        other = Task("b", "b", (node("b0", prompt=1400), node("b1", parent="b0", gap=12.)))
        changed = replace(short, nodes=(short.nodes[0], replace(short.nodes[1], prompt=1900, gap=40.),
                                        node("a2", parent="a1", gap=100., prompt=1200)))
        for arm in ("vanilla_vllm", "mori_safe_relief", "factor_req_only",
                    "factor_kv_only", "clean_joint_a", "clean_joint_b"):
            def prefix(task):
                trace = Trace("test", 2, (task, other), "test")
                sim = Capture(trace, ARMS[arm], FULL, 1500, 4000, Roofline(), 1)
                result = sim.run()
                self.assertEqual(result["metrics"]["future_oracle_reads"], 0)
                return [x for x in sim.admissions if x[0] < 5.]
            with self.subTest(arm=arm):
                self.assertEqual(prefix(short), prefix(changed))
                self.assertEqual(len(prefix(short)), 2)

    def test_low_pressure_uses_fifo_without_joint_paths(self):
        trace = Trace("test", 2, (Task("a", "a", (node("a0"), node("a1", parent="a0", gap=1.))),
                                 Task("b", "b", (node("b0"),))), "test")
        def run(arm):
            return Replay(trace, ARMS[arm], FULL, 20000, 20000, Roofline(), 1).run()
        vanilla, clean = run("vanilla_vllm"), run("clean_joint_a")
        self.assertEqual(vanilla["requests"], clean["requests"])
        self.assertEqual(clean["counters"].get("joint_decisions", 0), 0)
        self.assertEqual(clean["counters"].get("ski_backups", 0), 0)


class MatrixChecks(TestCase):
    def test_raw_files_agree_with_dependencies_capacity_dma_and_metrics(self):
        index = read_json(HERE / "matrix_index.json")
        self.assertEqual(len(index["runs"]), 43)
        swe = load_plan(SWE / "replay/replay-plan.json", 16, "swe")
        agent = load_plan(SNAP / "replay-plan.json", 32, "agentx",
                          SNAP / "replay-ir/requests.jsonl", AGENT)
        self.assertEqual((len(swe.tasks), sum(len(t.nodes) for t in swe.tasks)), (32, 2435))
        self.assertEqual((len(agent.tasks), sum(len(t.nodes) for t in agent.tasks)), (64, 2151))
        runs = list(index["runs"].values())
        path = HERE / "quantum_sensitivity.json"
        if path.exists():
            runs.extend(read_json(path).values())
        for entry in runs:
            with self.subTest(file=entry["file"]):
                data = read_json(HERE / Path(entry["file"]).name)
                self.assertEqual(data["metrics"], entry["metrics"])
                meters, config, counters = data["metrics"], data["config"], data["counters"]
                trace = swe if config["trace"] == "swe" else agent
                self.assertEqual(config["fingerprint"], trace.fingerprint)
                self.assertEqual(meters["future_oracle_reads"], 0)
                self.assertLessEqual(counters["hbm_peak_units"], config["hbm"])
                self.assertLessEqual(counters["dram_peak_units"], config["dram"])
                slots = {t["task"]: t for t in data["tasks"]}
                requests = {r["request"]: r for r in data["requests"]}
                self.assertEqual(len(requests), sum(len(task.nodes) for task in trace.tasks))
                for task in trace.tasks:
                    slot = slots[task.key]
                    done = {n.key: requests[n.uuid]["done_s"] for n in task.nodes}
                    self.assertAlmostEqual(slot["finish_s"], max(done.values()))
                    for n in task.nodes:
                        row = requests[n.uuid]
                        anchor = done[n.send_after] if n.send_after else slot["start_s"]
                        release = max(anchor + n.gap, done.get(n.context_after, 0.))
                        self.assertAlmostEqual(row["arrive_s"], release, places=6)
                        self.assertGreaterEqual(row["first_s"], release - 1e-7)
                        self.assertGreaterEqual(row["done_s"], row["first_s"])
                        self.assertEqual((row["input"], row["output"]), (n.prompt, n.output))
                        self.assertLess(row["hbm_hit"] + row["dram_hit"], row["input"])
                for slot in range(trace.slots):
                    ordered = [t for t in data["tasks"] if t["slot"] == slot]
                    self.assertEqual(ordered[0]["start_s"], 0.)
                    for left, right in zip(ordered, ordered[1:]):
                        self.assertAlmostEqual(left["finish_s"], right["start_s"])
                for direction in ("h2d", "d2h"):
                    transfers = [t for t in data["dma"] if t["direction"] == direction]
                    for left, right in zip(transfers, transfers[1:]):
                        self.assertLessEqual(left["finish_s"], right["start_s"])
                    self.assertAlmostEqual(meters[direction + "_gb"], sum(
                        t["units"] * config["roof"]["bytes_per_unit"] / 1e9 for t in transfers))
                self.assertAlmostEqual(meters["makespan_s"], max(t["finish_s"] for t in slots.values()))


if __name__ == "__main__":
    assert_cpu()
    main(verbosity=2)
