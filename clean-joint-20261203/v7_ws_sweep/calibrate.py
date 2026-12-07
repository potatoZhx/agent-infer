"""Fit one timing scale to Round 5 relief, then check V6 without fitting it."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
from statistics import mean

import mori_replay as mori
import summarize as audit
import sweep as ws

SCALES = (.45, .50, .55, .60, .65, .70, .80, .90, 1.00)
WEIGHTS = {
    "makespan_s": 3, "slot_jct_mean_s": 3, "common_jct_mean_s": 1,
    "ttft_p99_s": 1, "local_compute_mtok": 2, "dram_evictions": 1,
    "hbm_hit_pct": 2, "dram_hit_pct": 1,
}


def simulate(scale, gate=None):
    roof = replace(ROOF, time_scale=scale)
    sim = (mori.MoriReplay(roof, REFS, TERMINAL) if gate is None
           else ws.StructuredReplay(gate, roof, REFS, TERMINAL))
    raw = sim.run()
    label = "mori_safe_relief_source" if gate is None else gate.name
    raw["config"] = {"arm": label, "scale": scale, "mpl": gate.mpl if gate else None}
    audit.verify(raw, ws.TRACE, REFS, TERMINAL)
    import json
    with (ws.HERE / "raw" / f"cal-{label}-{scale:.2f}.json").open("w") as stream:
        json.dump(raw, stream, separators=(",", ":"), allow_nan=False)
        stream.write("\n")
    return audit.from_raw(label, raw) | {"scale": scale}


def main():
    assert ws.os.environ.get("CUDA_VISIBLE_DEVICES") == "" and ws.os.sched_getaffinity(0) <= set(range(56, 96))
    assert ws.sys.dont_write_bytecode
    global REFS, TERMINAL, ROOF
    ws.TRACE, REFS, TERMINAL, inputs = ws.freeze()
    ROOF = ws.Roofline(**inputs["calibrated_roof"])
    target = audit.actual(ws.R5, "GPU Round 5 relief")
    candidates = {"V6", "A-0.85", "B-0.90-1.05-6-lifo", "B-0.75-0.95-10-progress",
                  "C-0.85-1.00-6-kv_per_turn-300", "MPL-10"}
    with ProcessPoolExecutor(9, mp_context=get_context("fork")) as pool:
        trials = list(pool.map(simulate, SCALES))
        for row in trials:
            row["loss"] = mean(w * (row[k] / target[k] - 1)**2 for k, w in WEIGHTS.items())
            print(row["scale"], row["loss"], *(round(row[k], 3) for k in WEIGHTS), flush=True)
        best = min(trials, key=lambda r: r["loss"])
        results = [pool.submit(simulate, best["scale"], gate) for gate in ws.matrix() if gate.name in candidates]
        holdout = [f.result() for f in results]
    ws.write("calibration_check.json", dict(weights=WEIGHTS, round5_targets=target,
                                          trials=trials, selected=best, replay=holdout))
    print(f"selected scale {best['scale']} and verified {len(holdout)} additional replay cells", flush=True)


if __name__ == "__main__":
    main()
