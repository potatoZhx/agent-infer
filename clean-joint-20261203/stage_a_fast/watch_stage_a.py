#!/usr/bin/env python3
"""Event-driven anomaly watchdog for GPU 0 (SWE) and GPU 1 (AgentX64) clean_joint runs.
Exits non-zero immediately with diagnostic details ONLY on anomaly; exits 0 when both complete.
"""
import os, re, signal, sys, time
from pathlib import Path

RUNS = {
    "swe_gpu0": Path("/data/zx/agent-kvc/results/clean-joint-20261203/stage_a_fast/gpu_ab_20261204T064045Z_3900894/pair-01/swe/clean_joint"),
    "ax64_gpu1": Path("/data/zx/agent-kvc/results/clean-joint-20261203/stage_a_fast/gpu_ab_20261204T064626Z_3946499/pair-01/agentx64/clean_joint"),
}

zero_run_streak = {k: 0 for k in RUNS}
low_hit_streak = {k: 0 for k in RUNS}
done = set()

while len(done) < len(RUNS):
    for name, d in RUNS.items():
        if name in done:
            continue
        cell = d / "cell.json"
        if cell.exists():
            done.add(name)
            continue
        if (d / "watchdog_abort.txt").exists():
            print(f"[ALERT] {name}: watchdog_abort.txt triggered!", flush=True)
            sys.exit(2)
        clog = d / "client.log"
        if clog.exists():
            txt = clog.read_text(errors="ignore")
            for bad in ("_DependencyFailed", "ReadTimeout", "ConnectTimeout", "Traceback", "ValidationError"):
                if bad in txt:
                    print(f"[ALERT] {name}: client.log hit {bad}!\n" + txt[-1000:], flush=True)
                    sys.exit(2)
        elog = d / "engine.log"
        if elog.exists():
            lines = [l for l in elog.read_text(errors="ignore").splitlines() if "Avg prompt throughput" in l]
            if len(lines) >= 30:  # >= 5 min of traffic
                last = lines[-1]
                m_run = re.search(r"Running:\s*(\d+)\s*reqs,\s*Waiting:\s*(\d+)\s*reqs", last)
                m_hit = re.search(r"Prefix cache hit rate:\s*([\d.]+)%,\s*External prefix cache hit rate:\s*([\d.]+)%", last)
                if m_run and int(m_run.group(1)) == 0 and int(m_run.group(2)) > 0:
                    zero_run_streak[name] += 1
                    if zero_run_streak[name] >= 3:
                        print(f"[ALERT] {name}: Running=0 with Waiting>0 for 3 consecutive checks!\n{last}", flush=True)
                        sys.exit(3)
                else:
                    zero_run_streak[name] = 0
                if m_hit:
                    total_hit = float(m_hit.group(1)) + float(m_hit.group(2))
                    if total_hit < 20.0:
                        low_hit_streak[name] += 1
                        if low_hit_streak[name] >= 3:
                            print(f"[ALERT] {name}: Combined prefix hit < 20% ({total_hit:.1f}%) for 3 checks!\n{last}", flush=True)
                            sys.exit(4)
                    else:
                        low_hit_streak[name] = 0
    time.sleep(60)

print("[OK] Both GPU 0 (SWE) and GPU 1 (AgentX64) completed cleanly.", flush=True)
