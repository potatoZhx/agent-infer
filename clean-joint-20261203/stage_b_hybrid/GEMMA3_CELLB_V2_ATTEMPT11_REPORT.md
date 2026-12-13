# CleanJoint Stage B v2.3.4 · Gemma 3 Cell B Attempt 11

**Phase A STOP.** Physical GPU 7 completed 1,402 responses and 40 programs with 49,151 usable GPU slots. Replay makespan was 3,044.56 s and replay NVML mean SM was 76.73%. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/events.jsonl:1-4400` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/physical.tsv:90-1610`

**Phase B gated off.** `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11.verdict.log:1-15`

## Run contract and terminal checks

Worktree revision `ee113fca118ec0f7b9c251d0c98ca6f267d89202`. Probe and attempt preflights and launch receipts record the physical GPU. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-13.preflight.log:1-11` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11.preflight.log:1-7` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/contract.json:1-20`

```bash
/usr/bin/gpu run -G 7 -t 20m -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe_gemma3_v2.py 13
/usr/bin/gpu run -G 7 -t 2h -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/run_stage_b_v2.py gemma3-40x20-cellB clean_joint 11
```

`/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-13.launch.log:1-16` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11.launch.log:1-30`

| Gate | Verdict | Observed | Evidence |
| --- | --- | --- | --- |
| Probe 13 parity | PASS | PASS | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-13.parity-audit.log:1-10` |
| Request count | PASS | 1,402 / 1,402 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/events.jsonl:1-4400` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/summary.json:1-24` |
| Completed programs | PASS | 40 / 40 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/events.jsonl:1-4400` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/summary.json:1-24` |
| Usable GPU slots | PASS | 49,151 / 49,151 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/ready.metrics:567-567` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/summary.json:1-24` |
| Replay trace and releases | PASS | 1,402 sends, 92 releases | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/events.jsonl:1-4400` |
| Zero errors | PASS | 0 trace, 0 process log, 0 guard, 0 runner monitor | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/events.jsonl:1-4400` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11.checkpoints.jsonl:1-648` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/engine.log:1-2438` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/client.log:1-1` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/observer.log:1-6` |
| Guard coverage | PASS | 647 ownership polls, max 5.000 s between polls | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11.checkpoints.jsonl:1-648` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/physical.tsv:90-1610` |
| Zero stalls at 180 s | PASS | 0 detected | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11.checkpoints.jsonl:1-648` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/events.jsonl:1-4400` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/physical.tsv:90-1610` |
| Zero foreign or unresolved GPU PIDs | PASS | 0 foreign, 0 unresolved | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11.checkpoints.jsonl:1-648` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/health.jsonl:1-53` |
| Clean GPU release and exits | PASS | compute [], graphics [], scheduler exit 0, children {"client": 0, "observer": -2, "engine": 0} | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11.terminal-audit.log:1-9` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/process-exits.json:1-5` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11.launch.log:1-30` |
| Revision and physical GPU | PASS | GPU 7, worktree ee113fca118ec0f7b9c251d0c98ca6f267d89202 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11.preflight.log:1-7` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/contract.json:1-20` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11.terminal-audit.log:1-9` |
| Makespan ≤3,000.0 s | FAIL | 3,044.56 s | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/summary.json:1-24` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/events.jsonl:1-4400` |
| Replay NVML mean SM ≥85.0% | FAIL | 76.73% | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/physical.tsv:90-1610` |

The five-second guard recorded 647 ownership polls. The longest interval with requests in flight and no first token or response was 37.297 s. The longest replay trace gap was 120.847 s. The longest observed consecutive 0% SM span was 120.097 s. The maximum replay NVML interval was 2.110 s. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11.checkpoints.jsonl:1-648` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/stage_b_v234_guard.py:1-271` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/physical.tsv:90-1610`

The log audit classified Triton-bundler warning tracebacks and the observer's final SIGINT KeyboardInterrupt as expected diagnostics. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/engine.log:53-53` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/engine.log:60-60` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/engine.log:67-67` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/engine.log:74-74` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/engine.log:81-81` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/observer.log:1-6` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/process-exits.json:1-5`

The terminal scrape counted 64,776,256 HBM hits and 27,860,240 external hits over 103,498,962 prefix-query tokens. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/terminal.metrics:41-128`

## Replay comparison

HBM and external hit rates share the prefix-query token denominator. H2D counts completed restore blocks. Mean SM uses physical NVML observations inside the replay window. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/run_stage_b_v2.py:35-57` `/data/zx/agent-kvc/results/qwen38-agentx64-mori-20261201/observe.py:19-33`

| Arm | Makespan (s) | Mean replay JCT (s) | HBM / external / total hit (%) | H2D blocks | Preemptions | Mean SM (%) | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CleanJoint Att11 | 3,044.56 | 1,175.10 | 62.59 / 26.92 / 89.50 | 1,474,143 | 10 | 76.73 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/events.jsonl:1-4400` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/terminal.metrics:41-128` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/physical.tsv:90-1610` |
| CleanJoint Att05 | 2,939.05 | 1,162.92 | 50.86 / 32.10 / 82.96 | 1,647,026 | 1 | 91.19 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-05/events.jsonl:1-4400` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-05/terminal.metrics:41-128` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-05/physical.tsv:85-1553` |
| MORI 11 | 3,005.33 | 1,191.85 | 58.38 / 26.12 / 84.50 | 1,129,791 | 0 | 92.93 | `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/events.jsonl:1-4400` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/terminal.metrics:41-128` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/physical.tsv:91-1586` |
| Vanilla | 3,038.60 | 1,191.28 | 11.51 / 66.12 / 77.63 | 4,607,136 | 15 | 95.94 | `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/events.jsonl:1-4308` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/terminal.metrics:41-128` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/physical.tsv:108-1612` |
| PT | 3,114.32 | 1,238.78 | 25.73 / 53.99 / 79.72 | 3,734,411 | 1 | 93.71 | `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/events.jsonl:1-4308` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/terminal.metrics:41-128` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/physical.tsv:90-1627` |
| CleanJoint Att09 | 5,252.37 | 2,187.00 | 42.57 / 20.61 / 63.18 | 1,087,388 | 39 | 69.54 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09/events.jsonl:1-4400` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09/terminal.metrics:41-128` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09/physical.tsv:91-2707` |
| CleanJoint Att10 | 6,970.51 | 2,965.22 | 55.26 / 20.23 / 75.48 | 1,112,856 | 17 | 43.39 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10/events.jsonl:1-4400` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10/terminal.metrics:41-128` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10/physical.tsv:88-3554` |

TTFT P95 uses exclusive interpolation. TPOT uses (response latency − TTFT) / (output tokens − 1) for multi-token responses and inclusive interpolation for P95. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/run_stage_b_v2.py:84-115` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/GEMMA3_CELLB_V2_ATTEMPT05_REPORT.md:62-73`

| Arm | TTFT P50 / P95 / max (s) | TPOT P50 / P95 (ms) | Evidence |
| --- | --- | --- | --- |
| CleanJoint Att11 | 0.62 / 81.03 / 182.42 | 28.981 / 70.987 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/events.jsonl:1-4400` |
| CleanJoint Att05 | 0.62 / 81.63 / 102.95 | 26.129 / 62.860 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-05/events.jsonl:1-4400` |
| MORI 11 | 0.43 / 38.08 / 1,141.46 | 22.551 / 64.174 | `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/events.jsonl:1-4400` |
| Vanilla | 8.44 / 22.63 / 55.33 | 32.412 / 89.957 | `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/events.jsonl:1-4308` |
| PT | 0.56 / 60.01 / 315.45 | 23.817 / 73.063 | `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/events.jsonl:1-4308` |
| CleanJoint Att09 | 5.34 / 104.18 / 330.37 | 54.085 / 186.554 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09/events.jsonl:1-4400` |
| CleanJoint Att10 | 3.91 / 176.43 / 589.20 | 71.121 / 268.784 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10/events.jsonl:1-4400` |

Throughputs are arithmetic means over engine log samples whose logged timestamp falls in the replay window. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/stage_b_v234_replay_audit.py:102-117`

| Arm | NVML samples | 0% / 1–89% / ≥90% SM | Peak MiB | Engine samples | Prompt tokens/s | Generation tokens/s | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CleanJoint Att11 | 1,521 | 172 / 372 / 977 | 76,236.62 | 294 | 3,688.65 | 198.38 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/physical.tsv:90-1610` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/engine.log:216-2408` |
| CleanJoint Att05 | 1,469 | 60 / 174 / 1,235 | 76,215.06 | 291 | 6,054.09 | 200.48 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-05/physical.tsv:85-1553` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-05/engine.log:212-2394` |
| MORI 11 | 1,496 | 48 / 150 / 1,298 | 76,215.06 | 297 | 5,393.14 | 196.36 | `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/physical.tsv:91-1586` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/engine.log:217-2415` |
| Vanilla | 1,505 | 37 / 76 / 1,392 | 76,219.06 | 302 | 7,658.74 | 193.20 | `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/physical.tsv:108-1612` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/engine.log:231-2351` |
| PT | 1,538 | 71 / 81 / 1,386 | 76,449.06 | 304 | 6,897.02 | 191.84 | `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/physical.tsv:90-1627` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/engine.log:228-2504` |
| CleanJoint Att09 | 2,617 | 501 / 504 / 1,612 | 76,193.06 | 522 | 7,297.36 | 111.73 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09/physical.tsv:91-2707` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09/engine.log:213-2974` |
| CleanJoint Att10 | 3,467 | 1,316 / 989 / 1,162 | 76,212.38 | 688 | 3,684.97 | 84.79 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10/physical.tsv:88-3554` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10/engine.log:217-3392` |

| Reference | Makespan Δ (s) | Makespan Δ (%) | Evidence |
| --- | --- | --- | --- |
| CleanJoint Att05 | +105.51 | +3.59 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/events.jsonl:1-4400` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-05/events.jsonl:1-4400` |
| MORI 11 | +39.23 | +1.31 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/events.jsonl:1-4400` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/events.jsonl:1-4400` |
| Vanilla | +5.96 | +0.20 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/events.jsonl:1-4400` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/events.jsonl:1-4308` |
| PT | -69.76 | -2.24 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/events.jsonl:1-4400` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/events.jsonl:1-4308` |
| CleanJoint Att09 | -2,207.81 | -42.03 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/events.jsonl:1-4400` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09/events.jsonl:1-4400` |
| CleanJoint Att10 | -3,925.95 | -56.32 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/events.jsonl:1-4400` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10/events.jsonl:1-4400` |

## Replay input pairing

| Reference | Request IDs, prompt hashes and token targets | Cohort and plan fingerprints | Evidence |
| --- | --- | --- | --- |
| CleanJoint Att05 | PASS | PASS | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/events.jsonl:1-4400` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-05/events.jsonl:1-4400` |
| MORI 11 | PASS | PASS | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/events.jsonl:1-4400` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/events.jsonl:1-4400` |
| Vanilla | PASS | PASS | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/events.jsonl:1-4400` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/events.jsonl:1-4308` |
| PT | PASS | PASS | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/events.jsonl:1-4400` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/events.jsonl:1-4308` |
| CleanJoint Att09 | PASS | PASS | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/events.jsonl:1-4400` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09/events.jsonl:1-4400` |
| CleanJoint Att10 | PASS | PASS | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/events.jsonl:1-4400` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10/events.jsonl:1-4400` |

## Probe outcome and release follow-up

Probe 13 matched all three 32-token Vanilla continuations. CleanJoint restored 0 HBM tokens and 1,248 external tokens, totaling 1,248 hits, with 398 H2D blocks. The probe exited 0 after satisfying its internal external-hit assertion. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-13.parity-audit.log:1-10` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe_gemma3_v2.py:216-243`

The immediate and follow-up NVML queries both recorded zero compute and graphics PIDs on GPU 7. The follow-up recorded 0% SM utilization. The terminal git audit recorded the expected HEAD and an empty porcelain status. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11.terminal-audit.log:1-9` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11.post-release-gpu.log:1-2`
