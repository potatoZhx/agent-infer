# CleanJoint Stage B v2.3.5 · Gemma 3 12B Cell B Attempt 12

**Phase A STOP.** Replay validation passed. Physical GPU 7 recorded 1,402 responses, 40 completed programs, and 49,151 usable GPU slots. Replay makespan was 2,814.46 s and replay NVML mean SM was 83.91%. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12/events.jsonl:1-4400` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12/physical.tsv:85-1490`

**Phase B gated off.** `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12.verdict.log:2-2`

## Run contract and terminal checks

Requested worktree revision `58f3a326661052f775b1ddefb7c727a8bfff52ef`. The preflight receipts record the observed HEAD, worktree status, script hashes, selected physical GPU, and CST time. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-14.preflight.log:1-9` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12.preflight.log:1-9` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12/contract.json:1-20`

```bash
/usr/bin/gpu run -G 7 -t 20m -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe_gemma3_v2.py 14
/usr/bin/gpu run -G 7 -t 2h -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/run_stage_b_v2.py gemma3-40x20-cellB clean_joint 12
```

`/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-14.launch.log:1-15` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12.launch.log:1-30`

| Gate | Verdict | Observed | Evidence |
| --- | --- | --- | --- |
| Probe 14 parity | PASS | PASS | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-14.parity-audit.log:1-11` |
| Request count | PASS | 1,402 / 1,402 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12/events.jsonl:1-4400` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12/summary.json:1-24` |
| Completed programs | PASS | 40 / 40 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12/events.jsonl:1-4400` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12/summary.json:1-24` |
| Usable GPU slots | PASS | 49,151 / 49,151 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12/ready.metrics:567-567` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12/summary.json:1-24` |
| Replay trace and releases | PASS | 1,402 sends, 92 releases | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12/events.jsonl:1-4400` |
| Zero errors | PASS | 0 trace, 0 process log, 0 guard, 0 runner monitor | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12/events.jsonl:1-4400` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12.checkpoints.jsonl:1-600` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12/engine.log:1-2391` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12/client.log:1-1` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12/observer.log:1-6` |
| Guard coverage | PASS | 599 ownership polls, max 5.000 s between polls | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12.checkpoints.jsonl:1-600` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12/physical.tsv:85-1490` |
| Zero stalls at 180 s | PASS | 0 detected | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12.checkpoints.jsonl:1-600` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12/events.jsonl:1-4400` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12/physical.tsv:85-1490` |
| Zero foreign or unresolved GPU PIDs | PASS | 0 foreign, 0 unresolved | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12.checkpoints.jsonl:1-600` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12/health.jsonl:1-49` |
| Clean GPU release and exits | PASS | compute [], graphics [], scheduler exit 0, children {"client": 0, "observer": -2, "engine": 0} | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12.terminal-audit.log:1-9` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12/process-exits.json:1-5` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12.launch.log:1-30` |
| Revision and physical GPU | PASS | GPU 7, worktree 58f3a326661052f775b1ddefb7c727a8bfff52ef | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12.preflight.log:1-9` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12/contract.json:1-20` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12.terminal-audit.log:1-9` |
| Makespan ≤3,000.0 s | PASS | 2,814.46 s | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12/summary.json:1-24` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12/events.jsonl:1-4400` |
| Replay NVML mean SM ≥85.0% | FAIL | 83.91% | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12/physical.tsv:85-1490` |

The guard recorded 599 ownership polls. The longest gap with work in flight and no first token or response was 31.310 s. The longest replay trace gap was 60.780 s. The longest observed consecutive 0% SM span was 58.014 s. The maximum replay NVML interval was 2.068 s. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12.checkpoints.jsonl:1-600` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/stage_b_v235_guard.py:1-222` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/stage_b_v234_guard.py:85-191` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12/physical.tsv:85-1490`

Follow-up NVML release sample was clear with compute [], graphics []. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12.post-release-gpu.log:1-2`

Expected diagnostics included Triton-bundler warnings or the observer's terminal SIGINT. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12/engine.log:53-53` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12/engine.log:61-61` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12/engine.log:68-68` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12/engine.log:75-75` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12/engine.log:82-82` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12/observer.log:1-6` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12/process-exits.json:1-5`

The terminal scrape counted 66,236,160 HBM hits and 26,921,760 external hits over 103,498,962 prefix-query tokens. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12/terminal.metrics:41-128`

## Replay comparison

HBM and external hit rates share the prefix-query token denominator. H2D counts completed restore blocks. Mean SM uses physical NVML observations inside the replay window. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/run_stage_b_v2.py:35-57` `/data/zx/agent-kvc/results/qwen38-agentx64-mori-20261201/observe.py:19-33`

| Arm | Makespan (s) | Mean replay JCT (s) | HBM / external / total hit (%) | H2D blocks | Preemptions | Mean SM (%) | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CleanJoint Att12 | 2,814.46 | 1,090.47 | 64.00 / 26.01 / 90.01 | 1,386,538 | 5 | 83.91 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12/events.jsonl:1-4400` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12/terminal.metrics:41-128` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12/physical.tsv:85-1490` |
| CleanJoint Att05 | 2,939.05 | 1,162.92 | 50.86 / 32.10 / 82.96 | 1,647,026 | 1 | 91.19 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-05/events.jsonl:1-4400` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-05/terminal.metrics:41-128` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-05/physical.tsv:85-1553` |
| MORI 11 | 3,005.33 | 1,191.85 | 58.38 / 26.12 / 84.50 | 1,129,791 | 0 | 92.93 | `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/events.jsonl:1-4400` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/terminal.metrics:41-128` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/physical.tsv:91-1586` |
| Vanilla | 3,038.60 | 1,191.28 | 11.51 / 66.12 / 77.63 | 4,607,136 | 15 | 95.94 | `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/events.jsonl:1-4308` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/terminal.metrics:41-128` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/physical.tsv:108-1612` |
| PT | 3,114.32 | 1,238.78 | 25.73 / 53.99 / 79.72 | 3,734,411 | 1 | 93.71 | `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/events.jsonl:1-4308` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/terminal.metrics:41-128` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/physical.tsv:90-1627` |
| CleanJoint Att11 | 3,044.56 | 1,175.10 | 62.59 / 26.92 / 89.50 | 1,474,143 | 10 | 76.73 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/events.jsonl:1-4400` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/terminal.metrics:41-128` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/physical.tsv:90-1610` |
| CleanJoint Att10 | 6,970.51 | 2,965.22 | 55.26 / 20.23 / 75.48 | 1,112,856 | 17 | 43.39 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10/events.jsonl:1-4400` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10/terminal.metrics:41-128` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10/physical.tsv:88-3554` |
| CleanJoint Att09 | 5,252.37 | 2,187.00 | 42.57 / 20.61 / 63.18 | 1,087,388 | 39 | 69.54 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09/events.jsonl:1-4400` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09/terminal.metrics:41-128` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09/physical.tsv:91-2707` |

TTFT P95 uses exclusive interpolation. TPOT uses (response latency − TTFT) / (output tokens − 1) for multi-token responses and inclusive interpolation for P95. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/run_stage_b_v2.py:84-115` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/GEMMA3_CELLB_V2_ATTEMPT05_REPORT.md:62-73`

| Arm | TTFT P50 / P95 / max (s) | TPOT P50 / P95 (ms) | Evidence |
| --- | --- | --- | --- |
| CleanJoint Att12 | 0.54 / 55.05 / 98.89 | 26.861 / 62.491 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12/events.jsonl:1-4400` |
| CleanJoint Att05 | 0.62 / 81.63 / 102.95 | 26.129 / 62.860 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-05/events.jsonl:1-4400` |
| MORI 11 | 0.43 / 38.08 / 1,141.46 | 22.551 / 64.174 | `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/events.jsonl:1-4400` |
| Vanilla | 8.44 / 22.63 / 55.33 | 32.412 / 89.957 | `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/events.jsonl:1-4308` |
| PT | 0.56 / 60.01 / 315.45 | 23.817 / 73.063 | `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/events.jsonl:1-4308` |
| CleanJoint Att11 | 0.62 / 81.03 / 182.42 | 28.981 / 70.987 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/events.jsonl:1-4400` |
| CleanJoint Att10 | 3.91 / 176.43 / 589.20 | 71.121 / 268.784 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10/events.jsonl:1-4400` |
| CleanJoint Att09 | 5.34 / 104.18 / 330.37 | 54.085 / 186.554 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09/events.jsonl:1-4400` |

Throughputs are arithmetic means over engine log samples whose logged timestamp falls in the replay window. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/stage_b_v234_replay_audit.py:119-137`

| Arm | NVML samples | 0% / 1–89% / ≥90% SM | Peak MiB | Engine samples | Prompt tokens/s | Generation tokens/s | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CleanJoint Att12 | 1,406 | 96 / 291 / 1,019 | 76,213.06 | 277 | 3,729.64 | 210.55 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12/physical.tsv:85-1490` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12/engine.log:213-2361` |
| CleanJoint Att05 | 1,469 | 60 / 174 / 1,235 | 76,215.06 | 291 | 6,054.09 | 200.48 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-05/physical.tsv:85-1553` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-05/engine.log:212-2394` |
| MORI 11 | 1,496 | 48 / 150 / 1,298 | 76,215.06 | 297 | 5,393.14 | 196.36 | `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/physical.tsv:91-1586` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/engine.log:217-2415` |
| Vanilla | 1,505 | 37 / 76 / 1,392 | 76,219.06 | 302 | 7,658.74 | 193.20 | `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/physical.tsv:108-1612` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/engine.log:231-2351` |
| PT | 1,538 | 71 / 81 / 1,386 | 76,449.06 | 304 | 6,897.02 | 191.84 | `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/physical.tsv:90-1627` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/engine.log:228-2504` |
| CleanJoint Att11 | 1,521 | 172 / 372 / 977 | 76,236.62 | 294 | 3,688.65 | 198.38 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/physical.tsv:90-1610` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/engine.log:216-2408` |
| CleanJoint Att10 | 3,467 | 1,316 / 989 / 1,162 | 76,212.38 | 688 | 3,684.97 | 84.79 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10/physical.tsv:88-3554` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10/engine.log:217-3392` |
| CleanJoint Att09 | 2,617 | 501 / 504 / 1,612 | 76,193.06 | 522 | 7,297.36 | 111.73 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09/physical.tsv:91-2707` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09/engine.log:213-2974` |

| Reference | Makespan Δ (s) | Makespan Δ (%) | Evidence |
| --- | --- | --- | --- |
| CleanJoint Att05 | -124.59 | -4.24 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12/events.jsonl:1-4400` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-05/events.jsonl:1-4400` |
| MORI 11 | -190.87 | -6.35 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12/events.jsonl:1-4400` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/events.jsonl:1-4400` |
| Vanilla | -224.14 | -7.38 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12/events.jsonl:1-4400` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/events.jsonl:1-4308` |
| PT | -299.86 | -9.63 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12/events.jsonl:1-4400` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/events.jsonl:1-4308` |
| CleanJoint Att11 | -230.10 | -7.56 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12/events.jsonl:1-4400` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/events.jsonl:1-4400` |
| CleanJoint Att10 | -4,156.05 | -59.62 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12/events.jsonl:1-4400` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10/events.jsonl:1-4400` |
| CleanJoint Att09 | -2,437.91 | -46.42 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12/events.jsonl:1-4400` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09/events.jsonl:1-4400` |

## Replay input pairing

| Reference | Request IDs, prompt hashes and token targets | Cohort and plan fingerprints | Evidence |
| --- | --- | --- | --- |
| CleanJoint Att05 | PASS | PASS | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12/events.jsonl:1-4400` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-05/events.jsonl:1-4400` |
| MORI 11 | PASS | PASS | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12/events.jsonl:1-4400` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/events.jsonl:1-4400` |
| Vanilla | PASS | PASS | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12/events.jsonl:1-4400` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/events.jsonl:1-4308` |
| PT | PASS | PASS | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12/events.jsonl:1-4400` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/events.jsonl:1-4308` |
| CleanJoint Att11 | PASS | PASS | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12/events.jsonl:1-4400` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-11/events.jsonl:1-4400` |
| CleanJoint Att10 | PASS | PASS | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12/events.jsonl:1-4400` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10/events.jsonl:1-4400` |
| CleanJoint Att09 | PASS | PASS | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-12/events.jsonl:1-4400` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09/events.jsonl:1-4400` |

## Probe audit

Physical GPU 7. Scheduler exit=0. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-14.launch.log:1-15`
vanilla restored hbm_hits=0.0, external_hits=1248.0, total_hits=1248.0, response_cached_tokens=1248, h2d_blocks=398.0. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-14/vanilla/result.json:1-152`
clean_joint restored hbm_hits=0.0, external_hits=1248.0, total_hits=1248.0, response_cached_tokens=1248, h2d_blocks=398.0. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-14/clean_joint/result.json:1-152`
cold 32-token parity=True, token_counts=32/32. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-14/vanilla/result.json:36-69` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-14/clean_joint/result.json:36-69`
hbm 32-token parity=True, token_counts=32/32. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-14/vanilla/result.json:70-103` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-14/clean_joint/result.json:70-103`
restored 32-token parity=True, token_counts=32/32. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-14/vanilla/result.json:104-137` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-14/clean_joint/result.json:104-137`
Checks {"vanilla_contract": true, "restored_hit_gate": true, "clean_joint_contract": true, "cold_parity": true, "hbm_parity": true, "restored_parity": true, "probe_exit": true}.
The probe writes arm results before its 1,024 external-hit assertion. Expected internal assertion observed=False. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe_gemma3_v2.py:196-243`
Guard polls=52, errors=0, foreign=[], unresolved=[]. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-14.checkpoints.jsonl:1-53`
Terminal release=True; clean worktree=True. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-14.terminal-audit.log:1-5`
Parity gate PASS.
