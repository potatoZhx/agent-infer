# CleanJoint Stage B v2.3.3 · Gemma 3 Cell B Attempt 10

**Phase A STOP.** Physical GPU 5 returned 1,402 valid responses and completed 40 programs. Makespan was 6,970.51 s and replay NVML mean SM was 43.39%. `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10/summary.json:1-24` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10/events.jsonl:1-4400` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10/physical.tsv:88-3554`

Phase B was gated off. `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10.verdict.log:1-13`

Probe parity passed before submission. `results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-12.parity-audit.log:1-9`

## Run contract and terminal checks

Worktree revision `9c72be04bfec214069d7b3b0d8a072153f515533` and physical GPU 5 were checked before and after replay. `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10.preflight.log:1-60` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10/contract.json:1-20` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10.terminal-audit.log:1-66`

```bash
/usr/bin/gpu run -G 5 -t 20m -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe_gemma3_v2.py 12
/usr/bin/gpu run -G 5 -t 2h -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/run_stage_b_v2.py gemma3-40x20-cellB clean_joint 10
```

`results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-12.launch.log:1-14` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10.launch.log:1-28`

| Gate | Verdict | Evidence |
| --- | --- | --- |
| Summary counts and usable slots | PASS | `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10/summary.json:1-24` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10/ready.metrics:567-567` |
| Replay trace and releases | PASS | `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10/events.jsonl:1-4400` |
| Revision and physical GPU | PASS | `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10/contract.json:1-20` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10.launch.log:1-28` |
| Read-only guard coverage | PASS | `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10.checkpoints.jsonl:1-1423` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10/physical.tsv:88-3554` |
| Zero foreign or unresolved GPU PIDs | PASS | `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10.checkpoints.jsonl:1-1423` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10/health.jsonl:1-118` |
| Zero trace, engine, or guard errors | PASS | `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10.checkpoints.jsonl:1-1423` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10/engine.log:1-3421` |
| Zero event or zero-SM stalls | PASS | `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10.checkpoints.jsonl:1-1423` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10/events.jsonl:1-4400` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10/physical.tsv:88-3554` |
| Clean GPU release and terminal exits | PASS | `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10.terminal-audit.log:1-66` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10/process-exits.json:1-5` |
| Makespan ≤3,000.0 s | FAIL | `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10/summary.json:1-24` |
| Replay NVML mean SM ≥85.0% | FAIL | `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10/physical.tsv:88-3554` |

The trace recorded 1,402 sends, 1,402 responses, 0 trace errors, 92 successful releases and 0 cutoffs. The summary reported 49,151 usable slots. `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10/events.jsonl:1-4400` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10/summary.json:1-24` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10/ready.metrics:567-567`

The read-only guard inspected trace progress and NVML ownership every five seconds. It recorded 0 event-silence alerts and 0 confirmed event stalls. The longest response or first-token gap while requests were in flight was 106.169 s. Consecutive 0% SM samples produced 0 alerts and 0 confirmed stalls. The longest sampled zero-SM span was 130.031 s. Each channel used a 180 s threshold. The maximum guard poll and replay NVML sample intervals were 15.400 s and 13.719 s. `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10.checkpoints.jsonl:1-1423` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10/events.jsonl:1-4400` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10/physical.tsv:88-3554`

The guard recorded 1,422 ownership samples. It and 118 runner health samples recorded 0 foreign PIDs [] and 0 unresolved PIDs []. The guard recorded 0 trace errors, 0 engine/client/observer error lines and 0 monitor errors. Child exits were {'client': 0, 'observer': -2, 'engine': 0}. `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10.checkpoints.jsonl:1-1423` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10/health.jsonl:1-118` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10.terminal-audit.log:1-66` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10/process-exits.json:1-5`

Replay had 3,467 NVML samples. The 0%, 1–89% and ≥90% SM bins counted 1,316 / 989 / 1,162. Peak sampled memory was 76,212.38 MiB. `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10/physical.tsv:88-3554`

Across 688 replay throughput lines, the engine averaged 3,684.97 prompt tokens/s and 84.79 generation tokens/s. Running requests averaged 7.25 and peaked at 13. Waiting requests averaged 8.03 and peaked at 24. KV usage averaged 76.01% and peaked at 98.70%. `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10/engine.log:217-3392`

## Replay comparison

HBM and external hit shares use the engine prefix-query token denominator. H2D counts completed restore blocks. TTFT P95 uses the runner’s exclusive percentile. Multi-token TPOT divides response latency minus TTFT by output tokens minus one, with an inclusive P95. Mean SM averages the physical NVML samples inside the replay window. `results/clean-joint-20261203/stage_b_hybrid/run_stage_b_v2.py:76-118` `results/clean-joint-20261203/stage_b_hybrid/GEMMA3_CELLB_V2_ATTEMPT05_REPORT.md:62-73` `results/qwen38-agentx64-mori-20261201/observe.py:21-33`

| Arm | Makespan (s) | Mean replay JCT (s) | HBM / external / total hit (%) | H2D blocks | Preemptions | Mean SM (%) | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CleanJoint Att10 | 6,970.51 | 2,965.22 | 55.26 / 20.23 / 75.48 | 1,112,856 | 17 | 43.39 | `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10/events.jsonl:1-4400` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10/terminal.metrics:41-142` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10/physical.tsv:88-3554` |
| CleanJoint Att05 | 2,939.05 | 1,162.92 | 50.86 / 32.10 / 82.96 | 1,647,026 | 1 | 91.19 | `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-05/events.jsonl:1-4400` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-05/terminal.metrics:41-142` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-05/physical.tsv:85-1553` |
| CleanJoint Att09 | 5,252.37 | 2,187.00 | 42.57 / 20.61 / 63.18 | 1,087,388 | 39 | 69.54 | `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09/events.jsonl:1-4400` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09/terminal.metrics:41-142` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09/physical.tsv:91-2707` |
| Vanilla | 3,038.60 | 1,191.28 | 11.51 / 66.12 / 77.63 | 4,607,136 | 15 | 95.94 | `results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/events.jsonl:1-4308` `results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/terminal.metrics:41-142` `results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/physical.tsv:108-1612` |
| PT | 3,114.32 | 1,238.78 | 25.73 / 53.99 / 79.72 | 3,734,411 | 1 | 93.71 | `results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/events.jsonl:1-4308` `results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/terminal.metrics:41-142` `results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/physical.tsv:90-1627` |
| MORI 11 | 3,005.33 | 1,191.85 | 58.38 / 26.12 / 84.50 | 1,129,791 | 0 | 92.93 | `results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/events.jsonl:1-4400` `results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/terminal.metrics:41-142` `results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/physical.tsv:91-1586` |

| Arm | TTFT P50 / P95 / max (s) | TPOT P50 / P95 (ms) | Evidence |
| --- | --- | --- | --- |
| CleanJoint Att10 | 3.91 / 176.43 / 589.20 | 71.121 / 268.784 | `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10/events.jsonl:1-4400` |
| CleanJoint Att05 | 0.62 / 81.63 / 102.95 | 26.129 / 62.860 | `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-05/events.jsonl:1-4400` |
| CleanJoint Att09 | 5.34 / 104.18 / 330.37 | 54.085 / 186.554 | `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09/events.jsonl:1-4400` |
| Vanilla | 8.44 / 22.63 / 55.33 | 32.412 / 89.957 | `results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/events.jsonl:1-4308` |
| PT | 0.56 / 60.01 / 315.45 | 23.817 / 73.063 | `results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/events.jsonl:1-4308` |
| MORI 11 | 0.43 / 38.08 / 1,141.46 | 22.551 / 64.174 | `results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/events.jsonl:1-4400` |

Attempt counters recorded 57,191,776 HBM hits and 20,933,616 external hits across 103,498,962 prefix-query tokens. `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10/terminal.metrics:41-142`

| Reference | Makespan Δ (s) | Makespan Δ (%) | Evidence |
| --- | --- | --- | --- |
| CleanJoint Att05 | +4,031.46 | +137.17% | `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10/events.jsonl:1-4400` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-05/events.jsonl:1-4400` |
| CleanJoint Att09 | +1,718.14 | +32.71% | `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10/events.jsonl:1-4400` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09/events.jsonl:1-4400` |
| Vanilla | +3,931.91 | +129.40% | `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10/events.jsonl:1-4400` `results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/events.jsonl:1-4308` |
| PT | +3,856.19 | +123.82% | `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10/events.jsonl:1-4400` `results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/events.jsonl:1-4308` |
| MORI 11 | +3,965.18 | +131.94% | `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10/events.jsonl:1-4400` `results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/events.jsonl:1-4400` |

Cohort and plan fingerprint match was True. Request ID, prompt hash and token target match was True. `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-10/events.jsonl:1-1` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-05/events.jsonl:1-1` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09/events.jsonl:1-1` `results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/events.jsonl:1-1` `results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/events.jsonl:1-1` `results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/events.jsonl:1-1`
