# Gemma 3 Cell B CleanJoint v2.3.2 Attempt 09

**Phase A STOP.** Physical GPU 5 returned 1,402 valid responses and completed 40 programs. Makespan was 5,252.37 s. Mean replay NVML SM was 69.54%. `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09/events.jsonl:1-4400` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09/physical.tsv:91-2707` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09.control.jsonl:1-2`

Gemma Probe 11 passed all three 32-token parity comparisons against Vanilla. CleanJoint recorded 272 HBM hits and 976 external hits for a total of 1,248, with 361 loaded blocks. The script exited 1 at its separate 1,024-external-hit assertion. `results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-11.parity-audit.log:1-10`

The replay gate required a complete and error-free run, no stalls or foreign GPU PIDs, makespan ≤3,000.0 s and mean replay SM ≥85.0%. `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09/events.jsonl:1-4400` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09/physical.tsv:91-2707` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09.checkpoints.jsonl:1-1084`

Phase B remained unstarted under the Phase A stop gate. Attempt 09 continued to completion for the terminal summary. `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09.control.jsonl:1-2` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09.checkpoints.jsonl:1-1084`

## Execution and audit

```bash
/usr/bin/gpu run -G 5 -t 20m -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe_gemma3_v2.py 11
/usr/bin/gpu run -G 5 -t 2h -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/run_stage_b_v2.py gemma3-40x20-cellB clean_joint 09
```

The worktree was pinned to `8eab26f06c7e2323816e93716f42e8385a99a6aa`. The scheduler command reserved physical GPU 5. `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09.preflight.log:1-98` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09.launch.log:1-3` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09/contract.json:1-20`

Summary verification passed. The trace contains 1,402 sends, 1,402 responses, 40 completed programs, 0 trace errors, 0 cutoffs and 92 successful releases. The readiness scrape shows 49,151 usable GPU slots. `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09/events.jsonl:1-4400` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09/ready.metrics:567-567` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09/summary.json:1-24` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09/programs-terminal.json:1-1`

The read-only guard sampled both channels and CUDA ownership every five seconds. It required two polls with ≥180 s of overlapping in-flight event silence and sampled 0% SM to confirm a replay stall. Observed 0 event-gap episodes, 0 zero-SM episodes and 0 confirmed stalls. The longest in-flight response/first-token gap was 85.329 s. The longest sampled zero-SM span was 44.009 s, with a maximum replay NVML sample interval of 15.924 s. `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09.checkpoints.jsonl:1-1084` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09/physical.tsv:91-2707`

The guard recorded 1,081 samples while the runner was identified, with a maximum interval of 18.352 s. The guard and 90 runner health samples detected 0 foreign PIDs [] and 0 unresolved PIDs []. The engine scan found 0 error lines. There were 0 guard errors. `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09.checkpoints.jsonl:1-1084` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09/health.jsonl:1-90` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09/engine.log:1-3004`

Scheduler exit 0, guard exit 0, and child exits `{'client': 0, 'observer': -2, 'engine': 0}`. GPU 5 release verified with zero NVML compute and graphics PIDs. `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09.control.jsonl:1-2` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09/process-exits.json:1-5` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09.terminal-audit.log:1-92`

Replay had 2,617 NVML samples with 501 at 0% SM, 504 at 1–89%, and 1,612 at ≥90%. Peak sampled memory was 76,193.06 MiB. `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09/physical.tsv:91-2707` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09/events.jsonl:1-4400`

Across 522 engine throughput log lines in replay, average prompt and decode throughput were 7297.36 and 111.73 tokens/s. Mean and peak request counts were 7.02/13 running, 6.96/24 waiting, and 0.09/2 deferred. GPU KV usage averaged 75.44% and peaked at 99.40%. `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09/engine.log:213-2974` `/data/zx-envs/agentinfer-vllm-0.31.0/lib/python3.12/site-packages/vllm/v1/metrics/loggers.py:268-304`

## Replay comparison

HBM and external rates share the engine prefix-query denominator. Total uses the sum of both hit counters. H2D measures completed restore blocks. Replay mean SM averages NVML samples in the replay window. TTFT P95 uses the runner’s percentile convention. Multi-token TPOT is (response latency minus TTFT) divided by (output tokens minus one), with an inclusive P95. Partial rows use successful responses and the latest available scrape. `results/clean-joint-20261203/stage_b_hybrid/run_stage_b_v2.py:76-118` `results/clean-joint-20261203/stage_b_hybrid/GEMMA3_CELLB_V2_ATTEMPT05_REPORT.md:20-31` `results/clean-joint-20261203/stage_b_hybrid/GEMMA3_CELLB_V2_ATTEMPT05_REPORT.md:62-73` `results/qwen38-agentx64-mori-20261201/observe.py:21-33`

| Arm | Makespan (s) | Mean replay JCT (s) | HBM / external / total hit (%) | H2D blocks | Preemptions | Replay NVML mean SM (%) | Evidence | 
| --- | --- | --- | --- | --- | --- | --- | --- |
| CleanJoint Att09 | 5,252.37 | 2,187.00 | 42.57 / 20.61 / 63.18 | 1,087,388 | 39 | 69.54 | `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09/events.jsonl:1-4400` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09/terminal.metrics:41-128` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09/physical.tsv:91-2707` |
| CleanJoint Att05 | 2,939.05 | 1,162.92 | 50.86 / 32.10 / 82.96 | 1,647,026 | 1 | 91.19 | `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-05/events.jsonl:1-4400` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-05/terminal.metrics:41-128` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-05/physical.tsv:85-1553` |
| CleanJoint Att07 (stalled, partial) | — | — | 47.14 / 33.42 / 80.57 | 143,573 | 6 | 15.86 | `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-07/events.jsonl:1-457` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-07/metrics.jsonl:14-14` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-07/physical.tsv:101-523` |
| CleanJoint Att08 (stalled, partial) | — | — | 33.80 / 31.48 / 65.28 | 823,030 | 13 | 25.57 | `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-08/events.jsonl:1-1965` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-08/metrics.jsonl:81-81` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-08/physical.tsv:85-2532` |
| Vanilla | 3,038.60 | 1,191.28 | 11.51 / 66.12 / 77.63 | 4,607,136 | 15 | 95.94 | `results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/events.jsonl:1-4308` `results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/terminal.metrics:41-128` `results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/physical.tsv:108-1612` |
| PT | 3,114.32 | 1,238.78 | 25.73 / 53.99 / 79.72 | 3,734,411 | 1 | 93.71 | `results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/events.jsonl:1-4308` `results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/terminal.metrics:41-128` `results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/physical.tsv:90-1627` |
| MORI 11 | 3,005.33 | 1,191.85 | 58.38 / 26.12 / 84.50 | 1,129,791 | 0 | 92.93 | `results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/events.jsonl:1-4400` `results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/terminal.metrics:41-128` `results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/physical.tsv:91-1586` |

| Arm | TTFT P50 / P95 / max (s) | TPOT P50 / P95 (ms) | Evidence | 
| --- | --- | --- | --- |
| CleanJoint Att09 | 5.34 / 104.18 / 330.37 | 54.085 / 186.554 | `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09/events.jsonl:1-4400` |
| CleanJoint Att05 | 0.62 / 81.63 / 102.95 | 26.129 / 62.860 | `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-05/events.jsonl:1-4400` |
| CleanJoint Att07 (stalled, partial) | 6.43 / 357.84 / 440.87 | 62.320 / 784.379 | `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-07/events.jsonl:1-457` |
| CleanJoint Att08 (stalled, partial) | 34.25 / 323.58 / 663.66 | 84.298 / 494.861 | `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-08/events.jsonl:1-1965` |
| Vanilla | 8.44 / 22.63 / 55.33 | 32.412 / 89.957 | `results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/events.jsonl:1-4308` |
| PT | 0.56 / 60.01 / 315.45 | 23.817 / 73.063 | `results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/events.jsonl:1-4308` |
| MORI 11 | 0.43 / 38.08 / 1,141.46 | 22.551 / 64.174 | `results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/events.jsonl:1-4400` |

All listed replays shared a cohort SHA and workload plan fingerprint. `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09/events.jsonl:1-1` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-05/events.jsonl:1-1` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-07/events.jsonl:1-1` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-08/events.jsonl:1-1` `results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/events.jsonl:1-1` `results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/events.jsonl:1-1` `results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/events.jsonl:1-1`

Attempts 07 and 08 stalled. Their rows describe the observed partial replays. `results/clean-joint-20261203/stage_b_hybrid/GEMMA3_CELLB_V2_ATTEMPT07_REPORT.md:30-38` `results/clean-joint-20261203/stage_b_hybrid/GEMMA3_CELLB_V2_ATTEMPT08_REPORT.md:25-39`

| Reference | Makespan Δ (s) | Makespan Δ (%) | Evidence | 
| --- | --- | --- | --- |
| CleanJoint Att05 | +2,313.32 | +78.71% | `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09/events.jsonl:1-4400` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-05/events.jsonl:1-4400` |
| Vanilla | +2,213.77 | +72.85% | `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09/events.jsonl:1-4400` `results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/events.jsonl:1-4308` |
| PT | +2,138.06 | +68.65% | `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09/events.jsonl:1-4400` `results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/events.jsonl:1-4308` |
| MORI 11 | +2,247.04 | +74.77% | `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09/events.jsonl:1-4400` `results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/events.jsonl:1-4400` |

CleanJoint Att09 recorded 44,063,952 HBM hit tokens and 21,328,336 external hit tokens across 103,498,962 engine prefix-query tokens. `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-09/terminal.metrics:41-128`
