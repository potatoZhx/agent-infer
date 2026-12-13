# Gemma 3 Cell B CleanJoint v2.3.1 Attempt 08

**Phase A STOP.** Physical GPU 5, 635 sent, 615 of 1,402 responses, 9 of 40 completed programs, 0 trace errors, and 49,151 usable GPU slots. Completed-window makespan is unavailable. Partial replay NVML mean SM 25.57%. `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-08/events.jsonl:1-1965` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-08/physical.tsv:85-2532` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-08.launch.log:1-5` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-08/ready.metrics:567-567` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-08/contract.json:11-17`

The worktree was clean at revision `ef4d4dc55a14718efc319a9d210ad2a9c5e21788`. `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-08.preflight.log:1-6` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-08/contract.json:1-20` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-08.terminal-audit.log:1-65`

The independent probe receipt passed the requested gate. `results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-10.parity-audit.log:1-12`

Probe 10's script exited 1 at its internal 1,024-external-hit assertion. The saved receipts matched Vanilla across all three 32-token sequences and recorded 272 HBM plus 976 external hits for the requested total of 1,248. `results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-10.parity-audit.log:2-11`

A confirmed replay stall triggered the stop. The workload was incomplete, elapsed replay time had already exceeded 3,000.0 s, and the observed mean SM was below 85.0%. `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-08/events.jsonl:1-1965` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-08/physical.tsv:85-2532` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-08.checkpoints.jsonl:1-95` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-08.launch.log:1-5` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-08.terminal-audit.log:1-65`

The Phase A thresholds were makespan ≤3,000.0 s, mean replay SM ≥85.0%, complete error-free replay, zero stalls, and zero foreign GPU PIDs. `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-08/physical.tsv:85-2532` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-08.checkpoints.jsonl:1-95`

The Phase A stop gate kept Qwen3.8 Probe 03 and the AgentX 64×32 replay unstarted. `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-08.terminal-audit.log:68-70` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-08.launch.log:1-5` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-08/events.jsonl:1-1965` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-08.checkpoints.jsonl:1-95`

## Execution and ownership

```bash
/usr/bin/gpu run -G 5 -t 2h -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/run_stage_b_v2.py gemma3-40x20-cellB clean_joint 08
```

`results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-08.launch.log:1-3` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-08.preflight.log:1-57`

The read-only guard checked every five seconds and emitted checkpoints every 60 seconds and on signal changes. It checked the age of the last response or first token with requests in flight, consecutive zero-SM samples from `physical.tsv`, GPU process sessions, and explicit engine and trace errors. A confirmed stall required ≥180 s of overlapping request silence and consecutive 0% SM. `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-08.checkpoints.jsonl:1-95` `results/qwen38-agentx64-mori-20261201/observe.py:12-34` `results/mori-figure5-l20x-20261120/run_cell.py:72-79`

The guard recorded 9 checkpoint or signal records with a threshold alert, 2 with a confirmed stall, and 0 monitor errors. Both stall records describe one episode. The longest response/first-token gap while requests were in flight was 376.712 s. The longest consecutive 0% SM span was 216.254 s. The guard saw 0 foreign and 0 unresolved PIDs, and 0 explicit engine error lines. The scheduler exited 130 and returned GPU 5 to available at 20:40:24 CST. The guard exited cleanly and its temporary source was removed. `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-08.checkpoints.jsonl:1-95` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-08/health.jsonl:1-83` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-08.terminal-audit.log:1-66`

The replay window contains 2,448 NVML samples, including 1,689 at 0% SM. The maximum replay NVML sampling gap is 5.934 s. `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-08/physical.tsv:85-2532`

The observed replay elapsed time exceeded 3,000.0 s before termination. A completed-window makespan is unavailable. `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-08/events.jsonl:1-1965` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-08/physical.tsv:85-2532`

The partial replay ran for 4,911.881 s through the first recorded client cutoff. The client wrote 20 cutoffs. The runner produced no completed-window summary. `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-08/events.jsonl:1-1965` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-08.launch.log:1-5` `results/clean-joint-20261203/stage_b_hybrid/run_stage_b_v2.py:76-118`

The first confirmed stall had 20 requests in flight after 344.001 s of event silence and 182.223 s of consecutive 0% SM. `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-08.checkpoints.jsonl:91-91` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-08/physical.tsv:2424-2515` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-08/events.jsonl:1-1945` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-08.stall-evidence.log:1-18`

At the independent pre-interrupt recheck, 20 requests remained in flight. The event gap was 376.584 s and consecutive sampled 0% SM lasted 216.254 s. The engine reported seven running and 13 waiting requests, with intermittent 0.7 tok/s decode and zero prompt throughput in the recent rows. The H2D, hit-token and preemption counters were unchanged across the last five scrapes. `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-08.stall-evidence.log:3-15` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-08/physical.tsv:2424-2532`

The stop receipt records SIGINT to the verified owned runner. The client and observer exited on SIGINT. The cleanup escalated the engine to SIGKILL. `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-08/engine.log:1893-1894` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-08.stall-evidence.log:16-18` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-08/process-exits.json:1-5` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-08.terminal-audit.log:1-65`

## Replay performance

HBM and external rates use the same prefix-query token denominator. Total uses their summed hit counters. Replay mean SM is the arithmetic mean of two-second NVML samples inside the replay window. TTFT uses the runner's percentile convention. For multi-token responses, TPOT divides latency after first token by output tokens minus one, with an inclusive P95. `results/clean-joint-20261203/stage_b_hybrid/run_stage_b_v2.py:76-118` `results/clean-joint-20261203/stage_b_hybrid/GEMMA3_CELLB_V2_ATTEMPT05_REPORT.md:20-22` `results/clean-joint-20261203/stage_b_hybrid/GEMMA3_CELLB_V2_ATTEMPT05_REPORT.md:62-73` `results/qwen38-agentx64-mori-20261201/observe.py:21-33`

| Arm | Makespan (s) | Mean replay JCT (s) | HBM / Ext / Total (%) | H2D blocks | Preemptions | Replay NVML mean SM (%) | Evidence |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| CleanJoint Att08 (partial) | — | — | 33.80 / 31.48 / 65.28 | 823,030 | 13 | 25.57 | `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-08/events.jsonl:1-1965` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-08/metrics.jsonl:81-81` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-08/physical.tsv:85-2532` |
| CleanJoint Att05 | 2,939.05 | 1,162.92 | 50.86 / 32.10 / 82.96 | 1,647,026 | 1 | 91.19 | `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-05/events.jsonl:1-4400` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-05/terminal.metrics:41-128` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-05/physical.tsv:85-1553` |
| CleanJoint Att07 (partial) | — | — | 47.14 / 33.42 / 80.57 | 143,573 | 6 | 15.86 | `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-07/events.jsonl:1-457` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-07/metrics.jsonl:14-14` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-07/physical.tsv:101-523` |
| Vanilla | 3,038.60 | 1,191.28 | 11.51 / 66.12 / 77.63 | 4,607,136 | 15 | 95.94 | `results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/events.jsonl:1-4308` `results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/terminal.metrics:41-128` `results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/physical.tsv:108-1612` |
| PT | 3,114.32 | 1,238.78 | 25.73 / 53.99 / 79.72 | 3,734,411 | 1 | 93.71 | `results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/events.jsonl:1-4308` `results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/terminal.metrics:41-128` `results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/physical.tsv:90-1627` |
| MORI 11 | 3,005.33 | 1,191.85 | 58.38 / 26.12 / 84.50 | 1,129,791 | 0 | 92.93 | `results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/events.jsonl:1-4400` `results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/terminal.metrics:41-128` `results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/physical.tsv:91-1586` |

| Arm | TTFT P50 / P95 / Max (s) | TPOT P50 / P95 (ms) | Evidence |
| --- | ---: | ---: | --- |
| CleanJoint Att08 (partial) | 34.25 / 323.58 / 663.66 | 84.298 / 494.861 | `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-08/events.jsonl:1-1965` |
| CleanJoint Att05 | 0.62 / 81.63 / 102.95 | 26.129 / 62.860 | `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-05/events.jsonl:1-4400` |
| CleanJoint Att07 (partial) | 6.43 / 357.84 / 440.87 | 62.320 / 784.379 | `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-07/events.jsonl:1-457` |
| Vanilla | 8.44 / 22.63 / 55.33 | 32.412 / 89.957 | `results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/events.jsonl:1-4308` |
| PT | 0.56 / 60.01 / 315.45 | 23.817 / 73.063 | `results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/events.jsonl:1-4308` |
| MORI 11 | 0.43 / 38.08 / 1,141.46 | 22.551 / 64.174 | `results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/events.jsonl:1-4400` |

Attempt 07 stalled at revision `623e5819f23b6df84d69c8a85218f266bd294f94`. Its partial row uses completed responses, the final available replay scrape and NVML samples through interruption. Full-window makespan and mean JCT are unavailable. `results/clean-joint-20261203/stage_b_hybrid/GEMMA3_CELLB_V2_ATTEMPT07_REPORT.md:10-18` `results/clean-joint-20261203/stage_b_hybrid/GEMMA3_CELLB_V2_ATTEMPT07_REPORT.md:30-44` `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-07/contract.json:19-19`

Attempt counters were 14,755,632 HBM hit tokens, 13,742,336 external hit tokens, and 43,652,102 prefix-query tokens. `results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-08/metrics.jsonl:81-81`

