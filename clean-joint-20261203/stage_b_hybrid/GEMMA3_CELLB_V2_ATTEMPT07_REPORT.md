# Gemma 3 Cell B CleanJoint v2.3 Attempt 07

**Phase A STOP.** A confirmed replay stall ended Attempt 07 on physical GPU 4 at 18:33:35 CST, 846.13 s after replay began. GPU 4 was released cleanly. Phase B did not start. `gemma3-40x20-cellB-v2-clean_joint-07.stall-evidence.log:1-7` `gemma3-40x20-cellB-v2-clean_joint-07.terminal-audit.log:1-15` `stage-b-v23-phase1-worker/attempt07-execution.log:17-18`.

## Gate results


| Check | Result | Evidence |
| --- | --- | --- |
| Pinned revision and clean worktree | PASS | `gemma3-40x20-cellB-v2-clean_joint-07.preflight.log:1-11` `gemma3-40x20-cellB-v2-clean_joint-07.terminal-audit.log:1-15` |
| 49,151 usable GPU slots | PASS at readiness | `gemma3-40x20-cellB-v2-clean_joint-07/ready.metrics:567-567` |
| 1,402 requests and 40 completed programs | INCOMPLETE · 145 sent, 125 responses, 20 cutoffs, 20 admitted programs, 0 completed | `gemma3-40x20-cellB-v2-clean_joint-07/events.jsonl:1-457` |
| Response errors | 0 among 125 completed responses | `gemma3-40x20-cellB-v2-clean_joint-07/events.jsonl:1-457` |
| No stalls | FAIL · confirmed with 20 in-flight requests | `gemma3-40x20-cellB-v2-clean_joint-07.stall-evidence.log:1-7` |
| GPU ownership and release | PASS · zero sampled foreign or unresolved PIDs, zero live owned processes at release | `gemma3-40x20-cellB-v2-clean_joint-07.checkpoints.jsonl:1-20` `gemma3-40x20-cellB-v2-clean_joint-07/health.jsonl:1-16` `gemma3-40x20-cellB-v2-clean_joint-07.terminal-audit.log:1-15` |
| Makespan ≤3,000.0 s and replay NVML mean SM ≥85.0% | Full-window values unavailable after interruption. Observed partial replay mean SM 15.86%. | `gemma3-40x20-cellB-v2-clean_joint-07/events.jsonl:1-457` `gemma3-40x20-cellB-v2-clean_joint-07/physical.tsv:101-523` |

The incomplete replay produced no window-end event or summary.json. The runner records makespan and mean JCT after a completed replay and writes the summary after checking workload coverage. `gemma3-40x20-cellB-v2-clean_joint-07/events.jsonl:1-457` `run_stage_b_v2.py:76-118`.

## Execution and prerequisite

The worktree was clean at `623e5819f23b6df84d69c8a85218f266bd294f94`. The final check confirmed the same revision and matching historical report hashes. GPU 3 lost its candidate status before any submission. GPU 4 was available with 0% utilization and zero compute PIDs at launch. `stage-b-v23-phase1-worker/attempt07-session-preflight.log:1-5` `gemma3-40x20-cellB-v2-clean_joint-07.preflight.unstarted-gpu3-20261211T181026CST.log:6-11` `gemma3-40x20-cellB-v2-clean_joint-07.preflight.log:1-11` `gemma3-40x20-cellB-v2-clean_joint-07.terminal-audit.log:1-15`.

```bash
/usr/bin/gpu run -G 4 -t 2h -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/run_stage_b_v2.py gemma3-40x20-cellB clean_joint 07
```

GPU 4 was reserved at 18:16:11 CST. `gemma3-40x20-cellB-v2-clean_joint-07.gpu-run.log:1-6`.

The saved Gemma Probe 09 passed cold, HBM and host-restored token parity over 32 output tokens for each path. CleanJoint recorded 361 H2D blocks and 976 external hit tokens. Vanilla recorded 398 H2D blocks and 1,248 external hit tokens. The restored response in each arm had 1,248 cached tokens. The historical probe's separate 1,024 external-token threshold failed. This run reused the saved parity evidence. `probe-v2-gemma3-09.parity-audit.log:1-9`.

## Stall and cleanup

The last response or first token arrived 282.38 s before interruption. All 142 NVML samples over the final 282.15 s were at 0% SM. The last engine throughput line reported zero prompt and decode throughput with seven running and ten waiting requests, including two deferred. Four scrapes had identical cache and preemption counters. `gemma3-40x20-cellB-v2-clean_joint-07.stall-evidence.log:1-7`.

The background guard required repeated zero-throughput log lines and did not flag this stall. The installed logger prints idle throughput at DEBUG. The stop decision used the response trace, consecutive NVML samples and unchanged scrapes. `gemma3-40x20-cellB-v2-clean_joint-07.checkpoints.jsonl:1-20` `qwen38-64x32-v2-clean_joint-02.guard.py:94-113` `/data/zx-envs/agentinfer-vllm-0.31.0/lib/python3.12/site-packages/vllm/v1/metrics/loggers.py:268-278` `gemma3-40x20-cellB-v2-clean_joint-07.stall-evidence.log:1-7`.

SIGINT was sent to the verified owned runner. The client recorded 20 cutoffs during shutdown. The runner's cleanup escalated the server to SIGKILL. The scheduler returned 130 and marked GPU 4 available at 18:34:11 CST with zero compute contexts. Both monitors exited. `gemma3-40x20-cellB-v2-clean_joint-07/events.jsonl:438-457` `gemma3-40x20-cellB-v2-clean_joint-07/process-exits.json:1-5` `gemma3-40x20-cellB-v2-clean_joint-07.gpu-run.log:1-6` `gemma3-40x20-cellB-v2-clean_joint-07.terminal-audit.log:1-15` `gemma3-40x20-cellB-v2-clean_joint-07.stop-gate.log:1-2`.

The trace recorded 14 successful release calls before shutdown. The engine logged no explicit ERROR, FATAL, CUDA-error or HTTP 4xx/5xx lines. Five missing-cubin warnings occurred during startup, and the server subsequently reached readiness. The blocking operation remains undetermined. `gemma3-40x20-cellB-v2-clean_joint-07/engine.log:44-78` `gemma3-40x20-cellB-v2-clean_joint-07/engine.log:1-475` `gemma3-40x20-cellB-v2-clean_joint-07/events.jsonl:1-457`.

## Metrics and reference runs

Attempt 07 uses the last replay scrape, the 125 successful responses, and the 423 NVML samples from replay start through interruption. The historical rows use complete runs. HBM and external hit rates share the prefix-query denominator. TTFT uses the runner percentile convention, and TPOT P95 uses inclusive interpolation for multi-token responses. `gemma3-40x20-cellB-v2-clean_joint-07/metrics.jsonl:11-14` `gemma3-40x20-cellB-v2-clean_joint-07/physical.tsv:101-523` `run_stage_b_v2.py:91-115` `GEMMA3_CELLB_V2_ATTEMPT05_REPORT.md:20-31` `GEMMA3_CELLB_V2_ATTEMPT05_REPORT.md:62-73`.


| Arm | Makespan (s) | Mean replay JCT (s) | HBM / external / total hit (%) | H2D blocks | Preemptions | Replay NVML SM (%) | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Attempt 07 (partial) | — | — | 47.14 / 33.42 / 80.57 | 143,573 | 6 | 15.86 | `gemma3-40x20-cellB-v2-clean_joint-07/events.jsonl:1-457` `gemma3-40x20-cellB-v2-clean_joint-07/metrics.jsonl:11-14` `gemma3-40x20-cellB-v2-clean_joint-07/physical.tsv:101-523` |
| CleanJoint Att05 | 2,939.05 | 1,162.92 | 50.86 / 32.10 / 82.96 | 1,647,026 | 1 | 91.19 | `gemma3-40x20-cellB-v2-clean_joint-05/events.jsonl:1-4400` `gemma3-40x20-cellB-v2-clean_joint-05/terminal.metrics:41-529` `gemma3-40x20-cellB-v2-clean_joint-05/physical.tsv:85-1553` |
| Vanilla | 3,038.60 | 1,191.28 | 11.51 / 66.12 / 77.63 | 4,607,136 | 15 | 95.94 | `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/events.jsonl:1-4308` `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/terminal.metrics:41-529` `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/physical.tsv:108-1612` |
| PT | 3,114.32 | 1,238.78 | 25.73 / 53.99 / 79.72 | 3,734,411 | 1 | 93.71 | `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/events.jsonl:1-4308` `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/terminal.metrics:41-529` `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/physical.tsv:90-1627` |
| MORI 11 | 3,005.33 | 1,191.85 | 58.38 / 26.12 / 84.50 | 1,129,791 | 0 | 92.93 | `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/events.jsonl:1-4400` `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/terminal.metrics:41-529` `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/physical.tsv:91-1586` |


| Arm | TTFT P50 / P95 / max (s) | TPOT P50 / P95 (ms) | Evidence |
| --- | --- | --- | --- |
| Attempt 07 (partial) | 6.43 / 357.84 / 440.87 | 62.320 / 784.379 | `gemma3-40x20-cellB-v2-clean_joint-07/events.jsonl:1-457` |
| CleanJoint Att05 | 0.62 / 81.63 / 102.95 | 26.129 / 62.860 | `gemma3-40x20-cellB-v2-clean_joint-05/events.jsonl:1-4400` |
| Vanilla | 8.44 / 22.63 / 55.33 | 32.412 / 89.957 | `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/events.jsonl:1-4308` |
| PT | 0.56 / 60.01 / 315.45 | 23.817 / 73.063 | `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/events.jsonl:1-4308` |
| MORI 11 | 0.43 / 38.08 / 1,141.46 | 22.551 / 64.174 | `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/events.jsonl:1-4400` |

Attempt 07 recorded 3,544,896 HBM and 2,513,280 external hits over 7,519,163 queried tokens. `gemma3-40x20-cellB-v2-clean_joint-07/metrics.jsonl:11-14`.

Full-precision results and the supplemental stall decision are recorded in `gemma3-40x20-cellB-v2-clean_joint-07/gemma3-40x20-cellB-v2-clean_joint-07.report-metrics.json:1-1351`.
