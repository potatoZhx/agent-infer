# Gemma 3 12B IT AgentX 40/20 Cell B · CleanJoint v2.1c Attempt 05

Attempt 05 completed **1,402 requests across 40 programs** in **2,939.05 s** with **49,151 usable GPU slots**. `gemma3-40x20-cellB-v2-clean_joint-05/summary.json:4-13`, `gemma3-40x20-cellB-v2-clean_joint-05/ready.metrics:567-567`.

## Probe and run contract

Probe 07 passed cold, HBM and host-restored bit parity for the 32 generated tokens. CleanJoint and Vanilla each restored **398 blocks** and registered **1,248 external hit tokens**. The CleanJoint cold, HBM and restored responses used 0, 1,248 and 1,248 cached tokens, respectively, from 1,264 prompt tokens. `probe-v2-gemma3-07/comparison.json:2-8`, `probe-v2-gemma3-07/clean_joint/result.json:3-35`, `probe-v2-gemma3-07/clean_joint/result.json:138-151`.

The worktree was clean at revision `eae9b05c5f17617ed3ea314d9351f3bc4fe33a74` before both submissions. Both submissions selected GPU 4 while the CST curfew was in effect. `/usr/bin/gpu` was the scheduler on PATH. `probe-v2-gemma3-07.preflight.log:1-18`, `gemma3-40x20-cellB-v2-clean_joint-05.preflight.log:1-16`.

Cell B used a 20-program concurrency limit, 51,539,607,552 GPU KV bytes and 111,247,360,000 host KV bytes. The replay workload fingerprint matched each baseline. `gemma3-40x20-cellB-v2-clean_joint-05/contract.json:2-19`, `gemma3-40x20-cellB-v2-clean_joint-05/report-metrics.json:25-25,288-288,550-550,813-813,1076-1076,1315-1315`.

```bash
/usr/bin/gpu run -G 4 -t 20m -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe_gemma3_v2.py 07
/usr/bin/gpu run -G 4 -t 2h -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/run_stage_b_v2.py gemma3-40x20-cellB clean_joint 05
```

`probe-v2-gemma3-07.gpu-run.log:1-13`, `gemma3-40x20-cellB-v2-clean_joint-05.gpu-run.log:1-4`.

## Performance and cache

Hit rates divide HBM and external hit-token counters by the same prefix-query token count. Total hit rate uses the sum of the two hit-token counts. H2D counts completed restores. The installed connector exports completed load blocks, store admission outcomes and a pending-store gauge. D2H completed block counts are unavailable. `GEMMA3_CELLB_V2_ATTEMPT03_REPORT.md:37-49`, `/data/zx-envs/agentinfer-vllm-0.31.0/lib/python3.12/site-packages/vllm/v1/simple_kv_offload/manager.py:972-1006`, `/data/zx-envs/agentinfer-vllm-0.31.0/lib/python3.12/site-packages/vllm/v1/simple_kv_offload/metrics.py:185-221`.

| Arm | Makespan (s) | Preemptions | HBM hit | External hit | Total hit | H2D blocks | D2H blocks | Evidence |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| CleanJoint v2.1c (05) | 2,939.05 | 1 | 50.86% | 32.10% | 82.96% | 1,647,026 | — | `gemma3-40x20-cellB-v2-clean_joint-05/summary.json:4-13`, `gemma3-40x20-cellB-v2-clean_joint-05/terminal.metrics:41-128` |
| Vanilla | 3,038.60 | 15 | 11.51% | 66.12% | 77.63% | 4,607,136 | — | `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/summary.json:4-13`, `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/terminal.metrics:41-128` |
| PT | 3,114.32 | 1 | 25.73% | 53.99% | 79.72% | 3,734,411 | — | `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/summary.json:4-13`, `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/terminal.metrics:41-128` |
| v2.1a Attempt 03 | 3,389.97 | 0 | 45.59% | 35.64% | 81.23% | 1,929,253 | — | `gemma3-40x20-cellB-v2-clean_joint-03/summary.json:4-13`, `gemma3-40x20-cellB-v2-clean_joint-03/terminal.metrics:41-128` |
| v2.0 Attempt 01 | 3,947.57 | 0 | 9.71% | 50.00% | 59.70% | 3,049,457 | — | `gemma3-40x20-cellB-v2-clean_joint-01/summary.json:4-13`, `gemma3-40x20-cellB-v2-clean_joint-01/terminal.metrics:41-128` |
| MORI 07 | 5,226.46 | 0 | 18.03% | 52.33% | 70.36% | 2,018,028 | — | `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-07/summary.json:4-13`, `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-07/terminal.metrics:41-128` |

Makespan changes use the unrounded replay durations.

| Baseline | Attempt 05 makespan change (s) | Change | Evidence |
| --- | ---: | ---: | --- |
| Vanilla | -99.55 | -3.28% | `gemma3-40x20-cellB-v2-clean_joint-05/summary.json:8-8`, `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/summary.json:8-8` |
| PT | -175.26 | -5.63% | `gemma3-40x20-cellB-v2-clean_joint-05/summary.json:8-8`, `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/summary.json:8-8` |
| v2.1a Attempt 03 | -450.92 | -13.30% | `gemma3-40x20-cellB-v2-clean_joint-05/summary.json:8-8`, `gemma3-40x20-cellB-v2-clean_joint-03/summary.json:8-8` |
| v2.0 Attempt 01 | -1,008.52 | -25.55% | `gemma3-40x20-cellB-v2-clean_joint-05/summary.json:8-8`, `gemma3-40x20-cellB-v2-clean_joint-01/summary.json:8-8` |
| MORI 07 | -2,287.40 | -43.77% | `gemma3-40x20-cellB-v2-clean_joint-05/summary.json:8-8`, `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-07/summary.json:8-8` |

Attempt 05 recorded 52,634,672 HBM hit tokens and 33,227,776 external hit tokens over 103,498,962 prefix-query tokens. `gemma3-40x20-cellB-v2-clean_joint-05/terminal.metrics:41-128`.

## Replay GPU utilization

SM is NVML GPU utilization. The table uses two-second samples whose Unix timestamps fall inside the replay window. The three bins show sample shares. `GEMMA3_CELLB_V2_ATTEMPT03_REPORT.md:62-74`, `../../qwen38-agentx64-mori-20261201/observe.py:21-33`.

| Arm | Samples | Mean SM | 0% SM | 1–89% SM | ≥90% SM | Evidence |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| CleanJoint v2.1c (05) | 1,469 | 91.19% | 4.08% | 11.84% | 84.07% | `gemma3-40x20-cellB-v2-clean_joint-05/physical.tsv:85-1553` |
| Vanilla | 1,505 | 95.94% | 2.46% | 5.05% | 92.49% | `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/physical.tsv:108-1612` |
| PT | 1,538 | 93.71% | 4.62% | 5.27% | 90.12% | `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/physical.tsv:90-1627` |
| v2.1a Attempt 03 | 1,693 | 79.84% | 3.43% | 38.69% | 57.89% | `gemma3-40x20-cellB-v2-clean_joint-03/physical.tsv:89-1781` |
| v2.0 Attempt 01 | 1,972 | 94.08% | 3.45% | 7.10% | 89.45% | `gemma3-40x20-cellB-v2-clean_joint-01/physical.tsv:124-2095` |
| MORI 07 | 2,608 | 62.50% | 16.26% | 39.07% | 44.67% | `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-07/physical.tsv:83-2690` |

Attempt 05 sample counts were 60 at 0%, 174 at 1–89% and 1,235 at ≥90%. `gemma3-40x20-cellB-v2-clean_joint-05/physical.tsv:85-1553`.

The 51 health samples reported zero other GPU PIDs. The one-minute health samples averaged 86.90% SM over the full run and 92.33% in replay, with 5/51 and 2/48 zero-SM samples, respectively. `gemma3-40x20-cellB-v2-clean_joint-05/health.jsonl:1-51`.

## Latency and decode

TTFT uses the request's first-token timestamp and the runner's percentile convention. TPOT divides response latency minus TTFT by output tokens minus one for responses with at least two output tokens. TPOT P95 uses inclusive interpolation. Client Σdec sums the response latency minus TTFT in request-seconds. Engine Σdec is the Prometheus decode-time sum. `run_stage_b_v2.py:91-115`, `GEMMA3_CELLB_V2_ATTEMPT03_REPORT.md:18-28`.

| Arm | Mean JCT (s) | TTFT P50 / P95 / P99 / max (s) | TPOT P50 / P95 (ms) | Client Σdec (s) | Engine Σdec (s) | Evidence |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| CleanJoint v2.1c (05) | 1,162.92 | 0.62 / 81.63 / 93.13 / 102.95 | 26.129 / 62.860 | 17,842.61 | 17,893.88 | `gemma3-40x20-cellB-v2-clean_joint-05/events.jsonl:59-4396`, `gemma3-40x20-cellB-v2-clean_joint-05/terminal.metrics:529-529` |
| Vanilla | 1,191.28 | 8.44 / 22.63 / 31.10 / 55.33 | 32.412 / 89.957 | 20,171.38 | 20,261.78 | `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/events.jsonl:60-4305`, `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/terminal.metrics:529-529` |
| PT | 1,238.78 | 0.56 / 60.01 / 305.78 / 315.45 | 23.817 / 73.063 | 16,830.43 | 16,916.16 | `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/events.jsonl:64-4305`, `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/terminal.metrics:529-529` |
| v2.1a Attempt 03 | 1,391.28 | 0.83 / 86.58 / 93.89 / 146.00 | 36.943 / 70.241 | 21,977.39 | 21,995.42 | `gemma3-40x20-cellB-v2-clean_joint-03/events.jsonl:61-4396`, `gemma3-40x20-cellB-v2-clean_joint-03/terminal.metrics:529-529` |
| v2.0 Attempt 01 | 1,612.87 | 9.38 / 62.28 / 90.36 / 120.41 | 45.481 / 109.892 | 27,147.04 | 27,137.89 | `gemma3-40x20-cellB-v2-clean_joint-01/events.jsonl:59-4396`, `gemma3-40x20-cellB-v2-clean_joint-01/terminal.metrics:529-529` |
| MORI 07 | 2,219.82 | 6.15 / 132.98 / 261.65 / 545.39 | 67.355 / 145.450 | 36,214.60 | 35,877.53 | `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-07/events.jsonl:59-4396`, `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-07/terminal.metrics:529-529` |

## Per-request cache recovery

Pairs match the replay fingerprint, source key, request ID and input and output token counts. Weighted hit-share change divides net cached tokens by paired input tokens. `GEMMA3_CELLB_V2_ATTEMPT03_REPORT.md:51-58`.

| Baseline | Paired | Gained / same / lost | Zero to hit / hit to zero | Gross gained / lost tokens | Net tokens | Weighted change | Evidence |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| v2.0 Attempt 01 | 1,402 | 876 / 470 / 56 | 353 / 55 | 28,439,264 / 4,369,600 | +24,069,664 | +23.26 pp | `gemma3-40x20-cellB-v2-clean_joint-05/events.jsonl:59-4396`, `gemma3-40x20-cellB-v2-clean_joint-01/events.jsonl:59-4396` |
| PT | 1,402 | 331 / 989 / 82 | 119 / 81 | 9,764,336 / 6,413,072 | +3,351,264 | +3.24 pp | `gemma3-40x20-cellB-v2-clean_joint-05/events.jsonl:59-4396`, `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/events.jsonl:64-4305` |

## Engine log and GPU release

Peak logged GPU KV usage was **99.1%** over 291 throughput samples. `gemma3-40x20-cellB-v2-clean_joint-05/engine.log:258-258`.

Prometheus counted **one preemption**. The counter increased between 04:36:25 and 04:37:25 CST and stayed at one through completion. The engine log contains zero explicit preemption messages. `gemma3-40x20-cellB-v2-clean_joint-05/engine.metrics:610-738`, `gemma3-40x20-cellB-v2-clean_joint-05/engine.metrics:1246-1374`, `gemma3-40x20-cellB-v2-clean_joint-05/terminal.metrics:126-128`, `gemma3-40x20-cellB-v2-clean_joint-05/terminal.metrics:543-544`, `gemma3-40x20-cellB-v2-clean_joint-05/engine.log:1-2389`.

Startup logged five TorchInductor Triton-bundler missing-cubin warnings with ten traceback and exception lines. The engine reached readiness and processed the full replay. The engine log contained zero explicit ERROR or CUDA-error lines and zero failed HTTP response lines. `gemma3-40x20-cellB-v2-clean_joint-05/engine.log:47-80`, `gemma3-40x20-cellB-v2-clean_joint-05/engine.log:1-2389`, `gemma3-40x20-cellB-v2-clean_joint-05/ready.metrics:567-567`, `gemma3-40x20-cellB-v2-clean_joint-05/summary.json:4-7`.

The read-only monitor checked the logs and event size every 60 seconds through 2026-12-11T05:24:50+08:00. The final checkpoint recorded 1,402 successful responses, 0 failed responses, and 40 completed programs. `gemma3-40x20-cellB-v2-clean_joint-05.checkpoints.jsonl:1-53`.

After the scheduler exited, the cleanup audit found zero live owned processes and zero compute contexts on GPU 4. `gemma3-40x20-cellB-v2-clean_joint-05.terminal-audit.log:1-12`.

Parsed metrics with raw counters and source line numbers are in `gemma3-40x20-cellB-v2-clean_joint-05/report-metrics.json`. The preflight and terminal checks recorded matching SHA-256 digests for the Attempt 01 and Attempt 03 reports. `gemma3-40x20-cellB-v2-clean_joint-05.preflight.log:5-7`, `gemma3-40x20-cellB-v2-clean_joint-05.terminal-audit.log:15-16`.
