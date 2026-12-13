# Gemma 3 12B IT AgentX 40/20 Cell B · CleanJoint v2.1 attempt 03

CleanJoint v2.1 completed **1,402 requests across 40 programs** in **3,389.97 s**. Readiness exposed 49,152 blocks and the summary recorded 49,151 usable slots. All health samples recorded zero other GPU PIDs. `gemma3-40x20-cellB-v2-clean_joint-03/summary.json:4-13`, `gemma3-40x20-cellB-v2-clean_joint-03/ready.metrics:567-567`, `gemma3-40x20-cellB-v2-clean_joint-03/health.jsonl:1-59`.

## Probe and benchmark contract

Probe 05 passed cold, HBM, and host-restored token parity. The CleanJoint restore loaded 398 blocks and hit 1,248 external tokens. Both probe contracts record revision `7b960e1f5b5ecdf1b9a7eb4066cd3bd9e3c96694`. `probe-v2-gemma3-05/comparison.json:2-8`, `probe-v2-gemma3-05/vanilla/contract.json:4-9`, `probe-v2-gemma3-05/clean_joint/contract.json:4-9`.

Cell B ran on GPU 4 at the same revision in `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2`. The replay used concurrency 20, 51,539,607,552 GPU KV bytes, and 111,247,360,000 host KV bytes. `gemma3-40x20-cellB-v2-clean_joint-03/contract.json:2-19`, `gemma3-40x20-cellB-v2-clean_joint-03/engine.log:138-138`, `gemma3-40x20-cellB-v2-clean_joint-03/engine.log:2504-2504`.

```bash
gpu run -G 4 -t 30m -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe_gemma3_v2.py 05
gpu run -G 4 -t 2h -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/run_stage_b_v2.py gemma3-40x20-cellB clean_joint 03
```

`gemma3-cellb-v2-attempt03-worker/phase1-launch.log:1-15`, `gemma3-cellb-v2-attempt03-worker/phase2-launch.log:1-29`.

## Latency and decode

Makespan, JCT, and TTFT are in seconds. TPOT is in milliseconds and uses `(latency − TTFT) / (output tokens − 1)` for responses with at least two output tokens. TPOT P95 uses inclusive interpolation. Client Σdec sums response latency minus TTFT in request-seconds. The engine column is the separately measured Prometheus decode-time sum. `../../mori-figure5-l20x-20261120/replay_window.py:175-198`.

| Arm | Makespan | Mean JCT | TTFT P50 / P95 / P99 / max | TPOT P50 / P95 | Client Σdec | Engine decode sum | Evidence |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| CleanJoint v2.1 (03) | 3,389.97 | 1,391.28 | 0.83 / 86.58 / 93.89 / 146.00 | 36.943 / 70.241 | 21,977.39 | 21,995.42 | `gemma3-40x20-cellB-v2-clean_joint-03/summary.json:4-13`, `gemma3-40x20-cellB-v2-clean_joint-03/events.jsonl:61-4396`, `gemma3-40x20-cellB-v2-clean_joint-03/terminal.metrics:529-529` |
| CleanJoint v2.0 (01) | 3,947.57 | 1,612.87 | 9.38 / 62.28 / 90.36 / 120.41 | 45.481 / 109.892 | 27,147.04 | 27,137.89 | `gemma3-40x20-cellB-v2-clean_joint-01/summary.json:4-13`, `gemma3-40x20-cellB-v2-clean_joint-01/events.jsonl:59-4396`, `gemma3-40x20-cellB-v2-clean_joint-01/terminal.metrics:529-529` |
| Vanilla | 3,038.60 | 1,191.28 | 8.44 / 22.63 / 31.10 / 55.33 | 32.412 / 89.957 | 20,171.38 | 20,261.78 | `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/summary.json:4-13`, `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/events.jsonl:60-4305`, `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/terminal.metrics:529-529` |
| PT | 3,114.32 | 1,238.78 | 0.56 / 60.01 / 305.78 / 315.45 | 23.817 / 73.063 | 16,830.43 | 16,916.16 | `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/summary.json:4-13`, `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/events.jsonl:64-4305`, `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/terminal.metrics:529-529` |
| MORI 07 | 5,226.46 | 2,219.82 | 6.15 / 132.98 / 261.65 / 545.39 | 67.355 / 145.450 | 36,214.60 | 35,877.53 | `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-07/summary.json:4-13`, `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-07/events.jsonl:59-4396`, `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-07/terminal.metrics:529-529` |

| Baseline | v2.1 makespan change (s) | Change | Evidence |
| --- | ---: | ---: | --- |
| CleanJoint v2.0 (01) | -557.60 | -14.13% | `gemma3-40x20-cellB-v2-clean_joint-03/summary.json:4-13`, `gemma3-40x20-cellB-v2-clean_joint-01/summary.json:4-13` |
| Vanilla | +351.37 | +11.56% | `gemma3-40x20-cellB-v2-clean_joint-03/summary.json:4-13`, `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/summary.json:4-13` |
| PT | +275.65 | +8.85% | `gemma3-40x20-cellB-v2-clean_joint-03/summary.json:4-13`, `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/summary.json:4-13` |
| MORI 07 | -1,836.48 | -35.14% | `gemma3-40x20-cellB-v2-clean_joint-03/summary.json:4-13`, `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-07/summary.json:4-13` |

## Cache counters

HBM and external hit shares divide their terminal hit-token counts by the same prefix-query token count. Total hit share uses the sum of HBM and external hit tokens. H2D is the completed restored-block counter.

| Arm | Preemptions | HBM hit | External hit | Total hit | H2D blocks | Evidence |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| CleanJoint v2.1 (03) | 0 | 45.59% | 35.64% | 81.23% | 1,929,253 | `gemma3-40x20-cellB-v2-clean_joint-03/terminal.metrics:41-128` |
| CleanJoint v2.0 (01) | 0 | 9.71% | 50.00% | 59.70% | 3,049,457 | `gemma3-40x20-cellB-v2-clean_joint-01/terminal.metrics:41-128` |
| Vanilla | 15 | 11.51% | 66.12% | 77.63% | 4,607,136 | `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/terminal.metrics:41-128` |
| PT | 1 | 25.73% | 53.99% | 79.72% | 3,734,411 | `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/terminal.metrics:41-128` |
| MORI 07 | 0 | 18.03% | 52.33% | 70.36% | 2,018,028 | `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-07/terminal.metrics:41-128` |

v2.1 recorded 47,186,864 HBM hit tokens and 36,885,120 external hit tokens over 103,498,962 prefix-query tokens. `gemma3-40x20-cellB-v2-clean_joint-03/terminal.metrics:41-128`.

## Per-request cache hit recovery

Pairs use the same workload fingerprint and source key. Each pair matches on request ID and input and output token counts. Cached tokens come from response usage. The change in hit share divides net cached tokens by paired input tokens. `../../mori-figure5-l20x-20261120/replay_window.py:175-198`, `gemma3-40x20-cellB-v2-clean_joint-03/events.jsonl:1-1`, `gemma3-40x20-cellB-v2-clean_joint-03/events.jsonl:4400-4400`.

| Baseline | v2.1 gained / unchanged / lost requests | From zero to hit / from hit to zero | Gross gained / lost tokens | Net cached tokens | Weighted hit-share change | Evidence |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| CleanJoint v2.0 (01) | 859 / 472 / 71 | 346 / 71 | 27,751,904 / 5,472,704 | +22,279,200 | +21.53 pp | `gemma3-40x20-cellB-v2-clean_joint-03/events.jsonl:61-4396`, `gemma3-40x20-cellB-v2-clean_joint-01/events.jsonl:59-4396` |
| PT | 330 / 965 / 107 | 120 / 105 | 9,868,864 / 8,308,064 | +1,560,800 | +1.51 pp | `gemma3-40x20-cellB-v2-clean_joint-03/events.jsonl:61-4396`, `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/events.jsonl:64-4305` |

The paired data include cached-token counts and raw event line numbers for all three runs. `gemma3-cellb-v2-attempt03-worker/phase2-per-request-cache.tsv:1-1403`.

## GPU utilization

SM denotes NVML GPU utilization. The replay rows use timestamps inside the event window. `gemma3-40x20-cellB-v2-clean_joint-03/events.jsonl:1-1`, `gemma3-40x20-cellB-v2-clean_joint-03/events.jsonl:4400-4400`, `../../qwen38-agentx64-mori-20261201/observe.py:21-33`, `../../mori-figure5-l20x-20261120/run_cell.py:135-160`.

| Sample set | Zero-utilization samples | 0% SM share | Mean SM | Evidence |
| --- | ---: | ---: | ---: | --- |
| CleanJoint v2.1 (03) health, all | 4 / 59 | 6.78% | 81.88% | `gemma3-40x20-cellB-v2-clean_joint-03/health.jsonl:1-59` |
| CleanJoint v2.1 (03) health, replay | 1 / 56 | 1.79% | 86.27% | `gemma3-40x20-cellB-v2-clean_joint-03/health.jsonl:3-58` |
| CleanJoint v2.1 (03) two-second NVML, replay | 58 / 1,693 | 3.43% | 79.84% | `gemma3-40x20-cellB-v2-clean_joint-03/physical.tsv:89-1781` |
| CleanJoint v2.0 (01) two-second NVML, replay | 68 / 1,972 | 3.45% | 94.08% | `gemma3-40x20-cellB-v2-clean_joint-01/physical.tsv:124-2095` |
| Vanilla two-second NVML, replay | 37 / 1,505 | 2.46% | 95.94% | `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/physical.tsv:108-1612` |
| PT two-second NVML, replay | 71 / 1,538 | 4.62% | 93.71% | `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/physical.tsv:90-1627` |
| MORI 07 two-second NVML, replay | 424 / 2,608 | 16.26% | 62.50% | `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-07/physical.tsv:83-2690` |

## Run completion and GPU release

Both launchers exited with status 0. The terminal audit found zero live attempt 03 processes and confirmed that its reservation was released. The scheduler then assigned GPU 4 to the queued MORI v5.2 Cell B 10 job. `gemma3-cellb-v2-attempt03-worker/phase1-launch.log:15-15`, `gemma3-cellb-v2-attempt03-worker/phase2-launch.log:29-29`, `gemma3-cellb-v2-attempt03-worker/phase2-terminal-audit.log:49-54`, `gemma3-cellb-v2-attempt03-worker/phase2-terminal-audit.log:93-102`.
