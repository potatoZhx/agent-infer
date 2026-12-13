# Gemma 3 12B IT AgentX 40/20 Cell B · CleanJoint Stage B v2 attempt 01

**Completed.** CleanJoint v2 finished 1,402 requests across 40 programs in **3,947.57 s**. Readiness reported 49,152 GPU blocks and the summary recorded 49,151 usable slots. All 68 health records reported zero other GPU PIDs. `gemma3-40x20-cellB-v2-clean_joint-01/summary.json:1-24`, `gemma3-40x20-cellB-v2-clean_joint-01/ready.metrics:567-567`, `gemma3-40x20-cellB-v2-clean_joint-01/health.jsonl:1-68`.

## Probe and benchmark contract

Probe 02 passed all five gates. Cold, HBM, and restored token IDs matched between the arms. CleanJoint loaded 398 blocks and recorded 1,248 external hit tokens on the restore request. `probe-v2-gemma3-02/comparison.json:2-8`, `probe-v2-gemma3-02.terminal-audit.log:4-7`.

Cell B ran on GPU 4 at revision ef0cdec1ff33c4dccb0dc40077e1c6df855c6dcf in /data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2. The replay used concurrency 20, 51,539,607,552 GPU KV bytes, and 111,247,360,000 host KV bytes. `gemma3-40x20-cellB-v2-clean_joint-01/contract.json:1-20`.

~~~bash
gpu run -g 1 -t 30m -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe_gemma3_v2.py 02
gpu run -G 4 -t 2h -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/run_stage_b_v2.py gemma3-40x20-cellB clean_joint 01
~~~

`probe-v2-gemma3-02.gpu-run.log:1-19`, `gemma3-40x20-cellB-v2-clean_joint-01.gpu-run.log:1-31`, `gemma3-40x20-cellB-v2-clean_joint-01.terminal-audit.log:1-16`.

## Completed Cell B runs

Makespan, JCT, and TTFT are in seconds. TPOT is in milliseconds. Σdec is in request-seconds.

| Arm | Makespan | Mean JCT | TTFT P50 / P95 / P99 / max | TPOT P50 / P95 | Σdec | Evidence |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| CleanJoint v2 | 3,947.57 | 1,612.87 | 9.38 / 62.28 / 90.36 / 120.41 | 45.481 / 109.892 | 27,147.04 | `gemma3-40x20-cellB-v2-clean_joint-01/events.jsonl:1-4400` |
| Vanilla | 3,038.60 | 1,191.28 | 8.44 / 22.63 / 31.10 / 55.33 | 32.412 / 89.957 | 20,171.38 | `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/events.jsonl:1-4308` |
| PT | 3,114.32 | 1,238.78 | 0.56 / 60.01 / 305.78 / 315.45 | 23.817 / 73.063 | 16,830.43 | `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/events.jsonl:1-4308` |
| MORI 07 | 5,226.46 | 2,219.82 | 6.15 / 132.98 / 261.65 / 545.39 | 67.355 / 145.450 | 36,214.60 | `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-07/events.jsonl:1-4400` |

CleanJoint v2 took 29.91% longer than Vanilla and 26.76% longer than PT. It finished 24.47% sooner than MORI 07. gemma3-40x20-cellB-v2-clean_joint-01/summary.json:4-13, ../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/summary.json:4-6, ../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/summary.json:4-6, ../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-07/summary.json:4-6.

Decode time uses response latency minus TTFT. TPOT divides that interval by output tokens minus one for responses with two or more output tokens. TPOT P95 uses inclusive interpolation. ../../mori-figure5-l20x-20261120/replay_window.py:175-198.

| Arm | Preemptions | HBM hit | External hit | Total hit | H2D blocks | D2H blocks | Evidence |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| CleanJoint v2 | 0 | 9.71% | 50.00% | 59.70% | 3,049,457 | Unavailable | `gemma3-40x20-cellB-v2-clean_joint-01/terminal.metrics:41-128` |
| Vanilla | 15 | 11.51% | 66.12% | 77.63% | 4,607,136 | Unavailable | `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/terminal.metrics:41-128` |
| PT | 1 | 25.73% | 53.99% | 79.72% | 3,734,411 | Unavailable | `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/terminal.metrics:41-128` |
| MORI 07 | 0 | 18.03% | 52.33% | 70.36% | 2,018,028 | Unavailable | `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-07/terminal.metrics:41-128` |

All cache hit shares use the same denominator. CleanJoint v2 recorded 10,045,872 HBM hits and 51,746,912 external hits across 103,498,962 prefix-query tokens. `gemma3-40x20-cellB-v2-clean_joint-01/terminal.metrics:41-128`.

Cumulative D2H blocks are unavailable. The scrape exposes a pending-store gauge and omits the cumulative completed-store counter. `gemma3-40x20-cellB-v2-clean_joint-01/terminal.metrics:1-634`.

## GPU utilization

| Sample set | Zero-utilization samples | 0% SM share | Mean SM | Evidence |
| --- | ---: | ---: | ---: | --- |
| CleanJoint v2 health, all | 5 / 68 | 7.35% | 88.66% | `gemma3-40x20-cellB-v2-clean_joint-01/health.jsonl:1-68` |
| CleanJoint v2 health, replay | 2 / 65 | 3.08% | 92.75% | `gemma3-40x20-cellB-v2-clean_joint-01/health.jsonl:3-67` |
| CleanJoint v2 two-second NVML, replay | 68 / 1,972 | 3.45% | 94.08% | `gemma3-40x20-cellB-v2-clean_joint-01/physical.tsv:124-2095` |
| Vanilla two-second NVML, replay | 37 / 1,505 | 2.46% | 95.94% | `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/physical.tsv:108-1612` |
| PT two-second NVML, replay | 71 / 1,538 | 4.62% | 93.71% | `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/physical.tsv:90-1627` |
| MORI 07 two-second NVML, replay | 424 / 2,608 | 16.26% | 62.50% | `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-07/physical.tsv:83-2690` |

SM is NVML GPU utilization. The replay rows use samples within the recorded replay window. ../../qwen38-agentx64-mori-20261201/observe.py:21-33, ../../mori-figure5-l20x-20261120/run_cell.py:135-160.

## Retired eb49937 attempts

| Attempt | Projected makespan | Observed HBM hit | Observed external hit | Evidence |
| --- | ---: | ---: | ---: | --- |
| 01 | ~5,160 s | 4.47% | 69.76% | ../system_design/clean_joint_system_design_v1_0.md:397-397 |
| 02 | ~4,650 s | 3.5% | 82.0% | ../system_design/clean_joint_system_design_v1_0.md:398-398 |

The retired timings are projections from incomplete replays. The archived Attempt 02 record gives the point estimate shown above. ../system_design/clean_joint_system_design_v1_0.md:395-398.
