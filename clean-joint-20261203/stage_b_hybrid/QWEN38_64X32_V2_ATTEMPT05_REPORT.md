# Qwen3.8-27B AgentX 64/32 · CleanJoint Stage B v2.3.8 Attempt 05

**Phase B PASS.** Physical GPU 3 recorded 2,151 responses across 64 completed programs. Replay makespan was 5,351.12 s. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-05/summary.json:1-24`.

## Run contract and terminal audit

```bash
/usr/bin/gpu run -G 3 -t 30m -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe_qwen38_v2.py 06
/usr/bin/gpu run -G 3 -t 3h -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/run_stage_b_v2.py qwen38-64x32 clean_joint 05
```

`probe-v2-qwen38-06.preflight.log:1-48` `qwen38-64x32-v2-clean_joint-05.preflight.log:1-48` `qwen38-64x32-v2-clean_joint-05/contract.json:1-20`


| Gate | Verdict | Observed | Evidence |
| --- | --- | --- | --- |
| Probe 06 parity | PASS | 5/5 | `probe-v2-qwen38-06.parity-audit.log:1-12` |
| Request count | PASS | 2,151 / 2,151 | `qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-05/summary.json:1-24` |
| Completed programs | PASS | 64 / 64 | `qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-05/summary.json:1-24` |
| Usable GPU slots | PASS | 1483 / 1,483 | `qwen38-64x32-v2-clean_joint-05/ready.metrics:567-567` `qwen38-64x32-v2-clean_joint-05/summary.json:1-24` |
| Replay trace and releases | PASS | 2,151 sends, 137 releases, terminal programs empty=True | `qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-05/programs-terminal.json:1-1` |
| Zero trace, engine and guard errors | PASS | 0 trace, 0 process log, 0 guard, 0 runner monitor | `qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-05/engine.log:1-3904` `qwen38-64x32-v2-clean_joint-05.checkpoints.jsonl:1-1113` `qwen38-64x32-v2-clean_joint-05/client.log` (empty) `qwen38-64x32-v2-clean_joint-05/observer.log:1-6` |
| 5 s guard coverage | PASS | 1,112 ownership polls, max 5.772 s apart | `qwen38-64x32-v2-clean_joint-05.checkpoints.jsonl:1-1113` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-05/physical.tsv:96-2769` |
| Zero stalls at 180 s | PASS | 0 detected | `qwen38-64x32-v2-clean_joint-05.checkpoints.jsonl:1-1113` `qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-05/physical.tsv:96-2769` |
| Zero foreign and unresolved GPU PIDs | PASS | 0 foreign, 0 unresolved, 91 runner health samples | `qwen38-64x32-v2-clean_joint-05.checkpoints.jsonl:1-1113` `qwen38-64x32-v2-clean_joint-05/health.jsonl:1-91` |
| Clean terminal release and exits | PASS | compute [], graphics [], scheduler exit=0, child exits={"client": 0, "observer": -2, "engine": 0} | `qwen38-64x32-v2-clean_joint-05.terminal-audit.log:1-9` `qwen38-64x32-v2-clean_joint-05/process-exits.json:1-5` `qwen38-64x32-v2-clean_joint-05.launch.log:1-30` |
| Follow-up GPU verification | PASS | compute [], graphics [] | `qwen38-64x32-v2-clean_joint-05.post-release-gpu.log:1-2` |
| Exact revision, clean worktree and same GPU | PASS | GPU 3, f6a3949fc88e115f00295726384d42ef6aadaaad, terminal porcelain='' | `qwen38-64x32-v2-clean_joint-05.preflight.log:1-48` `qwen38-64x32-v2-clean_joint-05/contract.json:1-20` `qwen38-64x32-v2-clean_joint-05.terminal-audit.log:1-9` `probe-v2-qwen38-06/contract.json:1-16` |
| Independent metric recomputation | PASS | trace and terminal counters agree with runner | `qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-05/summary.json:1-24` `qwen38-64x32-v2-clean_joint-05/terminal.metrics:1-634` |
| Replay event identity | PASS | 2,151 unique first-token IDs, 64 program IDs, 137 release events | `qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` |
| NVML PID attribution at every guard poll | PASS | probe 106 polls (90 active), replay 1,112 polls (1,096 active), invalid polls 0 / 0 | `probe-v2-qwen38-06.checkpoints.jsonl:1-107` `qwen38-64x32-v2-clean_joint-05.checkpoints.jsonl:1-1113` |
| Guard brackets replay window | PASS | 1,070 in-window polls, maximum 5.006 s | `qwen38-64x32-v2-clean_joint-05.checkpoints.jsonl:1-1113` |
| Independent terminal and delayed GPU observations | PASS | Compute and graphics PID lists checked by NVML on the reserved UUID | `probe-v2-qwen38-06.terminal-gpu-verification.log:1-2` `probe-v2-qwen38-06.post-release-gpu.log:1-2` `qwen38-64x32-v2-clean_joint-05.terminal-gpu-verification.log:1-2` `qwen38-64x32-v2-clean_joint-05.post-release-gpu.log:1-2` |
| CST reservation windows | PASS | 30m and 3h reservation horizons | `probe-v2-qwen38-06.launch.log:1-192` `qwen38-64x32-v2-clean_joint-05.launch.log:1-30` |
| Replay model and configuration | PASS | 64 programs, concurrency 32, Qwen3.8-27B, CleanJoint v9 | `qwen38-64x32-v2-clean_joint-05/contract.json:1-20` |
| Independent trace, NVML and summary counters | PASS | Event counts, SM mean and bins, total GPU blocks and health peak compared | `qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-05/physical.tsv:96-2769` `qwen38-64x32-v2-clean_joint-05/summary.json:1-24` `qwen38-64x32-v2-clean_joint-05.terminal-audit.log:1-9` |
| Replay pairing against nine baselines | PASS | 9/9 plan, cohort, request-key and response-key matches | `qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-03/events.jsonl:1-6720` `stage_b_phase_b03_audit.py:273-287` |
| Exact blocking commands, idle L20X and same physical UUID | PASS | GPU 3 GPU-c2bead55-8621-7076-336f-43e4722b6a57. Full windows 3 h 31 min and 3 h 1 min | `probe-v2-qwen38-06.preflight.log:1-48` `qwen38-64x32-v2-clean_joint-05.preflight.log:1-48` |
| Worktree identity at both terminal boundaries and final audit | PASS | f6a3949fc88e115f00295726384d42ef6aadaaad, porcelain empty | `probe-v2-qwen38-06.terminal-audit.log:1-8` `qwen38-64x32-v2-clean_joint-05.terminal-audit.log:1-9` `stage-b-v238-qwen38-worker.log:1-7` |

The longest in-flight first-token or response gap was 61.367 s. The longest trace gap was 107.801 s. The longest consecutive 0% SM span was 104.076 s. The maximum NVML interval was 3.178 s. `qwen38-64x32-v2-clean_joint-05.checkpoints.jsonl:1-1113` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-05/physical.tsv:96-2769`.

The longest guard interval ending inside replay was 5.006 s. The maximum across the full reservation was 5.772 s. `qwen38-64x32-v2-clean_joint-05.checkpoints.jsonl:286-287` `qwen38-64x32-v2-clean_joint-05.terminal-audit.log:1-9`.

## Probe 06 parity

Physical GPU 3. Scheduler exit=0. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-06.launch.log:1-192`  
external_restore_observed=PASS (True). `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-06/generation-host.json:1-185`  
both_full_boundaries_external=PASS (True). `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-06/generation-host.json:1-185`  
identical_continuation=PASS (True). `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-06/generation-host.json:1-185`  
distinct_cold_outputs=PASS (True). `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-06/generation-host.json:1-185`  
usable_gpu_slots=PASS (1483). `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-06/ready.metrics:567-567`  
Checks passed=5/5. Probe contract verified=True. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-06/contract.json:1-16`  
Guard polls=106, errors=0, stalls at 180s=0, foreign=[], unresolved=[]. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-06.checkpoints.jsonl:1-107`  
Terminal release=True. Clean worktree=True. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-06.terminal-audit.log:1-8`  
Follow-up release=True. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-06.post-release-gpu.log:1-2`  
Child exits={"generation-host": 0, "engine": 0}. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-06/process-exits.json:1-4`  
Parity gate PASS.  


| Branch | Prompt tokens | Continuation tokens | Pressure requests | Cold / post-pressure cached tokens | External hit tokens | H2D blocks |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 12558 | 16 | 12 | 0 / 12,544 | 12,544 | 19 |
| 2 | 12556 | 16 | 12 | 0 / 12,544 | 12,544 | 19 |

Shared boundary measured 12,544 tokens. `probe-v2-qwen38-06/generation-host.json:1-185`.

GPU release evidence `probe-v2-qwen38-06.terminal-audit.log:1-8` `probe-v2-qwen38-06.terminal-gpu-verification.log:1-2` `probe-v2-qwen38-06.post-release-gpu.log:1-2`.

The 5 s guard recorded 106 ownership polls, including 90 with an owned GPU PID. Maximum observed interval 5.630 s. Invalid PID attributions 0. `probe-v2-qwen38-06.checkpoints.jsonl:1-107` `probe-v2-qwen38-06.checkpoints.jsonl:105-106`.

### Probe comparison deltas

Each delta is Probe 06 minus the named probe.

| Baseline | Branch | Post-pressure cached tokens Δ | External hit tokens Δ | H2D blocks Δ | Evidence |
| --- | --- | --- | --- | --- | --- |
| 05 | 1 | +0 | +0 | +0 | `probe-v2-qwen38-06/generation-host.json:1-185` `probe-v2-qwen38-05/generation-host.json:1-185` |
| 05 | 2 | +12,544 | +12,544 | +19 | `probe-v2-qwen38-06/generation-host.json:1-185` `probe-v2-qwen38-05/generation-host.json:1-185` |
| 04 | 1 | +0 | +0 | +0 | `probe-v2-qwen38-06/generation-host.json:1-185` `probe-v2-qwen38-04/generation-host.json:1-185` |
| 04 | 2 | +0 | +0 | +0 | `probe-v2-qwen38-06/generation-host.json:1-185` `probe-v2-qwen38-04/generation-host.json:1-185` |

## Performance and cache

HBM and external hit rates use the same prefix-query token denominator. Total hit rate sums the two numerators. H2D counts completed restores. `QWEN38_64X32_V2_ATTEMPT02_REPORT.md:27-29`.

Attempt 01 includes 15 runner health samples with foreign GPU PIDs. MORI 11 recorded one periodic nvidia-smi health-query timeout. Its independent NVML series supplies its SM and memory figures. `QWEN38_64X32_V2_ATTEMPT01_REPORT.md:3-5` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/monitor-error.log:1-1` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/physical.tsv:94-2741`.

| Arm | Makespan (s) | Mean JCT (s) | HBM / external / total hit | H2D blocks | Preemptions | Evidence |
| --- | --- | --- | --- | --- | --- | --- |
| CleanJoint Att05 | 5,351.12 | 2,041.16 | 74.04% / 15.98% / 90.02% | 24,394 | 0 | `qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-05/terminal.metrics:41-128` |
| CleanJoint Att03 | 8,914.35 | 3,810.33 | 41.11% / 25.22% / 66.33% | 42,448 | 0 | `qwen38-64x32-v2-clean_joint-03/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-03/terminal.metrics:41-128` |
| CleanJoint Att02 | 6,103.79 | 2,375.35 | 26.81% / 57.04% / 83.85% | 51,425 | 0 | `qwen38-64x32-v2-clean_joint-02/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-02/terminal.metrics:41-128` |
| CleanJoint Att01 | 9,566.39 | 4,106.77 | 25.63% / 37.01% / 62.64% | 38,839 | 0 | `qwen38-64x32-v2-clean_joint-01/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-01/terminal.metrics:41-128` |
| MORI 11 | 5,314.82 | 2,105.10 | 70.72% / 18.37% / 89.09% | 33,751 | 0 | `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/terminal.metrics:41-128` |
| MORI 04 | 6,306.90 | 2,495.19 | 15.79% / 66.64% / 82.43% | 139,355 | 0 | `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/terminal.metrics:41-128` |
| MORI 05 | 6,568.14 | 2,621.85 | 1.51% / 79.62% / 81.13% | 166,414 | 0 | `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/terminal.metrics:41-128` |
| MORI 08 | 6,614.93 | 2,672.52 | 69.67% / 11.31% / 80.97% | 13,845 | 0 | `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/terminal.metrics:41-128` |
| PT | 6,845.13 | 2,762.88 | 15.67% / 63.74% / 79.41% | 135,517 | 23 | `../../qwen38-agentx64-mori-20261201/pt-04/events.jsonl:1-6583` `../../qwen38-agentx64-mori-20261201/pt-04/engine.metrics:74886-74973` |
| Vanilla | 12,535.68 | 5,583.20 | 10.42% / 35.34% / 45.76% | 75,775 | 55 | `../../qwen38-agentx64-mori-20261201/vllm-03/events.jsonl:1-6583` `../../qwen38-agentx64-mori-20261201/vllm-03/engine.metrics:136638-136725` |

## Replay NVML and engine throughput

NVML rows are included when their timestamps fall inside replay. The SM bins show counts and shares of observed samples. Engine throughput is the arithmetic mean of the reported interval rates inside the replay window. `../../qwen38-agentx64-mori-20261201/observe.py:21-33` `stage_b_phase_b03_audit.py:49-66`.

| Arm | NVML samples | Mean SM | 0% / 1–89% / ≥90% SM count (share) | Peak MiB | Engine samples | Prompt / generation tok/s | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CleanJoint Att05 | 2,674 | 95.28% | 69 (2.58%) / 148 (5.53%) / 2,457 (91.88%) | 129,849.06 | 526 | 3,015.35 / 175.30 | `qwen38-64x32-v2-clean_joint-05/physical.tsv:96-2769` `qwen38-64x32-v2-clean_joint-05/engine.log:327-3876` |
| CleanJoint Att03 | 4,455 | 98.34% | 70 (1.57%) / 11 (0.25%) / 4,374 (98.18%) | 129,849.06 | 885 | 6,047.13 / 104.17 | `qwen38-64x32-v2-clean_joint-03/physical.tsv:91-4545` `qwen38-64x32-v2-clean_joint-03/engine.log:323-4765` |
| CleanJoint Att02 | 3,036 | 96.86% | 87 (2.87%) / 24 (0.79%) / 2,925 (96.34%) | 129,969.12 | 597 | 4,300.94 / 154.43 | `qwen38-64x32-v2-clean_joint-02/physical.tsv:121-3156` `qwen38-64x32-v2-clean_joint-02/engine.log:320-4049` |
| CleanJoint Att01 | 4,759 | 98.43% | 70 (1.47%) / 17 (0.36%) / 4,672 (98.17%) | 139,708.56 | 950 | 6,251.10 / 97.04 | `qwen38-64x32-v2-clean_joint-01/physical.tsv:146-4904` `qwen38-64x32-v2-clean_joint-01/engine.log:317-4919` |
| MORI 11 | 2,648 | 97.04% | 72 (2.72%) / 13 (0.49%) / 2,563 (96.79%) | 129,883.06 | 521 | 3,328.98 / 176.95 | `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/physical.tsv:94-2741` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/engine.log:326-3860` |
| MORI 04 | 3,137 | 97.34% | 71 (2.26%) / 41 (1.31%) / 3,025 (96.43%) | 129,969.06 | 624 | 4,476.80 / 147.74 | `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/physical.tsv:90-3226` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/engine.log:305-4095` |
| MORI 05 | 3,263 | 95.82% | 62 (1.90%) / 220 (6.74%) / 2,981 (91.36%) | 129,969.06 | 653 | 4,592.65 / 141.16 | `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/physical.tsv:100-3362` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/engine.log:324-4181` |
| MORI 08 | 3,293 | 97.82% | 67 (2.03%) / 13 (0.39%) / 3,213 (97.57%) | 129,883.06 | 652 | 4,639.01 / 141.41 | `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/physical.tsv:101-3393` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/engine.log:321-4184` |
| PT | 3,420 | 96.79% | 105 (3.07%) / 10 (0.29%) / 3,305 (96.64%) | 130,475.06 | 676 | 4,842.10 / 136.38 | `../../qwen38-agentx64-mori-20261201/pt-04/physical.tsv:103-3522` `../../qwen38-agentx64-mori-20261201/pt-04/engine.log:328-4359` |
| Vanilla | 6,244 | 97.35% | 149 (2.39%) / 40 (0.64%) / 6,055 (96.97%) | 130,435.06 | 1,246 | 6,919.25 / 73.99 | `../../qwen38-agentx64-mori-20261201/vllm-03/physical.tsv:104-6347` `../../qwen38-agentx64-mori-20261201/vllm-03/engine.log:322-5324` |

## Latency and decode

Mean JCT measures each program from admission to completion. TTFT uses the runner's percentile convention. TPOT divides response latency minus TTFT by output tokens minus one and uses inclusive interpolation for P95. The engine decode sum includes the preflight completion. `run_stage_b_v2.py:91-115` `qwen38-64x32-v2-clean_joint-01/report_metrics.py:163-190` `../../qwen38-agentx64-mori-20261201/client.py:45-58`.

| Arm | TTFT P50 / P95 / P99 / max (s) | TPOT P50 / P95 (ms) | Client / engine decode sum (s) | Evidence |
| --- | --- | --- | --- | --- |
| CleanJoint Att05 | 0.87 / 154.09 / 535.83 / 1,640.30 | 42.176 / 103.815 | 45,999.08 / 45,857.77 | `qwen38-64x32-v2-clean_joint-05/events.jsonl:92-6717` `qwen38-64x32-v2-clean_joint-05/terminal.metrics:529-529` |
| CleanJoint Att03 | 41.46 / 188.74 / 329.46 / 704.01 | 89.371 / 224.365 | 89,699.95 / 89,521.22 | `qwen38-64x32-v2-clean_joint-03/events.jsonl:92-6717` `qwen38-64x32-v2-clean_joint-03/terminal.metrics:529-529` |
| CleanJoint Att02 | 4.47 / 223.85 / 365.09 / 598.53 | 55.456 / 160.377 | 60,851.39 / 60,674.56 | `qwen38-64x32-v2-clean_joint-02/events.jsonl:92-6717` `qwen38-64x32-v2-clean_joint-02/terminal.metrics:529-529` |
| CleanJoint Att01 | 42.28 / 203.83 / 482.69 / 1,111.55 | 107.104 / 227.412 | 94,318.19 / 94,099.39 | `qwen38-64x32-v2-clean_joint-01/events.jsonl:88-6717` `qwen38-64x32-v2-clean_joint-01/terminal.metrics:529-529` |
| MORI 11 | 0.52 / 95.62 / 869.83 / 2,647.26 | 41.401 / 124.805 | 50,034.33 / 49,940.72 | `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/events.jsonl:120-6717` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/terminal.metrics:529-529` |
| MORI 04 | 10.41 / 224.77 / 299.23 / 343.24 | 69.617 / 156.149 | 64,582.08 / 64,304.72 | `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/events.jsonl:91-6717` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/terminal.metrics:529-529` |
| MORI 05 | 10.88 / 208.11 / 326.11 / 416.51 | 80.920 / 161.168 | 72,937.70 / 72,625.36 | `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/events.jsonl:91-6717` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/terminal.metrics:529-529` |
| MORI 08 | 0.47 / 101.93 / 1,251.73 / 3,255.25 | 62.543 / 179.377 | 66,515.66 / 66,431.95 | `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/events.jsonl:120-6717` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/terminal.metrics:529-529` |
| PT | 1.99 / 313.69 / 328.02 / 344.53 | 69.858 / 212.338 | 74,085.44 / 74,125.87 | `../../qwen38-agentx64-mori-20261201/pt-04/events.jsonl:92-6581` `../../qwen38-agentx64-mori-20261201/pt-04/engine.metrics:75374-75374` |
| Vanilla | 93.07 / 163.01 / 178.50 / 196.30 | 184.530 / 402.910 | 158,989.11 / 159,032.08 | `../../qwen38-agentx64-mori-20261201/vllm-03/events.jsonl:96-6581` `../../qwen38-agentx64-mori-20261201/vllm-03/engine.metrics:137126-137126` |

## Engine queue and KV cache

| Arm | Waiting mean / peak | Deferred mean / peak | Running mean / peak | KV usage mean / peak (%) | Mean queue time (s) | Evidence |
| --- | --- | --- | --- | --- | --- | --- |
| CleanJoint Att05 | 11.70 / 44 | 0.32 / 4 | 9.07 / 19 | 61.66 / 92.7 | 28.57 | `qwen38-64x32-v2-clean_joint-05/engine.log:327-3876` `qwen38-64x32-v2-clean_joint-05/terminal.metrics:419-442` |
| CleanJoint Att03 | 15.09 / 47 | 0.58 / 5 | 10.77 / 19 | 74.12 / 94.1 | 61.92 | `qwen38-64x32-v2-clean_joint-03/engine.log:323-4765` `qwen38-64x32-v2-clean_joint-03/terminal.metrics:419-442` |
| CleanJoint Att02 | 11.26 / 44 | 0.36 / 5 | 10.67 / 19 | 71.32 / 94.1 | 31.16 | `qwen38-64x32-v2-clean_joint-02/engine.log:320-4049` `qwen38-64x32-v2-clean_joint-02/terminal.metrics:419-442` |
| CleanJoint Att01 | 15.45 / 47 | 0.86 / 7 | 10.60 / 20 | 74.32 / 94.2 | 68.10 | `qwen38-64x32-v2-clean_joint-01/engine.log:317-4919` `qwen38-64x32-v2-clean_joint-01/terminal.metrics:419-442` |
| MORI 11 | 0.44 / 27 | 0.07 / 3 | 9.96 / 35 | 63.92 / 91.4 | 28.43 | `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/engine.log:326-3860` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/terminal.metrics:419-442` |
| MORI 04 | 0.50 / 29 | 0.18 / 2 | 10.82 / 19 | 80.24 / 95.2 | 32.81 | `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/engine.log:305-4095` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/terminal.metrics:419-442` |
| MORI 05 | 0.53 / 29 | 0.24 / 2 | 11.64 / 19 | 76.27 / 94.1 | 32.61 | `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/engine.log:324-4181` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/terminal.metrics:419-442` |
| MORI 08 | 0.54 / 27 | 0.05 / 2 | 10.69 / 35 | 68.30 / 93.3 | 37.32 | `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/engine.log:321-4184` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/terminal.metrics:419-442` |
| PT | 1.30 / 33 | 0.25 / 5 | 11.54 / 21 | 75.63 / 99.8 | 36.84 | `../../qwen38-agentx64-mori-20261201/pt-04/engine.log:328-4359` `../../qwen38-agentx64-mori-20261201/pt-04/engine.metrics:75264-75287` |
| Vanilla | 13.87 / 44 | 0.12 / 2 | 13.58 / 20 | 86.34 / 100.0 | 80.44 | `../../qwen38-agentx64-mori-20261201/vllm-03/engine.log:322-5324` `../../qwen38-agentx64-mori-20261201/vllm-03/engine.metrics:137016-137039` |

## Replay input pairing and comparison

Send keys include source key, request ID, prompt SHA-256, and input and output token targets. Response cache differences use paired request IDs, source keys, and realized token counts. Weighted cache change uses total paired input tokens. `stage_b_v234_replay_audit.py:47-52` `qwen38-64x32-v2-clean_joint-01/report_metrics.py:194-211`.

| Baseline | Pairs | Plan / cohort | Makespan Δ (s / %) | Gained / same / lost | Zero→hit / hit→zero | Gross gained / lost tokens | Net cached tokens | Weighted Δ | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CleanJoint Att03 | 2,151 | match / match | -3,563.22 / -39.97% | 716 / 1,366 / 69 | 576 / 12 | 38,862,096 / 1,202,656 | +37,659,440 | +23.69 pp | `qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-03/events.jsonl:1-6720` |
| CleanJoint Att02 | 2,151 | match / match | -752.66 / -12.33% | 172 / 1,829 / 150 | 170 / 41 | 12,728,240 / 2,910,208 | +9,818,032 | +6.18 pp | `qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-02/events.jsonl:1-6720` |
| CleanJoint Att01 | 2,151 | match / match | -4,215.26 / -44.06% | 595 / 1,469 / 87 | 593 / 21 | 44,970,240 / 1,440,208 | +43,530,032 | +27.38 pp | `qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-01/events.jsonl:1-6720` |
| MORI 11 | 2,151 | match / match | +36.31 / +0.68% | 73 / 1,891 / 187 | 68 / 59 | 5,440,960 / 3,956,064 | +1,484,896 | +0.93 pp | `qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/events.jsonl:1-6720` |
| MORI 04 | 2,151 | match / match | -955.77 / -15.15% | 219 / 1,785 / 147 | 206 / 38 | 14,921,872 / 2,844,352 | +12,077,520 | +7.60 pp | `qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/events.jsonl:1-6720` |
| MORI 05 | 2,151 | match / match | -1,217.02 / -18.53% | 287 / 1,726 / 138 | 222 / 36 | 16,657,648 / 2,520,560 | +14,137,088 | +8.89 pp | `qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/events.jsonl:1-6720` |
| MORI 08 | 2,151 | match / match | -1,263.81 / -19.11% | 231 / 1,784 / 136 | 225 / 37 | 16,975,168 / 2,587,200 | +14,387,968 | +9.05 pp | `qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/events.jsonl:1-6720` |
| PT | 2,151 | match / match | -1,494.01 / -21.83% | 256 / 1,772 / 123 | 251 / 29 | 19,029,248 / 2,153,648 | +16,875,600 | +10.62 pp | `qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` `../../qwen38-agentx64-mori-20261201/pt-04/events.jsonl:1-6583` |
| Vanilla | 2,151 | match / match | -7,184.55 / -57.31% | 966 / 1,115 / 70 | 958 / 20 | 71,888,880 / 1,520,960 | +70,367,920 | +44.26 pp | `qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` `../../qwen38-agentx64-mori-20261201/vllm-03/events.jsonl:1-6583` |

## Performance deltas

Deltas are Attempt 05 minus the baseline. Rate and utilization deltas are in percentage points.


| Baseline | Mean JCT Δ (s / %) | HBM / external / total Δ (pp) | H2D / preemption Δ | Mean SM Δ (pp) | Prompt / generation Δ (tok/s) | Evidence |
| --- | --- | --- | --- | --- | --- | --- |
| CleanJoint Att03 | -1,769.17 / -46.43% | +32.93 / -9.24 / +23.69 | -18,054 / +0 | -3.06 | -3,031.77 / +71.13 | `qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-03/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-03/physical.tsv:91-4545` `qwen38-64x32-v2-clean_joint-03/engine.log:323-4765` |
| CleanJoint Att02 | -334.20 / -14.07% | +47.23 / -41.06 / +6.18 | -27,031 / +0 | -1.58 | -1,285.59 / +20.87 | `qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-02/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-02/physical.tsv:121-3156` `qwen38-64x32-v2-clean_joint-02/engine.log:320-4049` |
| CleanJoint Att01 | -2,065.62 / -50.30% | +48.41 / -21.03 / +27.38 | -14,445 / +0 | -3.15 | -3,235.74 / +78.25 | `qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-01/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-01/physical.tsv:146-4904` `qwen38-64x32-v2-clean_joint-01/engine.log:317-4919` |
| MORI 11 | -63.95 / -3.04% | +3.33 / -2.39 / +0.93 | -9,357 / +0 | -1.76 | -313.63 / -1.65 | `qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/physical.tsv:94-2741` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/engine.log:326-3860` |
| MORI 04 | -454.04 / -18.20% | +58.26 / -50.66 / +7.60 | -114,961 / +0 | -2.06 | -1,461.45 / +27.55 | `qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/physical.tsv:90-3226` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/engine.log:305-4095` |
| MORI 05 | -580.69 / -22.15% | +72.53 / -63.64 / +8.89 | -142,020 / +0 | -0.54 | -1,577.30 / +34.14 | `qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/physical.tsv:100-3362` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/engine.log:324-4181` |
| MORI 08 | -631.36 / -23.62% | +4.37 / +4.68 / +9.05 | +10,549 / +0 | -2.54 | -1,623.65 / +33.89 | `qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/physical.tsv:101-3393` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/engine.log:321-4184` |
| PT | -721.73 / -26.12% | +58.37 / -47.76 / +10.62 | -111,123 / -23 | -1.51 | -1,826.74 / +38.92 | `qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` `../../qwen38-agentx64-mori-20261201/pt-04/events.jsonl:1-6583` `../../qwen38-agentx64-mori-20261201/pt-04/physical.tsv:103-3522` `../../qwen38-agentx64-mori-20261201/pt-04/engine.log:328-4359` |
| Vanilla | -3,542.05 / -63.44% | +63.62 / -19.36 / +44.26 | -51,381 / -55 | -2.07 | -3,903.90 / +101.31 | `qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` `../../qwen38-agentx64-mori-20261201/vllm-03/events.jsonl:1-6583` `../../qwen38-agentx64-mori-20261201/vllm-03/physical.tsv:104-6347` `../../qwen38-agentx64-mori-20261201/vllm-03/engine.log:322-5324` |

### Latency, decode and GPU memory deltas


| Baseline | TTFT P50 / P95 / P99 / max Δ (s) | TPOT P50 / P95 Δ (ms) | Client / engine decode sum Δ (s) | Peak replay memory Δ (MiB) | Evidence |
| --- | --- | --- | --- | --- | --- |
| CleanJoint Att03 | -40.59 / -34.65 / +206.38 / +936.29 | -47.195 / -120.550 | -43,700.87 / -43,663.44 | +0.00 | `qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-05/terminal.metrics:529-529` `qwen38-64x32-v2-clean_joint-05/physical.tsv:96-2769` `qwen38-64x32-v2-clean_joint-03/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-03/terminal.metrics:529-529` `qwen38-64x32-v2-clean_joint-03/physical.tsv:91-4545` |
| CleanJoint Att02 | -3.59 / -69.77 / +170.74 / +1,041.76 | -13.280 / -56.562 | -14,852.31 / -14,816.79 | -120.06 | `qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-05/terminal.metrics:529-529` `qwen38-64x32-v2-clean_joint-05/physical.tsv:96-2769` `qwen38-64x32-v2-clean_joint-02/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-02/terminal.metrics:529-529` `qwen38-64x32-v2-clean_joint-02/physical.tsv:121-3156` |
| CleanJoint Att01 | -41.41 / -49.75 / +53.14 / +528.75 | -64.928 / -123.597 | -48,319.11 / -48,241.61 | -9,859.50 | `qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-05/terminal.metrics:529-529` `qwen38-64x32-v2-clean_joint-05/physical.tsv:96-2769` `qwen38-64x32-v2-clean_joint-01/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-01/terminal.metrics:529-529` `qwen38-64x32-v2-clean_joint-01/physical.tsv:146-4904` |
| MORI 11 | +0.35 / +58.47 / -334.00 / -1,006.96 | +0.775 / -20.990 | -4,035.25 / -4,082.95 | -34.00 | `qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-05/terminal.metrics:529-529` `qwen38-64x32-v2-clean_joint-05/physical.tsv:96-2769` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/terminal.metrics:529-529` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/physical.tsv:94-2741` |
| MORI 04 | -9.54 / -70.69 / +236.60 / +1,297.06 | -27.441 / -52.334 | -18,583.00 / -18,446.95 | -120.00 | `qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-05/terminal.metrics:529-529` `qwen38-64x32-v2-clean_joint-05/physical.tsv:96-2769` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/terminal.metrics:529-529` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/physical.tsv:90-3226` |
| MORI 05 | -10.01 / -54.03 / +209.72 / +1,223.78 | -38.743 / -57.353 | -26,938.62 / -26,767.58 | -120.00 | `qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-05/terminal.metrics:529-529` `qwen38-64x32-v2-clean_joint-05/physical.tsv:96-2769` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/terminal.metrics:529-529` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/physical.tsv:100-3362` |
| MORI 08 | +0.40 / +52.16 / -715.89 / -1,614.95 | -20.367 / -75.562 | -20,516.58 / -20,574.18 | -34.00 | `qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-05/terminal.metrics:529-529` `qwen38-64x32-v2-clean_joint-05/physical.tsv:96-2769` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/terminal.metrics:529-529` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/physical.tsv:101-3393` |
| PT | -1.12 / -159.60 / +207.81 / +1,295.76 | -27.682 / -108.523 | -28,086.36 / -28,268.10 | -626.00 | `qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-05/terminal.metrics:529-529` `qwen38-64x32-v2-clean_joint-05/physical.tsv:96-2769` `../../qwen38-agentx64-mori-20261201/pt-04/events.jsonl:1-6583` `../../qwen38-agentx64-mori-20261201/pt-04/engine.metrics:75374-75374` `../../qwen38-agentx64-mori-20261201/pt-04/physical.tsv:103-3522` |
| Vanilla | -92.20 / -8.92 / +357.34 / +1,443.99 | -142.353 / -299.095 | -112,990.03 / -113,174.31 | -586.00 | `qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-05/terminal.metrics:529-529` `qwen38-64x32-v2-clean_joint-05/physical.tsv:96-2769` `../../qwen38-agentx64-mori-20261201/vllm-03/events.jsonl:1-6583` `../../qwen38-agentx64-mori-20261201/vllm-03/engine.metrics:137126-137126` `../../qwen38-agentx64-mori-20261201/vllm-03/physical.tsv:104-6347` |

### Queue, KV utilization and SM distribution deltas


| Baseline | Waiting mean / peak Δ | Deferred mean / peak Δ | Running mean / peak Δ | KV usage mean / peak Δ (pp) | Mean queue time Δ (s) | SM bin count Δ (0% / 1–89% / ≥90%) | SM bin share Δ (pp) | NVML / engine sample count Δ | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CleanJoint Att03 | -3.40 / -3.00 | -0.26 / -1.00 | -1.70 / +0.00 | -12.47 / -1.40 | -33.34 | -1 / +137 / -1,917 | +1.01 / +5.29 / -6.30 | -1,781 / -359 | `qwen38-64x32-v2-clean_joint-05/engine.log:327-3876` `qwen38-64x32-v2-clean_joint-05/physical.tsv:96-2769` `qwen38-64x32-v2-clean_joint-05/terminal.metrics:419-442` `qwen38-64x32-v2-clean_joint-03/engine.log:323-4765` `qwen38-64x32-v2-clean_joint-03/physical.tsv:91-4545` `qwen38-64x32-v2-clean_joint-03/terminal.metrics:419-442` |
| CleanJoint Att02 | +0.43 / +0.00 | -0.04 / -1.00 | -1.60 / +0.00 | -9.66 / -1.40 | -2.58 | -18 / +124 / -468 | -0.29 / +4.74 / -4.46 | -362 / -71 | `qwen38-64x32-v2-clean_joint-05/engine.log:327-3876` `qwen38-64x32-v2-clean_joint-05/physical.tsv:96-2769` `qwen38-64x32-v2-clean_joint-05/terminal.metrics:419-442` `qwen38-64x32-v2-clean_joint-02/engine.log:320-4049` `qwen38-64x32-v2-clean_joint-02/physical.tsv:121-3156` `qwen38-64x32-v2-clean_joint-02/terminal.metrics:419-442` |
| CleanJoint Att01 | -3.75 / -3.00 | -0.54 / -3.00 | -1.53 / -1.00 | -12.66 / -1.50 | -39.53 | -1 / +131 / -2,215 | +1.11 / +5.18 / -6.29 | -2,085 / -424 | `qwen38-64x32-v2-clean_joint-05/engine.log:327-3876` `qwen38-64x32-v2-clean_joint-05/physical.tsv:96-2769` `qwen38-64x32-v2-clean_joint-05/terminal.metrics:419-442` `qwen38-64x32-v2-clean_joint-01/engine.log:317-4919` `qwen38-64x32-v2-clean_joint-01/physical.tsv:146-4904` `qwen38-64x32-v2-clean_joint-01/terminal.metrics:419-442` |
| MORI 11 | +11.25 / +17.00 | +0.25 / +1.00 | -0.88 / -16.00 | -2.27 / +1.30 | +0.14 | -3 / +135 / -106 | -0.14 / +5.04 / -4.91 | +26 / +5 | `qwen38-64x32-v2-clean_joint-05/engine.log:327-3876` `qwen38-64x32-v2-clean_joint-05/physical.tsv:96-2769` `qwen38-64x32-v2-clean_joint-05/terminal.metrics:419-442` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/engine.log:326-3860` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/physical.tsv:94-2741` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/terminal.metrics:419-442` |
| MORI 04 | +11.19 / +15.00 | +0.14 / +2.00 | -1.74 / +0.00 | -18.59 / -2.50 | -4.24 | -2 / +107 / -568 | +0.32 / +4.23 / -4.54 | -463 / -98 | `qwen38-64x32-v2-clean_joint-05/engine.log:327-3876` `qwen38-64x32-v2-clean_joint-05/physical.tsv:96-2769` `qwen38-64x32-v2-clean_joint-05/terminal.metrics:419-442` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/engine.log:305-4095` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/physical.tsv:90-3226` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/terminal.metrics:419-442` |
| MORI 05 | +11.16 / +15.00 | +0.08 / +2.00 | -2.57 / +0.00 | -14.62 / -1.40 | -4.04 | +7 / -72 / -524 | +0.68 / -1.21 / +0.53 | -589 / -127 | `qwen38-64x32-v2-clean_joint-05/engine.log:327-3876` `qwen38-64x32-v2-clean_joint-05/physical.tsv:96-2769` `qwen38-64x32-v2-clean_joint-05/terminal.metrics:419-442` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/engine.log:324-4181` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/physical.tsv:100-3362` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/terminal.metrics:419-442` |
| MORI 08 | +11.16 / +17.00 | +0.26 / +2.00 | -1.61 / -16.00 | -6.64 / -0.60 | -8.75 | +2 / +135 / -756 | +0.55 / +5.14 / -5.69 | -619 / -126 | `qwen38-64x32-v2-clean_joint-05/engine.log:327-3876` `qwen38-64x32-v2-clean_joint-05/physical.tsv:96-2769` `qwen38-64x32-v2-clean_joint-05/terminal.metrics:419-442` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/engine.log:321-4184` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/physical.tsv:101-3393` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/terminal.metrics:419-442` |
| PT | +10.40 / +11.00 | +0.07 / -1.00 | -2.46 / -2.00 | -13.98 / -7.10 | -8.27 | -36 / +138 / -848 | -0.49 / +5.24 / -4.75 | -746 / -150 | `qwen38-64x32-v2-clean_joint-05/engine.log:327-3876` `qwen38-64x32-v2-clean_joint-05/physical.tsv:96-2769` `qwen38-64x32-v2-clean_joint-05/terminal.metrics:419-442` `../../qwen38-agentx64-mori-20261201/pt-04/engine.log:328-4359` `../../qwen38-agentx64-mori-20261201/pt-04/physical.tsv:103-3522` `../../qwen38-agentx64-mori-20261201/pt-04/engine.metrics:75264-75287` |
| Vanilla | -2.18 / +0.00 | +0.20 / +2.00 | -4.50 / -1.00 | -24.69 / -7.30 | -51.87 | -80 / +108 / -3,598 | +0.19 / +4.89 / -5.09 | -3,570 / -720 | `qwen38-64x32-v2-clean_joint-05/engine.log:327-3876` `qwen38-64x32-v2-clean_joint-05/physical.tsv:96-2769` `qwen38-64x32-v2-clean_joint-05/terminal.metrics:419-442` `../../qwen38-agentx64-mori-20261201/vllm-03/engine.log:322-5324` `../../qwen38-agentx64-mori-20261201/vllm-03/physical.tsv:104-6347` `../../qwen38-agentx64-mori-20261201/vllm-03/engine.metrics:137016-137039` |

## Engine and terminal diagnostics

The engine recorded 10 warning-level lines, 11 TorchInductor missing-cubin messages, 11 traceback headers, and 0 HTTP 4xx/5xx lines. `qwen38-64x32-v2-clean_joint-05/engine.log:1-3904`.

Expected process diagnostics `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-05/engine.log:141-141` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-05/engine.log:154-154` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-05/engine.log:161-161` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-05/engine.log:168-168` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-05/engine.log:175-175` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-05/engine.log:182-182` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-05/engine.log:189-189` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-05/engine.log:196-196` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-05/engine.log:203-203` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-05/engine.log:210-210` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-05/engine.log:217-217` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-05/observer.log:1-6`.

Full-precision metrics, comparison deltas and source line numbers `qwen38-64x32-v2-clean_joint-05.audit-metrics.json:1-4855`.
