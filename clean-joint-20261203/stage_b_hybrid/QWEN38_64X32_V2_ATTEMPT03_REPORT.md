# Qwen3.8-27B AgentX 64/32 · CleanJoint Stage B v2.3.6 Attempt 03

**Phase B PASS.** Physical GPU 3 recorded 2,151 responses across 64 completed programs. Replay makespan was 8,914.35 s. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-03/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-03/summary.json:1-24`.

## Run contract and terminal audit

```bash
/usr/bin/gpu run -G 3 -t 30m -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe_qwen38_v2.py 04
/usr/bin/gpu run -G 3 -t 3h -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/run_stage_b_v2.py qwen38-64x32 clean_joint 03
```

`probe-v2-qwen38-04.preflight.log:1-18` `qwen38-64x32-v2-clean_joint-03.preflight.log:1-11` `qwen38-64x32-v2-clean_joint-03/contract.json:1-20`.

| Gate | Verdict | Observed | Evidence |
| --- | --- | --- | --- |
| Probe 04 parity | PASS | 5/5 | `probe-v2-qwen38-04.parity-audit.log:1-12` |
| Request count | PASS | 2,151 / 2,151 | `qwen38-64x32-v2-clean_joint-03/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-03/summary.json:1-24` |
| Completed programs | PASS | 64 / 64 | `qwen38-64x32-v2-clean_joint-03/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-03/summary.json:1-24` |
| Usable GPU slots | PASS | 1483 / 1,483 | `qwen38-64x32-v2-clean_joint-03/ready.metrics:567-567` `qwen38-64x32-v2-clean_joint-03/summary.json:1-24` |
| Replay trace and releases | PASS | 2,151 sends, 137 releases, terminal programs empty=True | `qwen38-64x32-v2-clean_joint-03/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-03/programs-terminal.json:1-1` |
| Zero trace, engine and guard errors | PASS | 0 trace, 0 process log, 0 guard, 0 runner monitor | `qwen38-64x32-v2-clean_joint-03/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-03/engine.log:1-4797` `qwen38-64x32-v2-clean_joint-03.checkpoints.jsonl:1-1823` `qwen38-64x32-v2-clean_joint-03/client.log` (empty) `qwen38-64x32-v2-clean_joint-03/observer.log:1-6` |
| 5 s guard coverage | PASS | 1,822 ownership polls, max 7.405 s apart | `qwen38-64x32-v2-clean_joint-03.checkpoints.jsonl:1-1823` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-03/physical.tsv:91-4545` |
| Zero stalls at 180 s | PASS | 0 detected | `qwen38-64x32-v2-clean_joint-03.checkpoints.jsonl:1-1823` `qwen38-64x32-v2-clean_joint-03/events.jsonl:1-6720` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-03/physical.tsv:91-4545` |
| Zero foreign and unresolved GPU PIDs | PASS | 0 foreign, 0 unresolved, 151 runner health samples | `qwen38-64x32-v2-clean_joint-03.checkpoints.jsonl:1-1823` `qwen38-64x32-v2-clean_joint-03/health.jsonl:1-151` |
| Clean terminal release and exits | PASS | compute [], graphics [], scheduler exit=0, child exits={"client": 0, "observer": -2, "engine": 0} | `qwen38-64x32-v2-clean_joint-03.terminal-audit.log:1-9` `qwen38-64x32-v2-clean_joint-03/process-exits.json:1-5` `qwen38-64x32-v2-clean_joint-03.launch.log:1-30` |
| Follow-up GPU verification | PASS | compute [], graphics [] | `qwen38-64x32-v2-clean_joint-03.post-release-gpu.log:1-2` |
| Exact revision, clean worktree and same GPU | PASS | GPU 3, 85026fe660624272eff3c714dad2ee047dfacd72, terminal porcelain='' | `qwen38-64x32-v2-clean_joint-03.preflight.log:1-11` `qwen38-64x32-v2-clean_joint-03/contract.json:1-20` `qwen38-64x32-v2-clean_joint-03.terminal-audit.log:1-9` `probe-v2-qwen38-04/contract.json:1-16` |
| Independent metric recomputation | PASS | trace and terminal counters agree with runner | `qwen38-64x32-v2-clean_joint-03/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-03/summary.json:1-24` `qwen38-64x32-v2-clean_joint-03/terminal.metrics:1-634` |
| NVML PID attribution at every guard poll | PASS | 1,822 raw NVML compute and graphics PID samples | `qwen38-64x32-v2-clean_joint-03.checkpoints.jsonl:1-1823` |

The longest in-flight first-token or response gap was 61.434 s. The longest trace gap was 61.434 s. The longest consecutive 0% SM span was 58.017 s. The longest NVML sampling interval was 2.091 s. `qwen38-64x32-v2-clean_joint-03.checkpoints.jsonl:1-1823` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-03/physical.tsv:91-4545`.

## Probe 04 parity

Physical GPU 3. Scheduler exit=0. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-04.launch.log:1-192`  
external_restore_observed=PASS (True). `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-04/generation-host.json:1-185`  
both_full_boundaries_external=PASS (True). `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-04/generation-host.json:1-185`  
identical_continuation=PASS (True). `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-04/generation-host.json:1-185`  
distinct_cold_outputs=PASS (True). `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-04/generation-host.json:1-185`  
usable_gpu_slots=PASS (1483). `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-04/ready.metrics:567-567`  
Checks passed=5/5. Probe contract verified=True. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-04/contract.json:1-16`  
Guard polls=104, errors=0, stalls at 180s=0, foreign=[], unresolved=[]. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-04.checkpoints.jsonl:1-105`  
Terminal release=True. Clean worktree=True. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-04.terminal-audit.log:1-11`  
Follow-up release=True. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-04.post-release-gpu.log:1-2`  
Child exits={"generation-host": 0, "engine": 0}. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-04/process-exits.json:1-4`  
Parity gate PASS.  

The initial probe monitor logged the partition of NVML PIDs into owned, foreign, and unresolved classes. At scheduler exit all three lists were empty. A separate NVML query and the delayed follow-up both directly recorded empty compute and graphics PID lists. `probe-v2-qwen38-04.terminal-audit.log:1-11` `probe-v2-qwen38-04.terminal-gpu-verification.log:1-2` `probe-v2-qwen38-04.post-release-gpu.log:1-2`.


| Branch | Prompt tokens | Continuation tokens | Pressure requests | Cold / restored cached tokens | External hit tokens | H2D blocks |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 12558 | 16 | 12 | 0 / 12,544 | 12,544 | 19 |
| 2 | 12556 | 16 | 12 | 0 / 12,544 | 12,544 | 19 |

Shared boundary measured 12,544 tokens. `probe-v2-qwen38-04/generation-host.json:1-185`.

## Performance and cache

HBM and external hit rates use the same prefix-query token denominator. Total hit rate uses their summed numerators. H2D counts completed restores. `QWEN38_64X32_V2_ATTEMPT02_REPORT.md:27-29`.

Attempt 01 includes 15 runner health samples with foreign GPU PIDs. MORI 11 recorded one periodic nvidia-smi health-query timeout. Its independent NVML series supplies the utilization table. `QWEN38_64X32_V2_ATTEMPT01_REPORT.md:3-5` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/monitor-error.log:1-1` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/physical.tsv:94-2741`.

| Arm | Makespan (s) | Mean JCT (s) | HBM / external / total hit | H2D blocks | Preemptions | Evidence |
| --- | --- | --- | --- | --- | --- | --- |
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
| CleanJoint Att02 | 2,151 | match / match | +2,810.56 / +46.05% | 69 / 1,435 / 647 | 66 / 501 | 5,142,256 / 32,983,664 | -27,841,408 | -17.51 pp | `qwen38-64x32-v2-clean_joint-03/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-02/events.jsonl:1-6720` |
| CleanJoint Att01 | 2,151 | match / match | -652.04 / -6.82% | 322 / 1,433 / 396 | 320 / 312 | 25,997,440 / 20,126,848 | +5,870,592 | +3.69 pp | `qwen38-64x32-v2-clean_joint-03/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-01/events.jsonl:1-6720` |
| MORI 11 | 2,151 | match / match | +3,599.53 / +67.73% | 26 / 1,394 / 731 | 25 / 580 | 2,068,192 / 38,242,736 | -36,174,544 | -22.75 pp | `qwen38-64x32-v2-clean_joint-03/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/events.jsonl:1-6720` |
| MORI 04 | 2,151 | match / match | +2,607.45 / +41.34% | 104 / 1,419 / 628 | 92 / 488 | 6,733,776 / 32,315,696 | -25,581,920 | -16.09 pp | `qwen38-64x32-v2-clean_joint-03/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/events.jsonl:1-6720` |
| MORI 05 | 2,151 | match / match | +2,346.21 / +35.72% | 142 / 1,401 / 608 | 97 / 475 | 7,826,672 / 31,349,024 | -23,522,352 | -14.80 pp | `qwen38-64x32-v2-clean_joint-03/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/events.jsonl:1-6720` |
| MORI 08 | 2,151 | match / match | +2,299.42 / +34.76% | 120 / 1,409 / 622 | 118 / 494 | 9,520,112 / 32,791,584 | -23,271,472 | -14.64 pp | `qwen38-64x32-v2-clean_joint-03/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/events.jsonl:1-6720` |
| PT | 2,151 | match / match | +2,069.22 / +30.23% | 114 / 1,455 / 582 | 112 / 454 | 9,023,840 / 29,807,680 | -20,783,840 | -13.07 pp | `qwen38-64x32-v2-clean_joint-03/events.jsonl:1-6720` `../../qwen38-agentx64-mori-20261201/pt-04/events.jsonl:1-6583` |
| Vanilla | 2,151 | match / match | -3,621.33 / -28.89% | 562 / 1,364 / 225 | 554 / 180 | 44,605,680 / 11,897,200 | +32,708,480 | +20.57 pp | `qwen38-64x32-v2-clean_joint-03/events.jsonl:1-6720` `../../qwen38-agentx64-mori-20261201/vllm-03/events.jsonl:1-6583` |

## Engine and terminal diagnostics

The engine recorded 10 warning-level lines, 11 TorchInductor missing-cubin messages, 11 traceback headers, and 0 HTTP 4xx/5xx lines. `qwen38-64x32-v2-clean_joint-03/engine.log:1-4797`.

Expected process diagnostics `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-03/engine.log:140-140` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-03/engine.log:150-150` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-03/engine.log:157-157` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-03/engine.log:164-164` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-03/engine.log:171-171` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-03/engine.log:178-178` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-03/engine.log:185-185` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-03/engine.log:192-192` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-03/engine.log:199-199` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-03/engine.log:206-206` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-03/engine.log:213-213` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-03/observer.log:1-6`.

Full-precision metrics and source line numbers `qwen38-64x32-v2-clean_joint-03.audit-metrics.json:1-3994`.

## Guard timing and MORI 11 counter cross-check

The guard targeted a 5 s interval. The longest interval ending before replay completion was 5.001 s. The 7.405 s maximum across the full guard session occurred during teardown, after all 2,151 responses, 64 program completions, and 137 releases were recorded. `qwen38-64x32-v2-clean_joint-03.checkpoints.jsonl:1783-1784` `qwen38-64x32-v2-clean_joint-03.checkpoints.jsonl:1821-1823`.

MORI 11's final periodic metrics sample and terminal scrape agree on 158,974,815 prefix-query tokens, 112,420,112 HBM hits, 29,207,920 external hits, 33,751 H2D blocks, and zero preemptions. Its replay trace and physical samples independently provide the event-window and SM measurements. `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/metrics.jsonl:88-88` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/terminal.metrics:41-128` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/physical.tsv:94-2741`.
