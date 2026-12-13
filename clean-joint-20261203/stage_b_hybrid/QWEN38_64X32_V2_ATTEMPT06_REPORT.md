# Qwen3.8-27B AgentX 64/32 · CleanJoint Stage B v2.4 Attempt 06

**Phase B PASS.** Physical GPU 4 recorded 2,151 responses across 64 completed programs. Replay makespan was 5,648.65 s. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-06/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-06/summary.json:1-24`.

## Run contract and terminal audit

```bash
/usr/bin/gpu run -G 4 -t 30m -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe_qwen38_v2.py 07
/usr/bin/gpu run -G 4 -t 3h -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/run_stage_b_v2.py qwen38-64x32 clean_joint 06
```

`probe-v2-qwen38-07.preflight.log:1-50` `qwen38-64x32-v2-clean_joint-06.preflight.log:1-49` `qwen38-64x32-v2-clean_joint-06/contract.json:1-20`


| Gate | Verdict | Observed | Evidence |
| --- | --- | --- | --- |
| Probe 07 parity | PASS | 5/5 | `probe-v2-qwen38-07.parity-audit.log:1-12` |
| Request count | PASS | 2,151 / 2,151 | `qwen38-64x32-v2-clean_joint-06/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-06/summary.json:1-24` |
| Completed programs | PASS | 64 / 64 | `qwen38-64x32-v2-clean_joint-06/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-06/summary.json:1-24` |
| Usable GPU slots | PASS | 1483 / 1,483 | `qwen38-64x32-v2-clean_joint-06/ready.metrics:567-567` `qwen38-64x32-v2-clean_joint-06/summary.json:1-24` |
| Replay trace and releases | PASS | 2,151 sends, 137 releases, terminal programs empty=True | `qwen38-64x32-v2-clean_joint-06/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-06/programs-terminal.json:1-1` |
| Zero trace, engine and guard errors | PASS | 0 trace, 0 process log, 0 guard, 0 runner monitor | `qwen38-64x32-v2-clean_joint-06/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-06/engine.log:1-3967` `qwen38-64x32-v2-clean_joint-06.checkpoints.jsonl:1-1174` `qwen38-64x32-v2-clean_joint-06/client.log` (empty) `qwen38-64x32-v2-clean_joint-06/observer.log:1-6` |
| 5 s guard coverage | PASS | 1,173 ownership polls, max 7.486 s apart | `qwen38-64x32-v2-clean_joint-06.checkpoints.jsonl:1-1174` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-06/physical.tsv:101-2921` |
| Zero stalls at 180 s | PASS | 0 detected | `qwen38-64x32-v2-clean_joint-06.checkpoints.jsonl:1-1174` `qwen38-64x32-v2-clean_joint-06/events.jsonl:1-6720` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-06/physical.tsv:101-2921` |
| Zero foreign and unresolved GPU PIDs | PASS | 0 foreign, 0 unresolved, 96 runner health samples | `qwen38-64x32-v2-clean_joint-06.checkpoints.jsonl:1-1174` `qwen38-64x32-v2-clean_joint-06/health.jsonl:1-96` |
| Clean terminal release and exits | PASS | compute [], graphics [], scheduler exit=0, child exits={"client": 0, "observer": -2, "engine": 0} | `qwen38-64x32-v2-clean_joint-06.terminal-audit.log:1-9` `qwen38-64x32-v2-clean_joint-06/process-exits.json:1-5` `qwen38-64x32-v2-clean_joint-06.launch.log:1-30` |
| Follow-up GPU verification | PASS | compute [], graphics [] | `qwen38-64x32-v2-clean_joint-06.post-release-gpu.log:1-2` |
| Exact revision, clean worktree and same GPU | PASS | GPU 4, cd86298d3d08ac4420c5b06cd427160baa5ee19b, terminal porcelain='' | `qwen38-64x32-v2-clean_joint-06.preflight.log:1-49` `qwen38-64x32-v2-clean_joint-06/contract.json:1-20` `qwen38-64x32-v2-clean_joint-06.terminal-audit.log:1-9` `probe-v2-qwen38-07/contract.json:1-16` |
| Independent metric recomputation | PASS | trace and terminal counters agree with runner | `qwen38-64x32-v2-clean_joint-06/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-06/summary.json:1-24` `qwen38-64x32-v2-clean_joint-06/terminal.metrics:1-634` |
| Replay event identity | PASS | 2,151 unique first-token IDs, 64 program IDs, 137 release events | `qwen38-64x32-v2-clean_joint-06/events.jsonl:1-6720` |
| NVML PID attribution at every guard poll | PASS | probe 105 polls (89 active), replay 1,173 polls (1,155 active), invalid polls 0 / 0 | `probe-v2-qwen38-07.checkpoints.jsonl:1-106` `qwen38-64x32-v2-clean_joint-06.checkpoints.jsonl:1-1174` |
| Guard brackets replay window | PASS | 1,130 in-window polls, maximum 5.428 s | `qwen38-64x32-v2-clean_joint-06.checkpoints.jsonl:1-1174` |
| Independent terminal and delayed GPU observations | PASS | Compute and graphics PID lists checked by NVML on the reserved UUID | `probe-v2-qwen38-07.terminal-gpu-verification.log:1-2` `probe-v2-qwen38-07.post-release-gpu.log:1-2` `qwen38-64x32-v2-clean_joint-06.terminal-gpu-verification.log:1-2` `qwen38-64x32-v2-clean_joint-06.post-release-gpu.log:1-2` |
| CST reservation windows | PASS | 30m and 3h reservation horizons | `probe-v2-qwen38-07.launch.log:1-192` `qwen38-64x32-v2-clean_joint-06.launch.log:1-30` |
| Replay model and configuration | PASS | 64 programs, concurrency 32, Qwen3.8-27B, CleanJoint v9 | `qwen38-64x32-v2-clean_joint-06/contract.json:1-20` |
| Independent trace, NVML and summary counters | PASS | Event counts, SM mean and bins, total GPU blocks and health peak compared | `qwen38-64x32-v2-clean_joint-06/events.jsonl:1-6720` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-06/physical.tsv:101-2921` `qwen38-64x32-v2-clean_joint-06/summary.json:1-24` `qwen38-64x32-v2-clean_joint-06.terminal-audit.log:1-9` |
| Probe exact blocking command and reservation window | PASS | GPU 4, GPU-3e893502-9769-d3ff-450d-2033b31bb63e, wall-clock timeout 30m | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-07.preflight.log:1-50` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-07.launch.log:1-192` |
| Probe clean revision before launch and at terminal | PASS | Expected cd86298d3d08ac4420c5b06cd427160baa5ee19b, porcelain empty | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-07.preflight.log:1-6` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-07.terminal-audit.log:1-4` |
| Probe 5 s guard and session ownership | PASS | 105 polls, 89 with owned PIDs, maximum 5.000174 s | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-07.checkpoints.jsonl:1-106` |
| Probe terminal and follow-up NVML release | PASS | compute [], graphics [], SM 0%, compute [], graphics [], SM 0% | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-07.terminal-audit.log:1-8` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-07.terminal-gpu-verification.log:1-2` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-07.post-release-gpu.log:1-2` |
| Replay exact blocking command and reservation window | PASS | GPU 4, GPU-3e893502-9769-d3ff-450d-2033b31bb63e, wall-clock timeout 3h | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-06.preflight.log:1-49` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-06.launch.log:1-30` |
| Replay clean revision before launch and at terminal | PASS | Expected cd86298d3d08ac4420c5b06cd427160baa5ee19b, porcelain empty | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-06.preflight.log:1-6` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-06.terminal-audit.log:1-4` |
| Replay 5 s guard and session ownership | PASS | 1,173 polls, 1,155 with owned PIDs, maximum 7.486370 s, maximum with an owned GPU PID at either endpoint 5.428367 s, full maximum after replay with empty GPU PID lists | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-06.checkpoints.jsonl:1-1174` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-06.checkpoints.jsonl:1172-1173` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/stage_b_phase_b03_audit.py:170-178` |
| Replay terminal and follow-up NVML release | PASS | compute [], graphics [], SM 0%, compute [], graphics [], SM 0% | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-06.terminal-audit.log:1-9` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-06.terminal-gpu-verification.log:1-2` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-06.post-release-gpu.log:1-2` |
| Historical runner helper hashes | PASS | 4 helper script hashes checked | `stage-b-v24-qwen38-inputs.log:1-5` `probe-v2-qwen38-06.preflight.log:1-48` |
| Replay pairing against 10 baselines | PASS | 10/10 full request and response pairs, plans and cohorts | `qwen38-64x32-v2-clean_joint-06/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-03/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-02/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-01/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/events.jsonl:1-6720` `../../qwen38-agentx64-mori-20261201/pt-04/events.jsonl:1-6583` `../../qwen38-agentx64-mori-20261201/vllm-03/events.jsonl:1-6583` |
| Independent in-flight and full-window NVML recomputation | PASS | Full-window samples 2821, in-flight samples 2736 | `qwen38-64x32-v2-clean_joint-06/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-06/physical.tsv:1-2921` |
| Final independent worktree verification | PASS | cd86298d3d08ac4420c5b06cd427160baa5ee19b, porcelain='' | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/stage-b-v24-dual.selection.log:1-41` |

The longest in-flight first-token or response gap was 70.953 s. The longest trace gap was 142.492 s. The longest consecutive 0% SM span was 140.030 s. The maximum NVML interval was 5.878 s. `qwen38-64x32-v2-clean_joint-06.checkpoints.jsonl:1-1174` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-06/physical.tsv:101-2921`.

The longest guard interval ending inside replay was 5.428 s. The maximum across the full reservation was 7.486 s. `qwen38-64x32-v2-clean_joint-06.checkpoints.jsonl:565-566` `qwen38-64x32-v2-clean_joint-06.terminal-audit.log:1-9`.

## Probe 07 parity

Physical GPU 4 (GPU-3e893502-9769-d3ff-450d-2033b31bb63e). Scheduler exit=0. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-07.launch.log:1-192`  
external_restore_observed=PASS (True). `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-07/generation-host.json:1-185`  
both_full_boundaries_external=PASS (True). `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-07/generation-host.json:1-185`  
identical_continuation=PASS (True). `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-07/generation-host.json:1-185`  
distinct_cold_outputs=PASS (True). `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-07/generation-host.json:1-185`  
usable_gpu_slots=PASS (1483). `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-07/ready.metrics:567-567`  
Checks passed=5/5. Probe contract verified=True. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-07/contract.json:1-16`  
Child exits={"generation-host": 0, "engine": 0}. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-07/process-exits.json:1-4`  
Guard polls=105, owned polls=89, max interval=5.000174s, errors=0, stalls=0, foreign=[], unresolved=[]. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-07.checkpoints.jsonl:1-106`  
Terminal and follow-up verification. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-07.terminal-audit.log:1-8` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-07.terminal-gpu-verification.log:1-2` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-07.post-release-gpu.log:1-2`  
Exact and operational checks {"zero_scheduler_exit": true, "five_second_guard": true, "terminal_release": true, "clean_tree": true, "exact_gates": true, "contract": true, "child_exits": true}.  
Parity gate PASS.  


| Branch | Prompt tokens | Continuation tokens | Pressure requests | Cold / post-pressure cached tokens | External hit tokens | H2D blocks |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 12558 | 16 | 12 | 0 / 12,544 | 12,544 | 19 |
| 2 | 12556 | 16 | 12 | 0 / 12,544 | 12,544 | 19 |

Shared boundary measured 12,544 tokens. `probe-v2-qwen38-07/generation-host.json:1-185`.

GPU release evidence `probe-v2-qwen38-07.terminal-audit.log:1-8` `probe-v2-qwen38-07.terminal-gpu-verification.log:1-2` `probe-v2-qwen38-07.post-release-gpu.log:1-2`.

The 5 s guard recorded 105 ownership polls, including 89 with an owned GPU PID. Maximum observed interval 5.000 s. Invalid PID attributions 0. `probe-v2-qwen38-07.checkpoints.jsonl:1-106` `probe-v2-qwen38-07.checkpoints.jsonl:88-89`.

### Probe comparison deltas

Each delta is Probe 07 minus the named probe.

| Baseline | Branch | Post-pressure cached tokens Δ | External hit tokens Δ | H2D blocks Δ | Evidence |
| --- | --- | --- | --- | --- | --- |
| 06 | 1 | +0 | +0 | +0 | `probe-v2-qwen38-07/generation-host.json:1-185` `probe-v2-qwen38-06/generation-host.json:1-185` |
| 06 | 2 | +0 | +0 | +0 | `probe-v2-qwen38-07/generation-host.json:1-185` `probe-v2-qwen38-06/generation-host.json:1-185` |
| 05 | 1 | +0 | +0 | +0 | `probe-v2-qwen38-07/generation-host.json:1-185` `probe-v2-qwen38-05/generation-host.json:1-185` |
| 05 | 2 | +12,544 | +12,544 | +19 | `probe-v2-qwen38-07/generation-host.json:1-185` `probe-v2-qwen38-05/generation-host.json:1-185` |
| 04 | 1 | +0 | +0 | +0 | `probe-v2-qwen38-07/generation-host.json:1-185` `probe-v2-qwen38-04/generation-host.json:1-185` |
| 04 | 2 | +0 | +0 | +0 | `probe-v2-qwen38-07/generation-host.json:1-185` `probe-v2-qwen38-04/generation-host.json:1-185` |

## Performance and cache

HBM and external hit rates use the same prefix-query token denominator. Total hit rate sums the two numerators. H2D counts completed restores. `QWEN38_64X32_V2_ATTEMPT02_REPORT.md:27-29`.

Attempt 01 includes 15 runner health samples with foreign GPU PIDs. MORI 11 recorded one periodic nvidia-smi health-query timeout. Its independent NVML series supplies its SM and memory figures. `QWEN38_64X32_V2_ATTEMPT01_REPORT.md:3-5` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/monitor-error.log:1-1` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/physical.tsv:94-2741`.

| Arm | Makespan (s) | Mean JCT (s) | HBM / external / total hit | H2D blocks | Preemptions | Evidence |
| --- | --- | --- | --- | --- | --- | --- |
| CleanJoint Att06 | 5,648.65 | 2,240.32 | 72.86% / 18.09% / 90.95% | 28,715 | 0 | `qwen38-64x32-v2-clean_joint-06/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-06/terminal.metrics:41-128` |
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
| CleanJoint Att06 | 2,821 | 86.33% | 101 (3.58%) / 554 (19.64%) / 2,166 (76.78%) | 130,961.06 | 552 | 2,606.30 / 167.07 | `qwen38-64x32-v2-clean_joint-06/physical.tsv:101-2921` `qwen38-64x32-v2-clean_joint-06/engine.log:323-3939` |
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
| CleanJoint Att06 | 0.97 / 157.10 / 681.21 / 2,272.20 | 43.011 / 123.037 | 47,527.61 / 47,351.21 | `qwen38-64x32-v2-clean_joint-06/events.jsonl:106-6717` `qwen38-64x32-v2-clean_joint-06/terminal.metrics:529-529` |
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
| CleanJoint Att06 | 13.05 / 31 | 0.26 / 3 | 8.92 / 20 | 59.47 / 93.9 | 33.43 | `qwen38-64x32-v2-clean_joint-06/engine.log:323-3939` `qwen38-64x32-v2-clean_joint-06/terminal.metrics:419-442` |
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

## Active-window SM

In-flight samples include 0% readings while at least one request is outstanding. The request span covers the first send through the last response. `stage_b_v24_gemma_audit.py:45-64`.


| Arm | Request span mean / samples | In-flight mean / samples / zeros | Positive-only mean / samples | Evidence |
| --- | --- | --- | --- | --- |
| CleanJoint Att06 | 86.33% / 2,821 | 88.99% / 2,736 / 17 | 89.53% / 2,720 | `qwen38-64x32-v2-clean_joint-06/events.jsonl:1-6720` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-06/physical.tsv:101-2921` |
| CleanJoint Att05 | 95.28% / 2,674 | 97.63% / 2,605 / 6 | 97.80% / 2,605 | `qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-05/physical.tsv:96-2769` |
| CleanJoint Att03 | 98.34% / 4,455 | 99.78% / 4,389 / 6 | 99.91% / 4,385 | `qwen38-64x32-v2-clean_joint-03/events.jsonl:1-6720` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-03/physical.tsv:91-4545` |
| CleanJoint Att02 | 96.86% / 3,036 | 99.64% / 2,949 / 4 | 99.72% / 2,949 | `qwen38-64x32-v2-clean_joint-02/events.jsonl:1-6720` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-02/physical.tsv:121-3156` |
| CleanJoint Att01 | 98.43% / 4,759 | 99.77% / 4,691 / 7 | 99.90% / 4,689 | `qwen38-64x32-v2-clean_joint-01/events.jsonl:1-6720` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-01/physical.tsv:146-4904` |
| MORI 11 | 97.04% / 2,648 | 99.64% / 2,577 / 4 | 99.76% / 2,576 | `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/events.jsonl:1-6720` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/qwen38-64x32-p0-11/physical.tsv:94-2741` |
| MORI 04 | 97.34% / 3,137 | 99.46% / 3,070 / 5 | 99.59% / 3,066 | `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/events.jsonl:1-6720` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/qwen38-64x32-p0-04/physical.tsv:90-3226` |
| MORI 05 | 95.82% / 3,263 | 97.37% / 3,210 / 10 | 97.68% / 3,201 | `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/events.jsonl:1-6720` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/qwen38-64x32-p0-05/physical.tsv:100-3362` |
| MORI 08 | 97.82% / 3,293 | 99.82% / 3,226 / 3 | 99.86% / 3,226 | `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/events.jsonl:1-6720` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/qwen38-64x32-p0-08/physical.tsv:101-3393` |
| PT | 96.79% / 3,420 | 98.70% / 3,351 / 39 | 99.85% / 3,315 | `../../qwen38-agentx64-mori-20261201/pt-04/events.jsonl:1-6583` `/data/zx/agent-kvc/results/qwen38-agentx64-mori-20261201/pt-04/physical.tsv:103-3522` |
| Vanilla | 97.35% / 6,244 | 98.35% / 6,178 / 86 | 99.73% / 6,095 | `../../qwen38-agentx64-mori-20261201/vllm-03/events.jsonl:1-6583` `/data/zx/agent-kvc/results/qwen38-agentx64-mori-20261201/vllm-03/physical.tsv:104-6347` |

## Replay input pairing and comparison

Send keys include source key, request ID, prompt SHA-256, and input and output token targets. Response cache differences use paired request IDs, source keys, and realized token counts. Weighted cache change uses total paired input tokens. `stage_b_v234_replay_audit.py:47-52` `qwen38-64x32-v2-clean_joint-01/report_metrics.py:194-211`.

| Baseline | Pairs | Plan / cohort | Makespan Δ (s / %) | Gained / same / lost | Zero→hit / hit→zero | Gross gained / lost tokens | Net cached tokens | Weighted Δ | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CleanJoint Att05 | 2,151 | match / match | +297.53 / +5.56% | 156 / 1,859 / 136 | 52 / 33 | 3,944,304 / 2,470,384 | +1,473,920 | +0.93 pp | `qwen38-64x32-v2-clean_joint-06/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` |
| CleanJoint Att03 | 2,151 | match / match | -3,265.70 / -36.63% | 737 / 1,354 / 60 | 591 / 8 | 39,812,304 / 678,944 | +39,133,360 | +24.62 pp | `qwen38-64x32-v2-clean_joint-06/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-03/events.jsonl:1-6720` |
| CleanJoint Att02 | 2,151 | match / match | -455.14 / -7.46% | 174 / 1,846 / 131 | 171 / 23 | 12,951,680 / 1,659,728 | +11,291,952 | +7.10 pp | `qwen38-64x32-v2-clean_joint-06/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-02/events.jsonl:1-6720` |
| CleanJoint Att01 | 2,151 | match / match | -3,917.74 / -40.95% | 603 / 1,474 / 74 | 600 / 9 | 45,640,560 / 636,608 | +45,003,952 | +28.31 pp | `qwen38-64x32-v2-clean_joint-06/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-01/events.jsonl:1-6720` |
| MORI 11 | 2,151 | match / match | +333.83 / +6.28% | 77 / 1,900 / 174 | 72 / 44 | 5,946,640 / 2,987,824 | +2,958,816 | +1.86 pp | `qwen38-64x32-v2-clean_joint-06/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/events.jsonl:1-6720` |
| MORI 04 | 2,151 | match / match | -658.25 / -10.44% | 227 / 1,792 / 132 | 213 / 26 | 15,476,944 / 1,925,504 | +13,551,440 | +8.52 pp | `qwen38-64x32-v2-clean_joint-06/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/events.jsonl:1-6720` |
| MORI 05 | 2,151 | match / match | -919.49 / -14.00% | 294 / 1,739 / 118 | 227 / 22 | 17,221,344 / 1,610,336 | +15,611,008 | +9.82 pp | `qwen38-64x32-v2-clean_joint-06/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/events.jsonl:1-6720` |
| MORI 08 | 2,151 | match / match | -966.28 / -14.61% | 247 / 1,775 / 129 | 241 / 34 | 18,284,448 / 2,422,560 | +15,861,888 | +9.98 pp | `qwen38-64x32-v2-clean_joint-06/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/events.jsonl:1-6720` |
| PT | 2,151 | match / match | -1,196.48 / -17.48% | 265 / 1,779 / 107 | 260 / 19 | 19,748,176 / 1,398,656 | +18,349,520 | +11.54 pp | `qwen38-64x32-v2-clean_joint-06/events.jsonl:1-6720` `../../qwen38-agentx64-mori-20261201/pt-04/events.jsonl:1-6583` |
| Vanilla | 2,151 | match / match | -6,887.03 / -54.94% | 974 / 1,131 / 46 | 966 / 9 | 72,501,968 / 660,128 | +71,841,840 | +45.19 pp | `qwen38-64x32-v2-clean_joint-06/events.jsonl:1-6720` `../../qwen38-agentx64-mori-20261201/vllm-03/events.jsonl:1-6583` |

## Performance deltas

Deltas are Attempt 06 minus the baseline. Rate and utilization deltas are in percentage points.


| Baseline | Mean JCT Δ (s / %) | HBM / external / total Δ (pp) | H2D / preemption Δ | Mean SM Δ (pp) | Prompt / generation Δ (tok/s) | Evidence |
| --- | --- | --- | --- | --- | --- | --- |
| CleanJoint Att05 | +199.17 / +9.76% | -1.18 / +2.11 / +0.93 | +4,321 / +0 | -8.95 | -409.05 / -8.23 | `qwen38-64x32-v2-clean_joint-06/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-05/physical.tsv:96-2769` `qwen38-64x32-v2-clean_joint-05/engine.log:327-3876` |
| CleanJoint Att03 | -1,570.00 / -41.20% | +31.75 / -7.13 / +24.62 | -13,733 / +0 | -12.02 | -3,440.83 / +62.90 | `qwen38-64x32-v2-clean_joint-06/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-03/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-03/physical.tsv:91-4545` `qwen38-64x32-v2-clean_joint-03/engine.log:323-4765` |
| CleanJoint Att02 | -135.03 / -5.68% | +46.05 / -38.95 / +7.10 | -22,710 / +0 | -10.53 | -1,694.64 / +12.64 | `qwen38-64x32-v2-clean_joint-06/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-02/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-02/physical.tsv:121-3156` `qwen38-64x32-v2-clean_joint-02/engine.log:320-4049` |
| CleanJoint Att01 | -1,866.45 / -45.45% | +47.23 / -18.92 / +28.31 | -10,124 / +0 | -12.11 | -3,644.79 / +70.03 | `qwen38-64x32-v2-clean_joint-06/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-01/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-01/physical.tsv:146-4904` `qwen38-64x32-v2-clean_joint-01/engine.log:317-4919` |
| MORI 11 | +135.22 / +6.42% | +2.15 / -0.29 / +1.86 | -5,036 / +0 | -10.72 | -722.68 / -9.88 | `qwen38-64x32-v2-clean_joint-06/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/physical.tsv:94-2741` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/engine.log:326-3860` |
| MORI 04 | -254.87 / -10.21% | +57.08 / -48.55 / +8.52 | -110,640 / +0 | -11.01 | -1,870.50 / +19.33 | `qwen38-64x32-v2-clean_joint-06/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/physical.tsv:90-3226` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/engine.log:305-4095` |
| MORI 05 | -381.52 / -14.55% | +71.35 / -61.53 / +9.82 | -137,699 / +0 | -9.49 | -1,986.35 / +25.91 | `qwen38-64x32-v2-clean_joint-06/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/physical.tsv:100-3362` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/engine.log:324-4181` |
| MORI 08 | -432.19 / -16.17% | +3.20 / +6.78 / +9.98 | +14,870 / +0 | -11.50 | -2,032.70 / +25.67 | `qwen38-64x32-v2-clean_joint-06/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/physical.tsv:101-3393` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/engine.log:321-4184` |
| PT | -522.56 / -18.91% | +57.20 / -45.65 / +11.54 | -106,802 / -23 | -10.46 | -2,235.79 / +30.69 | `qwen38-64x32-v2-clean_joint-06/events.jsonl:1-6720` `../../qwen38-agentx64-mori-20261201/pt-04/events.jsonl:1-6583` `../../qwen38-agentx64-mori-20261201/pt-04/physical.tsv:103-3522` `../../qwen38-agentx64-mori-20261201/pt-04/engine.log:328-4359` |
| Vanilla | -3,342.88 / -59.87% | +62.44 / -17.25 / +45.19 | -47,060 / -55 | -11.02 | -4,312.95 / +93.08 | `qwen38-64x32-v2-clean_joint-06/events.jsonl:1-6720` `../../qwen38-agentx64-mori-20261201/vllm-03/events.jsonl:1-6583` `../../qwen38-agentx64-mori-20261201/vllm-03/physical.tsv:104-6347` `../../qwen38-agentx64-mori-20261201/vllm-03/engine.log:322-5324` |

### Latency, decode and GPU memory deltas


| Baseline | TTFT P50 / P95 / P99 / max Δ (s) | TPOT P50 / P95 Δ (ms) | Client / engine decode sum Δ (s) | Peak replay memory Δ (MiB) | Evidence |
| --- | --- | --- | --- | --- | --- |
| CleanJoint Att05 | +0.10 / +3.01 / +145.38 / +631.90 | +0.835 / +19.222 | +1,528.53 / +1,493.43 | +1,112.00 | `qwen38-64x32-v2-clean_joint-06/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-06/terminal.metrics:529-529` `qwen38-64x32-v2-clean_joint-06/physical.tsv:101-2921` `qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-05/terminal.metrics:529-529` `qwen38-64x32-v2-clean_joint-05/physical.tsv:96-2769` |
| CleanJoint Att03 | -40.49 / -31.64 / +351.76 / +1,568.19 | -46.360 / -101.328 | -42,172.34 / -42,170.01 | +1,112.00 | `qwen38-64x32-v2-clean_joint-06/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-06/terminal.metrics:529-529` `qwen38-64x32-v2-clean_joint-06/physical.tsv:101-2921` `qwen38-64x32-v2-clean_joint-03/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-03/terminal.metrics:529-529` `qwen38-64x32-v2-clean_joint-03/physical.tsv:91-4545` |
| CleanJoint Att02 | -3.49 / -66.75 / +316.12 / +1,673.67 | -12.445 / -37.340 | -13,323.78 / -13,323.36 | +991.94 | `qwen38-64x32-v2-clean_joint-06/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-06/terminal.metrics:529-529` `qwen38-64x32-v2-clean_joint-06/physical.tsv:101-2921` `qwen38-64x32-v2-clean_joint-02/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-02/terminal.metrics:529-529` `qwen38-64x32-v2-clean_joint-02/physical.tsv:121-3156` |
| CleanJoint Att01 | -41.31 / -46.74 / +198.52 / +1,160.65 | -64.092 / -104.375 | -46,790.58 / -46,748.18 | -8,747.50 | `qwen38-64x32-v2-clean_joint-06/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-06/terminal.metrics:529-529` `qwen38-64x32-v2-clean_joint-06/physical.tsv:101-2921` `qwen38-64x32-v2-clean_joint-01/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-01/terminal.metrics:529-529` `qwen38-64x32-v2-clean_joint-01/physical.tsv:146-4904` |
| MORI 11 | +0.45 / +61.48 / -188.62 / -375.06 | +1.611 / -1.767 | -2,506.72 / -2,589.52 | +1,078.00 | `qwen38-64x32-v2-clean_joint-06/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-06/terminal.metrics:529-529` `qwen38-64x32-v2-clean_joint-06/physical.tsv:101-2921` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/terminal.metrics:529-529` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/physical.tsv:94-2741` |
| MORI 04 | -9.44 / -67.68 / +381.98 / +1,928.96 | -26.606 / -33.112 | -17,054.46 / -16,953.51 | +992.00 | `qwen38-64x32-v2-clean_joint-06/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-06/terminal.metrics:529-529` `qwen38-64x32-v2-clean_joint-06/physical.tsv:101-2921` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/terminal.metrics:529-529` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/physical.tsv:90-3226` |
| MORI 05 | -9.91 / -51.02 / +355.10 / +1,855.69 | -37.908 / -38.131 | -25,410.08 / -25,274.15 | +992.00 | `qwen38-64x32-v2-clean_joint-06/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-06/terminal.metrics:529-529` `qwen38-64x32-v2-clean_joint-06/physical.tsv:101-2921` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/terminal.metrics:529-529` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/physical.tsv:100-3362` |
| MORI 08 | +0.50 / +55.17 / -570.52 / -983.05 | -19.532 / -56.340 | -18,988.04 / -19,080.74 | +1,078.00 | `qwen38-64x32-v2-clean_joint-06/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-06/terminal.metrics:529-529` `qwen38-64x32-v2-clean_joint-06/physical.tsv:101-2921` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/terminal.metrics:529-529` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/physical.tsv:101-3393` |
| PT | -1.02 / -156.59 / +353.19 / +1,927.67 | -26.847 / -89.300 | -26,557.83 / -26,774.67 | +486.00 | `qwen38-64x32-v2-clean_joint-06/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-06/terminal.metrics:529-529` `qwen38-64x32-v2-clean_joint-06/physical.tsv:101-2921` `../../qwen38-agentx64-mori-20261201/pt-04/events.jsonl:1-6583` `../../qwen38-agentx64-mori-20261201/pt-04/engine.metrics:75374-75374` `../../qwen38-agentx64-mori-20261201/pt-04/physical.tsv:103-3522` |
| Vanilla | -92.10 / -5.91 / +502.71 / +2,075.90 | -141.518 / -279.873 | -111,461.49 / -111,680.87 | +526.00 | `qwen38-64x32-v2-clean_joint-06/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-06/terminal.metrics:529-529` `qwen38-64x32-v2-clean_joint-06/physical.tsv:101-2921` `../../qwen38-agentx64-mori-20261201/vllm-03/events.jsonl:1-6583` `../../qwen38-agentx64-mori-20261201/vllm-03/engine.metrics:137126-137126` `../../qwen38-agentx64-mori-20261201/vllm-03/physical.tsv:104-6347` |

### Queue, KV utilization and SM distribution deltas


| Baseline | Waiting mean / peak Δ | Deferred mean / peak Δ | Running mean / peak Δ | KV usage mean / peak Δ (pp) | Mean queue time Δ (s) | SM bin count Δ (0% / 1–89% / ≥90%) | SM bin share Δ (pp) | NVML / engine sample count Δ | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CleanJoint Att05 | +1.35 / -13.00 | -0.06 / -1.00 | -0.16 / +1.00 | -2.18 / +1.20 | +4.86 | +32 / +406 / -291 | +1.00 / +14.10 / -15.10 | +147 / +26 | `qwen38-64x32-v2-clean_joint-06/engine.log:323-3939` `qwen38-64x32-v2-clean_joint-06/physical.tsv:101-2921` `qwen38-64x32-v2-clean_joint-06/terminal.metrics:419-442` `qwen38-64x32-v2-clean_joint-05/engine.log:327-3876` `qwen38-64x32-v2-clean_joint-05/physical.tsv:96-2769` `qwen38-64x32-v2-clean_joint-05/terminal.metrics:419-442` |
| CleanJoint Att03 | -2.05 / -16.00 | -0.32 / -2.00 | -1.85 / +1.00 | -14.65 / -0.20 | -28.49 | +31 / +543 / -2,208 | +2.01 / +19.39 / -21.40 | -1,634 / -333 | `qwen38-64x32-v2-clean_joint-06/engine.log:323-3939` `qwen38-64x32-v2-clean_joint-06/physical.tsv:101-2921` `qwen38-64x32-v2-clean_joint-06/terminal.metrics:419-442` `qwen38-64x32-v2-clean_joint-03/engine.log:323-4765` `qwen38-64x32-v2-clean_joint-03/physical.tsv:91-4545` `qwen38-64x32-v2-clean_joint-03/terminal.metrics:419-442` |
| CleanJoint Att02 | +1.78 / -13.00 | -0.10 / -2.00 | -1.75 / +1.00 | -11.85 / -0.20 | +2.27 | +14 / +530 / -759 | +0.71 / +18.85 / -19.56 | -215 / -45 | `qwen38-64x32-v2-clean_joint-06/engine.log:323-3939` `qwen38-64x32-v2-clean_joint-06/physical.tsv:101-2921` `qwen38-64x32-v2-clean_joint-06/terminal.metrics:419-442` `qwen38-64x32-v2-clean_joint-02/engine.log:320-4049` `qwen38-64x32-v2-clean_joint-02/physical.tsv:121-3156` `qwen38-64x32-v2-clean_joint-02/terminal.metrics:419-442` |
| CleanJoint Att01 | -2.40 / -16.00 | -0.60 / -4.00 | -1.68 / +0.00 | -14.85 / -0.30 | -34.67 | +31 / +537 / -2,506 | +2.11 / +19.28 / -21.39 | -1,938 / -398 | `qwen38-64x32-v2-clean_joint-06/engine.log:323-3939` `qwen38-64x32-v2-clean_joint-06/physical.tsv:101-2921` `qwen38-64x32-v2-clean_joint-06/terminal.metrics:419-442` `qwen38-64x32-v2-clean_joint-01/engine.log:317-4919` `qwen38-64x32-v2-clean_joint-01/physical.tsv:146-4904` `qwen38-64x32-v2-clean_joint-01/terminal.metrics:419-442` |
| MORI 11 | +12.60 / +4.00 | +0.19 / +0.00 | -1.04 / -15.00 | -4.45 / +2.50 | +4.99 | +29 / +541 / -397 | +0.86 / +19.15 / -20.01 | +173 / +31 | `qwen38-64x32-v2-clean_joint-06/engine.log:323-3939` `qwen38-64x32-v2-clean_joint-06/physical.tsv:101-2921` `qwen38-64x32-v2-clean_joint-06/terminal.metrics:419-442` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/engine.log:326-3860` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/physical.tsv:94-2741` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/terminal.metrics:419-442` |
| MORI 04 | +12.54 / +2.00 | +0.08 / +1.00 | -1.90 / +1.00 | -20.77 / -1.30 | +0.62 | +30 / +513 / -859 | +1.32 / +18.33 / -19.65 | -316 / -72 | `qwen38-64x32-v2-clean_joint-06/engine.log:323-3939` `qwen38-64x32-v2-clean_joint-06/physical.tsv:101-2921` `qwen38-64x32-v2-clean_joint-06/terminal.metrics:419-442` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/engine.log:305-4095` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/physical.tsv:90-3226` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/terminal.metrics:419-442` |
| MORI 05 | +12.51 / +2.00 | +0.02 / +1.00 | -2.72 / +1.00 | -16.80 / -0.20 | +0.82 | +39 / +334 / -815 | +1.68 / +12.90 / -14.58 | -442 / -101 | `qwen38-64x32-v2-clean_joint-06/engine.log:323-3939` `qwen38-64x32-v2-clean_joint-06/physical.tsv:101-2921` `qwen38-64x32-v2-clean_joint-06/terminal.metrics:419-442` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/engine.log:324-4181` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/physical.tsv:100-3362` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/terminal.metrics:419-442` |
| MORI 08 | +12.51 / +4.00 | +0.21 / +1.00 | -1.77 / -15.00 | -8.83 / +0.60 | -3.89 | +34 / +541 / -1,047 | +1.55 / +19.24 / -20.79 | -472 / -100 | `qwen38-64x32-v2-clean_joint-06/engine.log:323-3939` `qwen38-64x32-v2-clean_joint-06/physical.tsv:101-2921` `qwen38-64x32-v2-clean_joint-06/terminal.metrics:419-442` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/engine.log:321-4184` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/physical.tsv:101-3393` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/terminal.metrics:419-442` |
| PT | +11.74 / -2.00 | +0.01 / -2.00 | -2.62 / -1.00 | -16.16 / -5.90 | -3.41 | -4 / +544 / -1,139 | +0.51 / +19.35 / -19.86 | -599 / -124 | `qwen38-64x32-v2-clean_joint-06/engine.log:323-3939` `qwen38-64x32-v2-clean_joint-06/physical.tsv:101-2921` `qwen38-64x32-v2-clean_joint-06/terminal.metrics:419-442` `../../qwen38-agentx64-mori-20261201/pt-04/engine.log:328-4359` `../../qwen38-agentx64-mori-20261201/pt-04/physical.tsv:103-3522` `../../qwen38-agentx64-mori-20261201/pt-04/engine.metrics:75264-75287` |
| Vanilla | -0.83 / -13.00 | +0.14 / +1.00 | -4.66 / +0.00 | -26.87 / -6.10 | -47.01 | -48 / +514 / -3,889 | +1.19 / +19.00 / -20.19 | -3,423 / -694 | `qwen38-64x32-v2-clean_joint-06/engine.log:323-3939` `qwen38-64x32-v2-clean_joint-06/physical.tsv:101-2921` `qwen38-64x32-v2-clean_joint-06/terminal.metrics:419-442` `../../qwen38-agentx64-mori-20261201/vllm-03/engine.log:322-5324` `../../qwen38-agentx64-mori-20261201/vllm-03/physical.tsv:104-6347` `../../qwen38-agentx64-mori-20261201/vllm-03/engine.metrics:137016-137039` |

### SM deltas by request activity


| Baseline | Replay / request span / in-flight / positive-only Δ (pp) | Evidence |
| --- | --- | --- |
| CleanJoint Att05 | -8.95 / -8.95 / -8.63 / -8.27 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-06/physical.tsv:101-2921` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-05/physical.tsv:96-2769` |
| CleanJoint Att03 | -12.02 / -12.02 / -10.79 / -10.38 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-06/physical.tsv:101-2921` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-03/physical.tsv:91-4545` |
| CleanJoint Att02 | -10.53 / -10.53 / -10.64 / -10.19 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-06/physical.tsv:101-2921` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-02/physical.tsv:121-3156` |
| CleanJoint Att01 | -12.11 / -12.11 / -10.78 / -10.37 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-06/physical.tsv:101-2921` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-01/physical.tsv:146-4904` |
| MORI 11 | -10.72 / -10.72 / -10.64 / -10.22 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-06/physical.tsv:101-2921` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/qwen38-64x32-p0-11/physical.tsv:94-2741` |
| MORI 04 | -11.01 / -11.01 / -10.47 / -10.06 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-06/physical.tsv:101-2921` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/qwen38-64x32-p0-04/physical.tsv:90-3226` |
| MORI 05 | -9.49 / -9.49 / -8.38 / -8.14 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-06/physical.tsv:101-2921` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/qwen38-64x32-p0-05/physical.tsv:100-3362` |
| MORI 08 | -11.50 / -11.50 / -10.82 / -10.32 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-06/physical.tsv:101-2921` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/qwen38-64x32-p0-08/physical.tsv:101-3393` |
| PT | -10.46 / -10.46 / -9.70 / -10.32 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-06/physical.tsv:101-2921` `/data/zx/agent-kvc/results/qwen38-agentx64-mori-20261201/pt-04/physical.tsv:103-3522` |
| Vanilla | -11.02 / -11.02 / -9.36 / -10.19 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-06/physical.tsv:101-2921` `/data/zx/agent-kvc/results/qwen38-agentx64-mori-20261201/vllm-03/physical.tsv:104-6347` |

## Engine and terminal diagnostics

The engine recorded 10 warning-level lines, 11 TorchInductor missing-cubin messages, 11 traceback headers, and 0 HTTP 4xx/5xx lines. `qwen38-64x32-v2-clean_joint-06/engine.log:1-3967`.

Expected process diagnostics `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-06/engine.log:120-120` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-06/engine.log:130-130` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-06/engine.log:137-137` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-06/engine.log:144-144` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-06/engine.log:151-151` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-06/engine.log:158-158` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-06/engine.log:165-165` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-06/engine.log:172-172` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-06/engine.log:179-179` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-06/engine.log:186-186` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-06/engine.log:193-193` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-06/observer.log:1-6`.

Full-precision metrics, comparison deltas and source line numbers `qwen38-64x32-v2-clean_joint-06.audit-metrics.json:1-5672`.
