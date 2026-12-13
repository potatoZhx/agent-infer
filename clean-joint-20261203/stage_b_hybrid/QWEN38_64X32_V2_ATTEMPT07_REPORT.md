# Qwen3.8-27B AgentX 64/32 · CleanJoint Stage B v2.5 Attempt 07

**Phase B FAIL.** Physical GPU 5 recorded 2,151 responses across 64 completed programs. Replay makespan was 7,861.46 s. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-07/summary.json` (missing).

## Run contract and terminal audit

```bash
/usr/bin/gpu run -G 5 -t 30m -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe_qwen38_v2.py 08
/usr/bin/gpu run -G 5 -t 3h -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/run_stage_b_v2.py qwen38-64x32 clean_joint 07
```

`probe-v2-qwen38-08.preflight.log:1-53` `qwen38-64x32-v2-clean_joint-07.preflight.log:1-52` `qwen38-64x32-v2-clean_joint-07/contract.json:1-20`


| Gate | Verdict | Observed | Evidence |
| --- | --- | --- | --- |
| Probe 08 parity | PASS | 5/5 | `probe-v2-qwen38-08.parity-audit.log:1-12` |
| Request count | FAIL | 2,151 / 2,151 | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-07/summary.json` (missing) |
| Completed programs | FAIL | 64 / 64 | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-07/summary.json` (missing) |
| Usable GPU slots | FAIL | 1483 / 1,483 | `qwen38-64x32-v2-clean_joint-07/ready.metrics:567-567` `qwen38-64x32-v2-clean_joint-07/summary.json` (missing) |
| Replay trace and releases | PASS | 2,151 sends, 137 releases, terminal programs empty=True | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-07/programs-terminal.json:1-1` |
| Zero trace, engine and guard errors | PASS | 0 trace, 0 process log, 0 guard, 0 runner monitor | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-07/engine.log:1-4515` `qwen38-64x32-v2-clean_joint-07.checkpoints.jsonl:1-1612` `qwen38-64x32-v2-clean_joint-07/client.log` (empty) `qwen38-64x32-v2-clean_joint-07/observer.log:1-6` |
| 5 s guard coverage | PASS | 1,611 ownership polls, max 17.823 s apart | `qwen38-64x32-v2-clean_joint-07.checkpoints.jsonl:1-1612` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-07/physical.tsv:98-4006` |
| Zero stalls at 180 s | PASS | 0 detected | `qwen38-64x32-v2-clean_joint-07.checkpoints.jsonl:1-1612` `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-07/physical.tsv:98-4006` |
| Zero foreign and unresolved GPU PIDs | FAIL | 1 foreign, 0 unresolved, 133 runner health samples | `qwen38-64x32-v2-clean_joint-07.checkpoints.jsonl:1-1612` `qwen38-64x32-v2-clean_joint-07/health.jsonl:1-133` |
| Clean terminal release and exits | FAIL | compute [], graphics [], scheduler exit=1, child exits={"client": 0, "observer": -2, "engine": 0} | `qwen38-64x32-v2-clean_joint-07.terminal-audit.log:1-9` `qwen38-64x32-v2-clean_joint-07/process-exits.json:1-5` `qwen38-64x32-v2-clean_joint-07.launch.log:1-16` |
| Follow-up GPU verification | PASS | compute [], graphics [] | `qwen38-64x32-v2-clean_joint-07.post-release-gpu.log:1-2` |
| Exact revision, clean worktree and same GPU | PASS | GPU 5, fb3b998783fcede3302b3cd778d95d83f7fb3a18, terminal porcelain='' | `qwen38-64x32-v2-clean_joint-07.preflight.log:1-52` `qwen38-64x32-v2-clean_joint-07/contract.json:1-20` `qwen38-64x32-v2-clean_joint-07.terminal-audit.log:1-9` `probe-v2-qwen38-08/contract.json:1-16` |
| Independent metric recomputation | FAIL | incomplete or mismatched | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-07/summary.json` (missing) `qwen38-64x32-v2-clean_joint-07/terminal.metrics:1-634` |
| Replay event identity | PASS | 2,151 unique first-token IDs, 64 program IDs, 137 release events | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` |
| NVML PID attribution at every guard poll | FAIL | probe 109 polls (92 active), replay 1,611 polls (1,594 active), invalid polls 0 / 70 | `probe-v2-qwen38-08.checkpoints.jsonl:1-110` `qwen38-64x32-v2-clean_joint-07.checkpoints.jsonl:1-1612` |
| Guard brackets replay window | PASS | 1,569 in-window polls, maximum 17.823 s | `qwen38-64x32-v2-clean_joint-07.checkpoints.jsonl:1-1612` |
| Independent terminal and delayed GPU observations | PASS | Compute and graphics PID lists checked by NVML on the reserved UUID | `probe-v2-qwen38-08.terminal-gpu-verification.log:1-2` `probe-v2-qwen38-08.post-release-gpu.log:1-2` `qwen38-64x32-v2-clean_joint-07.terminal-gpu-verification.log:1-2` `qwen38-64x32-v2-clean_joint-07.post-release-gpu.log:1-2` |
| CST reservation windows | PASS | 30m and 3h reservation horizons | `probe-v2-qwen38-08.launch.log:1-192` `qwen38-64x32-v2-clean_joint-07.launch.log:1-16` |
| Replay model and configuration | PASS | 64 programs, concurrency 32, Qwen3.8-27B, CleanJoint v9 | `qwen38-64x32-v2-clean_joint-07/contract.json:1-20` |
| Independent trace, NVML and summary counters | FAIL | Event counts, SM mean and bins, total GPU blocks and health peak compared | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-07/physical.tsv:98-4006` `qwen38-64x32-v2-clean_joint-07/summary.json` (missing) `qwen38-64x32-v2-clean_joint-07.terminal-audit.log:1-9` |
| Probe exact blocking command and reservation window | PASS | GPU 5, GPU-74686e20-1b86-e2b5-32e3-cee14db6d96c, wall-clock timeout 30m | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-08.preflight.log:1-53` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-08.launch.log:1-192` |
| Probe clean revision before launch and at terminal | PASS | Expected fb3b998783fcede3302b3cd778d95d83f7fb3a18, porcelain empty | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-08.preflight.log:1-6` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-08.terminal-audit.log:1-4` |
| Probe 5 s guard and session ownership | PASS | 109 polls, 92 with owned PIDs, maximum 5.000166 s | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-08.checkpoints.jsonl:1-110` |
| Probe terminal and follow-up NVML release | PASS | compute [], graphics [], SM 0%, compute [], graphics [], SM 0% | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-08.terminal-audit.log:1-8` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-08.terminal-gpu-verification.log:1-2` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-08.post-release-gpu.log:1-2` |
| Replay exact blocking command and reservation window | PASS | GPU 5, GPU-74686e20-1b86-e2b5-32e3-cee14db6d96c, wall-clock timeout 3h | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-07.preflight.log:1-52` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-07.launch.log:1-16` |
| Replay clean revision before launch and at terminal | PASS | Expected fb3b998783fcede3302b3cd778d95d83f7fb3a18, porcelain empty | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-07.preflight.log:1-6` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-07.terminal-audit.log:1-4` |
| Replay 5 s guard and session ownership | FAIL | 1,611 polls, 1,594 with owned PIDs, maximum 17.823405 s, maximum with an owned GPU PID at either endpoint 17.823405 s | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-07.checkpoints.jsonl:1-1612` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-07.checkpoints.jsonl:200-201` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/stage_b_phase_b03_audit.py:170-178` |
| Replay terminal and follow-up NVML release | PASS | compute [], graphics [], SM 0%, compute [], graphics [], SM 0% | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-07.terminal-audit.log:1-9` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-07.terminal-gpu-verification.log:1-2` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-07.post-release-gpu.log:1-2` |
| Historical runner helper hashes | PASS | 4 helper script hashes checked in both preflights | `stage-b-v24-qwen38-inputs.log:1-5` `probe-v2-qwen38-08.preflight.log:1-53` `qwen38-64x32-v2-clean_joint-07.preflight.log:1-52` |
| Replay pairing against 11 baselines | PASS | 11/11 full request and response pairs, plans and cohorts | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-06/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-03/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-02/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-01/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/events.jsonl:1-6720` `../../qwen38-agentx64-mori-20261201/pt-04/events.jsonl:1-6583` `../../qwen38-agentx64-mori-20261201/vllm-03/events.jsonl:1-6583` |
| Independent in-flight and full-window NVML recomputation | PASS | Full-window samples 3909, in-flight samples 3796 | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-07/physical.tsv:1-4007` |
| Final independent worktree verification | PASS | fb3b998783fcede3302b3cd778d95d83f7fb3a18, porcelain='' | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/stage-b-v25-dual.selection.log:1-41` |

The longest in-flight first-token or response gap was 54.777 s. The longest trace gap was 155.960 s. The longest consecutive 0% SM span was 152.061 s. The maximum NVML interval was 22.048 s. `qwen38-64x32-v2-clean_joint-07.checkpoints.jsonl:1-1612` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-07/physical.tsv:98-4006`.

The longest guard interval ending inside replay was 17.823 s. The maximum across the full reservation was 17.823 s. `qwen38-64x32-v2-clean_joint-07.checkpoints.jsonl:200-201` `qwen38-64x32-v2-clean_joint-07.terminal-audit.log:1-9`.

## Probe 08 parity

Physical GPU 5 (GPU-74686e20-1b86-e2b5-32e3-cee14db6d96c). Scheduler exit=0. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-08.launch.log:1-192`  
external_restore_observed=PASS (True). `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-08/generation-host.json:1-185`  
both_full_boundaries_external=PASS (True). `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-08/generation-host.json:1-185`  
identical_continuation=PASS (True). `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-08/generation-host.json:1-185`  
distinct_cold_outputs=PASS (True). `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-08/generation-host.json:1-185`  
usable_gpu_slots=PASS (1483). `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-08/ready.metrics:567-567`  
Checks passed=5/5. Probe contract verified=True. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-08/contract.json:1-16`  
Child exits={"generation-host": 0, "engine": 0}. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-08/process-exits.json:1-4`  
Guard polls=109, owned polls=92, max interval=5.000166s, errors=0, stalls=0, foreign=[], unresolved=[]. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-08.checkpoints.jsonl:1-110`  
Terminal and follow-up verification. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-08.terminal-audit.log:1-8` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-08.terminal-gpu-verification.log:1-2` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-08.post-release-gpu.log:1-2`  
Exact and operational checks {"zero_scheduler_exit": true, "five_second_guard": true, "terminal_release": true, "clean_tree": true, "exact_gates": true, "contract": true, "child_exits": true}.  
Parity gate PASS.  


| Branch | Prompt tokens | Continuation tokens | Pressure requests | Cold / post-pressure cached tokens | External hit tokens | H2D blocks |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 12558 | 16 | 12 | 0 / 12,544 | 12,544 | 19 |
| 2 | 12556 | 16 | 12 | 0 / 12,544 | 12,544 | 19 |

Shared boundary measured 12,544 tokens. `probe-v2-qwen38-08/generation-host.json:1-185`.

GPU release evidence `probe-v2-qwen38-08.terminal-audit.log:1-8` `probe-v2-qwen38-08.terminal-gpu-verification.log:1-2` `probe-v2-qwen38-08.post-release-gpu.log:1-2`.

The 5 s guard recorded 109 ownership polls, including 92 with an owned GPU PID. Maximum observed interval 5.000 s. Invalid PID attributions 0. `probe-v2-qwen38-08.checkpoints.jsonl:1-110` `probe-v2-qwen38-08.checkpoints.jsonl:87-88`.

### Probe comparison deltas

Each delta is Probe 08 minus the named probe.

| Baseline | Branch | Post-pressure cached tokens Δ | External hit tokens Δ | H2D blocks Δ | Evidence |
| --- | --- | --- | --- | --- | --- |
| 07 | 1 | +0 | +0 | +0 | `probe-v2-qwen38-08/generation-host.json:1-185` `probe-v2-qwen38-07/generation-host.json:1-185` |
| 07 | 2 | +0 | +0 | +0 | `probe-v2-qwen38-08/generation-host.json:1-185` `probe-v2-qwen38-07/generation-host.json:1-185` |
| 06 | 1 | +0 | +0 | +0 | `probe-v2-qwen38-08/generation-host.json:1-185` `probe-v2-qwen38-06/generation-host.json:1-185` |
| 06 | 2 | +0 | +0 | +0 | `probe-v2-qwen38-08/generation-host.json:1-185` `probe-v2-qwen38-06/generation-host.json:1-185` |
| 05 | 1 | +0 | +0 | +0 | `probe-v2-qwen38-08/generation-host.json:1-185` `probe-v2-qwen38-05/generation-host.json:1-185` |
| 05 | 2 | +12,544 | +12,544 | +19 | `probe-v2-qwen38-08/generation-host.json:1-185` `probe-v2-qwen38-05/generation-host.json:1-185` |
| 04 | 1 | +0 | +0 | +0 | `probe-v2-qwen38-08/generation-host.json:1-185` `probe-v2-qwen38-04/generation-host.json:1-185` |
| 04 | 2 | +0 | +0 | +0 | `probe-v2-qwen38-08/generation-host.json:1-185` `probe-v2-qwen38-04/generation-host.json:1-185` |

## Performance and cache

HBM and external hit rates use the same prefix-query token denominator. Total hit rate sums the two numerators. H2D counts completed restores. `QWEN38_64X32_V2_ATTEMPT02_REPORT.md:27-29`.

Attempt 01 includes 15 runner health samples with foreign GPU PIDs. MORI 11 recorded one periodic nvidia-smi health-query timeout. Its independent NVML series supplies its SM and memory figures. `QWEN38_64X32_V2_ATTEMPT01_REPORT.md:3-5` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/monitor-error.log:1-1` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/physical.tsv:94-2741`.

Attempt 07 metrics are descriptive following failed validation. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720`.

| Arm | Makespan (s) | Mean JCT (s) | HBM / external / total hit | H2D blocks | Preemptions | Evidence |
| --- | --- | --- | --- | --- | --- | --- |
| CleanJoint Att07 | 7,861.46 | 3,263.24 | 46.48% / 27.55% / 74.03% | 51,383 | 4 | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-07/terminal.metrics:41-128` |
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
| CleanJoint Att07 | 3,909 | 96.63% | 116 (2.97%) / 43 (1.10%) / 3,750 (95.93%) | 132,008.62 | 769 | 5,367.79 / 119.90 | `qwen38-64x32-v2-clean_joint-07/physical.tsv:98-4006` `qwen38-64x32-v2-clean_joint-07/engine.log:327-4487` |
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
| CleanJoint Att07 | 23.40 / 140.36 / 208.37 / 504.87 | 78.284 / 199.211 | 77,088.72 / 76,855.93 | `qwen38-64x32-v2-clean_joint-07/events.jsonl:106-6717` `qwen38-64x32-v2-clean_joint-07/terminal.metrics:529-529` |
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
| CleanJoint Att07 | 13.70 / 46 | 0.53 / 5 | 10.62 / 18 | 72.92 / 94.5 | 48.94 | `qwen38-64x32-v2-clean_joint-07/engine.log:327-4487` `qwen38-64x32-v2-clean_joint-07/terminal.metrics:419-442` |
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

In-flight samples include 0% readings while at least one request is outstanding. The request span covers the first send through the last response. `stage_b_v25_gemma_audit.py:45-64`.


| Arm | Request span mean / samples | In-flight mean / samples / zeros | Positive-only mean / samples | Evidence |
| --- | --- | --- | --- | --- |
| CleanJoint Att07 | 96.63% / 3,909 | 99.45% / 3,796 / 6 | 99.58% / 3,793 | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-07/physical.tsv:98-4006` |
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
| CleanJoint Att06 | 2,151 | match / match | — | 101 / 1,434 / 616 | 29 / 400 | 2,011,744 / 28,904,512 | -26,892,768 | -16.92 pp | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-06/events.jsonl:1-6720` |
| CleanJoint Att05 | 2,151 | match / match | — | 115 / 1,425 / 611 | 38 / 390 | 2,718,912 / 28,137,760 | -25,418,848 | -15.99 pp | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` |
| CleanJoint Att03 | 2,151 | match / match | — | 547 / 1,247 / 357 | 439 / 227 | 29,354,528 / 17,113,936 | +12,240,592 | +7.70 pp | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-03/events.jsonl:1-6720` |
| CleanJoint Att02 | 2,151 | match / match | — | 123 / 1,459 / 569 | 122 / 345 | 9,326,464 / 24,927,280 | -15,600,816 | -9.81 pp | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-02/events.jsonl:1-6720` |
| CleanJoint Att01 | 2,151 | match / match | — | 432 / 1,362 / 357 | 432 / 212 | 32,949,952 / 14,838,768 | +18,111,184 | +11.39 pp | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-01/events.jsonl:1-6720` |
| MORI 11 | 2,151 | match / match | — | 59 / 1,457 / 635 | 53 / 396 | 4,375,504 / 28,309,456 | -23,933,952 | -15.06 pp | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/events.jsonl:1-6720` |
| MORI 04 | 2,151 | match / match | — | 165 / 1,441 / 545 | 156 / 340 | 11,261,376 / 24,602,704 | -13,341,328 | -8.39 pp | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/events.jsonl:1-6720` |
| MORI 05 | 2,151 | match / match | — | 205 / 1,413 / 533 | 160 / 326 | 12,148,864 / 23,430,624 | -11,281,760 | -7.10 pp | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/events.jsonl:1-6720` |
| MORI 08 | 2,151 | match / match | — | 171 / 1,437 / 543 | 165 / 329 | 12,576,144 / 23,607,024 | -11,030,880 | -6.94 pp | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/events.jsonl:1-6720` |
| PT | 2,151 | match / match | — | 197 / 1,430 / 524 | 194 / 324 | 14,775,264 / 23,318,512 | -8,543,248 | -5.37 pp | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `../../qwen38-agentx64-mori-20261201/pt-04/events.jsonl:1-6583` |
| Vanilla | 2,151 | match / match | — | 713 / 1,235 / 203 | 707 / 121 | 53,431,952 / 8,482,880 | +44,949,072 | +28.27 pp | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `../../qwen38-agentx64-mori-20261201/vllm-03/events.jsonl:1-6583` |

## Engine and terminal diagnostics

The engine recorded 10 warning-level lines, 11 TorchInductor missing-cubin messages, 11 traceback headers, and 0 HTTP 4xx/5xx lines. `qwen38-64x32-v2-clean_joint-07/engine.log:1-4515`.

Expected process diagnostics `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-07/engine.log:126-126` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-07/engine.log:134-134` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-07/engine.log:141-141` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-07/engine.log:148-148` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-07/engine.log:155-155` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-07/engine.log:162-162` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-07/engine.log:169-169` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-07/engine.log:176-176` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-07/engine.log:183-183` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-07/engine.log:190-190` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-07/engine.log:197-197` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-07/observer.log:1-6`.

Full-precision metrics, comparison deltas and source line numbers `qwen38-64x32-v2-clean_joint-07.audit-metrics.json:1-6194`.

### GPU ownership incident

The guard classified compute PID(s) [1830596] as foreign on 70 polls. The first was at 2026-12-12T18:24:40.184+08:00 and the last at 2026-12-12T18:30:25.189+08:00. `qwen38-64x32-v2-clean_joint-07.checkpoints.jsonl:656-725` `qwen38-64x32-v2-clean_joint-07.ownership-incident.log:1-34`

The runner checks ownership before writing its summary. See the scheduler exit and runner traceback in `qwen38-64x32-v2-clean_joint-07.launch.log:1-16` `run_stage_b_v2.py:76-117`.

### Descriptive makespan comparisons

These differences use the completed raw replay trace. This attempt failed validation.


| Baseline | Makespan Δ (s / %) | Evidence |
| --- | --- | --- |
| CleanJoint Att06 | +2,212.81 / +39.17% | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-06/events.jsonl:1-6720` |
| CleanJoint Att05 | +2,510.33 / +46.91% | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` |
| CleanJoint Att03 | -1,052.89 / -11.81% | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-03/events.jsonl:1-6720` |
| CleanJoint Att02 | +1,757.67 / +28.80% | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-02/events.jsonl:1-6720` |
| CleanJoint Att01 | -1,704.93 / -17.82% | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-01/events.jsonl:1-6720` |
| MORI 11 | +2,546.64 / +47.92% | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/events.jsonl:1-6720` |
| MORI 04 | +1,554.56 / +24.65% | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/events.jsonl:1-6720` |
| MORI 05 | +1,293.32 / +19.69% | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/events.jsonl:1-6720` |
| MORI 08 | +1,246.53 / +18.84% | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/events.jsonl:1-6720` |
| PT | +1,016.33 / +14.85% | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `../../qwen38-agentx64-mori-20261201/pt-04/events.jsonl:1-6583` |
| Vanilla | -4,674.22 / -37.29% | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `../../qwen38-agentx64-mori-20261201/vllm-03/events.jsonl:1-6583` |

## Performance deltas

Deltas are Attempt 07 minus the baseline. Rate and utilization deltas are in percentage points.


| Baseline | Mean JCT Δ (s / %) | HBM / external / total Δ (pp) | H2D / preemption Δ | Mean SM Δ (pp) | Prompt / generation Δ (tok/s) | Evidence |
| --- | --- | --- | --- | --- | --- | --- |
| CleanJoint Att06 | +1,022.91 / +45.66% | -26.38 / +9.47 / -16.92 | +22,668 / +4 | +10.30 | +2,761.49 / -47.17 | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-06/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-06/physical.tsv:101-2921` `qwen38-64x32-v2-clean_joint-06/engine.log:323-3939` |
| CleanJoint Att05 | +1,222.08 / +59.87% | -27.56 / +11.57 / -15.99 | +26,989 / +4 | +1.35 | +2,352.44 / -55.40 | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-05/physical.tsv:96-2769` `qwen38-64x32-v2-clean_joint-05/engine.log:327-3876` |
| CleanJoint Att03 | -547.09 / -14.36% | +5.37 / +2.33 / +7.70 | +8,935 / +4 | -1.72 | -679.34 / +15.73 | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-03/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-03/physical.tsv:91-4545` `qwen38-64x32-v2-clean_joint-03/engine.log:323-4765` |
| CleanJoint Att02 | +887.89 / +37.38% | +19.67 / -29.49 / -9.81 | -42 / +4 | -0.23 | +1,066.85 / -34.53 | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-02/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-02/physical.tsv:121-3156` `qwen38-64x32-v2-clean_joint-02/engine.log:320-4049` |
| CleanJoint Att01 | -843.53 / -20.54% | +20.85 / -9.45 / +11.39 | +12,544 / +4 | -1.81 | -883.30 / +22.86 | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-01/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-01/physical.tsv:146-4904` `qwen38-64x32-v2-clean_joint-01/engine.log:317-4919` |
| MORI 11 | +1,158.13 / +55.02% | -24.23 / +9.18 / -15.06 | +17,632 / +4 | -0.42 | +2,038.81 / -57.05 | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/physical.tsv:94-2741` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/engine.log:326-3860` |
| MORI 04 | +768.05 / +30.78% | +30.70 / -39.09 / -8.39 | -87,972 / +4 | -0.71 | +890.99 / -27.84 | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/physical.tsv:90-3226` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/engine.log:305-4095` |
| MORI 05 | +641.39 / +24.46% | +44.97 / -52.06 / -7.10 | -115,031 / +4 | +0.81 | +775.14 / -21.26 | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/physical.tsv:100-3362` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/engine.log:324-4181` |
| MORI 08 | +590.72 / +22.10% | -23.19 / +16.25 / -6.94 | +37,538 / +4 | -1.20 | +728.79 / -21.50 | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/physical.tsv:101-3393` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/engine.log:321-4184` |
| PT | +500.35 / +18.11% | +30.81 / -36.19 / -5.37 | -84,134 / -19 | -0.16 | +525.69 / -16.48 | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `../../qwen38-agentx64-mori-20261201/pt-04/events.jsonl:1-6583` `../../qwen38-agentx64-mori-20261201/pt-04/physical.tsv:103-3522` `../../qwen38-agentx64-mori-20261201/pt-04/engine.log:328-4359` |
| Vanilla | -2,319.96 / -41.55% | +36.06 / -7.78 / +28.27 | -24,392 / -51 | -0.72 | -1,551.46 / +45.91 | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `../../qwen38-agentx64-mori-20261201/vllm-03/events.jsonl:1-6583` `../../qwen38-agentx64-mori-20261201/vllm-03/physical.tsv:104-6347` `../../qwen38-agentx64-mori-20261201/vllm-03/engine.log:322-5324` |

### Latency, decode and GPU memory deltas


| Baseline | TTFT P50 / P95 / P99 / max Δ (s) | TPOT P50 / P95 Δ (ms) | Client / engine decode sum Δ (s) | Peak replay memory Δ (MiB) | Evidence |
| --- | --- | --- | --- | --- | --- |
| CleanJoint Att06 | +22.43 / -16.74 / -472.84 / -1,767.33 | +35.272 / +76.173 | +29,561.11 / +29,504.73 | +1,047.56 | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-07/terminal.metrics:529-529` `qwen38-64x32-v2-clean_joint-07/physical.tsv:98-4006` `qwen38-64x32-v2-clean_joint-06/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-06/terminal.metrics:529-529` `qwen38-64x32-v2-clean_joint-06/physical.tsv:101-2921` |
| CleanJoint Att05 | +22.53 / -13.72 / -327.46 / -1,135.43 | +36.107 / +95.396 | +31,089.64 / +30,998.16 | +2,159.56 | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-07/terminal.metrics:529-529` `qwen38-64x32-v2-clean_joint-07/physical.tsv:98-4006` `qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-05/terminal.metrics:529-529` `qwen38-64x32-v2-clean_joint-05/physical.tsv:96-2769` |
| CleanJoint Att03 | -18.06 / -48.38 / -121.09 / -199.14 | -11.087 / -25.155 | -12,611.23 / -12,665.28 | +2,159.56 | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-07/terminal.metrics:529-529` `qwen38-64x32-v2-clean_joint-07/physical.tsv:98-4006` `qwen38-64x32-v2-clean_joint-03/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-03/terminal.metrics:529-529` `qwen38-64x32-v2-clean_joint-03/physical.tsv:91-4545` |
| CleanJoint Att02 | +18.93 / -83.49 / -156.72 / -93.67 | +22.828 / +38.833 | +16,237.33 / +16,181.37 | +2,039.50 | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-07/terminal.metrics:529-529` `qwen38-64x32-v2-clean_joint-07/physical.tsv:98-4006` `qwen38-64x32-v2-clean_joint-02/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-02/terminal.metrics:529-529` `qwen38-64x32-v2-clean_joint-02/physical.tsv:121-3156` |
| CleanJoint Att01 | -18.88 / -63.47 / -274.32 / -606.68 | -28.820 / -28.202 | -17,229.47 / -17,243.45 | -7,699.94 | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-07/terminal.metrics:529-529` `qwen38-64x32-v2-clean_joint-07/physical.tsv:98-4006` `qwen38-64x32-v2-clean_joint-01/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-01/terminal.metrics:529-529` `qwen38-64x32-v2-clean_joint-01/physical.tsv:146-4904` |
| MORI 11 | +22.88 / +44.74 / -661.46 / -2,142.39 | +36.883 / +74.406 | +27,054.39 / +26,915.21 | +2,125.56 | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-07/terminal.metrics:529-529` `qwen38-64x32-v2-clean_joint-07/physical.tsv:98-4006` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/terminal.metrics:529-529` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/physical.tsv:94-2741` |
| MORI 04 | +12.99 / -84.41 / -90.86 / +161.63 | +8.667 / +43.061 | +12,506.65 / +12,551.21 | +2,039.56 | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-07/terminal.metrics:529-529` `qwen38-64x32-v2-clean_joint-07/physical.tsv:98-4006` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/terminal.metrics:529-529` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/physical.tsv:90-3226` |
| MORI 05 | +12.52 / -67.75 / -117.74 / +88.35 | -2.636 / +38.042 | +4,151.03 / +4,230.58 | +2,039.56 | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-07/terminal.metrics:529-529` `qwen38-64x32-v2-clean_joint-07/physical.tsv:98-4006` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/terminal.metrics:529-529` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/physical.tsv:100-3362` |
| MORI 08 | +22.93 / +38.43 / -1,043.36 / -2,750.38 | +15.740 / +19.834 | +10,573.07 / +10,423.98 | +2,125.56 | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-07/terminal.metrics:529-529` `qwen38-64x32-v2-clean_joint-07/physical.tsv:98-4006` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/terminal.metrics:529-529` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/physical.tsv:101-3393` |
| PT | +21.41 / -173.33 / -119.65 / +160.33 | +8.426 / -13.127 | +3,003.28 / +2,730.06 | +1,533.56 | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-07/terminal.metrics:529-529` `qwen38-64x32-v2-clean_joint-07/physical.tsv:98-4006` `../../qwen38-agentx64-mori-20261201/pt-04/events.jsonl:1-6583` `../../qwen38-agentx64-mori-20261201/pt-04/engine.metrics:75374-75374` `../../qwen38-agentx64-mori-20261201/pt-04/physical.tsv:103-3522` |
| Vanilla | -69.67 / -22.64 / +29.87 / +308.56 | -106.246 / -203.700 | -81,900.38 / -82,176.15 | +1,573.56 | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-07/terminal.metrics:529-529` `qwen38-64x32-v2-clean_joint-07/physical.tsv:98-4006` `../../qwen38-agentx64-mori-20261201/vllm-03/events.jsonl:1-6583` `../../qwen38-agentx64-mori-20261201/vllm-03/engine.metrics:137126-137126` `../../qwen38-agentx64-mori-20261201/vllm-03/physical.tsv:104-6347` |

### Queue, KV utilization and SM distribution deltas


| Baseline | Waiting mean / peak Δ | Deferred mean / peak Δ | Running mean / peak Δ | KV usage mean / peak Δ (pp) | Mean queue time Δ (s) | SM bin count Δ (0% / 1–89% / ≥90%) | SM bin share Δ (pp) | NVML / engine sample count Δ | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CleanJoint Att06 | +0.65 / +15.00 | +0.28 / +2.00 | +1.70 / -2.00 | +13.45 / +0.60 | +15.51 | +15 / -511 / +1,584 | -0.61 / -18.54 / +19.15 | +1,088 / +217 | `qwen38-64x32-v2-clean_joint-07/engine.log:327-4487` `qwen38-64x32-v2-clean_joint-07/physical.tsv:98-4006` `qwen38-64x32-v2-clean_joint-07/terminal.metrics:419-442` `qwen38-64x32-v2-clean_joint-06/engine.log:323-3939` `qwen38-64x32-v2-clean_joint-06/physical.tsv:101-2921` `qwen38-64x32-v2-clean_joint-06/terminal.metrics:419-442` |
| CleanJoint Att05 | +2.00 / +2.00 | +0.22 / +1.00 | +1.54 / -1.00 | +11.26 / +1.80 | +20.37 | +47 / -105 / +1,293 | +0.39 / -4.43 / +4.05 | +1,235 / +243 | `qwen38-64x32-v2-clean_joint-07/engine.log:327-4487` `qwen38-64x32-v2-clean_joint-07/physical.tsv:98-4006` `qwen38-64x32-v2-clean_joint-07/terminal.metrics:419-442` `qwen38-64x32-v2-clean_joint-05/engine.log:327-3876` `qwen38-64x32-v2-clean_joint-05/physical.tsv:96-2769` `qwen38-64x32-v2-clean_joint-05/terminal.metrics:419-442` |
| CleanJoint Att03 | -1.40 / -1.00 | -0.04 / +0.00 | -0.16 / -1.00 | -1.20 / +0.40 | -12.98 | +46 / +32 / -624 | +1.40 / +0.85 / -2.25 | -546 / -116 | `qwen38-64x32-v2-clean_joint-07/engine.log:327-4487` `qwen38-64x32-v2-clean_joint-07/physical.tsv:98-4006` `qwen38-64x32-v2-clean_joint-07/terminal.metrics:419-442` `qwen38-64x32-v2-clean_joint-03/engine.log:323-4765` `qwen38-64x32-v2-clean_joint-03/physical.tsv:91-4545` `qwen38-64x32-v2-clean_joint-03/terminal.metrics:419-442` |
| CleanJoint Att02 | +2.43 / +2.00 | +0.18 / +0.00 | -0.06 / -1.00 | +1.60 / +0.40 | +17.78 | +29 / +19 / +825 | +0.10 / +0.31 / -0.41 | +873 / +172 | `qwen38-64x32-v2-clean_joint-07/engine.log:327-4487` `qwen38-64x32-v2-clean_joint-07/physical.tsv:98-4006` `qwen38-64x32-v2-clean_joint-07/terminal.metrics:419-442` `qwen38-64x32-v2-clean_joint-02/engine.log:320-4049` `qwen38-64x32-v2-clean_joint-02/physical.tsv:121-3156` `qwen38-64x32-v2-clean_joint-02/terminal.metrics:419-442` |
| CleanJoint Att01 | -1.75 / -1.00 | -0.32 / -2.00 | +0.02 / -2.00 | -1.40 / +0.30 | -19.16 | +46 / +26 / -922 | +1.50 / +0.74 / -2.24 | -850 / -181 | `qwen38-64x32-v2-clean_joint-07/engine.log:327-4487` `qwen38-64x32-v2-clean_joint-07/physical.tsv:98-4006` `qwen38-64x32-v2-clean_joint-07/terminal.metrics:419-442` `qwen38-64x32-v2-clean_joint-01/engine.log:317-4919` `qwen38-64x32-v2-clean_joint-01/physical.tsv:146-4904` `qwen38-64x32-v2-clean_joint-01/terminal.metrics:419-442` |
| MORI 11 | +13.25 / +19.00 | +0.47 / +2.00 | +0.66 / -17.00 | +9.00 / +3.10 | +20.50 | +44 / +30 / +1,187 | +0.25 / +0.61 / -0.86 | +1,261 / +248 | `qwen38-64x32-v2-clean_joint-07/engine.log:327-4487` `qwen38-64x32-v2-clean_joint-07/physical.tsv:98-4006` `qwen38-64x32-v2-clean_joint-07/terminal.metrics:419-442` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/engine.log:326-3860` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/physical.tsv:94-2741` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/terminal.metrics:419-442` |
| MORI 04 | +13.19 / +17.00 | +0.35 / +3.00 | -0.20 / -1.00 | -7.32 / -0.70 | +16.13 | +45 / +2 / +725 | +0.70 / -0.21 / -0.50 | +772 / +145 | `qwen38-64x32-v2-clean_joint-07/engine.log:327-4487` `qwen38-64x32-v2-clean_joint-07/physical.tsv:98-4006` `qwen38-64x32-v2-clean_joint-07/terminal.metrics:419-442` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/engine.log:305-4095` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/physical.tsv:90-3226` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/terminal.metrics:419-442` |
| MORI 05 | +13.16 / +17.00 | +0.29 / +3.00 | -1.03 / -1.00 | -3.35 / +0.40 | +16.33 | +54 / -177 / +769 | +1.07 / -5.64 / +4.57 | +646 / +116 | `qwen38-64x32-v2-clean_joint-07/engine.log:327-4487` `qwen38-64x32-v2-clean_joint-07/physical.tsv:98-4006` `qwen38-64x32-v2-clean_joint-07/terminal.metrics:419-442` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/engine.log:324-4181` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/physical.tsv:100-3362` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/terminal.metrics:419-442` |
| MORI 08 | +13.16 / +19.00 | +0.48 / +3.00 | -0.07 / -17.00 | +4.62 / +1.20 | +11.62 | +49 / +30 / +537 | +0.93 / +0.71 / -1.64 | +616 / +117 | `qwen38-64x32-v2-clean_joint-07/engine.log:327-4487` `qwen38-64x32-v2-clean_joint-07/physical.tsv:98-4006` `qwen38-64x32-v2-clean_joint-07/terminal.metrics:419-442` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/engine.log:321-4184` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/physical.tsv:101-3393` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/terminal.metrics:419-442` |
| PT | +12.40 / +13.00 | +0.29 / +0.00 | -0.92 / -3.00 | -2.71 / -5.30 | +12.10 | +11 / +33 / +445 | -0.10 / +0.81 / -0.70 | +489 / +93 | `qwen38-64x32-v2-clean_joint-07/engine.log:327-4487` `qwen38-64x32-v2-clean_joint-07/physical.tsv:98-4006` `qwen38-64x32-v2-clean_joint-07/terminal.metrics:419-442` `../../qwen38-agentx64-mori-20261201/pt-04/engine.log:328-4359` `../../qwen38-agentx64-mori-20261201/pt-04/physical.tsv:103-3522` `../../qwen38-agentx64-mori-20261201/pt-04/engine.metrics:75264-75287` |
| Vanilla | -0.18 / +2.00 | +0.41 / +3.00 | -2.96 / -2.00 | -13.42 / -5.50 | -31.50 | -33 / +3 / -2,305 | +0.58 / +0.46 / -1.04 | -2,335 / -477 | `qwen38-64x32-v2-clean_joint-07/engine.log:327-4487` `qwen38-64x32-v2-clean_joint-07/physical.tsv:98-4006` `qwen38-64x32-v2-clean_joint-07/terminal.metrics:419-442` `../../qwen38-agentx64-mori-20261201/vllm-03/engine.log:322-5324` `../../qwen38-agentx64-mori-20261201/vllm-03/physical.tsv:104-6347` `../../qwen38-agentx64-mori-20261201/vllm-03/engine.metrics:137016-137039` |

### SM deltas by request activity


| Baseline | Replay / request span / in-flight / positive-only Δ (pp) | Evidence |
| --- | --- | --- |
| CleanJoint Att06 | +10.30 / +10.30 / +10.46 / +10.05 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-07/physical.tsv:98-4006` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-06/physical.tsv:101-2921` |
| CleanJoint Att05 | +1.35 / +1.35 / +1.82 / +1.78 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-07/physical.tsv:98-4006` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-05/physical.tsv:96-2769` |
| CleanJoint Att03 | -1.72 / -1.72 / -0.33 / -0.33 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-07/physical.tsv:98-4006` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-03/physical.tsv:91-4545` |
| CleanJoint Att02 | -0.23 / -0.23 / -0.19 / -0.14 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-07/physical.tsv:98-4006` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-02/physical.tsv:121-3156` |
| CleanJoint Att01 | -1.81 / -1.81 / -0.32 / -0.32 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-07/physical.tsv:98-4006` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-01/physical.tsv:146-4904` |
| MORI 11 | -0.42 / -0.42 / -0.19 / -0.17 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-07/physical.tsv:98-4006` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/qwen38-64x32-p0-11/physical.tsv:94-2741` |
| MORI 04 | -0.71 / -0.71 / -0.01 / -0.01 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-07/physical.tsv:98-4006` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/qwen38-64x32-p0-04/physical.tsv:90-3226` |
| MORI 05 | +0.81 / +0.81 / +2.08 / +1.91 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-07/physical.tsv:98-4006` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/qwen38-64x32-p0-05/physical.tsv:100-3362` |
| MORI 08 | -1.20 / -1.20 / -0.37 / -0.27 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-07/physical.tsv:98-4006` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/qwen38-64x32-p0-08/physical.tsv:101-3393` |
| PT | -0.16 / -0.16 / +0.75 / -0.27 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-07/physical.tsv:98-4006` `/data/zx/agent-kvc/results/qwen38-agentx64-mori-20261201/pt-04/physical.tsv:103-3522` |
| Vanilla | -0.72 / -0.72 / +1.10 / -0.14 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-07/physical.tsv:98-4006` `/data/zx/agent-kvc/results/qwen38-agentx64-mori-20261201/vllm-03/physical.tsv:104-6347` |
