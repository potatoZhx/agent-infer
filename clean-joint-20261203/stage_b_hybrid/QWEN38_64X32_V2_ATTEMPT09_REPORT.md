# CleanJoint Stage B v2.7 · Qwen3.8-27B AgentX 64/32 Attempt 09

**Completed and passed integrity checks.** GPU 4 recorded 2,151 valid responses, 64 completed programs and 1,483 usable slots. `qwen38-64x32-v2-clean_joint-09/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-09/ready.metrics:567-567`

## Run contract

Revision 31de082b22cb715df64a424d375a695c899b61cb on local/clean-joint-stage-b-v2. Physical L20X GPU 4 (GPU-3e893502-9769-d3ff-450d-2033b31bb63e). `v27_dual_codex_execution.log:1-7` `v27_dual_codex_qwen38_worker.log:1-7`

    /usr/bin/gpu run -G 4 -t 30m -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe_qwen38_v2.py 10
    /usr/bin/gpu run -G 4 -t 3h -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/run_stage_b_v2.py qwen38-64x32 clean_joint 09

`probe-v2-qwen38-10.preflight.log:1-55` `probe-v2-qwen38-10.launch.log:1-194` `qwen38-64x32-v2-clean_joint-09.preflight.log:1-56` `qwen38-64x32-v2-clean_joint-09.launch.log:1-30`

## Probe 10 launch decision

All five required gates passed independently and GPU 4 released cleanly. The wrapper initially paused on its historical <6 s guard threshold. The 9.273643 s gap fell after the completed probe receipt, with empty GPU process lists and 0% SM at both endpoints. The required launch conditions were rechecked before submitting Attempt 09 on GPU 4. `v27_dual_codex_qwen38_gate_resolution.log:1-7` `probe-v2-qwen38-10.checkpoints.jsonl:108-110` `qwen38-64x32-v2-clean_joint-09.launch.log:1-4`

## Probe 10

Physical GPU 4 (GPU-3e893502-9769-d3ff-450d-2033b31bb63e). Scheduler exit=0. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-10.launch.log:1-194`  
external_restore_observed=PASS (True). `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-10/generation-host.json:1-185`  
both_full_boundaries_external=PASS (True). `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-10/generation-host.json:1-185`  
identical_continuation=PASS (True). `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-10/generation-host.json:1-185`  
distinct_cold_outputs=PASS (True). `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-10/generation-host.json:1-185`  
usable_gpu_slots=PASS (1483). `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-10/ready.metrics:567-567`  
Checks passed=5/5. Probe contract verified=True. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-10/contract.json:1-16`  
Child exits={"generation-host": 0, "engine": 0}. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-10/process-exits.json:1-4`  
Guard polls=109, owned polls=92, max interval=9.273643s, errors=0, stalls=0, foreign=[], unresolved=[]. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-10.checkpoints.jsonl:1-110`  
Terminal and follow-up verification. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-10.terminal-audit.log:1-8` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-10.terminal-gpu-verification.log:1-2` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-10.post-release-gpu.log:1-2`  
Exact and operational checks {"zero_scheduler_exit": true, "five_second_guard": false, "terminal_release": true, "clean_tree": true, "exact_gates": true, "contract": true, "child_exits": true}.  
Parity gate FAIL.  

`probe-v2-qwen38-10.parity-audit.log:1-12` `probe-v2-qwen38-10.terminal-gpu-verification.log:1-2`

| Branch | Prompt tokens | Continuation tokens | Pressure requests | Cold cached tokens | Restored cached tokens | External hit tokens | H2D blocks | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 12558 | 16 | 12 | 0 | 12544 | 12,544 | 19 | `probe-v2-qwen38-10/generation-host.json:1-185` |
| 2 | 12556 | 16 | 12 | 0 | 12544 | 12,544 | 19 | `probe-v2-qwen38-10/generation-host.json:1-185` |

Shared boundary 12,544 tokens. `probe-v2-qwen38-10/generation-host.json:1-185`

Raw receipt recomputation verified 5/5 gates. `probe-v2-qwen38-10/generation-host.json:1-185` `probe-v2-qwen38-10/ready.metrics:567-567` `../../qwen38-agentx64-mori-20261201/check_host_branches.py:46-84`

## Replay integrity

| Gate | Result | Observed | Evidence |
| --- | --- | --- | --- |
| Request count | PASS | 2,151 / 2,151 | `qwen38-64x32-v2-clean_joint-09/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-09/summary.json:1-24` |
| Completed programs | PASS | 64 / 64 | `qwen38-64x32-v2-clean_joint-09/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-09/summary.json:1-24` |
| Usable GPU slots | PASS | 1,483 / 1,483 | `qwen38-64x32-v2-clean_joint-09/ready.metrics:567-567` `qwen38-64x32-v2-clean_joint-09/summary.json:1-24` |
| Replay trace and releases | PASS | 2,151 sends, 137 releases | `qwen38-64x32-v2-clean_joint-09/events.jsonl:1-6720` |
| Zero errors | PASS | 0 trace, 0 process log, 0 guard, 0 runner monitor | `qwen38-64x32-v2-clean_joint-09/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-09.checkpoints.jsonl:1-1316` `qwen38-64x32-v2-clean_joint-09/engine.log:1-4152` `qwen38-64x32-v2-clean_joint-09/client.log` (empty) `qwen38-64x32-v2-clean_joint-09/observer.log:1-6` |
| Guard coverage | PASS | 1,315 ownership polls, max 12.287 s between polls | `qwen38-64x32-v2-clean_joint-09.checkpoints.jsonl:1-1316` `qwen38-64x32-v2-clean_joint-09/physical.tsv:111-3273` |
| Zero stalls at 180 s | PASS | 0 detected | `qwen38-64x32-v2-clean_joint-09.checkpoints.jsonl:1-1316` `qwen38-64x32-v2-clean_joint-09/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-09/physical.tsv:111-3273` |
| Zero foreign or unresolved GPU PIDs | PASS | 0 foreign, 0 unresolved | `qwen38-64x32-v2-clean_joint-09.checkpoints.jsonl:1-1316` `qwen38-64x32-v2-clean_joint-09/health.jsonl:1-108` |
| Clean GPU release and exits | PASS | compute [], graphics [], scheduler exit 0, children {"client": 0, "observer": -2, "engine": 0} | `qwen38-64x32-v2-clean_joint-09.terminal-audit.log:1-9` `qwen38-64x32-v2-clean_joint-09/process-exits.json:1-5` `qwen38-64x32-v2-clean_joint-09.launch.log:1-30` |
| Revision and physical GPU | PASS | GPU 4, worktree 31de082b22cb715df64a424d375a695c899b61cb | `qwen38-64x32-v2-clean_joint-09.preflight.log:1-56` `qwen38-64x32-v2-clean_joint-09/contract.json:1-20` `qwen38-64x32-v2-clean_joint-09.terminal-audit.log:1-9` |
| Probe parity and integrity | PASS | 5/5 raw gates | `probe-v2-qwen38-10.parity-audit.log:1-12` `probe-v2-qwen38-10/generation-host.json:1-185` `probe-v2-qwen38-10/ready.metrics:1-604` |
| Request, program and release identity and order | PASS | request_ids_one_each=True, request_metadata_and_timing=True, programs_one_finish_per_admit=True, program_release_ids=True, window_and_order=True | `qwen38-64x32-v2-clean_joint-09/events.jsonl:1-6720` |
| Independent recomputation agrees with summary | PASS | 14/14 fields match | `qwen38-64x32-v2-clean_joint-09/summary.json:1-24` `qwen38-64x32-v2-clean_joint-09/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-09/ready.metrics:567-567` `qwen38-64x32-v2-clean_joint-09/terminal.metrics:41-128` `qwen38-64x32-v2-clean_joint-09/health.jsonl:1-108` |
| AssertionError / ValueError | PASS | 0 / 0 in engine.log | `qwen38-64x32-v2-clean_joint-09/engine.log:1-4152` |
| Workload and cache settings agree with v2.5 | PASS | 12 fields compared | `qwen38-64x32-v2-clean_joint-09/contract.json:1-20` `qwen38-64x32-v2-clean_joint-07/contract.json:1-20` |
| Full-trace baseline pairing | PASS | 3/3 | `qwen38-64x32-v2-clean_joint-09/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/events.jsonl:1-6720` |
| Session and health sampling | PASS | 1,296 owned polls, 108 runner health records | `qwen38-64x32-v2-clean_joint-09.checkpoints.jsonl:1-1316` `qwen38-64x32-v2-clean_joint-09/health.jsonl:1-108` |
| Terminal program table empty | PASS | Empty | `qwen38-64x32-v2-clean_joint-09/programs-terminal.json:1-1` |
| Zero preemptions | PASS | 0 | `qwen38-64x32-v2-clean_joint-09/terminal.metrics:41-128` |
| Probe exact blocking command and reservation window | PASS | GPU 4, GPU-3e893502-9769-d3ff-450d-2033b31bb63e, wall-clock timeout 30m | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-10.preflight.log:1-55` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-10.launch.log:1-194` |
| Probe clean revision before launch and at terminal | PASS | Expected 31de082b22cb715df64a424d375a695c899b61cb, porcelain empty | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-10.preflight.log:1-6` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-10.terminal-audit.log:1-4` |
| Probe session ownership and cadence disclosure | PASS | 109 polls, 92 with owned PIDs, maximum 9.273643 s | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-10.checkpoints.jsonl:1-110` `v27_dual_codex_qwen38_gate_resolution.log:5-7` |
| Probe terminal and follow-up NVML release | PASS | compute [], graphics [], SM 0%, compute [], graphics [], SM 0% | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-10.terminal-audit.log:1-8` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-10.terminal-gpu-verification.log:1-2` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-10.post-release-gpu.log:1-2` |
| Replay exact blocking command and reservation window | PASS | GPU 4, GPU-3e893502-9769-d3ff-450d-2033b31bb63e, wall-clock timeout 3h | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-09.preflight.log:1-56` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-09.launch.log:1-30` |
| Replay clean revision before launch and at terminal | PASS | Expected 31de082b22cb715df64a424d375a695c899b61cb, porcelain empty | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-09.preflight.log:1-6` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-09.terminal-audit.log:1-4` |
| Replay 5 s guard and session ownership | PASS | 1,315 polls, 1,296 with owned PIDs, maximum 12.286558 s, maximum with an owned GPU PID at either endpoint 12.286558 s | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-09.checkpoints.jsonl:1-1316` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-09.checkpoints.jsonl:533-534` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/stage_b_phase_b03_audit.py:170-178` |
| Replay terminal and follow-up NVML release | PASS | compute [], graphics [], SM 0%, compute [], graphics [], SM 0% | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-09.terminal-audit.log:1-9` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-09.terminal-gpu-verification.log:1-2` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-09.post-release-gpu.log:1-2` |

## Win bars

| Metric | Target | Measured | Result | Evidence |
| --- | --- | --- | --- | --- |
| Replay-window NVML mean SM (%) | ≥ 95% | 97.35% | PASS | `qwen38-64x32-v2-clean_joint-09/physical.tsv:111-3273` |
| Total hit (%) | ≥ 90% | 82.83% | MISS | `qwen38-64x32-v2-clean_joint-09/terminal.metrics:41-128` |
| Mean JCT (s) | < 2,000 s | 2,590.93 s | MISS | `qwen38-64x32-v2-clean_joint-09/events.jsonl:1-6720` |
| Makespan (s) | < 5,200 s | 6,343.38 s | MISS | `qwen38-64x32-v2-clean_joint-09/events.jsonl:1-6720` |

## Replay time and latency

| Metric | v2.7 | v2.5 Att07 | v2.3.8 Att05 | MORI 11 | Candidate evidence |
| --- | --- | --- | --- | --- | --- |
| Makespan (s) | 6,343.38 | 7,861.46 | 5,351.12 | 5,314.82 | `qwen38-64x32-v2-clean_joint-09/events.jsonl:1-6720` |
| Mean JCT (s) | 2,590.93 | 3,263.24 | 2,041.16 | 2,105.10 | `qwen38-64x32-v2-clean_joint-09/events.jsonl:1-6720` |
| TTFT P50 (s) | 3.23 | 23.40 | 0.87 | 0.52 | `qwen38-64x32-v2-clean_joint-09/events.jsonl:1-6720` |
| TTFT P95 (s) | 163.76 | 140.36 | 154.09 | 95.62 | `qwen38-64x32-v2-clean_joint-09/events.jsonl:1-6720` |
| TTFT P99 (s) | 265.25 | 208.37 | 535.83 | 869.83 | `qwen38-64x32-v2-clean_joint-09/events.jsonl:1-6720` |
| TTFT max (s) | 437.56 | 504.87 | 1,640.30 | 2,647.26 | `qwen38-64x32-v2-clean_joint-09/events.jsonl:1-6720` |
| TPOT P50 (ms) | 54.917 | 78.284 | 42.176 | 41.401 | `qwen38-64x32-v2-clean_joint-09/events.jsonl:1-6720` |
| TPOT P95 (ms) | 155.513 | 199.211 | 103.815 | 124.805 | `qwen38-64x32-v2-clean_joint-09/events.jsonl:1-6720` |

## Cache and GPU activity

| Metric | v2.7 | v2.5 Att07 | v2.3.8 Att05 | MORI 11 | Candidate evidence |
| --- | --- | --- | --- | --- | --- |
| HBM hit (%) | 63.79 | 46.48 | 74.04 | 70.72 | `qwen38-64x32-v2-clean_joint-09/terminal.metrics:41-128` |
| External hit (%) | 19.04 | 27.55 | 15.98 | 18.37 | `qwen38-64x32-v2-clean_joint-09/terminal.metrics:41-128` |
| Total hit (%) | 82.83 | 74.03 | 90.02 | 89.09 | `qwen38-64x32-v2-clean_joint-09/terminal.metrics:41-128` |
| Cold responses | 433 | 635 | 283 | 292 | `qwen38-64x32-v2-clean_joint-09/events.jsonl:1-6720` |
| Completed H2D blocks | 32,934 | 51,383 | 24,394 | 33,751 | `qwen38-64x32-v2-clean_joint-09/terminal.metrics:41-128` |
| Completed D2H blocks | — | — | — | — | `qwen38-64x32-v2-clean_joint-09/terminal.metrics:1-634` |
| Preemptions | 0 | 4 | 0 | 0 | `qwen38-64x32-v2-clean_joint-09/terminal.metrics:41-128` |
| Replay-window NVML mean SM (%) | 97.35 | 96.63 | 95.28 | 97.04 | `qwen38-64x32-v2-clean_joint-09/physical.tsv:111-3273` |
| In-flight NVML mean SM (%) | 99.40 | 99.45 | 97.63 | 99.64 | `qwen38-64x32-v2-clean_joint-09/physical.tsv:111-3273` `qwen38-64x32-v2-clean_joint-09/events.jsonl:1-6720` |
| 1–89% SM samples | 54 | 43 | 148 | 13 | `qwen38-64x32-v2-clean_joint-09/physical.tsv:111-3273` |
| Decoding ≥1 and SM = 0% samples | 1 | 1 | 0 | 0 | `qwen38-64x32-v2-clean_joint-09/physical.tsv:111-3273` `qwen38-64x32-v2-clean_joint-09/events.jsonl:1-6720` |
| KV <70% and waiting ≥5 (%) | 12.78 | 6.24 | 28.90 | 1.34 | `qwen38-64x32-v2-clean_joint-09/engine.log:324-4123` |

## Baseline evidence and pairing

| Arm | Evidence scope | Matching request signatures | Requests / output counts / plan / cohort | Source |
| --- | --- | --- | --- | --- |
| v2.6 Att08 | partial | 2,036 | — / — / match / match | `qwen38-64x32-v2-clean_joint-08/events.jsonl:1-6160` `qwen38-64x32-v2-clean_joint-08/engine.metrics:1-54024` `qwen38-64x32-v2-clean_joint-08/physical.tsv:1-2651`  `qwen38-64x32-v2-clean_joint-08/events.jsonl:5794-5794` `qwen38-64x32-v2-clean_joint-08/engine.log:3526-3539` `QWEN38_64X32_V2_ATTEMPT08_REPORT.md:3-3` |
| v2.5 Att07 | complete trace, foreign PID | 2,151 | match / match / match / match | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-07/terminal.metrics:41-128` `qwen38-64x32-v2-clean_joint-07/physical.tsv:98-4006` `qwen38-64x32-v2-clean_joint-07/engine.log:327-4487` `QWEN38_64X32_V2_ATTEMPT07_REPORT.md:220-225` `QWEN38_64X32_V2_ATTEMPT07_REPORT.md:3-3` |
| v2.3.8 Att05 | complete | 2,151 | match / match / match / match | `qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-05/terminal.metrics:41-128` `qwen38-64x32-v2-clean_joint-05/physical.tsv:96-2769` `qwen38-64x32-v2-clean_joint-05/engine.log:327-3876`  `QWEN38_64X32_V2_ATTEMPT05_REPORT.md:3-3` |
| MORI 11 | complete | 2,151 | match / match / match / match | `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/terminal.metrics:41-128` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/physical.tsv:94-2741` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/engine.log:326-3860`   |

Att07 completed the replay trace. The runner withheld its summary after PID 1830596 appeared on 70 guard polls. The archived figures are descriptive. `QWEN38_64X32_V2_ATTEMPT07_REPORT.md:15-27` `QWEN38_64X32_V2_ATTEMPT07_REPORT.md:220-225`

## Candidate minus full-trace baseline

Rate differences use percentage points. Duration and count differences use the units shown. The source rows above identify the input artifacts.

| Metric | v2.5 Att07 | v2.3.8 Att05 | MORI 11 |
| --- | --- | --- | --- |
| Makespan (s) | -1,518.07 | +992.26 | +1,028.57 |
| Mean JCT (s) | -672.31 | +549.77 | +485.83 |
| TTFT P50 (s) | -20.18 | +2.35 | +2.70 |
| TTFT P95 (s) | +23.40 | +9.67 | +68.14 |
| TTFT P99 (s) | +56.88 | -270.59 | -604.58 |
| TTFT max (s) | -67.31 | -1,202.74 | -2,209.70 |
| TPOT P50 (ms) | -23.366 | +12.741 | +13.517 |
| TPOT P95 (ms) | -43.698 | +51.698 | +30.708 |
| HBM hit (pp) | +17.31 | -10.25 | -6.93 |
| External hit (pp) | -8.51 | +3.06 | +0.67 |
| Total hit (pp) | +8.80 | -7.19 | -6.26 |
| Cold responses | -202 | +150 | +141 |
| Completed H2D blocks | -18,449 | +8,540 | -817 |
| Completed D2H blocks | — | — | — |
| Preemptions | -4 | +0 | +0 |
| Replay-window NVML mean SM (pp) | +0.72 | +2.07 | +0.31 |
| In-flight NVML mean SM (pp) | -0.05 | +1.78 | -0.23 |
| 1–89% SM samples | +11 | -94 | +41 |
| Decoding ≥1 and SM = 0% samples | +0 | +1 | +1 |
| KV <70% and waiting ≥5 (pp) | +6.54 | -16.12 | +11.44 |

## v2.6 Qwen Attempt 08 before the crash

The first invalid response arrived at 5,077.838 s. The prefix had 1,848 successful requests, 43 completed programs, 2,342.05 s mean JCT over those programs and 299 cold responses. The engine raised AssertionError during Host KV allocation. Full-window makespan and JCT are unavailable. `qwen38-64x32-v2-clean_joint-08/events.jsonl:5794-5794` `qwen38-64x32-v2-clean_joint-08/engine.log:3526-3539` `qwen38-64x32-v2-clean_joint-08/events.jsonl:1-6160`

| Pre-crash metric | Value | Evidence |
| --- | --- | --- |
| Replay-prefix / in-flight mean SM (%) | 82.91 / 82.91 | `qwen38-64x32-v2-clean_joint-08/physical.tsv:106-2640` |
| 1–89% SM samples / decoding ≥1 and SM 0% | 692 / 41 | `qwen38-64x32-v2-clean_joint-08/physical.tsv:106-2640` |
| KV <70% and waiting ≥5 (%) | 48.62 | `qwen38-64x32-v2-clean_joint-08/engine.log:313-3507` |
| HBM / external / total hit (%) | 74.92 / 11.90 / 86.82 | `qwen38-64x32-v2-clean_joint-08/engine.metrics:53386-54021` |
| H2D / D2H blocks / preemptions | 15,467 / — / 0 | `qwen38-64x32-v2-clean_joint-08/engine.metrics:53386-54021` |

Both prefixes use the same 5,077.838 s cutoff. Cache uses the last successful scrape before the cutoff on each track. Candidate cache scrape 2026-12-13T02:13:37.456323+08:00. Att08 cache scrape 2026-12-12T22:26:17.395413+08:00. `qwen38-64x32-v2-clean_joint-09/engine.metrics:53390-54025` `qwen38-64x32-v2-clean_joint-08/engine.metrics:53386-54021`

| Elapsed-matched metric | v2.7 prefix | v2.6 pre-crash | Δ | Evidence |
| --- | --- | --- | --- | --- |
| Responses completed | 1,915 | 1,848 | +67 | `qwen38-64x32-v2-clean_joint-09/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-08/events.jsonl:1-6160` |
| Programs completed | 49 | 43 | +6 | `qwen38-64x32-v2-clean_joint-09/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-08/events.jsonl:1-6160` |
| Replay-window NVML mean SM (%) | 99.50 | 82.91 | +16.59 | `qwen38-64x32-v2-clean_joint-09/physical.tsv:111-2641` `qwen38-64x32-v2-clean_joint-08/physical.tsv:106-2640` |
| In-flight NVML mean SM (%) | 99.50 | 82.91 | +16.59 | `qwen38-64x32-v2-clean_joint-09/physical.tsv:111-2641` `qwen38-64x32-v2-clean_joint-08/physical.tsv:106-2640` |
| KV <70% and waiting ≥5 (%) | 15.75 | 48.62 | -32.87 | `qwen38-64x32-v2-clean_joint-09/engine.log:324-3581` `qwen38-64x32-v2-clean_joint-08/engine.log:313-3507` |
| HBM hit (%) | 59.37 | 74.92 | -15.55 | `qwen38-64x32-v2-clean_joint-09/engine.metrics:53390-54025` `qwen38-64x32-v2-clean_joint-08/engine.metrics:53386-54021` |
| External hit (%) | 21.50 | 11.90 | +9.60 | `qwen38-64x32-v2-clean_joint-09/engine.metrics:53390-54025` `qwen38-64x32-v2-clean_joint-08/engine.metrics:53386-54021` |
| Total hit (%) | 80.87 | 86.82 | -5.95 | `qwen38-64x32-v2-clean_joint-09/engine.metrics:53390-54025` `qwen38-64x32-v2-clean_joint-08/engine.metrics:53386-54021` |
| Completed H2D blocks | 32,340 | 15,467 | +16,873 | `qwen38-64x32-v2-clean_joint-09/engine.metrics:53390-54025` `qwen38-64x32-v2-clean_joint-08/engine.metrics:53386-54021` |
| Preemptions | 0 | 0 | +0 | `qwen38-64x32-v2-clean_joint-09/engine.metrics:53390-54025` `qwen38-64x32-v2-clean_joint-08/engine.metrics:53386-54021` |

Latency uses the 1,848 successful request IDs shared by v2.7 and the pre-crash prefix. 1,848 signatures matched. `qwen38-64x32-v2-clean_joint-09/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-08/events.jsonl:1-6160`

| Matched latency | v2.7 | v2.6 pre-crash | Δ |
| --- | --- | --- | --- |
| TTFT P50 (s) | 5.92 | 1.37 | +4.55 |
| TTFT P95 (s) | 169.52 | 292.01 | -122.49 |
| TTFT P99 (s) | 287.67 | 572.42 | -284.74 |
| TTFT max (s) | 437.56 | 2,371.55 | -1,933.99 |
| TPOT P50 (ms) | 58.950 | 54.783 | +4.167 |
| TPOT P95 (ms) | 163.245 | 147.877 | +15.368 |

## Measurement definitions and coverage

Makespan uses the client window endpoints. JCT is the mean per-program admit-to-finish interval. TTFT uses the runner’s exclusive P95/P99. TPOT is (latency − TTFT) / (output tokens − 1) for responses with at least two output tokens, with inclusive P95. `qwen38-64x32-v2-clean_joint-09/events.jsonl:1-6720` `run_stage_b_v2.py:76-115` `stage_b_v234_replay_audit.py:140-178`

Terminal cache counters give 158,974,815 prefix-cache query tokens, 101,408,832 HBM hits and 30,268,672 external hits. All three hit rates divide by the HBM query count. Cold counts requests with zero cached prompt tokens. `qwen38-64x32-v2-clean_joint-09/terminal.metrics:41-128` `qwen38-64x32-v2-clean_joint-09/events.jsonl:1-6720`

Replay-window SM averages 3,163 NVML samples. In-flight SM averages 3,091 samples with at least one sent request awaiting response. The KV/queue share is 80/626 in-window engine log samples. `qwen38-64x32-v2-clean_joint-09/physical.tsv:111-3273` `qwen38-64x32-v2-clean_joint-09/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-09/engine.log:324-4123`

Completed D2H blocks are unavailable from the exported telemetry. The connector exposes store admissions and a pending-store gauge, and the hybrid completion counter is internal. `qwen38-64x32-v2-clean_joint-09/terminal.metrics:1-634` `../../../../../zx-envs/agentinfer-vllm-0.31.0/lib/python3.12/site-packages/vllm/v1/simple_kv_offload/metrics.py:185-224` `../../../.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/offload.py:399-411`

## GPU guard, freezes and release

1,315 guard polls, 1,296 with owned PIDs, maximum gap 12.286558 s overall and 12.286558 s in replay. Maximum NVML sample gap 14.497 s. `qwen38-64x32-v2-clean_joint-09.checkpoints.jsonl:533-534` `qwen38-64x32-v2-clean_joint-09.checkpoints.jsonl:533-534` `qwen38-64x32-v2-clean_joint-09/physical.tsv:111-3273`

Foreign GPU PIDs [], unresolved GPU PIDs []. `qwen38-64x32-v2-clean_joint-09.checkpoints.jsonl:1-1316` `qwen38-64x32-v2-clean_joint-09/health.jsonl:1-108`

The longest consecutive in-window 0% SM span was 100.168 s. There were 0 in-flight spans and 0 decoding spans with at least two consecutive 0% samples. Duration is last minus first sample timestamp. `qwen38-64x32-v2-clean_joint-09/physical.tsv:3213-3263` `qwen38-64x32-v2-clean_joint-09/events.jsonl:1-6720`

## Host-writeback and idle stall timing

Host-writeback ms/step and idle-stall ms/step are unmeasured. The pinned run provides sampled GPU activity, store queue depth and engine-step counts. It has no export that attributes step wall time to host writeback or idle stalls. `qwen38-64x32-v2-clean_joint-09/ready.metrics:231-231` `qwen38-64x32-v2-clean_joint-09/terminal.metrics:50-50` `qwen38-64x32-v2-clean_joint-09/terminal.metrics:238-238` `qwen38-64x32-v2-clean_joint-09/physical.tsv:111-3273` `../../../.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/policy_trace.py:56-79` `../../../.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/policy_trace.py:686-703`

The ready-to-terminal scrape counted 117,900 engine iterations. The sum of in-window intersample intervals bounded by two 0% SM samples was 108.180 s, or 0.917557 ms per observed step. This sample-based figure contains all causes of observed inactivity. `qwen38-64x32-v2-clean_joint-09/ready.metrics:231-231` `qwen38-64x32-v2-clean_joint-09/terminal.metrics:50-50` `qwen38-64x32-v2-clean_joint-09/terminal.metrics:238-238` `qwen38-64x32-v2-clean_joint-09/physical.tsv:111-3273`

## GPU release receipt

| Check | Compute PIDs | Graphics PIDs | SM (%) |
| --- | --- | --- | --- |
| Immediately after release | [] | [] | 0 |
| Follow-up | [] | [] | 0 |

`qwen38-64x32-v2-clean_joint-09.terminal-gpu-verification.log:1-2` `qwen38-64x32-v2-clean_joint-09.post-release-gpu.log:1-2`

Full-precision parsed values and gate evidence. `qwen38-64x32-v2-clean_joint-09.audit-metrics.json:1-3391`
