# CleanJoint Stage B v2.7 · Gemma 3 12B IT Cell B Attempt 17

**Completed and passed integrity checks.** GPU 5 recorded 1,402 valid responses, 40 completed programs and 49,151 usable slots. `gemma3-40x20-cellB-v2-clean_joint-17/events.jsonl:1-4400` `gemma3-40x20-cellB-v2-clean_joint-17/ready.metrics:567-567`

## Run contract

Revision 31de082b22cb715df64a424d375a695c899b61cb on local/clean-joint-stage-b-v2. Physical L20X GPU 5 (GPU-74686e20-1b86-e2b5-32e3-cee14db6d96c). `v27_dual_codex_execution.log:1-7` `v27_dual_codex_gemma3_worker.log:1-5`

    /usr/bin/gpu run -G 5 -t 20m -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe_gemma3_v2.py 19
    /usr/bin/gpu run -G 5 -t 2h -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/run_stage_b_v2.py gemma3-40x20-cellB clean_joint 17

`probe-v2-gemma3-19.preflight.log:1-55` `probe-v2-gemma3-19.launch.log:1-15` `gemma3-40x20-cellB-v2-clean_joint-17.preflight.log:1-55` `gemma3-40x20-cellB-v2-clean_joint-17.launch.log:1-30`

## Probe 19

Physical GPU 5 (GPU-74686e20-1b86-e2b5-32e3-cee14db6d96c). Scheduler exit=0. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-19.launch.log:1-15`  
vanilla restored hbm_hits=0.0, external_hits=1248.0, total_hits=1248.0, response_cached_tokens=1248, h2d_blocks=398.0. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-19/vanilla/result.json:1-152`  
clean_joint restored hbm_hits=0.0, external_hits=1248.0, total_hits=1248.0, response_cached_tokens=1248, h2d_blocks=398.0. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-19/clean_joint/result.json:1-152`  
cold 32-token parity=True, token_counts=32/32. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-19/vanilla/result.json:36-69` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-19/clean_joint/result.json:36-69`  
hbm 32-token parity=True, token_counts=32/32. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-19/vanilla/result.json:70-103` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-19/clean_joint/result.json:70-103`  
restored 32-token parity=True, token_counts=32/32. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-19/vanilla/result.json:104-137` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-19/clean_joint/result.json:104-137`  
Checks {"vanilla_contract": true, "restored_hit_gate": true, "clean_joint_contract": true, "cold_parity": true, "hbm_parity": true, "restored_parity": true, "probe_exit": true}.  
The probe writes arm results before its 1,024 external-hit assertion. Expected internal assertion observed=False. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe_gemma3_v2.py:196-243`  
vanilla engine exits={"engine": 0}. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-19/vanilla/process-exits.json:1-3`  
clean_joint engine exits={"engine": 0}. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-19/clean_joint/process-exits.json:1-3`  
Guard polls=54, owned polls=23, max interval=5.000120s, errors=0, stalls=0, foreign=[], unresolved=[]. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-19.checkpoints.jsonl:1-55`  
Terminal and follow-up verification. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-19.terminal-audit.log:1-5` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-19.terminal-gpu-verification.log:1-2` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-19.post-release-gpu.log:1-2`  
Exact and operational checks {"zero_scheduler_exit": true, "five_second_guard": true, "terminal_release": true, "clean_tree": true, "historical_parity": true, "vanilla_exact_restore": true, "vanilla_engine_exit": true, "clean_joint_exact_restore": true, "clean_joint_engine_exit": true}.  
Parity gate PASS.  

`probe-v2-gemma3-19.parity-audit.log:1-14` `probe-v2-gemma3-19.terminal-gpu-verification.log:1-2`

## Replay integrity

| Gate | Result | Observed | Evidence |
| --- | --- | --- | --- |
| Request count | PASS | 1,402 / 1,402 | `gemma3-40x20-cellB-v2-clean_joint-17/events.jsonl:1-4400` `gemma3-40x20-cellB-v2-clean_joint-17/summary.json:1-24` |
| Completed programs | PASS | 40 / 40 | `gemma3-40x20-cellB-v2-clean_joint-17/events.jsonl:1-4400` `gemma3-40x20-cellB-v2-clean_joint-17/summary.json:1-24` |
| Usable GPU slots | PASS | 49,151 / 49,151 | `gemma3-40x20-cellB-v2-clean_joint-17/ready.metrics:567-567` `gemma3-40x20-cellB-v2-clean_joint-17/summary.json:1-24` |
| Replay trace and releases | PASS | 1,402 sends, 92 releases | `gemma3-40x20-cellB-v2-clean_joint-17/events.jsonl:1-4400` |
| Zero errors | PASS | 0 trace, 0 process log, 0 guard, 0 runner monitor | `gemma3-40x20-cellB-v2-clean_joint-17/events.jsonl:1-4400` `gemma3-40x20-cellB-v2-clean_joint-17.checkpoints.jsonl:1-614` `gemma3-40x20-cellB-v2-clean_joint-17/engine.log:1-2372` `gemma3-40x20-cellB-v2-clean_joint-17/client.log` (empty) `gemma3-40x20-cellB-v2-clean_joint-17/observer.log:1-6` |
| Guard coverage | PASS | 613 ownership polls, max 12.444 s between polls | `gemma3-40x20-cellB-v2-clean_joint-17.checkpoints.jsonl:1-614` `gemma3-40x20-cellB-v2-clean_joint-17/physical.tsv:101-1520` |
| Zero stalls at 180 s | PASS | 0 detected | `gemma3-40x20-cellB-v2-clean_joint-17.checkpoints.jsonl:1-614` `gemma3-40x20-cellB-v2-clean_joint-17/events.jsonl:1-4400` `gemma3-40x20-cellB-v2-clean_joint-17/physical.tsv:101-1520` |
| Zero foreign or unresolved GPU PIDs | PASS | 0 foreign, 0 unresolved | `gemma3-40x20-cellB-v2-clean_joint-17.checkpoints.jsonl:1-614` `gemma3-40x20-cellB-v2-clean_joint-17/health.jsonl:1-50` |
| Clean GPU release and exits | PASS | compute [], graphics [], scheduler exit 0, children {"client": 0, "observer": -2, "engine": 0} | `gemma3-40x20-cellB-v2-clean_joint-17.terminal-audit.log:1-9` `gemma3-40x20-cellB-v2-clean_joint-17/process-exits.json:1-5` `gemma3-40x20-cellB-v2-clean_joint-17.launch.log:1-30` |
| Revision and physical GPU | PASS | GPU 5, worktree 31de082b22cb715df64a424d375a695c899b61cb | `gemma3-40x20-cellB-v2-clean_joint-17.preflight.log:1-55` `gemma3-40x20-cellB-v2-clean_joint-17/contract.json:1-20` `gemma3-40x20-cellB-v2-clean_joint-17.terminal-audit.log:1-9` |
| Probe parity and integrity | PASS | Published parity and integrity gates | `probe-v2-gemma3-19.parity-audit.log:1-14` |
| Request, program and release identity and order | PASS | request_ids_one_each=True, request_metadata_and_timing=True, programs_one_finish_per_admit=True, program_release_ids=True, window_and_order=True | `gemma3-40x20-cellB-v2-clean_joint-17/events.jsonl:1-4400` |
| Independent recomputation agrees with summary | PASS | 14/14 fields match | `gemma3-40x20-cellB-v2-clean_joint-17/summary.json:1-24` `gemma3-40x20-cellB-v2-clean_joint-17/events.jsonl:1-4400` `gemma3-40x20-cellB-v2-clean_joint-17/ready.metrics:567-567` `gemma3-40x20-cellB-v2-clean_joint-17/terminal.metrics:41-128` `gemma3-40x20-cellB-v2-clean_joint-17/health.jsonl:1-50` |
| AssertionError / ValueError | PASS | 0 / 0 in engine.log | `gemma3-40x20-cellB-v2-clean_joint-17/engine.log:1-2372` |
| Workload and cache settings agree with v2.5 | PASS | 12 fields compared | `gemma3-40x20-cellB-v2-clean_joint-17/contract.json:1-20` `gemma3-40x20-cellB-v2-clean_joint-15/contract.json:1-20` |
| Full-trace baseline pairing | PASS | 4/4 | `gemma3-40x20-cellB-v2-clean_joint-17/events.jsonl:1-4400` `gemma3-40x20-cellB-v2-clean_joint-16/events.jsonl:1-4400` `gemma3-40x20-cellB-v2-clean_joint-15/events.jsonl:1-4400` `gemma3-40x20-cellB-v2-clean_joint-13/events.jsonl:1-4400` `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/events.jsonl:1-4400` |
| Session and health sampling | PASS | 594 owned polls, 50 runner health records | `gemma3-40x20-cellB-v2-clean_joint-17.checkpoints.jsonl:1-614` `gemma3-40x20-cellB-v2-clean_joint-17/health.jsonl:1-50` |
| Terminal program table empty | PASS | Empty | `gemma3-40x20-cellB-v2-clean_joint-17/programs-terminal.json:1-1` |
| Probe exact blocking command and reservation window | PASS | GPU 5, GPU-74686e20-1b86-e2b5-32e3-cee14db6d96c, wall-clock timeout 20m | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-19.preflight.log:1-55` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-19.launch.log:1-15` |
| Probe clean revision before launch and at terminal | PASS | Expected 31de082b22cb715df64a424d375a695c899b61cb, porcelain empty | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-19.preflight.log:1-6` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-19.terminal-audit.log:1-4` |
| Probe 5 s guard and session ownership | PASS | 54 polls, 23 with owned PIDs, maximum 5.000120 s | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-19.checkpoints.jsonl:1-55` |
| Probe terminal and follow-up NVML release | PASS | compute [], graphics [], SM 0%, compute [], graphics [], SM 0% | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-19.terminal-audit.log:1-5` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-19.terminal-gpu-verification.log:1-2` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-19.post-release-gpu.log:1-2` |
| Replay exact blocking command and reservation window | PASS | GPU 5, GPU-74686e20-1b86-e2b5-32e3-cee14db6d96c, wall-clock timeout 2h | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-17.preflight.log:1-55` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-17.launch.log:1-30` |
| Replay clean revision before launch and at terminal | PASS | Expected 31de082b22cb715df64a424d375a695c899b61cb, porcelain empty | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-17.preflight.log:1-6` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-17.terminal-audit.log:1-4` |
| Replay session ownership and measured guard cadence | PASS | 613 polls, 594 with owned PIDs, maximum 12.444414 s | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-17.checkpoints.jsonl:1-614` |
| Replay terminal and follow-up NVML release | PASS | compute [], graphics [], SM 0%, compute [], graphics [], SM 0% | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-17.terminal-audit.log:1-9` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-17.terminal-gpu-verification.log:1-2` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-17.post-release-gpu.log:1-2` |

## Win bars

| Metric | Target | Measured | Result | Evidence |
| --- | --- | --- | --- | --- |
| Replay-window NVML mean SM (%) | ≥ 90% | 86.05% | MISS | `gemma3-40x20-cellB-v2-clean_joint-17/physical.tsv:101-1520` |
| HBM hit (%) | ≥ 64% | 65.76% | PASS | `gemma3-40x20-cellB-v2-clean_joint-17/terminal.metrics:41-128` |
| Preemptions | ≤ 2 | 0 | PASS | `gemma3-40x20-cellB-v2-clean_joint-17/terminal.metrics:41-128` |
| Makespan (s) | < 2,750 s | 2,851.87 s | MISS | `gemma3-40x20-cellB-v2-clean_joint-17/events.jsonl:1-4400` |

## Replay time and latency

| Metric | v2.7 | v2.6 Att16 | v2.5 Att15 | v2.3.8 Att13 | MORI 11 | Candidate evidence |
| --- | --- | --- | --- | --- | --- | --- |
| Makespan (s) | 2,851.87 | 2,840.08 | 2,842.31 | 2,882.66 | 3,005.33 | `gemma3-40x20-cellB-v2-clean_joint-17/events.jsonl:1-4400` |
| Mean JCT (s) | 1,109.78 | 1,098.07 | 1,100.72 | 1,115.42 | 1,191.85 | `gemma3-40x20-cellB-v2-clean_joint-17/events.jsonl:1-4400` |
| TTFT P50 (s) | 0.58 | 0.55 | 0.57 | 0.55 | 0.43 | `gemma3-40x20-cellB-v2-clean_joint-17/events.jsonl:1-4400` |
| TTFT P95 (s) | 57.01 | 61.84 | 50.94 | 66.15 | 38.08 | `gemma3-40x20-cellB-v2-clean_joint-17/events.jsonl:1-4400` |
| TTFT P99 (s) | 84.57 | 85.68 | 84.65 | 87.27 | 343.97 | `gemma3-40x20-cellB-v2-clean_joint-17/events.jsonl:1-4400` |
| TTFT max (s) | 96.63 | 99.73 | 91.74 | 102.29 | 1,141.46 | `gemma3-40x20-cellB-v2-clean_joint-17/events.jsonl:1-4400` |
| TPOT P50 (ms) | 27.702 | 27.307 | 27.580 | 27.851 | 22.551 | `gemma3-40x20-cellB-v2-clean_joint-17/events.jsonl:1-4400` |
| TPOT P95 (ms) | 63.204 | 57.431 | 56.628 | 63.320 | 64.174 | `gemma3-40x20-cellB-v2-clean_joint-17/events.jsonl:1-4400` |

## Cache and GPU activity

| Metric | v2.7 | v2.6 Att16 | v2.5 Att15 | v2.3.8 Att13 | MORI 11 | Candidate evidence |
| --- | --- | --- | --- | --- | --- | --- |
| HBM hit (%) | 65.76 | 66.25 | 63.78 | 65.16 | 58.38 | `gemma3-40x20-cellB-v2-clean_joint-17/terminal.metrics:41-128` |
| External hit (%) | 23.10 | 23.38 | 25.31 | 24.16 | 26.12 | `gemma3-40x20-cellB-v2-clean_joint-17/terminal.metrics:41-128` |
| Total hit (%) | 88.86 | 89.63 | 89.10 | 89.32 | 84.50 | `gemma3-40x20-cellB-v2-clean_joint-17/terminal.metrics:41-128` |
| Cold responses | 213 | 204 | 210 | 207 | 257 | `gemma3-40x20-cellB-v2-clean_joint-17/events.jsonl:1-4400` |
| Completed H2D blocks | 1,298,710 | 1,369,128 | 1,468,032 | 1,393,840 | 1,129,791 | `gemma3-40x20-cellB-v2-clean_joint-17/terminal.metrics:41-128` |
| Completed D2H blocks | — | — | — | — | — | `gemma3-40x20-cellB-v2-clean_joint-17/terminal.metrics:1-634` |
| Preemptions | 0 | 3 | 2 | 6 | 0 | `gemma3-40x20-cellB-v2-clean_joint-17/terminal.metrics:41-128` |
| Replay-window NVML mean SM (%) | 86.05 | 83.19 | 84.76 | 82.70 | 92.93 | `gemma3-40x20-cellB-v2-clean_joint-17/physical.tsv:101-1520` |
| In-flight NVML mean SM (%) | 88.21 | 86.57 | 87.67 | 85.90 | 95.08 | `gemma3-40x20-cellB-v2-clean_joint-17/physical.tsv:101-1520` `gemma3-40x20-cellB-v2-clean_joint-17/events.jsonl:1-4400` |
| 1–89% SM samples | 250 | 280 | 253 | 305 | 150 | `gemma3-40x20-cellB-v2-clean_joint-17/physical.tsv:101-1520` |
| Decoding ≥1 and SM = 0% samples | 45 | 50 | 55 | 54 | 8 | `gemma3-40x20-cellB-v2-clean_joint-17/physical.tsv:101-1520` `gemma3-40x20-cellB-v2-clean_joint-17/events.jsonl:1-4400` |
| KV <70% and waiting ≥5 (%) | 10.92 | 8.63 | 7.12 | 9.93 | 0.34 | `gemma3-40x20-cellB-v2-clean_joint-17/engine.log:177-2342` |

## Baseline evidence and pairing

| Arm | Evidence scope | Matching request signatures | Requests / output counts / plan / cohort | Source |
| --- | --- | --- | --- | --- |
| v2.6 Att16 | complete | 1,402 | match / match / match / match | `gemma3-40x20-cellB-v2-clean_joint-16/events.jsonl:1-4400` `gemma3-40x20-cellB-v2-clean_joint-16/terminal.metrics:41-128` `gemma3-40x20-cellB-v2-clean_joint-16/physical.tsv:87-1502` `gemma3-40x20-cellB-v2-clean_joint-16/engine.log:179-2331`  `GEMMA3_CELLB_V2_ATTEMPT16_REPORT.md:3-3` |
| v2.5 Att15 | complete | 1,402 | match / match / match / match | `gemma3-40x20-cellB-v2-clean_joint-15/events.jsonl:1-4400` `gemma3-40x20-cellB-v2-clean_joint-15/terminal.metrics:41-128` `gemma3-40x20-cellB-v2-clean_joint-15/physical.tsv:104-1503` `gemma3-40x20-cellB-v2-clean_joint-15/engine.log:176-2335`  `GEMMA3_CELLB_V2_ATTEMPT15_REPORT.md:3-3` |
| v2.3.8 Att13 | complete | 1,402 | match / match / match / match | `gemma3-40x20-cellB-v2-clean_joint-13/events.jsonl:1-4400` `gemma3-40x20-cellB-v2-clean_joint-13/terminal.metrics:41-128` `gemma3-40x20-cellB-v2-clean_joint-13/physical.tsv:85-1524` `gemma3-40x20-cellB-v2-clean_joint-13/engine.log:177-2338`  `GEMMA3_CELLB_V2_ATTEMPT13_REPORT.md:3-3` |
| MORI 11 | complete | 1,402 | match / match / match / match | `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/events.jsonl:1-4400` `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/terminal.metrics:41-128` `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/physical.tsv:91-1586` `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/engine.log:181-2379`   |

## Candidate minus full-trace baseline

Rate differences use percentage points. Duration and count differences use the units shown. The source rows above identify the input artifacts.

| Metric | v2.6 Att16 | v2.5 Att15 | v2.3.8 Att13 | MORI 11 |
| --- | --- | --- | --- | --- |
| Makespan (s) | +11.80 | +9.56 | -30.79 | -153.46 |
| Mean JCT (s) | +11.70 | +9.06 | -5.64 | -82.07 |
| TTFT P50 (s) | +0.03 | +0.01 | +0.02 | +0.15 |
| TTFT P95 (s) | -4.83 | +6.07 | -9.15 | +18.93 |
| TTFT P99 (s) | -1.11 | -0.08 | -2.70 | -259.40 |
| TTFT max (s) | -3.10 | +4.89 | -5.66 | -1,044.83 |
| TPOT P50 (ms) | +0.396 | +0.122 | -0.149 | +5.151 |
| TPOT P95 (ms) | +5.773 | +6.576 | -0.117 | -0.971 |
| HBM hit (pp) | -0.49 | +1.98 | +0.60 | +7.38 |
| External hit (pp) | -0.27 | -2.21 | -1.06 | -3.02 |
| Total hit (pp) | -0.77 | -0.24 | -0.46 | +4.36 |
| Cold responses | +9 | +3 | +6 | -44 |
| Completed H2D blocks | -70,418 | -169,322 | -95,130 | +168,919 |
| Completed D2H blocks | — | — | — | — |
| Preemptions | -3 | -2 | -6 | +0 |
| Replay-window NVML mean SM (pp) | +2.87 | +1.29 | +3.35 | -6.88 |
| In-flight NVML mean SM (pp) | +1.64 | +0.54 | +2.30 | -6.87 |
| 1–89% SM samples | -30 | -3 | -55 | +100 |
| Decoding ≥1 and SM = 0% samples | -5 | -10 | -9 | +37 |
| KV <70% and waiting ≥5 (pp) | +2.28 | +3.80 | +0.99 | +10.58 |

## Measurement definitions and coverage

Makespan uses the client window endpoints. JCT is the mean per-program admit-to-finish interval. TTFT uses the runner’s exclusive P95/P99. TPOT is (latency − TTFT) / (output tokens − 1) for responses with at least two output tokens, with inclusive P95. `gemma3-40x20-cellB-v2-clean_joint-17/events.jsonl:1-4400` `run_stage_b_v2.py:76-115` `stage_b_v234_replay_audit.py:140-178`

Terminal cache counters give 103,498,962 prefix-cache query tokens, 68,058,336 HBM hits and 23,911,216 external hits. All three hit rates divide by the HBM query count. Cold counts requests with zero cached prompt tokens. `gemma3-40x20-cellB-v2-clean_joint-17/terminal.metrics:41-128` `gemma3-40x20-cellB-v2-clean_joint-17/events.jsonl:1-4400`

Replay-window SM averages 1,420 NVML samples. In-flight SM averages 1,383 samples with at least one sent request awaiting response. The KV/queue share is 31/284 in-window engine log samples. `gemma3-40x20-cellB-v2-clean_joint-17/physical.tsv:101-1520` `gemma3-40x20-cellB-v2-clean_joint-17/events.jsonl:1-4400` `gemma3-40x20-cellB-v2-clean_joint-17/engine.log:177-2342`

Completed D2H blocks are unavailable from the exported telemetry. The connector exposes store admissions and a pending-store gauge, and the hybrid completion counter is internal. `gemma3-40x20-cellB-v2-clean_joint-17/terminal.metrics:1-634` `../../../../../zx-envs/agentinfer-vllm-0.31.0/lib/python3.12/site-packages/vllm/v1/simple_kv_offload/metrics.py:185-224` `../../../.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/offload.py:399-411`

## GPU guard, freezes and release

613 guard polls, 594 with owned PIDs, maximum gap 12.444414 s overall and 8.434182 s in replay. Maximum NVML sample gap 11.366 s. `gemma3-40x20-cellB-v2-clean_joint-17.checkpoints.jsonl:612-613` `gemma3-40x20-cellB-v2-clean_joint-17.checkpoints.jsonl:54-55` `gemma3-40x20-cellB-v2-clean_joint-17/physical.tsv:101-1520`

Foreign GPU PIDs [], unresolved GPU PIDs []. `gemma3-40x20-cellB-v2-clean_joint-17.checkpoints.jsonl:1-614` `gemma3-40x20-cellB-v2-clean_joint-17/health.jsonl:1-50`

The longest consecutive in-window 0% SM span was 32.011 s. There were 2 in-flight spans and 2 decoding spans with at least two consecutive 0% samples. Duration is last minus first sample timestamp. `gemma3-40x20-cellB-v2-clean_joint-17/physical.tsv:1481-1497` `gemma3-40x20-cellB-v2-clean_joint-17/events.jsonl:1-4400`

| Active state throughout | 0% SM samples | First Unix s | Last Unix s | Span (s) | Source |
| --- | --- | --- | --- | --- | --- |
| In flight | 2 | 1797094402.992 | 1797094404.992 | 2.000 | `gemma3-40x20-cellB-v2-clean_joint-17/physical.tsv:426-427` |
| In flight | 2 | 1797095223.381 | 1797095225.381 | 2.000 | `gemma3-40x20-cellB-v2-clean_joint-17/physical.tsv:836-837` |
| Decoding | 2 | 1797094402.992 | 1797094404.992 | 2.000 | `gemma3-40x20-cellB-v2-clean_joint-17/physical.tsv:426-427` |
| Decoding | 2 | 1797095223.381 | 1797095225.381 | 2.000 | `gemma3-40x20-cellB-v2-clean_joint-17/physical.tsv:836-837` |

## GPU release receipt

| Check | Compute PIDs | Graphics PIDs | SM (%) |
| --- | --- | --- | --- |
| Immediately after release | [] | [] | 0 |
| Follow-up | [] | [] | 0 |

`gemma3-40x20-cellB-v2-clean_joint-17.terminal-gpu-verification.log:1-2` `gemma3-40x20-cellB-v2-clean_joint-17.post-release-gpu.log:1-2`

Full-precision parsed values and gate evidence. `gemma3-40x20-cellB-v2-clean_joint-17.audit-metrics.json:1-1669`
