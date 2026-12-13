# CleanJoint Stage B v2.6 · Gemma 3 12B IT Cell B Attempt 16

**Replay validation FAIL.** GPU 7 recorded 1,402 valid responses, 40 completed programs and 49,151 usable slots. Makespan 2,840.08 s and replay-window SM 83.19%. `gemma3-40x20-cellB-v2-clean_joint-16/events.jsonl:1-4400` `gemma3-40x20-cellB-v2-clean_joint-16/ready.metrics:567-567` `gemma3-40x20-cellB-v2-clean_joint-16/physical.tsv:87-1502`

## Run contract

Physical L20X GPU 7 (GPU-0e488755-d8ed-b688-81e7-8e377dc10fd5), branch `local/clean-joint-stage-b-v2`, revision `85b951b3b21c4c21586d7013615fc2196398180b`. `v26_dual_codex_execution.log:1-5` `v26_dual_codex_gemma3_worker.log:1-5`

```bash
/usr/bin/gpu run -G 7 -t 20m -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe_gemma3_v2.py 18
/usr/bin/gpu run -G 7 -t 2h -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/run_stage_b_v2.py gemma3-40x20-cellB clean_joint 16
```

`probe-v2-gemma3-18.launch.log:1-15` `gemma3-40x20-cellB-v2-clean_joint-16.launch.log:1-30`

## Probe 18

Physical GPU 7 (GPU-0e488755-d8ed-b688-81e7-8e377dc10fd5). Scheduler exit=0. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-18.launch.log:1-15`  
vanilla restored hbm_hits=0.0, external_hits=1248.0, total_hits=1248.0, response_cached_tokens=1248, h2d_blocks=398.0. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-18/vanilla/result.json:1-152`  
clean_joint restored hbm_hits=0.0, external_hits=1248.0, total_hits=1248.0, response_cached_tokens=1248, h2d_blocks=398.0. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-18/clean_joint/result.json:1-152`  
cold 32-token parity=True, token_counts=32/32. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-18/vanilla/result.json:36-69` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-18/clean_joint/result.json:36-69`  
hbm 32-token parity=True, token_counts=32/32. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-18/vanilla/result.json:70-103` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-18/clean_joint/result.json:70-103`  
restored 32-token parity=True, token_counts=32/32. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-18/vanilla/result.json:104-137` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-18/clean_joint/result.json:104-137`  
Checks {"vanilla_contract": true, "restored_hit_gate": true, "clean_joint_contract": true, "cold_parity": true, "hbm_parity": true, "restored_parity": true, "probe_exit": true}.  
The probe writes arm results before its 1,024 external-hit assertion. Expected internal assertion observed=False. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe_gemma3_v2.py:196-243`  
vanilla engine exits={"engine": 0}. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-18/vanilla/process-exits.json:1-3`  
clean_joint engine exits={"engine": 0}. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-18/clean_joint/process-exits.json:1-3`  
Guard polls=52, owned polls=21, max interval=5.000114s, errors=0, stalls=0, foreign=[], unresolved=[]. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-18.checkpoints.jsonl:1-53`  
Terminal and follow-up verification. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-18.terminal-audit.log:1-5` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-18.terminal-gpu-verification.log:1-2` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-18.post-release-gpu.log:1-2`  
Exact and operational checks {"zero_scheduler_exit": true, "five_second_guard": true, "terminal_release": true, "clean_tree": true, "historical_parity": true, "vanilla_exact_restore": true, "vanilla_engine_exit": true, "clean_joint_exact_restore": true, "clean_joint_engine_exit": true}.  
Parity gate PASS.  

`probe-v2-gemma3-18.parity-audit.log:1-14` `probe-v2-gemma3-18.terminal-gpu-verification.log:1-2`

## Replay validation

| Gate | Result | Observed | Evidence |
| --- | --- | --- | --- |
| Request count | PASS | 1,402 / 1,402 | `gemma3-40x20-cellB-v2-clean_joint-16/events.jsonl:1-4400` `gemma3-40x20-cellB-v2-clean_joint-16/summary.json:1-24` |
| Completed programs | PASS | 40 / 40 | `gemma3-40x20-cellB-v2-clean_joint-16/events.jsonl:1-4400` `gemma3-40x20-cellB-v2-clean_joint-16/summary.json:1-24` |
| Usable GPU slots | PASS | 49,151 / 49,151 | `gemma3-40x20-cellB-v2-clean_joint-16/ready.metrics:567-567` `gemma3-40x20-cellB-v2-clean_joint-16/summary.json:1-24` |
| Replay trace and releases | PASS | 1,402 sends, 92 releases | `gemma3-40x20-cellB-v2-clean_joint-16/events.jsonl:1-4400` |
| Zero errors | PASS | 0 trace, 0 process log, 0 guard, 0 runner monitor | `gemma3-40x20-cellB-v2-clean_joint-16/events.jsonl:1-4400` `gemma3-40x20-cellB-v2-clean_joint-16.checkpoints.jsonl:1-607` `gemma3-40x20-cellB-v2-clean_joint-16/engine.log:1-2360` `gemma3-40x20-cellB-v2-clean_joint-16/client.log` (empty) `gemma3-40x20-cellB-v2-clean_joint-16/observer.log:1-6` |
| Guard coverage | PASS | 606 ownership polls, max 5.001 s between polls | `gemma3-40x20-cellB-v2-clean_joint-16.checkpoints.jsonl:1-607` `gemma3-40x20-cellB-v2-clean_joint-16/physical.tsv:87-1502` |
| Zero stalls at 180 s | PASS | 0 detected | `gemma3-40x20-cellB-v2-clean_joint-16.checkpoints.jsonl:1-607` `gemma3-40x20-cellB-v2-clean_joint-16/events.jsonl:1-4400` `gemma3-40x20-cellB-v2-clean_joint-16/physical.tsv:87-1502` |
| Zero foreign or unresolved GPU PIDs | PASS | 0 foreign, 0 unresolved | `gemma3-40x20-cellB-v2-clean_joint-16.checkpoints.jsonl:1-607` `gemma3-40x20-cellB-v2-clean_joint-16/health.jsonl:1-50` |
| Clean GPU release and exits | PASS | compute [], graphics [], scheduler exit 0, children {"client": 0, "observer": -2, "engine": 0} | `gemma3-40x20-cellB-v2-clean_joint-16.terminal-audit.log:1-9` `gemma3-40x20-cellB-v2-clean_joint-16/process-exits.json:1-5` `gemma3-40x20-cellB-v2-clean_joint-16.launch.log:1-30` |
| Revision and physical GPU | PASS | GPU 7, worktree 85b951b3b21c4c21586d7013615fc2196398180b | `gemma3-40x20-cellB-v2-clean_joint-16.preflight.log:1-53` `gemma3-40x20-cellB-v2-clean_joint-16/contract.json:1-20` `gemma3-40x20-cellB-v2-clean_joint-16.terminal-audit.log:1-9` |
| Makespan ≤3,000.0 s | PASS | 2,840.08 s | `gemma3-40x20-cellB-v2-clean_joint-16/summary.json:1-24` `gemma3-40x20-cellB-v2-clean_joint-16/events.jsonl:1-4400` |
| Replay NVML mean SM ≥85.0% | FAIL | 83.19% | `gemma3-40x20-cellB-v2-clean_joint-16/physical.tsv:87-1502` |
| Probe parity and release | PASS | Passed launch gate | `probe-v2-gemma3-18.parity-audit.log:1-14` |
| Replay event identity and order | PASS | request_ids_one_each=True, request_metadata_and_timing=True, programs_one_finish_per_admit=True, program_release_ids=True, window_and_order=True | `gemma3-40x20-cellB-v2-clean_joint-16/events.jsonl:1-4400` |
| Finite latency and NVML audit | PASS | Cache arithmetic agrees True, guard NVML count agrees True, 278 engine samples | `gemma3-40x20-cellB-v2-clean_joint-16/events.jsonl:1-4400` `gemma3-40x20-cellB-v2-clean_joint-16/terminal.metrics:41-128` `gemma3-40x20-cellB-v2-clean_joint-16/physical.tsv:87-1502` `gemma3-40x20-cellB-v2-clean_joint-16/engine.log:179-2331` |
| Summary matches independent recomputation | PASS | 14/14 fields or counter maps agree | `gemma3-40x20-cellB-v2-clean_joint-16/summary.json:1-24` `gemma3-40x20-cellB-v2-clean_joint-16/events.jsonl:1-4400` `gemma3-40x20-cellB-v2-clean_joint-16/ready.metrics:567-567` `gemma3-40x20-cellB-v2-clean_joint-16/terminal.metrics:1-634` `gemma3-40x20-cellB-v2-clean_joint-16/health.jsonl:1-50` |
| Model and replay configuration | PASS | 12 workload and cache settings checked against v2.5 | `gemma3-40x20-cellB-v2-clean_joint-16/contract.json:1-20` `gemma3-40x20-cellB-v2-clean_joint-15/contract.json:1-20` |
| Guard PID attribution and health sampling | PASS | 606 polls, 588 with owned PIDs, 50 health records | `gemma3-40x20-cellB-v2-clean_joint-16.checkpoints.jsonl:1-607` `gemma3-40x20-cellB-v2-clean_joint-16/health.jsonl:1-50` |
| Replay request, response, plan and cohort match | PASS | 5/5 exact trace pairings | `gemma3-40x20-cellB-v2-clean_joint-16/events.jsonl:1-4400` `gemma3-40x20-cellB-v2-clean_joint-15/events.jsonl:1-4400` `gemma3-40x20-cellB-v2-clean_joint-14/events.jsonl:1-4400` `gemma3-40x20-cellB-v2-clean_joint-13/events.jsonl:1-4400` `gemma3-40x20-cellB-v2-clean_joint-12/events.jsonl:1-4400` `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/events.jsonl:1-4400` |
| Engine lifecycle terminal state | PASS | terminal payload={} | `gemma3-40x20-cellB-v2-clean_joint-16/programs-terminal.json:1-1` |
| Historical 5 s guard cadence | PASS | Maximum 5.001365 s against <6 s | `gemma3-40x20-cellB-v2-clean_joint-16.checkpoints.jsonl:244-245` |
| Probe exact blocking command and reservation window | PASS | GPU 7, GPU-0e488755-d8ed-b688-81e7-8e377dc10fd5, wall-clock timeout 20m | `probe-v2-gemma3-18.preflight.log:1-53` `probe-v2-gemma3-18.launch.log:1-15` |
| Probe clean revision before launch and at terminal | PASS | Expected 85b951b3b21c4c21586d7013615fc2196398180b, porcelain empty | `probe-v2-gemma3-18.preflight.log:1-6` `probe-v2-gemma3-18.terminal-audit.log:1-4` |
| Probe 5 s guard and session ownership | PASS | 52 polls, 21 with owned PIDs, maximum 5.000114 s | `probe-v2-gemma3-18.checkpoints.jsonl:1-53` |
| Probe terminal and follow-up NVML release | PASS | compute [], graphics [], SM 0%, compute [], graphics [], SM 0% | `probe-v2-gemma3-18.terminal-audit.log:1-5` `probe-v2-gemma3-18.terminal-gpu-verification.log:1-2` `probe-v2-gemma3-18.post-release-gpu.log:1-2` |
| Replay exact blocking command and reservation window | PASS | GPU 7, GPU-0e488755-d8ed-b688-81e7-8e377dc10fd5, wall-clock timeout 2h | `gemma3-40x20-cellB-v2-clean_joint-16.preflight.log:1-53` `gemma3-40x20-cellB-v2-clean_joint-16.launch.log:1-30` |
| Replay clean revision before launch and at terminal | PASS | Expected 85b951b3b21c4c21586d7013615fc2196398180b, porcelain empty | `gemma3-40x20-cellB-v2-clean_joint-16.preflight.log:1-6` `gemma3-40x20-cellB-v2-clean_joint-16.terminal-audit.log:1-4` |
| Replay 5 s guard and session ownership | PASS | 606 polls, 588 with owned PIDs, maximum 5.001365 s | `gemma3-40x20-cellB-v2-clean_joint-16.checkpoints.jsonl:1-607` |
| Replay terminal and follow-up NVML release | PASS | compute [], graphics [], SM 0%, compute [], graphics [], SM 0% | `gemma3-40x20-cellB-v2-clean_joint-16.terminal-audit.log:1-9` `gemma3-40x20-cellB-v2-clean_joint-16.terminal-gpu-verification.log:1-2` `gemma3-40x20-cellB-v2-clean_joint-16.post-release-gpu.log:1-2` |

The historical Phase A makespan headroom was +159.922 s. The mean-SM margin against 85% was -1.812 percentage points. `gemma3-40x20-cellB-v2-clean_joint-16/events.jsonl:1-4400` `gemma3-40x20-cellB-v2-clean_joint-16/physical.tsv:87-1502` `GEMMA3_CELLB_V2_ATTEMPT15_REPORT.md:33-34`

Attempt 16 figures are descriptive because replay validation failed. `gemma3-40x20-cellB-v2-clean_joint-16/events.jsonl:1-4400`

## Guard, freezes and GPU release

The guard recorded 606 polls, with a maximum interval of 5.001365 s overall and 5.001365 s ending inside the observed replay. NVML's maximum sample gap was 8.515 s. `gemma3-40x20-cellB-v2-clean_joint-16.checkpoints.jsonl:244-245` `gemma3-40x20-cellB-v2-clean_joint-16.checkpoints.jsonl:244-245` `gemma3-40x20-cellB-v2-clean_joint-16/physical.tsv:87-1502`

Foreign PIDs [], unresolved PIDs []. `gemma3-40x20-cellB-v2-clean_joint-16.checkpoints.jsonl:1-607` `gemma3-40x20-cellB-v2-clean_joint-16/health.jsonl:1-50`

Longest in-window 0% SM span was 72.017 s. In-flight freeze spans numbered 2, and spans with active decoding throughout numbered 1. The longest decoding span was 2.000 s. `gemma3-40x20-cellB-v2-clean_joint-16/physical.tsv:1451-1487` `gemma3-40x20-cellB-v2-clean_joint-16/events.jsonl:1-4400`

| Request state throughout span | 0% SM samples | First NVML timestamp (Unix s) | Last NVML timestamp (Unix s) | Span (s) | Evidence |
| --- | --- | --- | --- | --- | --- |
| In flight | 2 | 1797081441.317 | 1797081443.317 | 2.000 | `gemma3-40x20-cellB-v2-clean_joint-16/physical.tsv:698-699` |
| In flight | 2 | 1797083030.269 | 1797083032.269 | 2.000 | `gemma3-40x20-cellB-v2-clean_joint-16/physical.tsv:1492-1493` |
| Decoding | 2 | 1797081441.317 | 1797081443.317 | 2.000 | `gemma3-40x20-cellB-v2-clean_joint-16/physical.tsv:698-699` |

The terminal scrape counted 103,498,962 prefix-query tokens, 68,567,536 HBM hits and 24,194,544 external hits. `gemma3-40x20-cellB-v2-clean_joint-16/terminal.metrics:41-128`

Cumulative completed D2H blocks are unavailable. The scrape exposes the pending-store gauge and has no cumulative store-block counter. Save outcomes count admission decisions. `gemma3-40x20-cellB-v2-clean_joint-16/terminal.metrics:1-634` `/data/zx-envs/agentinfer-vllm-0.31.0/lib/python3.12/site-packages/vllm/v1/simple_kv_offload/metrics.py:185-224`

## Release verification

Terminal and delayed NVML checks confirmed compute [], graphics [], SM 0% on GPU 7. `gemma3-40x20-cellB-v2-clean_joint-16.terminal-gpu-verification.log:1-2` `gemma3-40x20-cellB-v2-clean_joint-16.post-release-gpu.log:1-2`

## Performance and cache

| Arm | Makespan / mean JCT (s) | HBM / external / total (%) | Cold responses | H2D / D2H / preemptions | Evidence |
| --- | --- | --- | --- | --- | --- |
| v2.6 | 2,840.08 / 1,098.07 | 66.25 / 23.38 / 89.63 | 204 | 1,369,128 / — / 3 | `gemma3-40x20-cellB-v2-clean_joint-16/events.jsonl:1-4400` `gemma3-40x20-cellB-v2-clean_joint-16/terminal.metrics:41-128` |
| v2.5 Att15 | 2,842.31 / 1,100.72 | 63.78 / 25.31 / 89.10 | 210 | 1,468,032 / — / 2 | `gemma3-40x20-cellB-v2-clean_joint-15/events.jsonl:1-4400` `gemma3-40x20-cellB-v2-clean_joint-15/terminal.metrics:41-128` |
| v2.4 Att14 | 2,912.07 / 1,123.42 | 41.28 / 48.44 / 89.73 | 201 | 2,775,029 / — / 7 | `gemma3-40x20-cellB-v2-clean_joint-14/events.jsonl:1-4400` `gemma3-40x20-cellB-v2-clean_joint-14/terminal.metrics:41-128` |
| v2.3.8 Att13 | 2,882.66 / 1,115.42 | 65.16 / 24.16 / 89.32 | 207 | 1,393,840 / — / 6 | `gemma3-40x20-cellB-v2-clean_joint-13/events.jsonl:1-4400` `gemma3-40x20-cellB-v2-clean_joint-13/terminal.metrics:41-128` |
| v2.2 Att12 | 2,814.46 / 1,090.47 | 64.00 / 26.01 / 90.01 | 198 | 1,386,538 / — / 5 | `gemma3-40x20-cellB-v2-clean_joint-12/events.jsonl:1-4400` `gemma3-40x20-cellB-v2-clean_joint-12/terminal.metrics:41-128` |
| MORI 11 | 3,005.33 / 1,191.85 | 58.38 / 26.12 / 84.50 | 257 | 1,129,791 / — / 0 | `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/events.jsonl:1-4400` `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/terminal.metrics:41-128` |

All cache rates use cumulative terminal prefix-query tokens as the denominator. Total hit rate sums HBM and external hit tokens. A cold response is a successful response with zero client-reported cached tokens. H2D is the completed load-block counter. An em dash means the metric is unavailable. `stage_b_v234_replay_audit.py:94-115` `run_stage_b_v2.py:35-57`

## Latency

| Arm | TTFT P50 / P95 / P99 / max (s) | TPOT P50 / P95 (ms) | Evidence |
| --- | --- | --- | --- |
| v2.6 | 0.55 / 61.84 / 85.68 / 99.73 | 27.307 / 57.431 | `gemma3-40x20-cellB-v2-clean_joint-16/events.jsonl:1-4400` |
| v2.5 Att15 | 0.57 / 50.94 / 84.65 / 91.74 | 27.580 / 56.628 | `gemma3-40x20-cellB-v2-clean_joint-15/events.jsonl:1-4400` |
| v2.4 Att14 | 1.86 / 49.35 / 90.17 / 174.33 | 30.758 / 66.438 | `gemma3-40x20-cellB-v2-clean_joint-14/events.jsonl:1-4400` |
| v2.3.8 Att13 | 0.55 / 66.15 / 87.27 / 102.29 | 27.851 / 63.320 | `gemma3-40x20-cellB-v2-clean_joint-13/events.jsonl:1-4400` |
| v2.2 Att12 | 0.54 / 55.05 / 88.42 / 98.89 | 26.861 / 62.491 | `gemma3-40x20-cellB-v2-clean_joint-12/events.jsonl:1-4400` |
| MORI 11 | 0.43 / 38.08 / 343.97 / 1,141.46 | 22.551 / 64.174 | `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/events.jsonl:1-4400` |

JCT spans slot admission to completion. TTFT uses the runner’s percentile convention. TPOT divides latency after the first token by output tokens minus one, with inclusive interpolation for P95. `run_stage_b_v2.py:91-114` `stage_b_v234_replay_audit.py:148-176`

## GPU and queue samples

| Arm | Replay / in-flight samples | Replay / in-flight mean SM (%) | 1–89% SM count (share) | Decoding with SM 0% | Longest consecutive 0% SM (s) | KV <70% and waiting ≥5 | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v2.6 | 1,416 / 1,356 | 83.19 / 86.57 | 280 (19.77%) | 50 | 72.02 | 24 / 278 (8.63%) | `gemma3-40x20-cellB-v2-clean_joint-16/physical.tsv:87-1502` `gemma3-40x20-cellB-v2-clean_joint-16/engine.log:179-2331` |
| v2.5 Att15 | 1,400 / 1,353 | 84.76 / 87.67 | 253 (18.07%) | 55 | 60.01 | 20 / 281 (7.12%) | `gemma3-40x20-cellB-v2-clean_joint-15/physical.tsv:104-1503` `gemma3-40x20-cellB-v2-clean_joint-15/engine.log:176-2335` |
| v2.4 Att14 | 1,451 / 1,407 | 81.53 / 83.91 | 316 (21.78%) | 75 | 58.01 | 11 / 287 (3.83%) | `gemma3-40x20-cellB-v2-clean_joint-14/physical.tsv:87-1537` `gemma3-40x20-cellB-v2-clean_joint-14/engine.log:179-2352` |
| v2.3.8 Att13 | 1,440 / 1,384 | 82.70 / 85.90 | 305 (21.18%) | 54 | 76.02 | 28 / 282 (9.93%) | `gemma3-40x20-cellB-v2-clean_joint-13/physical.tsv:85-1524` `gemma3-40x20-cellB-v2-clean_joint-13/engine.log:177-2338` |
| v2.2 Att12 | 1,406 / 1,359 | 83.91 / 86.77 | 291 (20.70%) | 46 | 58.01 | 23 / 277 (8.30%) | `gemma3-40x20-cellB-v2-clean_joint-12/physical.tsv:85-1490` `gemma3-40x20-cellB-v2-clean_joint-12/engine.log:177-2325` |
| MORI 11 | 1,496 / 1,460 | 92.93 / 95.08 | 150 (10.03%) | 8 | 42.02 | 1 / 297 (0.34%) | `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/physical.tsv:91-1586` `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/engine.log:181-2379` |

Replay SM averages NVML rows whose timestamps fall inside the trace window. In-flight spans send to response. Decode spans first-token event to response. A freeze is at least two consecutive qualifying 0% SM observations. Its duration is elapsed time between its first and last observations. The queue share uses in-window engine log rows containing both the waiting-request count and GPU KV-cache usage. `../../qwen38-agentx64-mori-20261201/observe.py:20-33` `stage_b_v25_gemma_audit.py:46-65` `stage_b_v234_replay_audit.py:119-137`

## Candidate minus baseline

| Baseline | Makespan Δ (s / %) | Mean JCT Δ (s) | HBM / external / total Δ (pp) | Cold Δ | H2D / D2H / preemptions Δ | Replay / in-flight SM Δ (pp) | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v2.5 Att15 | -2.23 / -0.08 | -2.65 | +2.47 / -1.94 / +0.53 | -6 | -98,904 / — / +1 | -1.58 / -1.10 | `gemma3-40x20-cellB-v2-clean_joint-15/events.jsonl:1-4400` `gemma3-40x20-cellB-v2-clean_joint-15/terminal.metrics:41-128` `gemma3-40x20-cellB-v2-clean_joint-15/physical.tsv:104-1503` |
| v2.4 Att14 | -71.99 / -2.47 | -25.34 | +24.97 / -25.07 / -0.10 | +3 | -1,405,901 / — / -4 | +1.66 / +2.66 | `gemma3-40x20-cellB-v2-clean_joint-14/events.jsonl:1-4400` `gemma3-40x20-cellB-v2-clean_joint-14/terminal.metrics:41-128` `gemma3-40x20-cellB-v2-clean_joint-14/physical.tsv:87-1537` |
| v2.3.8 Att13 | -42.58 / -1.48 | -17.34 | +1.09 / -0.78 / +0.31 | -3 | -24,712 / — / -3 | +0.49 / +0.66 | `gemma3-40x20-cellB-v2-clean_joint-13/events.jsonl:1-4400` `gemma3-40x20-cellB-v2-clean_joint-13/terminal.metrics:41-128` `gemma3-40x20-cellB-v2-clean_joint-13/physical.tsv:85-1524` |
| v2.2 Att12 | +25.62 / +0.91 | +7.61 | +2.25 / -2.64 / -0.38 | +6 | -17,410 / — / -2 | -0.72 / -0.20 | `gemma3-40x20-cellB-v2-clean_joint-12/events.jsonl:1-4400` `gemma3-40x20-cellB-v2-clean_joint-12/terminal.metrics:41-128` `gemma3-40x20-cellB-v2-clean_joint-12/physical.tsv:85-1490` |
| MORI 11 | -165.25 / -5.50 | -93.77 | +7.87 / -2.75 / +5.13 | -53 | +239,337 / — / +3 | -9.75 / -8.51 | `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/events.jsonl:1-4400` `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/terminal.metrics:41-128` `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/physical.tsv:91-1586` |

| Baseline | TTFT P50 / P95 / P99 / max Δ (s) | TPOT P50 / P95 Δ (ms) | 1–89% SM Δ count | Decoding with SM 0% Δ count | KV <70% and waiting ≥5 Δ (pp) | Evidence |
| --- | --- | --- | --- | --- | --- | --- |
| v2.5 Att15 | -0.02 / +10.90 / +1.03 / +7.99 | -0.274 / +0.803 | +27 | -5 | +1.52 | `gemma3-40x20-cellB-v2-clean_joint-15/events.jsonl:1-4400` `gemma3-40x20-cellB-v2-clean_joint-15/physical.tsv:104-1503` `gemma3-40x20-cellB-v2-clean_joint-15/engine.log:176-2335` |
| v2.4 Att14 | -1.31 / +12.49 / -4.49 / -74.60 | -3.451 / -9.007 | -36 | -25 | +4.80 | `gemma3-40x20-cellB-v2-clean_joint-14/events.jsonl:1-4400` `gemma3-40x20-cellB-v2-clean_joint-14/physical.tsv:87-1537` `gemma3-40x20-cellB-v2-clean_joint-14/engine.log:179-2352` |
| v2.3.8 Att13 | -0.01 / -4.31 / -1.59 / -2.56 | -0.544 / -5.889 | -25 | -4 | -1.30 | `gemma3-40x20-cellB-v2-clean_joint-13/events.jsonl:1-4400` `gemma3-40x20-cellB-v2-clean_joint-13/physical.tsv:85-1524` `gemma3-40x20-cellB-v2-clean_joint-13/engine.log:177-2338` |
| v2.2 Att12 | +0.01 / +6.79 / -2.74 / +0.84 | +0.446 / -5.060 | -11 | +4 | +0.33 | `gemma3-40x20-cellB-v2-clean_joint-12/events.jsonl:1-4400` `gemma3-40x20-cellB-v2-clean_joint-12/physical.tsv:85-1490` `gemma3-40x20-cellB-v2-clean_joint-12/engine.log:177-2325` |
| MORI 11 | +0.12 / +23.76 / -258.29 / -1,041.73 | +4.756 / -6.743 | +130 | +42 | +8.30 | `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/events.jsonl:1-4400` `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/physical.tsv:91-1586` `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/engine.log:181-2379` |

## Replay pairing

| Baseline | Matching request signatures | Pairing / response tokens / plan / cohort | Evidence |
| --- | --- | --- | --- |
| v2.5 Att15 | 1,402 | match / match / match / match | `gemma3-40x20-cellB-v2-clean_joint-16/events.jsonl:1-4400` `gemma3-40x20-cellB-v2-clean_joint-15/events.jsonl:1-4400` |
| v2.4 Att14 | 1,402 | match / match / match / match | `gemma3-40x20-cellB-v2-clean_joint-16/events.jsonl:1-4400` `gemma3-40x20-cellB-v2-clean_joint-14/events.jsonl:1-4400` |
| v2.3.8 Att13 | 1,402 | match / match / match / match | `gemma3-40x20-cellB-v2-clean_joint-16/events.jsonl:1-4400` `gemma3-40x20-cellB-v2-clean_joint-13/events.jsonl:1-4400` |
| v2.2 Att12 | 1,402 | match / match / match / match | `gemma3-40x20-cellB-v2-clean_joint-16/events.jsonl:1-4400` `gemma3-40x20-cellB-v2-clean_joint-12/events.jsonl:1-4400` |
| MORI 11 | 1,402 | match / match / match / match | `gemma3-40x20-cellB-v2-clean_joint-16/events.jsonl:1-4400` `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/events.jsonl:1-4400` |

## Baseline qualifications

- v2.5 Att15 recorded Phase A STOP. `GEMMA3_CELLB_V2_ATTEMPT15_REPORT.md:3-3`
- v2.4 Att14 recorded Phase A STOP. `GEMMA3_CELLB_V2_ATTEMPT14_REPORT.md:3-3`
- v2.3.8 Att13 recorded Phase A STOP. `GEMMA3_CELLB_V2_ATTEMPT13_REPORT.md:3-3`
- v2.2 Att12 recorded Phase A STOP. `GEMMA3_CELLB_V2_ATTEMPT12_REPORT.md:3-3`

Attempt 12 follows the requested run ID. Its archived report identifies the revision as Stage B v2.3.5. `GEMMA3_CELLB_V2_ATTEMPT12_REPORT.md:1-3`

Full-precision recomputation and gate results. `gemma3-40x20-cellB-v2-clean_joint-16.audit-metrics.json:1-1946`
