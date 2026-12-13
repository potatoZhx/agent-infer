# CleanJoint Stage B v2.6 · Qwen3.8-27B AgentX 64/32 Attempt 08

**Replay validation FAIL.** GPU 5 recorded 1,848 valid responses, 43 completed programs and 1,483 usable slots. The engine exited before the window closed. `qwen38-64x32-v2-clean_joint-08/events.jsonl:1-6160` `qwen38-64x32-v2-clean_joint-08/ready.metrics:567-567` `qwen38-64x32-v2-clean_joint-08/physical.tsv:1-2651`

## Run contract

Physical L20X GPU 5 (GPU-74686e20-1b86-e2b5-32e3-cee14db6d96c), branch `local/clean-joint-stage-b-v2`, revision `85b951b3b21c4c21586d7013615fc2196398180b`. `v26_dual_codex_execution.log:1-5` `v26_dual_codex_qwen38_worker.log:1-5`

```bash
/usr/bin/gpu run -G 5 -t 30m -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe_qwen38_v2.py 09
/usr/bin/gpu run -G 5 -t 3h -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/run_stage_b_v2.py qwen38-64x32 clean_joint 08
```

`probe-v2-qwen38-09.launch.log:1-192` `qwen38-64x32-v2-clean_joint-08.launch.log:1-12`

## Probe 09

Physical GPU 5 (GPU-74686e20-1b86-e2b5-32e3-cee14db6d96c). Scheduler exit=0. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-09.launch.log:1-192`  
external_restore_observed=PASS (True). `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-09/generation-host.json:1-185`  
both_full_boundaries_external=PASS (True). `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-09/generation-host.json:1-185`  
identical_continuation=PASS (True). `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-09/generation-host.json:1-185`  
distinct_cold_outputs=PASS (True). `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-09/generation-host.json:1-185`  
usable_gpu_slots=PASS (1483). `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-09/ready.metrics:567-567`  
Checks passed=5/5. Probe contract verified=True. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-09/contract.json:1-16`  
Child exits={"generation-host": 0, "engine": 0}. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-09/process-exits.json:1-4`  
Guard polls=107, owned polls=89, max interval=5.403372s, errors=0, stalls=0, foreign=[], unresolved=[]. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-09.checkpoints.jsonl:1-108`  
Terminal and follow-up verification. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-09.terminal-audit.log:1-8` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-09.terminal-gpu-verification.log:1-2` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-09.post-release-gpu.log:1-2`  
Exact and operational checks {"zero_scheduler_exit": true, "five_second_guard": true, "terminal_release": true, "clean_tree": true, "exact_gates": true, "contract": true, "child_exits": true}.  
Parity gate PASS.  

`probe-v2-qwen38-09.parity-audit.log:1-12` `probe-v2-qwen38-09.terminal-gpu-verification.log:1-2`

| Branch | Prompt tokens | Continuation tokens | Pressure requests | Cold cached tokens | Restored cached tokens | External hit tokens | H2D blocks | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 12558 | 16 | 12 | 0 | 12544 | 12,544 | 19 | `probe-v2-qwen38-09/generation-host.json:1-185` |
| 2 | 12556 | 16 | 12 | 0 | 12544 | 12,544 | 19 | `probe-v2-qwen38-09/generation-host.json:1-185` |

Shared boundary 12,544 tokens. `probe-v2-qwen38-09/generation-host.json:1-185`

## Replay validation

| Gate | Result | Observed | Evidence |
| --- | --- | --- | --- |
| Full-run response count | FAIL | 2,036 / 2,151 | `qwen38-64x32-v2-clean_joint-08/events.jsonl:1-6160` `qwen38-64x32-v2-clean_joint-08/summary.json` (absent) |
| Completed programs | FAIL | 43 / 64 | `qwen38-64x32-v2-clean_joint-08/events.jsonl:1-6160` `qwen38-64x32-v2-clean_joint-08/summary.json` (absent) |
| Usable GPU slots with summary corroboration | FAIL | 1,483 / 1,483 | `qwen38-64x32-v2-clean_joint-08/ready.metrics:567-567` `qwen38-64x32-v2-clean_joint-08/summary.json` (absent) |
| Replay trace and releases | FAIL | 2,036 sends, 112 releases | `qwen38-64x32-v2-clean_joint-08/events.jsonl:1-6160` |
| Zero errors | FAIL | 198 trace, 1524 process log, 0 guard, 0 runner monitor | `qwen38-64x32-v2-clean_joint-08/events.jsonl:1-6160` `qwen38-64x32-v2-clean_joint-08.checkpoints.jsonl:1-1066` `qwen38-64x32-v2-clean_joint-08/engine.log:1-5064` `qwen38-64x32-v2-clean_joint-08/client.log:1-43` `qwen38-64x32-v2-clean_joint-08/observer.log` (empty) |
| Full replay-window guard coverage | FAIL | 1,065 ownership polls, max 12.366 s between polls | `qwen38-64x32-v2-clean_joint-08.checkpoints.jsonl:1-1066` `qwen38-64x32-v2-clean_joint-08/physical.tsv:1-2651` |
| Zero stalls at 180 s | PASS | 0 detected | `qwen38-64x32-v2-clean_joint-08.checkpoints.jsonl:1-1066` `qwen38-64x32-v2-clean_joint-08/events.jsonl:1-6160` `qwen38-64x32-v2-clean_joint-08/physical.tsv:1-2651` |
| Zero foreign or unresolved GPU PIDs | PASS | 0 foreign, 0 unresolved | `qwen38-64x32-v2-clean_joint-08.checkpoints.jsonl:1-1066` `qwen38-64x32-v2-clean_joint-08/health.jsonl:1-87` |
| Successful scheduler and child exits | FAIL | compute [], graphics [], scheduler exit 1, children {"client": -2, "observer": 0, "engine": 0} | `qwen38-64x32-v2-clean_joint-08.terminal-audit.log:1-9` `qwen38-64x32-v2-clean_joint-08/process-exits.json:1-5` `qwen38-64x32-v2-clean_joint-08.launch.log:1-12` |
| Revision and physical GPU | PASS | GPU 5, worktree 85b951b3b21c4c21586d7013615fc2196398180b | `qwen38-64x32-v2-clean_joint-08.preflight.log:1-53` `qwen38-64x32-v2-clean_joint-08/contract.json:1-20` `qwen38-64x32-v2-clean_joint-08.terminal-audit.log:1-9` |
| Ready-scrape GPU slots | PASS | 1,483 / 1,483 | `qwen38-64x32-v2-clean_joint-08/ready.metrics:567-567` |
| Probe parity and release | PASS | Passed launch gate | `probe-v2-qwen38-09.parity-audit.log:1-12` |
| Replay event identity and order | FAIL | request_ids_one_each=False, request_metadata_and_timing=False, programs_one_finish_per_admit=False, program_release_ids=False, window_and_order=False | `qwen38-64x32-v2-clean_joint-08/events.jsonl:1-6160` |
| Finite latency and NVML audit | FAIL | Cache arithmetic agrees False, guard NVML count agrees False, 0 engine samples | `qwen38-64x32-v2-clean_joint-08/events.jsonl:1-6160` `qwen38-64x32-v2-clean_joint-08/engine.metrics:1-54024` `qwen38-64x32-v2-clean_joint-08/physical.tsv:1-2651` `qwen38-64x32-v2-clean_joint-08/engine.log:1-5064` |
| Summary matches independent recomputation | FAIL | Summary unavailable | `qwen38-64x32-v2-clean_joint-08/summary.json` (absent) `qwen38-64x32-v2-clean_joint-08/events.jsonl:1-6160` `qwen38-64x32-v2-clean_joint-08/ready.metrics:567-567` `qwen38-64x32-v2-clean_joint-08/terminal.metrics` (absent) `qwen38-64x32-v2-clean_joint-08/health.jsonl:1-87` |
| Model and replay configuration | PASS | 12 workload and cache settings checked against v2.5 | `qwen38-64x32-v2-clean_joint-08/contract.json:1-20` `qwen38-64x32-v2-clean_joint-07/contract.json:1-20` |
| Guard PID attribution and health sampling | PASS | 1,065 polls, 1,044 with owned PIDs, 87 health records | `qwen38-64x32-v2-clean_joint-08.checkpoints.jsonl:1-1066` `qwen38-64x32-v2-clean_joint-08/health.jsonl:1-87` |
| Replay request, response, plan and cohort match | FAIL | 0/4 exact trace pairings | `qwen38-64x32-v2-clean_joint-08/events.jsonl:1-6160` `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-06/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/events.jsonl:1-6720` |
| Engine lifecycle terminal state | FAIL | terminal payload={} | `qwen38-64x32-v2-clean_joint-08/programs-terminal.json` (absent) |
| Probe blocking reservation, GPU and revision | PASS | GPU 5, scheduler exit=0 | `probe-v2-qwen38-09.preflight.log:1-53` `probe-v2-qwen38-09.terminal-audit.log:1-8` |
| Replay blocking reservation, GPU and revision | PASS | GPU 5, scheduler exit=1 | `qwen38-64x32-v2-clean_joint-08.preflight.log:1-53` `qwen38-64x32-v2-clean_joint-08.terminal-audit.log:1-9` |

Attempt 08 figures are descriptive because replay validation failed. `qwen38-64x32-v2-clean_joint-08/events.jsonl:1-6160`

## Measurements before the engine failure

The first invalid response arrived 5,077.838 s after replay start. The trace stopped at 5,114.328 s with 2,036 sends, 1,848 valid responses, 188 invalid responses (20 engine errors and 168 connection errors), and 43 completed programs out of 64. Full-run makespan, mean JCT and summary.json are unavailable. `qwen38-64x32-v2-clean_joint-08/events.jsonl:1-6160` `qwen38-64x32-v2-clean_joint-08/events.jsonl:5794-5794` `qwen38-64x32-v2-clean_joint-08.launch.log:1-12`

| Measurement scope | Value | Evidence |
| --- | --- | --- |
| Mean JCT of completed programs (s) | 2,342.05 | `qwen38-64x32-v2-clean_joint-08/events.jsonl:1-6160` |
| Successful-response TTFT P50 / P95 / P99 / max (s) | 1.37 / 292.01 / 572.42 / 2,371.55 | `qwen38-64x32-v2-clean_joint-08/events.jsonl:1-6160` |
| Successful-response TPOT P50 / P95 (ms) | 54.783 / 147.877 | `qwen38-64x32-v2-clean_joint-08/events.jsonl:1-6160` |
| Cold responses / valid responses before failure | 299 / 1,848 | `qwen38-64x32-v2-clean_joint-08/events.jsonl:1-6160` |
| Last successful scrape HBM / external / total (%) | 74.92 / 11.90 / 86.82 | `qwen38-64x32-v2-clean_joint-08/engine.metrics:53386-54021` |
| Last successful scrape H2D / D2H blocks / preemptions | 15,467 / — / 0 | `qwen38-64x32-v2-clean_joint-08/engine.metrics:53386-54021` |
| Pre-failure NVML samples / in-flight samples | 2,535 / 2,535 | `qwen38-64x32-v2-clean_joint-08/physical.tsv:106-2640` |
| Pre-failure NVML / in-flight SM mean (%) | 82.91 / 82.91 | `qwen38-64x32-v2-clean_joint-08/physical.tsv:106-2640` |
| Pre-failure NVML low-SM samples (1–89%) / share (%) | 692 / 27.30 | `qwen38-64x32-v2-clean_joint-08/physical.tsv:106-2640` |
| Pre-failure samples with decoding ≥1 and SM 0% | 41 | `qwen38-64x32-v2-clean_joint-08/physical.tsv:106-2640` `qwen38-64x32-v2-clean_joint-08/events.jsonl:1-6160` |
| Pre-failure KV <70% and waiting ≥5 count / total (%) | 247 / 508 (48.62%) | `qwen38-64x32-v2-clean_joint-08/engine.log:313-3507` |

The last successful scrape was at 2026-12-12T22:26:17.395413+08:00. Its counters agree with the runner’s periodic metric record. `qwen38-64x32-v2-clean_joint-08/engine.metrics:53386-54021` `qwen38-64x32-v2-clean_joint-08/metrics.jsonl:84-84` `qwen38-64x32-v2-clean_joint-08/engine.metrics:54022-54023`

Completed D2H blocks are unavailable in the surviving scrapes. Pending-store occupancy and save admission outcomes are available metric families. `/data/zx-envs/agentinfer-vllm-0.31.0/lib/python3.12/site-packages/vllm/v1/simple_kv_offload/metrics.py:185-224` `qwen38-64x32-v2-clean_joint-08/engine.metrics:53386-54021`

## Latency for the same successful requests

The selected request IDs are those completed successfully in Attempt 08. Candidate-minus-baseline deltas below compare those IDs only. Full-run comparative deltas are unavailable.

| Baseline | Matched responses | TTFT P50 / P95 / P99 / max Δ (s) | TPOT P50 / P95 Δ (ms) | Evidence |
| --- | --- | --- | --- | --- |
| v2.5 Att07 | 1,848 | -51.58 / +144.62 / +356.01 / +1,866.68 | -31.331 / -63.265 | `qwen38-64x32-v2-clean_joint-08/events.jsonl:1-6160` `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` |
| v2.4 Att06 | 1,848 | +0.18 / +110.69 / -124.34 / +99.35 | +9.760 / +13.982 | `qwen38-64x32-v2-clean_joint-08/events.jsonl:1-6160` `qwen38-64x32-v2-clean_joint-06/events.jsonl:1-6720` |
| v2.3.8 Att05 | 1,848 | +0.20 / +125.64 / +18.19 / +731.25 | +10.476 / +38.770 | `qwen38-64x32-v2-clean_joint-08/events.jsonl:1-6160` `qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` |
| MORI 11 | 1,848 | +0.78 / +188.56 / -348.68 / -275.71 | +11.788 / +20.989 | `qwen38-64x32-v2-clean_joint-08/events.jsonl:1-6160` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/events.jsonl:1-6720` |

## Guard, freezes and GPU release

The guard recorded 1,065 polls, with a maximum interval of 12.365833 s overall and 6.608932 s ending inside the observed replay. NVML's maximum sample gap was 8.374 s. `qwen38-64x32-v2-clean_joint-08.checkpoints.jsonl:1060-1061` `qwen38-64x32-v2-clean_joint-08.checkpoints.jsonl:550-551` `qwen38-64x32-v2-clean_joint-08/physical.tsv:106-2640`

Foreign PIDs [], unresolved PIDs []. `qwen38-64x32-v2-clean_joint-08.checkpoints.jsonl:1-1066` `qwen38-64x32-v2-clean_joint-08/health.jsonl:1-87`

## Diagnostics

- At 22:26:40 CST, the Qwen engine failed during hybrid checkpoint writeback. The host allocation selected a block that failed the physical-free predicate, which requires a non-null block, zero references and both free-list links. The trace establishes the invariant violation and leaves the offending block's state unresolved. `qwen38-64x32-v2-clean_joint-08/engine.log:3526-3539` `../../../.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/offload.py:214-256` `../../../.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/block_pool.py:210-238` `../../../.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/hiradix.py:628-634`
- Scheduler exit 1 followed the engine failure. The pinned run left a started marker and partial artifacts. The requested attempt ID is consumed, and the pinned source and launch contract were preserved. `qwen38-64x32-v2-clean_joint-08.launch.log:1-12` `run_stage_b_v2.py:131-135`
- Scheduler log recorded `Traceback (most recent call last):`. `qwen38-64x32-v2-clean_joint-08.launch.log:5-5`
- Scheduler log recorded `RuntimeError: engine exited during replay`. `qwen38-64x32-v2-clean_joint-08.launch.log:10-10`

## Release verification

Terminal and delayed NVML checks confirmed compute [], graphics [], SM 0% on GPU 5. `qwen38-64x32-v2-clean_joint-08.terminal-gpu-verification.log:1-2` `qwen38-64x32-v2-clean_joint-08.post-release-gpu.log:1-2`

## Performance and cache

| Arm | Makespan / mean JCT (s) | HBM / external / total (%) | Cold responses | H2D / D2H / preemptions | Evidence |
| --- | --- | --- | --- | --- | --- |
| v2.5 Att07 | 7,861.46 / 3,263.24 | 46.48 / 27.55 / 74.03 | 635 | 51,383 / — / 4 | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-07/terminal.metrics:41-128` |
| v2.4 Att06 | 5,648.65 / 2,240.32 | 72.86 / 18.09 / 90.95 | 264 | 28,715 / — / 0 | `qwen38-64x32-v2-clean_joint-06/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-06/terminal.metrics:41-128` |
| v2.3.8 Att05 | 5,351.12 / 2,041.16 | 74.04 / 15.98 / 90.02 | 283 | 24,394 / — / 0 | `qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-05/terminal.metrics:41-128` |
| MORI 11 | 5,314.82 / 2,105.10 | 70.72 / 18.37 / 89.09 | 292 | 33,751 / — / 0 | `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/terminal.metrics:41-128` |

All cache rates use cumulative terminal prefix-query tokens as the denominator. Total hit rate sums HBM and external hit tokens. A cold response is a successful response with zero client-reported cached tokens. H2D is the completed load-block counter. An em dash means the metric is unavailable. `stage_b_v234_replay_audit.py:94-115` `run_stage_b_v2.py:35-57`

## Latency

| Arm | TTFT P50 / P95 / P99 / max (s) | TPOT P50 / P95 (ms) | Evidence |
| --- | --- | --- | --- |
| v2.5 Att07 | 23.40 / 140.36 / 208.37 / 504.87 | 78.284 / 199.211 | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` |
| v2.4 Att06 | 0.97 / 157.10 / 681.21 / 2,272.20 | 43.011 / 123.037 | `qwen38-64x32-v2-clean_joint-06/events.jsonl:1-6720` |
| v2.3.8 Att05 | 0.87 / 154.09 / 535.83 / 1,640.30 | 42.176 / 103.815 | `qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` |
| MORI 11 | 0.52 / 95.62 / 869.83 / 2,647.26 | 41.401 / 124.805 | `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/events.jsonl:1-6720` |

JCT spans slot admission to completion. TTFT uses the runner’s percentile convention. TPOT divides latency after the first token by output tokens minus one, with inclusive interpolation for P95. `run_stage_b_v2.py:91-114` `stage_b_v234_replay_audit.py:148-176`

## GPU and queue samples

| Arm | Replay / in-flight samples | Replay / in-flight mean SM (%) | 1–89% SM count (share) | Decoding with SM 0% | Longest consecutive 0% SM (s) | KV <70% and waiting ≥5 | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v2.5 Att07 | 3,909 / 3,796 | 96.63 / 99.45 | 43 (1.10%) | 1 | 152.06 | 48 / 769 (6.24%) | `qwen38-64x32-v2-clean_joint-07/physical.tsv:98-4006` `qwen38-64x32-v2-clean_joint-07/engine.log:327-4487` |
| v2.4 Att06 | 2,821 / 2,736 | 86.33 / 88.99 | 554 (19.64%) | 13 | 140.03 | 249 / 552 (45.11%) | `qwen38-64x32-v2-clean_joint-06/physical.tsv:101-2921` `qwen38-64x32-v2-clean_joint-06/engine.log:323-3939` |
| v2.3.8 Att05 | 2,674 / 2,605 | 95.28 / 97.63 | 148 (5.53%) | 0 | 104.08 | 152 / 526 (28.90%) | `qwen38-64x32-v2-clean_joint-05/physical.tsv:96-2769` `qwen38-64x32-v2-clean_joint-05/engine.log:327-3876` |
| MORI 11 | 2,648 / 2,577 | 97.04 / 99.64 | 13 (0.49%) | 0 | 116.08 | 7 / 521 (1.34%) | `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/physical.tsv:94-2741` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/engine.log:326-3860` |

Replay SM averages NVML rows whose timestamps fall inside the trace window. In-flight spans send to response. Decode spans first-token event to response. A freeze is at least two consecutive qualifying 0% SM observations. Its duration is elapsed time between its first and last observations. The queue share uses in-window engine log rows containing both the waiting-request count and GPU KV-cache usage. `../../qwen38-agentx64-mori-20261201/observe.py:20-33` `stage_b_v25_gemma_audit.py:46-65` `stage_b_v234_replay_audit.py:119-137`

## Baseline qualifications

- v2.5 Att07 recorded Phase B FAIL. `QWEN38_64X32_V2_ATTEMPT07_REPORT.md:3-3`
- v2.4 Att06 recorded Phase B PASS. `QWEN38_64X32_V2_ATTEMPT06_REPORT.md:3-3`
- v2.3.8 Att05 recorded Phase B PASS. `QWEN38_64X32_V2_ATTEMPT05_REPORT.md:3-3`

The v2.5 Att07 comparison uses raw replay measurements. A foreign PID appeared on 70 guard polls and the runner exited before writing its summary. MORI 11 recorded one periodic health-query timeout. `QWEN38_64X32_V2_ATTEMPT07_REPORT.md:218-224` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/monitor-error.log:1-1`

Full-precision recomputation and gate results. `qwen38-64x32-v2-clean_joint-08.audit-metrics.json:1-4796`
