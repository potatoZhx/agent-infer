# CleanJoint Stage B v2.7 · Qwen3.8-27B AgentX 64/32 Attempt 09

**Replay skipped after probe failure.** `v27_dual_codex_qwen38_worker.log:1-4` `probe-v2-qwen38-10.parity-audit.log:1-12`

## Run contract

Revision 31de082b22cb715df64a424d375a695c899b61cb on local/clean-joint-stage-b-v2. Physical L20X GPU 4 (GPU-3e893502-9769-d3ff-450d-2033b31bb63e). `v27_dual_codex_execution.log:1-7` `v27_dual_codex_qwen38_worker.log:1-4`

    /usr/bin/gpu run -G 4 -t 30m -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe_qwen38_v2.py 10

`probe-v2-qwen38-10.preflight.log:1-55` `probe-v2-qwen38-10.launch.log:1-194`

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

Performance and win bars are unmeasured. `v27_dual_codex_qwen38_worker.log:1-4`

## Replay time and latency

| Metric | v2.7 (skipped) | v2.5 Att07 | v2.3.8 Att05 | MORI 11 | Candidate evidence |
| --- | --- | --- | --- | --- | --- |
| Makespan (s) | — | 7,861.46 | 5,351.12 | 5,314.82 | Missing artifact events.jsonl |
| Mean JCT (s) | — | 3,263.24 | 2,041.16 | 2,105.10 | Missing artifact events.jsonl |
| TTFT P50 (s) | — | 23.40 | 0.87 | 0.52 | Missing artifact events.jsonl |
| TTFT P95 (s) | — | 140.36 | 154.09 | 95.62 | Missing artifact events.jsonl |
| TTFT P99 (s) | — | 208.37 | 535.83 | 869.83 | Missing artifact events.jsonl |
| TTFT max (s) | — | 504.87 | 1,640.30 | 2,647.26 | Missing artifact events.jsonl |
| TPOT P50 (ms) | — | 78.284 | 42.176 | 41.401 | Missing artifact events.jsonl |
| TPOT P95 (ms) | — | 199.211 | 103.815 | 124.805 | Missing artifact events.jsonl |

## Cache and GPU activity

| Metric | v2.7 (skipped) | v2.5 Att07 | v2.3.8 Att05 | MORI 11 | Candidate evidence |
| --- | --- | --- | --- | --- | --- |
| HBM hit (%) | — | 46.48 | 74.04 | 70.72 | Missing artifact engine.metrics |
| External hit (%) | — | 27.55 | 15.98 | 18.37 | Missing artifact engine.metrics |
| Total hit (%) | — | 74.03 | 90.02 | 89.09 | Missing artifact engine.metrics |
| Cold responses | — | 635 | 283 | 292 | Missing artifact events.jsonl |
| Completed H2D blocks | — | 51,383 | 24,394 | 33,751 | Missing artifact engine.metrics |
| Completed D2H blocks | — | — | — | — | `qwen38-64x32-v2-clean_joint-09/terminal.metrics` (absent) |
| Preemptions | — | 4 | 0 | 0 | Missing artifact engine.metrics |
| Replay-window NVML mean SM (%) | — | 96.63 | 95.28 | 97.04 | Missing artifact physical.tsv |
| In-flight NVML mean SM (%) | — | 99.45 | 97.63 | 99.64 | Missing artifact physical.tsv Missing artifact events.jsonl |
| 1–89% SM samples | — | 43 | 148 | 13 | Missing artifact physical.tsv |
| Decoding ≥1 and SM = 0% samples | — | 1 | 0 | 0 | Missing artifact physical.tsv Missing artifact events.jsonl |
| KV <70% and waiting ≥5 (%) | — | 6.24 | 28.90 | 1.34 | `qwen38-64x32-v2-clean_joint-09/engine.log` (absent) |

## Baseline evidence and pairing

| Arm | Evidence scope | Matching request signatures | Requests / output counts / plan / cohort | Source |
| --- | --- | --- | --- | --- |
| v2.6 Att08 | partial | 0 | — / — / — / — | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-08/events.jsonl:1-6160` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-08/engine.metrics:1-54024` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-08/physical.tsv:1-2651`  `qwen38-64x32-v2-clean_joint-08/events.jsonl:5794-5794` `qwen38-64x32-v2-clean_joint-08/engine.log:3526-3539` `QWEN38_64X32_V2_ATTEMPT08_REPORT.md:3-3` |
| v2.5 Att07 | complete trace, foreign PID | 0 | — / — / — / — | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-07/terminal.metrics:41-128` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-07/physical.tsv:98-4006` `qwen38-64x32-v2-clean_joint-07/engine.log:327-4487` `QWEN38_64X32_V2_ATTEMPT07_REPORT.md:220-225` `QWEN38_64X32_V2_ATTEMPT07_REPORT.md:3-3` |
| v2.3.8 Att05 | complete | 0 | — / — / — / — | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-05/terminal.metrics:41-128` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-05/physical.tsv:96-2769` `qwen38-64x32-v2-clean_joint-05/engine.log:327-3876`  `QWEN38_64X32_V2_ATTEMPT05_REPORT.md:3-3` |
| MORI 11 | complete | 0 | — / — / — / — | `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/qwen38-64x32-p0-11/events.jsonl:1-6720` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/qwen38-64x32-p0-11/terminal.metrics:41-128` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/qwen38-64x32-p0-11/physical.tsv:94-2741` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/engine.log:326-3860`   |

Att07 completed the replay trace. The runner withheld its summary after PID 1830596 appeared on 70 guard polls. The archived figures are descriptive. `QWEN38_64X32_V2_ATTEMPT07_REPORT.md:15-27` `QWEN38_64X32_V2_ATTEMPT07_REPORT.md:220-225`

## v2.6 Qwen Attempt 08 before the crash

The first invalid response arrived at 5,077.838 s. The prefix had 1,848 successful requests, 43 completed programs, 2,342.05 s mean JCT over those programs and 299 cold responses. The engine raised AssertionError during Host KV allocation. Full-window makespan and JCT are unavailable. `qwen38-64x32-v2-clean_joint-08/events.jsonl:5794-5794` `qwen38-64x32-v2-clean_joint-08/engine.log:3526-3539` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-08/events.jsonl:1-6160`

| Pre-crash metric | Value | Evidence |
| --- | --- | --- |
| Replay-prefix / in-flight mean SM (%) | 82.91 / 82.91 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-08/physical.tsv:106-2640` |
| 1–89% SM samples / decoding ≥1 and SM 0% | 692 / 41 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-08/physical.tsv:106-2640` |
| KV <70% and waiting ≥5 (%) | 48.62 | `qwen38-64x32-v2-clean_joint-08/engine.log:313-3507` |
| HBM / external / total hit (%) | 74.92 / 11.90 / 86.82 | `qwen38-64x32-v2-clean_joint-08/engine.metrics:53386-54021` |
| H2D / D2H blocks / preemptions | 15,467 / — / 0 | `qwen38-64x32-v2-clean_joint-08/engine.metrics:53386-54021` |

## GPU release receipt

| Check | Compute PIDs | Graphics PIDs | SM (%) |
| --- | --- | --- | --- |
| Immediately after release | [] | [] | 0 |
| Follow-up | [] | [] | 0 |

`probe-v2-qwen38-10.terminal-gpu-verification.log:1-2` `probe-v2-qwen38-10.post-release-gpu.log:1-2`

Full-precision parsed values and gate evidence. `qwen38-64x32-v2-clean_joint-09.audit-metrics.json:1-2977`
