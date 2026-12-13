# Gemma-3 12B IT Cell B CleanJoint Stage B v2.9 Attempt 19

**Failed replay.** EngineCore raised IndexError in the sliding-window attention cache publication path at 07:43:29 CST. The first invalid response arrived 33.018 s into replay. The scheduler exited 1. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/engine.log:197-234` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19.launch.log:5-12` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/events.jsonl:1-622` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/events.jsonl:111-111` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19.terminal-audit.log:1-9`

## Execution record

| Workload | Blocking GPU command | Evidence |
| --- | --- | --- |
| Probe 21 | `/usr/bin/gpu run -G 5 -t 20m -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe_gemma3_v2.py 21` | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-21.preflight.log:1-8` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-21.launch.log:1-15` |
| Attempt 19 | `/usr/bin/gpu run -G 5 -t 2h -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/run_stage_b_v2.py gemma3-40x20-cellB clean_joint 19` | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19.preflight.log:1-8` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19.launch.log:1-12` |

Both reservations used L20X GPU 5 (GPU-74686e20-1b86-e2b5-32e3-cee14db6d96c). The preflight and post-run worktree checks found `11558df9d1f0de73217d0efdc0eaacc6ea5f3ed5` and empty porcelain. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/v29_dual_codex_selection.log:33-38` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19.preflight.log:1-8` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19.terminal-audit.log:1-9`

## Probe parity and integrity

**Final probe gate PASS.** `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-21.final-gate.log:1-6` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-21.parity-audit.log:1-14`

vanilla restored hbm_hits=0.0, external_hits=1248.0, total_hits=1248.0, response_cached_tokens=1248, h2d_blocks=398.0. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-21/vanilla/result.json:1-152`

clean_joint restored hbm_hits=0.0, external_hits=1248.0, total_hits=1248.0, response_cached_tokens=1248, h2d_blocks=398.0. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-21/clean_joint/result.json:1-152`

cold 32-token parity=True, token_counts=32/32. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-21/vanilla/result.json:36-69` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-21/clean_joint/result.json:36-69`

hbm 32-token parity=True, token_counts=32/32. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-21/vanilla/result.json:70-103` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-21/clean_joint/result.json:70-103`

restored 32-token parity=True, token_counts=32/32. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-21/vanilla/result.json:104-137` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-21/clean_joint/result.json:104-137`

Guard polls=48, owned polls=20, max interval=5.000103s, errors=0, stalls=0, foreign=[], unresolved=[]. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-21.checkpoints.jsonl:1-49`

vanilla_num_gpu_blocks=[(538, 600), (1121, 600)] /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-21/vanilla/engine.metrics:538-1121

clean_joint_num_gpu_blocks=[(538, 600), (1121, 600)] /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-21/clean_joint/engine.metrics:538-1121

Probe release evidence. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-21.terminal-audit.log:1-5` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-21.terminal-gpu-verification.log:1-2` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-21.post-release-gpu.log:1-2`

## Replay integrity and failure

| Check | Observation | Evidence |
| --- | --- | --- |
| Trace completion | 18/1,402 successful requests, 0/40 completed programs, 282 sends, 282 response records, 264 invalid responses and 12 acknowledged releases. Window-end marker absent. | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/events.jsonl:1-622` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/events.jsonl:111-111` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19.terminal-audit.log:1-9` |
| Usable GPU slots | 49,151 from 49,152 allocated blocks, including the null block. | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/ready.metrics:567-567` |
| Summary and counter agreement | Summary and terminal metrics absent. The first post-start scrape got connection refused. | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/engine.metrics:610-612` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/run_stage_b_v2.py:283-318` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19.terminal-audit.log:1-9` |
| Process exits | Scheduler 1, client -2, observer 0, engine 0. EngineCore traceback identifies the failure. | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19.terminal-audit.log:1-9` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/engine.log:197-234` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/process-exits.json:1-5` |
| Ownership | 46 guard polls, 27 with owned PIDs. Foreign [], unresolved [], health foreign []. | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19.checkpoints.jsonl:1-47` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/health.jsonl:1-3` |
| Physical release | Two post-scheduler samples with compute [], graphics [], SM 0%. | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19.terminal-gpu-verification.log:1-2` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19.post-release-gpu.log:1-2` |

The invalid responses comprise 17 EngineCore internal errors and 247 connection failures after the engine died. The first response streamed an internal error in an HTTP 200 connection. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/events.jsonl:111-130` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/events.jsonl:130-622` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/engine.log:231-242`

`_confirm_swa` obtains radix spans before passing a lazy iterator to `publish_swa`. The publisher inserts the new prefix before consuming the iterator. A divergence can split a referenced edge and shorten its slot arrays. The iterator retains the old base and stop offsets, and its array access then exceeds the shortened edge. `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/kv_cache_manager.py:448-474` `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/kv_cache_manager.py:548-558` `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/hiradix.py:980-990` `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/hiradix.py:1025-1038` `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/hiradix.py:1066-1095` `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/hiradix.py:1476-1498` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/engine.log:222-234`

A CPU-only probe of the pinned publication path reproduced the same exception. Its saved span covers blocks 0–7 and points to an edge with 12 slots before insertion. After the split, the saved edge is the four-slot suffix starting at block 8. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/v29_dual_codex_gemma3_cpu_probe.log:2-17` `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/tests/agentcache/mori/test_clean_joint_stage_b_v2.py:52-110`

Attempt 19 ran once at the required revision. The pinned code reproduced the fault without GPU or scheduler contention. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/v29_dual_codex_gemma3_cpu_probe.log:2-17` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19.preflight.log:1-8` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19.launch.log:1-12`

## Win bars

A full valid replay is required to evaluate each win bar. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/events.jsonl:1-622` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/events.jsonl:111-111` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19.terminal-audit.log:1-9`

| Metric | Target | Result | Evidence |
| --- | --- | --- | --- |
| Replay-window NVML SM (%) | ≥ 90% | UNEVALUATED | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/events.jsonl:1-622` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/events.jsonl:111-111` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19.terminal-audit.log:1-9` |
| HBM hit (%) | ≥ 64% | UNEVALUATED | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/events.jsonl:1-622` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/events.jsonl:111-111` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19.terminal-audit.log:1-9` |
| Preemptions | ≤ 2 | UNEVALUATED | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/events.jsonl:1-622` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/events.jsonl:111-111` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19.terminal-audit.log:1-9` |
| Makespan (s) | < 2,750 s | UNEVALUATED | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/events.jsonl:1-622` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/events.jsonl:111-111` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19.terminal-audit.log:1-9` |

## Elapsed-matched prefix

Each replay contributes the first 33.018153 s measured from its own window-start event. Latency statistics include completed successful responses by that cutoff. The response sets can differ as program dependencies become ready at different times. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/events.jsonl:1-111`

| Metric | Att19 | v2.8 Att18 | v2.7 Att17 | v2.3.8 Att13 | MORI 11 | Candidate evidence |
| --- | --- | --- | --- | --- | --- | --- |
| Requests sent | 34 | 34 | 33 | 32 | 32 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/events.jsonl:1-111` |
| Requests succeeded | 18 | 18 | 18 | 13 | 13 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/events.jsonl:1-111` |
| Programs completed | 0 | 0 | 0 | 0 | 0 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/events.jsonl:1-111` |
| Total cached prompt tokens in successful responses (%) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/events.jsonl:1-111` |
| Window NVML SM (%) | 96.38 | 95.81 | 95.31 | 85.12 | 100.00 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/physical.tsv:87-102` |
| In-flight NVML SM (%) | 96.38 | 95.81 | 95.31 | 90.44 | 100.00 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/physical.tsv:87-102` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/events.jsonl:1-111` |
| SM 0% samples | 0 | 0 | 0 | 1 | 0 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/physical.tsv:87-102` |
| SM 1–89% samples | 1 | 2 | 2 | 4 | 0 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/physical.tsv:87-102` |
| Decoding ≥1 and SM 0% samples | 0 | 0 | 0 | 0 | 0 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/physical.tsv:87-102` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/events.jsonl:1-111` |
| KV <70% and waiting ≥5 (%) | 66.67 | 33.33 | 66.67 | 66.67 | 33.33 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/engine.log:178-193` |
| TTFT P50 (s) | 3.50 | 3.53 | 3.53 | 14.36 | 13.98 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/events.jsonl:1-111` |
| TTFT P95 (s) | 14.49 | 14.53 | 14.51 | 25.00 | 29.04 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/events.jsonl:1-111` |
| TTFT P99 (s) | 16.01 | 16.05 | 16.02 | 27.26 | 33.26 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/events.jsonl:1-111` |
| TTFT max (s) | 14.39 | 14.43 | 14.41 | 23.80 | 26.79 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/events.jsonl:1-111` |
| TPOT P50 (ms) | 344.413 | 345.289 | 345.197 | 368.249 | 623.949 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/events.jsonl:1-111` |
| TPOT P95 (ms) | 361.089 | 362.201 | 361.324 | 376.233 | 1,340.095 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/events.jsonl:1-111` |

Elapsed-matched deltas are Att19 minus baseline. Rate deltas are percentage points.

| Metric | v2.8 Att18 | v2.7 Att17 | v2.3.8 Att13 | MORI 11 | Candidate evidence |
| --- | --- | --- | --- | --- | --- |
| Requests sent | +0 | +1 | +2 | +2 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/events.jsonl:1-111` |
| Requests succeeded | +0 | +0 | +5 | +5 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/events.jsonl:1-111` |
| Programs completed | +0 | +0 | +0 | +0 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/events.jsonl:1-111` |
| Total cached prompt tokens in successful responses (pp) | +0.00 | +0.00 | +0.00 | +0.00 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/events.jsonl:1-111` |
| Window NVML SM (pp) | +0.56 | +1.06 | +11.26 | -3.62 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/physical.tsv:87-102` |
| In-flight NVML SM (pp) | +0.56 | +1.06 | +5.94 | -3.62 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/physical.tsv:87-102` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/events.jsonl:1-111` |
| SM 0% samples | +0 | +0 | -1 | +0 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/physical.tsv:87-102` |
| SM 1–89% samples | -1 | -1 | -3 | +1 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/physical.tsv:87-102` |
| Decoding ≥1 and SM 0% samples | +0 | +0 | +0 | +0 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/physical.tsv:87-102` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/events.jsonl:1-111` |
| KV <70% and waiting ≥5 (pp) | +33.33 | +0.00 | +0.00 | +33.33 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/engine.log:178-193` |
| TTFT P50 (s) | -0.03 | -0.03 | -10.86 | -10.48 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/events.jsonl:1-111` |
| TTFT P95 (s) | -0.04 | -0.02 | -10.51 | -14.55 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/events.jsonl:1-111` |
| TTFT P99 (s) | -0.04 | -0.01 | -11.25 | -17.25 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/events.jsonl:1-111` |
| TTFT max (s) | -0.04 | -0.02 | -9.40 | -12.39 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/events.jsonl:1-111` |
| TPOT P50 (ms) | -0.876 | -0.784 | -23.836 | -279.536 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/events.jsonl:1-111` |
| TPOT P95 (ms) | -1.112 | -0.234 | -15.144 | -979.006 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/events.jsonl:1-111` |

| Baseline | Common sends in prefix | Same plan and cohort | Prefix evidence |
| --- | --- | --- | --- |
| v2.8 Att18 | 34 | True | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/events.jsonl:1-110` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/physical.tsv:92-107` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/engine.log:178-192` |
| v2.7 Att17 | 33 | True | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-17/events.jsonl:1-109` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-17/physical.tsv:101-116` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-17/engine.log:177-193` |
| v2.3.8 Att13 | 32 | True | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-13/events.jsonl:1-100` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-13/physical.tsv:85-101` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-13/engine.log:177-192` |
| MORI 11 | 32 | True | `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/events.jsonl:1-101` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/physical.tsv:91-106` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/engine.log:181-191` |

## Full-trace comparison

| Metric | v2.9 Att19 | v2.8 Att18 | v2.7 Att17 | v2.3.8 Att13 | MORI 11 | Candidate evidence |
| --- | --- | --- | --- | --- | --- | --- |
| Requests succeeded | — | 1,402 | 1,402 | 1,402 | 1,402 | — |
| Programs completed | — | 40 | 40 | 40 | 40 | — |
| Usable GPU slots | — | 49,151 | 49,151 | 49,151 | 49,151 | — |
| Makespan (s) | — | 2,850.90 | 2,851.87 | 2,882.66 | 3,005.33 | — |
| Mean JCT (s) | — | 1,094.69 | 1,109.78 | 1,115.42 | 1,191.85 | — |
| TTFT P50 (s) | — | 2.42 | 0.58 | 0.55 | 0.43 | — |
| TTFT P95 (s) | — | 38.19 | 57.01 | 66.15 | 38.08 | — |
| TTFT P99 (s) | — | 86.41 | 84.57 | 87.27 | 343.97 | — |
| TTFT max (s) | — | 106.56 | 96.63 | 102.29 | 1,141.46 | — |
| TPOT P50 (ms) | — | 30.452 | 27.702 | 27.851 | 22.551 | — |
| TPOT P95 (ms) | — | 58.201 | 63.204 | 63.320 | 64.174 | — |
| Engine steps | — | 107,913 | 113,014 | 111,746 | 130,675 | — |
| HBM hit (%) | — | 32.40 | 65.76 | 65.16 | 58.38 | — |
| External hit (%) | — | 57.18 | 23.10 | 24.16 | 26.12 | — |
| Total hit (%) | — | 89.58 | 88.86 | 89.32 | 84.50 | — |
| Cold responses | — | 204 | 213 | 207 | 257 | — |
| Cold uncached tokens | — | 9,331,368 | 10,052,764 | 9,582,154 | 13,411,742 | — |
| Summed request prefill time (s) | — | 793.166 | 905.943 | 866.165 | 889.788 | — |
| Local-compute prefill tokens | — | 10,787,746 | 11,529,410 | 11,058,274 | 16,042,514 | — |
| Completed H2D blocks | — | 3,339,528 | 1,298,710 | 1,393,840 | 1,129,791 | — |
| Completed D2H blocks | — | — | — | — | — | — |
| Preemptions | — | 4 | 0 | 6 | 0 | — |
| Replay-window NVML SM (%) | — | 83.70 | 86.05 | 82.70 | 92.93 | — |
| In-flight NVML SM (%) | — | 87.70 | 88.21 | 85.90 | 95.08 | — |
| SM 0% samples | — | 116 | 81 | 112 | 48 | — |
| SM 1–89% samples | — | 256 | 250 | 305 | 150 | — |
| Decode ≥1 and SM 0% samples | — | 47 | 45 | 54 | 8 | — |
| KV <70% and waiting ≥5 (%) | — | 1.44 | 10.92 | 9.93 | 0.34 | — |
| Zero-SM interval proxy (ms/step) | — | 1.131967 | 0.495638 | 0.877213 | 0.413384 | — |
| No-in-flight zero-SM interval proxy (ms/step) | — | 1.039245 | 0.442547 | 0.751920 | 0.336851 | — |

### Trace pairing and baseline sources

| Baseline | Common signatures | Send / output counts / plan / cohort | Evidence |
| --- | --- | --- | --- |
| v2.8 Att18 | — | — | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/events.jsonl:1-4400` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/physical.tsv:92-1510` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/engine.log:178-2330` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/ready.metrics:567-567` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/terminal.metrics:41-568` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/ready.metrics:231-231` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/terminal.metrics:238-568` |
| v2.7 Att17 | — | — | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-17/events.jsonl:1-4400` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-17/physical.tsv:101-1520` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-17/engine.log:177-2342` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-17/ready.metrics:567-567` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-17/terminal.metrics:41-568` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-17/ready.metrics:231-231` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-17/terminal.metrics:238-568` |
| v2.3.8 Att13 | — | — | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-13/events.jsonl:1-4400` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-13/physical.tsv:85-1524` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-13/engine.log:177-2338` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-13/ready.metrics:567-567` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-13/terminal.metrics:41-568` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-13/ready.metrics:231-231` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-13/terminal.metrics:238-568` |
| MORI 11 | — | — | `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/events.jsonl:1-4400` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/physical.tsv:91-1586` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/engine.log:181-2379` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/ready.metrics:567-567` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/terminal.metrics:41-568` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/ready.metrics:231-231` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/terminal.metrics:238-568` |

### Candidate minus baseline

Rate differences use percentage points. Counts and durations use the units shown. The calculation uses full-precision values.

| Metric | v2.8 Att18 | v2.7 Att17 | v2.3.8 Att13 | MORI 11 | Candidate evidence |
| --- | --- | --- | --- | --- | --- |
| Requests succeeded | — | — | — | — | — |
| Programs completed | — | — | — | — | — |
| Usable GPU slots | — | — | — | — | — |
| Makespan (s) | — | — | — | — | — |
| Mean JCT (s) | — | — | — | — | — |
| TTFT P50 (s) | — | — | — | — | — |
| TTFT P95 (s) | — | — | — | — | — |
| TTFT P99 (s) | — | — | — | — | — |
| TTFT max (s) | — | — | — | — | — |
| TPOT P50 (ms) | — | — | — | — | — |
| TPOT P95 (ms) | — | — | — | — | — |
| Engine steps | — | — | — | — | — |
| HBM hit (pp) | — | — | — | — | — |
| External hit (pp) | — | — | — | — | — |
| Total hit (pp) | — | — | — | — | — |
| Cold responses | — | — | — | — | — |
| Cold uncached tokens | — | — | — | — | — |
| Summed request prefill time (s) | — | — | — | — | — |
| Local-compute prefill tokens | — | — | — | — | — |
| Completed H2D blocks | — | — | — | — | — |
| Completed D2H blocks | — | — | — | — | — |
| Preemptions | — | — | — | — | — |
| Replay-window NVML SM (pp) | — | — | — | — | — |
| In-flight NVML SM (pp) | — | — | — | — | — |
| SM 0% samples | — | — | — | — | — |
| SM 1–89% samples | — | — | — | — | — |
| Decode ≥1 and SM 0% samples | — | — | — | — | — |
| KV <70% and waiting ≥5 (pp) | — | — | — | — | — |
| Zero-SM interval proxy (ms/step) | — | — | — | — | — |
| No-in-flight zero-SM interval proxy (ms/step) | — | — | — | — | — |

## Failure-prefix SM and stalls

The prefix contained 16 NVML samples, all in flight, and 2/3 engine samples with KV <70% and waiting ≥5. Client events place requests awaiting their first token in prefill_active and requests past their first token in decode_only when no request is awaiting its first token. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/physical.tsv:87-102` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/events.jsonl:1-111` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/engine.log:178-193`

| Client activity | Samples | SM 0% | SM 1–49% | Evidence |
| --- | --- | --- | --- | --- |
| decode_only | 0 | 0 | 0 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/events.jsonl:1-111` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/physical.tsv:87-102` |
| no_inflight | 0 | 0 | 0 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/events.jsonl:1-111` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/physical.tsv:87-102` |
| prefill_active | 16 | 0 | 1 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/events.jsonl:1-111` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/physical.tsv:87-102` |

Before the first invalid response, the prefill/decode-conditioned two-sample stall check found 0 active spans and 0 decoding spans. There were 0 zero-SM samples. The longest subsequent observer span was 22.272 s across 7 samples during failure/teardown. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/events.jsonl:1-111` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/physical.tsv:87-102` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/physical.tsv:103-109`

Guard poll count 46, max gap 10.128384 s, foreign [], unresolved [], guard stall flags {}. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19.checkpoints.jsonl:43-44` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19.checkpoints.jsonl:1-47` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/health.jsonl:1-3`

Engine log mentions for DrainWitness and admission_miss were 0 and 0. The scheduler holds these states in memory. The export provides no state-attributed stall counts or durations. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/engine.log:1-1353` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/engine.metrics:1-612` `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/scheduler.py:1593-1606` `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/scheduler.py:1728-1735` `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/scheduler.py:1883-1894`

## Measurement coverage

Full-run makespan, mean JCT, HBM/external/total engine hit rates, H2D/D2H blocks, steps and preemptions are unavailable. The engine logged 0.0% HBM and external prefix hit rates in each of three startup samples after window start. All 18 completed responses were cold. The only post-ready scrape failed. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/engine.log:178-194` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/engine.metrics:610-612` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/events.jsonl:1-111` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19.terminal-audit.log:1-9`

TTFT P95/P99 use exclusive quantiles. With 18 observations the P99 estimate can exceed the observed maximum. TPOT uses response latency less TTFT per output token after the first, with inclusive P95. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19/events.jsonl:1-111` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/run_stage_b_v2.py:76-115`

Full-precision recomputation and source indexes. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-19.audit-metrics.json:1-4411`

Joint terminal verification. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/v29_dual_codex_joint_final_verification.log:1-8`
