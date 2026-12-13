# gemma3-40x20-cellB CleanJoint Stage B v2.8 Attempt 18

**Valid completed replay.** Pinned commit ddce4321352da923804f63d46d44d302fa5c2760. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-20.preflight.log:1-8` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18.terminal-audit.log:1-9`

## Execution record

| Workload | Blocking GPU command | Evidence |
| --- | --- | --- |
| Probe 20 | /usr/bin/gpu run -G 5 -t 20m -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe_gemma3_v2.py 20 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-20.preflight.log:1-51` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-20.launch.log:1-18` |
| Attempt 18 | /usr/bin/gpu run -G 5 -t 2h -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/run_stage_b_v2.py gemma3-40x20-cellB clean_joint 18 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18.preflight.log:1-50` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18.launch.log:1-30` |

Scheduler selection, concurrent launch records and observation checkpoints. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/v28_dual_codex_selection.log:1-40` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/v28_dual_codex_gemma3.worker.log:1-10` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/v28_dual_codex_health_watch.jsonl:1-20`

## Probe parity and integrity

The gate audit reports both the historical guard result and the final reservation-window check. The small Gemma probe uses forced eviction and a different KV geometry from the full replay. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-20.parity-audit.log:1-19` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-20.checkpoints.jsonl:1-1425`

vanilla restored hbm_hits=0.0, external_hits=1248.0, total_hits=1248.0, response_cached_tokens=1248, h2d_blocks=398.0. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-20/vanilla/result.json:1-152` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-20.parity-audit.log:2-2`

clean_joint restored hbm_hits=0.0, external_hits=1248.0, total_hits=1248.0, response_cached_tokens=1248, h2d_blocks=398.0. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-20/clean_joint/result.json:1-152` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-20.parity-audit.log:3-3`

cold 32-token parity=True, token_counts=32/32. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-20/vanilla/result.json:36-69` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-20/clean_joint/result.json:36-69` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-20.parity-audit.log:4-4`

hbm 32-token parity=True, token_counts=32/32. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-20/vanilla/result.json:70-103` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-20/clean_joint/result.json:70-103` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-20.parity-audit.log:5-5`

restored 32-token parity=True, token_counts=32/32. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-20/vanilla/result.json:104-137` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-20/clean_joint/result.json:104-137` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-20.parity-audit.log:6-6`

Reserved-window polls=52, maximum internal poll gap=5.000095s. Queued samples are outside run ownership coverage. Original historical auditor pass=True. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-20.parity-audit.log:17-17`

Final checks {"zero_scheduler_exit": true, "five_second_guard": true, "terminal_release": true, "clean_tree": true, "historical_parity": true, "vanilla_exact_restore": true, "vanilla_engine_exit": true, "clean_joint_exact_restore": true, "clean_joint_engine_exit": true, "vanilla_probe_geometry": true, "clean_joint_probe_geometry": true}. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-20.parity-audit.log:18-18`

Final probe gate PASS. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-20.parity-audit.log:19-19`

## Replay integrity

| Check | Result | Observation | Evidence |
| --- | --- | --- | --- |
| Probe parity and integrity | PASS | probe-v2-gemma3-20 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-20.parity-audit.log:1-19` |
| Trace counts and replay window | PASS | 1,402/1,402 successful requests, 40/40 completed programs, 0 invalid responses | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/events.jsonl:1-4400` |
| Usable slots | PASS | 49,151 / 49,151 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/ready.metrics:567-567` |
| Independent summary agreement | PASS | 14/14 fields matched | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/summary.json:1-24` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/events.jsonl:1-4400` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/health.jsonl:1-50` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/ready.metrics:567-567` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/terminal.metrics:41-574` |
| Terminal counter agreement | PASS | Different fields across terminal scrapes {} | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/terminal.metrics:41-574` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/engine.metrics:30502-31137` |
| Clean process exits and crash audit | PASS | scheduler 0, exit codes {"client": 0, "observer": -2, "engine": 0}, 0 AssertionError/ValueError log lines, 0 fatal log lines, 5 caught Triton cache reload warnings | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18.terminal-audit.log:1-9` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/process-exits.json:1-5` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/engine.log:1-2358` |
| GPU ownership and monitor coverage | PASS | 609 reservation polls, 50 health samples, foreign [], unresolved [], monitor errors []/[] | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18.checkpoints.jsonl:1-611` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/health.jsonl:1-50` |
| GPU release | PASS | compute [], graphics [], SM 0% | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18.terminal-audit.log:1-9` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18.terminal-gpu-verification.log:1-2` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18.post-release-gpu.log:1-2` |
| Worktree and physical GPU identity | PASS | GPU 5 GPU-74686e20-1b86-e2b5-32e3-cee14db6d96c, HEAD ddce4321352da923804f63d46d44d302fa5c2760 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18.preflight.log:1-8` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/contract.json:1-20` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18.terminal-audit.log:1-9` |

## Win bars

| Metric | Target | Measurement | Result | Evidence |
| --- | --- | --- | --- | --- |
| Replay-window NVML SM | ≥ 90% | 83.70% | MISS | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/physical.tsv:92-1510` |
| HBM hit | ≥ 64% | 32.40% | MISS | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/terminal.metrics:41-574` |
| Preemptions | ≤ 2 | 4 | MISS | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/terminal.metrics:41-574` |
| Makespan | < 2,750 s | 2,850.90 s | MISS | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/events.jsonl:1-4400` |

PyTorch logged 5 caught RuntimeErrors during startup while reloading cached Triton kernels. The handler emitted warning-level tracebacks and continued initialization. The replay integrity check uses uncaught crashes and fatal errors. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/engine.log:45-79` `/data/zx-envs/agentinfer-vllm-0.31.0/lib/python3.12/site-packages/torch/_inductor/triton_bundler.py:233-247` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/process-exits.json:1-5`

## Full-trace comparison

| Metric | v2.8 | v2.7 Att17 | v2.6 Att16 | v2.3.8 Att13 | MORI 11 | Candidate evidence |
| --- | --- | --- | --- | --- | --- | --- |
| Makespan (s) | 2,850.90 | 2,851.87 | 2,840.08 | 2,882.66 | 3,005.33 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/events.jsonl:1-4400` |
| Mean JCT (s) | 1,094.69 | 1,109.78 | 1,098.07 | 1,115.42 | 1,191.85 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/events.jsonl:1-4400` |
| TTFT P50 (s) | 2.42 | 0.58 | 0.55 | 0.55 | 0.43 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/events.jsonl:1-4400` |
| TTFT P95 (s) | 38.19 | 57.01 | 61.84 | 66.15 | 38.08 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/events.jsonl:1-4400` |
| TTFT P99 (s) | 86.41 | 84.57 | 85.68 | 87.27 | 343.97 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/events.jsonl:1-4400` |
| TTFT max (s) | 106.56 | 96.63 | 99.73 | 102.29 | 1,141.46 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/events.jsonl:1-4400` |
| TPOT P50 (ms) | 30.452 | 27.702 | 27.307 | 27.851 | 22.551 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/events.jsonl:1-4400` |
| TPOT P95 (ms) | 58.201 | 63.204 | 57.431 | 63.320 | 64.174 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/events.jsonl:1-4400` |
| Engine steps | 107,913 | 113,014 | 111,592 | 111,746 | 130,675 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/ready.metrics:231-231` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/terminal.metrics:238-238` |
| HBM hit (%) | 32.40 | 65.76 | 66.25 | 65.16 | 58.38 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/terminal.metrics:41-574` |
| External hit (%) | 57.18 | 23.10 | 23.38 | 24.16 | 26.12 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/terminal.metrics:41-574` |
| Total hit (%) | 89.58 | 88.86 | 89.63 | 89.32 | 84.50 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/terminal.metrics:41-574` |
| Cold responses | 204 | 213 | 204 | 207 | 257 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/events.jsonl:1-4400` |
| Completed H2D blocks | 3,339,528 | 1,298,710 | 1,369,128 | 1,393,840 | 1,129,791 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/terminal.metrics:41-574` |
| Completed D2H blocks | — | — | — | — | — | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/terminal.metrics:41-574` |
| Preemptions | 4 | 0 | 3 | 6 | 0 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/terminal.metrics:41-574` |
| Replay-window NVML SM (%) | 83.70 | 86.05 | 83.19 | 82.70 | 92.93 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/physical.tsv:92-1510` |
| In-flight NVML SM (%) | 87.70 | 88.21 | 86.57 | 85.90 | 95.08 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/physical.tsv:92-1510` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/events.jsonl:1-4400` |
| 1–89% SM samples | 256 | 250 | 280 | 305 | 150 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/physical.tsv:92-1510` |
| Decoding ≥1 and SM 0% samples | 47 | 45 | 50 | 54 | 8 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/physical.tsv:92-1510` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/events.jsonl:1-4400` |
| KV <70% and waiting ≥5 (%) | 1.44 | 10.92 | 8.63 | 9.93 | 0.34 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/engine.log:178-2330` |

### Baseline pairing and evidence

| Arm | Scope | Common signatures | Exact send signatures / output counts / plan / cohort | Raw evidence |
| --- | --- | --- | --- | --- |
| v2.7 Att17 | Full window | 1402 | True / True / True / True | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-17/events.jsonl:1-4400` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-17/terminal.metrics:41-574` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-17/physical.tsv:101-1520` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-17/engine.log:177-2342` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-17/ready.metrics:231-231` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-17/terminal.metrics:238-238` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-17/ready.metrics:133-493` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-17/terminal.metrics:140-500` |
| v2.6 Att16 | Full window | 1402 | True / True / True / True | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-16/events.jsonl:1-4400` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-16/terminal.metrics:41-574` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-16/physical.tsv:87-1502` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-16/engine.log:179-2331` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-16/ready.metrics:231-231` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-16/terminal.metrics:238-238` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-16/ready.metrics:133-493` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-16/terminal.metrics:140-500` |
| v2.3.8 Att13 | Full window | 1402 | True / True / True / True | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-13/events.jsonl:1-4400` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-13/terminal.metrics:41-574` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-13/physical.tsv:85-1524` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-13/engine.log:177-2338` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-13/ready.metrics:231-231` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-13/terminal.metrics:238-238` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-13/ready.metrics:133-493` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-13/terminal.metrics:140-500` |
| MORI 11 | Full window | 1402 | True / True / True / True | `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/events.jsonl:1-4400` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/terminal.metrics:41-574` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/physical.tsv:91-1586` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/engine.log:181-2379` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/ready.metrics:231-231` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/terminal.metrics:238-238` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/ready.metrics:133-493` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/terminal.metrics:140-500` |

### v2.8 minus full-trace baseline

| Metric | v2.7 Att17 | v2.6 Att16 | v2.3.8 Att13 | MORI 11 |
| --- | --- | --- | --- | --- |
| Makespan (s) | -0.97 | +10.82 | -31.76 | -154.43 |
| Mean JCT (s) | -15.09 | -3.39 | -20.73 | -97.16 |
| TTFT P50 (s) | +1.84 | +1.87 | +1.87 | +1.99 |
| TTFT P95 (s) | -18.82 | -23.66 | -27.97 | +0.11 |
| TTFT P99 (s) | +1.84 | +0.73 | -0.86 | -257.57 |
| TTFT max (s) | +9.93 | +6.83 | +4.27 | -1,034.90 |
| TPOT P50 (ms) | +2.750 | +3.145 | +2.601 | +7.901 |
| TPOT P95 (ms) | -5.002 | +0.770 | -5.119 | -5.973 |
| Engine steps | -5,101 | -3,679 | -3,833 | -22,762 |
| HBM hit (pp) | -33.36 | -33.85 | -32.76 | -25.98 |
| External hit (pp) | +34.07 | +33.80 | +33.02 | +31.05 |
| Total hit (pp) | +0.72 | -0.05 | +0.26 | +5.08 |
| Cold responses | -9 | +0 | -3 | -53 |
| Completed H2D blocks | +2,040,818 | +1,970,400 | +1,945,688 | +2,209,737 |
| Completed D2H blocks | — | — | — | — |
| Preemptions | +4 | +1 | -2 | +4 |
| Replay-window NVML SM (pp) | -2.36 | +0.51 | +1.00 | -9.23 |
| In-flight NVML SM (pp) | -0.51 | +1.13 | +1.80 | -7.38 |
| 1–89% SM samples | +6 | -24 | -49 | +106 |
| Decoding ≥1 and SM 0% samples | +2 | -3 | -7 | +39 |
| KV <70% and waiting ≥5 (pp) | -9.48 | -7.19 | -8.49 | +1.10 |

## GPU utilization, stalls, ownership and release

Replay-window mean uses 1,419 NVML samples and the in-flight mean uses 1,352. KV <70% and waiting ≥5 held in 4/278 engine samples. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/physical.tsv:92-1510` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/events.jsonl:1-4400` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/engine.log:178-2330`

The prefill and decode categories use client event boundaries. A request is in flight from send to response. The prefill-active class includes every sample with a sent request awaiting its first token, including queued requests and samples with concurrent decode. Decode-only requires a request past first token and no request awaiting first token. The decoding ≥1 count includes mixed samples. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/events.jsonl:1-4400` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/physical.tsv:92-1510`

| Client activity at sample | Samples | SM 0% | SM 1–49% |
| --- | --- | --- | --- |
| prefill_active | 1,036 | 48 | 80 |
| decode_only | 316 | 3 | 10 |
| no_inflight | 67 | 65 | 0 |

Active 0% SM spans with at least two consecutive samples 2. Decoding 0% SM spans with at least two consecutive samples 2. Longest in-window 0% SM span 90.145 s over 46 samples. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/physical.tsv:1442-1487` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/events.jsonl:1-4400`

| Condition | Samples | First CST | Last CST | Duration (s) | Evidence |
| --- | --- | --- | --- | --- | --- |
| In flight | 2 | 2026-12-13T05:41:04.697+08:00 | 2026-12-13T05:41:06.701+08:00 | 2.004 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/physical.tsv:296-297` |
| In flight | 2 | 2026-12-13T05:44:46.876+08:00 | 2026-12-13T05:44:48.876+08:00 | 2.000 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/physical.tsv:407-408` |
| Decoding | 2 | 2026-12-13T05:41:04.697+08:00 | 2026-12-13T05:41:06.701+08:00 | 2.004 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/physical.tsv:296-297` |
| Decoding | 2 | 2026-12-13T05:44:46.876+08:00 | 2026-12-13T05:44:48.876+08:00 | 2.000 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/physical.tsv:407-408` |

609 reservation guard polls, 592 with owned GPU PIDs and 1 before reservation. Maximum poll gap 8.315842 s. Maximum gap ending inside the replay window 7.016499 s. Maximum NVML sampling gap 12.045 s. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18.checkpoints.jsonl:609-610` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18.checkpoints.jsonl:56-57` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/physical.tsv:92-1510`

Foreign GPU PIDs [], unresolved GPU PIDs [], runner health rows 50, guard stalls {}. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18.checkpoints.jsonl:1-611` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/health.jsonl:1-50`

Engine log mentions for DrainWitness and admission_miss were 0 and 0. The scheduler holds both states in memory. State-attributed stall counts and durations are unavailable in the captured export. The consecutive NVML spans above provide the observed stalls. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/engine.log:1-2358` `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/scheduler.py:1593-1605` `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/scheduler.py:1724-1735` `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/scheduler.py:1859-1872`

| Release sample | Compute | Graphics | SM (%) | Evidence |
| --- | --- | --- | --- | --- |
| After scheduler release | [] | [] | 0 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18.terminal-gpu-verification.log:1-2` |
| Follow-up | [] | [] | 0 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18.post-release-gpu.log:1-2` |

## Measurement definitions and telemetry coverage

Makespan uses the replay endpoint difference. JCT uses slot admit-to-finish intervals. TTFT uses exclusive P95/P99. TPOT is response latency less TTFT, divided by output token count less one, with inclusive P95 and responses of at least two tokens. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/events.jsonl:1-4400` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/run_stage_b_v2.py:76-115`

The terminal scrape recorded 103,498,962 prefix-cache query tokens, 33,533,392 HBM hits and 59,177,824 external hits. All three rates divide by prefix-cache queries. Cold responses have zero cached tokens. The request trace contains 103,498,960 input tokens, 92,711,216 cached tokens and 10,787,744 uncached tokens. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/events.jsonl:1-4400` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/terminal.metrics:41-574`

The ready-to-terminal step count was 107,913. The engine recorded 10,787,746 local-compute prompt tokens and 793.166 s of summed request prefill time. The engine interval includes the two-token client round-trip before the replay window. Summed per-request time can overlap across requests. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/terminal.metrics:41-574` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/events.jsonl:1-4400` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/ready.metrics:133-493` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/terminal.metrics:140-500` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/ready.metrics:231-231` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/terminal.metrics:238-238` `/data/zx/agent-kvc/results/mori-hybrid-gemma3-traces-20261201/client.py:48-66`

Completed H2D was 3,339,528 blocks. The complete D2H count is unavailable from the exported metrics. The pending-store gauge counts live work, and the hybrid completed-block total lives on the controller. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/terminal.metrics:41-50` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18/terminal.metrics:1-634` `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/offload.py:399-414`

Final joint verification, with the scheduler and NVML snapshots after both blocking tracks completed. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/v28_dual_codex_final_verification.log:1-50`

Full-precision recomputation and baseline evidence. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-18.audit-metrics.json:1-4747`
