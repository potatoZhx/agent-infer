# qwen38-64x32 CleanJoint Stage B v2.8 Attempt 10

**Valid completed replay.** Pinned commit ddce4321352da923804f63d46d44d302fa5c2760. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-11.preflight.log:1-8` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10.terminal-audit.log:1-9`

## Execution record

| Workload | Blocking GPU command | Evidence |
| --- | --- | --- |
| Probe 11 | /usr/bin/gpu run -G 4 -t 30m -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe_qwen38_v2.py 11 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-11.preflight.log:1-51` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-11.launch.log:1-195` |
| Attempt 10 | /usr/bin/gpu run -G 4 -t 3h -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/run_stage_b_v2.py qwen38-64x32 clean_joint 10 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10.preflight.log:1-48` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10.launch.log:1-30` |

Scheduler selection, concurrent launch records and observation checkpoints. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/v28_dual_codex_selection.log:1-40` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/v28_dual_codex_qwen38.worker.log:1-10` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/v28_dual_codex_health_watch.jsonl:1-20`

## Probe parity and integrity

The Qwen probe uses four raw generation parity flags and the independently parsed 1,483-slot gate. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-11.parity-audit.log:1-17` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-11.checkpoints.jsonl:1-1482`

external_restore_observed=PASS (True). `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-11/generation-host.json:1-185` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-11.parity-audit.log:2-2`

both_full_boundaries_external=PASS (True). `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-11/generation-host.json:1-185` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-11.parity-audit.log:3-3`

identical_continuation=PASS (True). `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-11/generation-host.json:1-185` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-11.parity-audit.log:4-4`

distinct_cold_outputs=PASS (True). `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-11/generation-host.json:1-185` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-11.parity-audit.log:5-5`

usable_gpu_slots=PASS (1483). `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-11/ready.metrics:567-567` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-11.parity-audit.log:6-6`

Reserved-window polls=109, maximum internal poll gap=9.853971s. Queued samples are outside run ownership coverage. Original historical auditor pass=False. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-11.parity-audit.log:13-13`

Final checks {"zero_scheduler_exit": true, "five_second_guard": true, "terminal_release": true, "clean_tree": true, "exact_gates": true, "contract": true, "child_exits": true}. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-11.parity-audit.log:14-14`

Final probe gate PASS. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-11.parity-audit.log:15-15`

Guard-gap review. The 9.853971 s interval began after the final generation-host receipt was present. Both endpoints had compute [], graphics [], SM 0%, and equal receipt sizes of 4,241 bytes. The five raw gates, process exit status and both release samples passed. This is the same release-tail criterion as the v2.7 Qwen gate review. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-11.parity-audit.log:16-16`

Evidence: probe-v2-qwen38-11.checkpoints.jsonl:1480-1482 probe-v2-qwen38-11.terminal-gpu-verification.log:1-2 probe-v2-qwen38-11.post-release-gpu.log:1-2 v27_dual_codex_qwen38_gate_resolution.log:1-7 `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-11.parity-audit.log:17-17`

## Replay integrity

| Check | Result | Observation | Evidence |
| --- | --- | --- | --- |
| Probe parity and integrity | PASS | probe-v2-qwen38-11 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-11.parity-audit.log:1-17` |
| Trace counts and replay window | PASS | 2,151/2,151 successful requests, 64/64 completed programs, 0 invalid responses | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/events.jsonl:1-6720` |
| Usable slots | PASS | 1,483 / 1,483 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/ready.metrics:567-567` |
| Independent summary agreement | PASS | 14/14 fields matched | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/summary.json:1-24` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/events.jsonl:1-6720` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/health.jsonl:1-89` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/ready.metrics:567-567` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/terminal.metrics:41-574` |
| Terminal counter agreement | PASS | Different fields across terminal scrapes {} | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/terminal.metrics:41-574` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/engine.metrics:55294-55929` |
| Clean process exits and crash audit | PASS | scheduler 0, exit codes {"client": 0, "observer": -2, "engine": 0}, 0 AssertionError/ValueError log lines, 0 fatal log lines, 11 caught Triton cache reload warnings | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10.terminal-audit.log:1-9` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/process-exits.json:1-5` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/engine.log:1-3869` |
| GPU ownership and monitor coverage | PASS | 1077 reservation polls, 89 health samples, foreign [], unresolved [], monitor errors []/[] | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10.checkpoints.jsonl:1-1079` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/health.jsonl:1-89` |
| GPU release | PASS | compute [], graphics [], SM 0% | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10.terminal-audit.log:1-9` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10.terminal-gpu-verification.log:1-2` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10.post-release-gpu.log:1-2` |
| Worktree and physical GPU identity | PASS | GPU 4 GPU-3e893502-9769-d3ff-450d-2033b31bb63e, HEAD ddce4321352da923804f63d46d44d302fa5c2760 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10.preflight.log:1-8` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/contract.json:1-20` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10.terminal-audit.log:1-9` |
| Zero preemptions | PASS | 0 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/terminal.metrics:128-128` |

## Win bars

| Metric | Target | Measurement | Result | Evidence |
| --- | --- | --- | --- | --- |
| Replay-window NVML SM | ≥ 95% | 94.08% | MISS | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/physical.tsv:100-2680` |
| Total hit | ≥ 90.0% | 91.26% | PASS | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/terminal.metrics:41-574` |
| Mean JCT | < 2,000 s | 1,992.79 s | PASS | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/events.jsonl:1-6720` |
| Makespan | < 5,200 s | 5,176.10 s | PASS | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/events.jsonl:1-6720` |

PyTorch logged 11 caught RuntimeErrors during startup while reloading cached Triton kernels. The handler emitted warning-level tracebacks and continued initialization. The replay integrity check uses uncaught crashes and fatal errors. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/engine.log:120-200` `/data/zx-envs/agentinfer-vllm-0.31.0/lib/python3.12/site-packages/torch/_inductor/triton_bundler.py:233-247` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/process-exits.json:1-5`

## Full-trace comparison

| Metric | v2.8 | v2.7 Att09 | v2.3.8 Att05 | MORI 11 | Candidate evidence |
| --- | --- | --- | --- | --- | --- |
| Makespan (s) | 5,176.10 | 6,343.38 | 5,351.12 | 5,314.82 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/events.jsonl:1-6720` |
| Mean JCT (s) | 1,992.79 | 2,590.93 | 2,041.16 | 2,105.10 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/events.jsonl:1-6720` |
| TTFT P50 (s) | 1.14 | 3.23 | 0.87 | 0.52 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/events.jsonl:1-6720` |
| TTFT P95 (s) | 141.37 | 163.76 | 154.09 | 95.62 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/events.jsonl:1-6720` |
| TTFT P99 (s) | 472.96 | 265.25 | 535.83 | 869.83 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/events.jsonl:1-6720` |
| TTFT max (s) | 1,999.59 | 437.56 | 1,640.30 | 2,647.26 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/events.jsonl:1-6720` |
| TPOT P50 (ms) | 39.240 | 54.917 | 42.176 | 41.401 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/events.jsonl:1-6720` |
| TPOT P95 (ms) | 108.500 | 155.513 | 103.815 | 124.805 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/events.jsonl:1-6720` |
| Engine steps | 126,898 | 117,900 | 124,118 | 115,223 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/ready.metrics:231-231` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/terminal.metrics:238-238` |
| HBM hit (%) | 70.81 | 63.79 | 74.04 | 70.72 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/terminal.metrics:41-574` |
| External hit (%) | 20.45 | 19.04 | 15.98 | 18.37 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/terminal.metrics:41-574` |
| Total hit (%) | 91.26 | 82.83 | 90.02 | 89.09 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/terminal.metrics:41-574` |
| Cold responses | 256 | 433 | 283 | 292 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/events.jsonl:1-6720` |
| Completed H2D blocks | 31,789 | 32,934 | 24,394 | 33,751 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/terminal.metrics:41-574` |
| Completed D2H blocks | — | — | — | — | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/terminal.metrics:41-574` |
| Preemptions | 0 | 0 | 0 | 0 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/terminal.metrics:41-574` |
| Replay-window NVML SM (%) | 94.08 | 97.35 | 95.28 | 97.04 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/physical.tsv:100-2680` |
| In-flight NVML SM (%) | 96.62 | 99.40 | 97.63 | 99.64 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/physical.tsv:100-2680` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/events.jsonl:1-6720` |
| 1–89% SM samples | 251 | 54 | 148 | 13 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/physical.tsv:100-2680` |
| Decoding ≥1 and SM 0% samples | 0 | 1 | 0 | 0 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/physical.tsv:100-2680` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/events.jsonl:1-6720` |
| KV <70% and waiting ≥5 (%) | 40.82 | 12.78 | 28.90 | 1.34 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/engine.log:325-3834` |
| Source turn >0 cold misses | 192 | 369 | 219 | 228 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/events.jsonl:1-6720` |
| Source turn >0 uncached tokens, cold misses | 8,609,888 | 21,859,253 | 10,647,189 | 12,429,848 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/events.jsonl:1-6720` |
| Source turn >0 uncached tokens, all responses | 12,325,293 | 25,732,477 | 14,297,053 | 15,781,949 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/events.jsonl:1-6720` |
| Local-compute prompt tokens | 13,890,127 | 27,297,311 | 15,861,887 | 17,346,783 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/ready.metrics:133-493` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/terminal.metrics:140-500` |
| Request prefill time sum (s) | 2,121.544 | 3,835.493 | 2,374.777 | 2,432.730 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/ready.metrics:133-493` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/terminal.metrics:140-500` |
| Peak sampled pending store blocks | 0 | 0 | 0 | 0 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/engine.metrics:1-55929` |

### Baseline pairing and evidence

| Arm | Scope | Common signatures | Exact send signatures / output counts / plan / cohort | Raw evidence |
| --- | --- | --- | --- | --- |
| v2.7 Att09 | Full window | 2151 | True / True / True / True | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-09/events.jsonl:1-6720` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-09/terminal.metrics:41-574` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-09/physical.tsv:111-3273` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-09/engine.log:324-4123` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-09/ready.metrics:231-231` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-09/terminal.metrics:238-238` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-09/ready.metrics:133-493` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-09/terminal.metrics:140-500` |
| v2.6 Att08 | Before first invalid response | 1867 | False / False / True / True | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-08/events.jsonl:1-6160` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-08/engine.metrics:53386-54021` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-08/physical.tsv:106-2640` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-08/engine.log:313-3507` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-08/ready.metrics:231-231` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-08/engine.metrics:53624-53624` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-08/ready.metrics:133-493` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-08/engine.metrics:53526-53886` |
| v2.3.8 Att05 | Full window | 2151 | True / True / True / True | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-05/terminal.metrics:41-574` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-05/physical.tsv:96-2769` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-05/engine.log:327-3876` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-05/ready.metrics:231-231` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-05/terminal.metrics:238-238` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-05/ready.metrics:133-493` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-05/terminal.metrics:140-500` |
| MORI 11 | Full window | 2151 | True / True / True / True | `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/qwen38-64x32-p0-11/events.jsonl:1-6720` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/qwen38-64x32-p0-11/terminal.metrics:41-574` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/qwen38-64x32-p0-11/physical.tsv:94-2741` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/qwen38-64x32-p0-11/engine.log:326-3860` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/qwen38-64x32-p0-11/ready.metrics:231-231` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/qwen38-64x32-p0-11/terminal.metrics:238-238` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/qwen38-64x32-p0-11/ready.metrics:133-493` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/qwen38-64x32-p0-11/terminal.metrics:140-500` |

### v2.8 minus full-trace baseline

| Metric | v2.7 Att09 | v2.3.8 Att05 | MORI 11 |
| --- | --- | --- | --- |
| Makespan (s) | -1,167.29 | -175.03 | -138.72 |
| Mean JCT (s) | -598.14 | -48.36 | -112.31 |
| TTFT P50 (s) | -2.09 | +0.27 | +0.61 |
| TTFT P95 (s) | -22.39 | -12.72 | +45.74 |
| TTFT P99 (s) | +207.71 | -62.88 | -396.87 |
| TTFT max (s) | +1,562.03 | +359.29 | -647.67 |
| TPOT P50 (ms) | -15.677 | -2.936 | -2.160 |
| TPOT P95 (ms) | -47.013 | +4.685 | -16.304 |
| Engine steps | +8,998 | +2,780 | +11,675 |
| HBM hit (pp) | +7.03 | -3.23 | +0.10 |
| External hit (pp) | +1.41 | +4.47 | +2.08 |
| Total hit (pp) | +8.43 | +1.24 | +2.17 |
| Cold responses | -177 | -27 | -36 |
| Completed H2D blocks | -1,145 | +7,395 | -1,962 |
| Completed D2H blocks | — | — | — |
| Preemptions | +0 | +0 | +0 |
| Replay-window NVML SM (pp) | -3.27 | -1.20 | -2.96 |
| In-flight NVML SM (pp) | -2.78 | -1.01 | -3.02 |
| 1–89% SM samples | +197 | +103 | +238 |
| Decoding ≥1 and SM 0% samples | -1 | +0 | +0 |
| KV <70% and waiting ≥5 (pp) | +28.04 | +11.92 | +39.48 |
| Source turn >0 cold misses | -177 | -27 | -36 |
| Source turn >0 uncached tokens, cold misses | -13,249,365 | -2,037,301 | -3,819,960 |
| Source turn >0 uncached tokens, all responses | -13,407,184 | -1,971,760 | -3,456,656 |
| Local-compute prompt tokens | -13,407,184 | -1,971,760 | -3,456,656 |
| Request prefill time sum (s) | -1,713.949 | -253.234 | -311.186 |
| Peak sampled pending store blocks | +0 | +0 | +0 |

## Qwen v2.6 Att08 before the crash

The elapsed cutoff is 5,077.838 s from replay start. The first invalid response in Att08 was associated with a Host KV allocation AssertionError. Both prefixes use the same elapsed cutoff. Full-run makespan and JCT are unavailable for Att08. 1,867 sent request IDs were shared with the v2.8 trace. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-08/events.jsonl:5794-5794` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-08/engine.log:3539-3539`

The last successful scrapes at or before the cutoff were 2026-12-13T07:03:22.668+08:00 for v2.8 and 2026-12-12T22:26:17.395+08:00 for v2.6. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/engine.metrics:53386-54021` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-08/engine.metrics:53386-54021`

| Elapsed-matched metric | v2.8 prefix | v2.6 pre-crash | Δ | Evidence |
| --- | --- | --- | --- | --- |
| Successful responses | 2,144 | 1,848 | +296 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/events.jsonl:1-6720` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-08/events.jsonl:1-6160` |
| Completed programs | 62 | 43 | +19 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/events.jsonl:1-6720` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-08/events.jsonl:1-6160` |
| Mean JCT of completed programs (s) | 1,971.60 | 2,342.05 | -370.45 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/events.jsonl:1-6720` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-08/events.jsonl:1-6160` |
| Replay-window NVML SM (%) | 95.23 | 82.91 | +12.32 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/physical.tsv:100-2631` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-08/physical.tsv:106-2640` |
| In-flight NVML SM (%) | 96.64 | 82.91 | +13.73 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/physical.tsv:100-2631` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/events.jsonl:1-6720` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-08/physical.tsv:106-2640` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-08/events.jsonl:1-6160` |
| 1–89% SM samples | 251 | 692 | -441 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/physical.tsv:100-2631` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-08/physical.tsv:106-2640` |
| Decoding ≥1 and SM 0% samples | 0 | 41 | -41 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/physical.tsv:100-2631` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/events.jsonl:1-6720` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-08/physical.tsv:106-2640` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-08/events.jsonl:1-6160` |
| KV <70% and waiting ≥5 (%) | 41.30 | 48.62 | -7.32 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/engine.log:325-3815` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-08/engine.log:313-3507` |
| HBM hit (%) | 70.66 | 74.92 | -4.27 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/engine.metrics:53386-54021` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-08/engine.metrics:53386-54021` |
| External hit (%) | 20.57 | 11.90 | +8.67 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/engine.metrics:53386-54021` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-08/engine.metrics:53386-54021` |
| Total hit (%) | 91.22 | 86.82 | +4.40 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/engine.metrics:53386-54021` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-08/engine.metrics:53386-54021` |
| Completed H2D blocks | 31,789 | 15,467 | +16,322 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/engine.metrics:53386-54021` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-08/engine.metrics:53386-54021` |
| Completed D2H blocks | — | — | — | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/engine.metrics:53386-54021` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-08/engine.metrics:53386-54021` |
| Preemptions | 0 | 0 | +0 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/engine.metrics:53386-54021` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-08/engine.metrics:53386-54021` |
| Cold responses | 256 | 299 | -43 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/events.jsonl:1-6720` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-08/events.jsonl:1-6160` |
| Source turn >0 cold misses | 192 | 235 | -43 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/events.jsonl:1-6720` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-08/events.jsonl:1-6160` |
| Source turn >0 uncached tokens, cold misses | 8,609,888 | 12,597,996 | -3,988,108 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/events.jsonl:1-6720` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-08/events.jsonl:1-6160` |
| Engine steps | 123,676 | 73,298 | +50,378 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/ready.metrics:231-231` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/engine.metrics:53624-53624` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-08/ready.metrics:231-231` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-08/engine.metrics:53624-53624` |
| Local-compute prompt tokens | 13,876,410 | 17,248,981 | -3,372,571 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/ready.metrics:133-493` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/engine.metrics:53526-53886` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-08/ready.metrics:133-493` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-08/engine.metrics:53526-53886` |
| Request prefill time sum (s) | 2,118.660 | 2,623.204 | -504.544 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/ready.metrics:133-493` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/engine.metrics:53526-53886` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-08/ready.metrics:133-493` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-08/engine.metrics:53526-53886` |

Latency uses 1,848 successful requests shared with the v2.6 pre-crash prefix, including v2.8 responses that finished after the cutoff. 1,848 exact signatures matched. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/events.jsonl:1-6720` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-08/events.jsonl:1-6160`

| Matched latency | v2.8 | v2.6 pre-crash | Δ |
| --- | --- | --- | --- |
| TTFT P50 (s) | 1.49 | 1.37 | +0.12 |
| TTFT P95 (s) | 155.87 | 292.01 | -136.14 |
| TTFT P99 (s) | 608.57 | 572.42 | +36.15 |
| TTFT max (s) | 1,999.59 | 2,371.55 | -371.96 |
| TPOT P50 (ms) | 40.032 | 54.783 | -14.751 |
| TPOT P95 (ms) | 114.711 | 147.877 | -33.167 |

## GPU utilization, stalls, ownership and release

Replay-window mean uses 2,581 NVML samples and the in-flight mean uses 2,513. KV <70% and waiting ≥5 held in 209/512 engine samples. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/physical.tsv:100-2680` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/events.jsonl:1-6720` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/engine.log:325-3834`

The prefill and decode categories use client event boundaries. A request is in flight from send to response. The prefill-active class includes every sample with a sent request awaiting its first token, including queued requests and samples with concurrent decode. Decode-only requires a request past first token and no request awaiting first token. The decoding ≥1 count includes mixed samples. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/events.jsonl:1-6720` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/physical.tsv:100-2680`

| Client activity at sample | Samples | SM 0% | SM 1–49% |
| --- | --- | --- | --- |
| prefill_active | 2,141 | 3 | 42 |
| decode_only | 372 | 0 | 0 |
| no_inflight | 68 | 67 | 1 |

Active 0% SM spans with at least two consecutive samples 0. Decoding 0% SM spans with at least two consecutive samples 0. Longest in-window 0% SM span 56.116 s over 29 samples. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/physical.tsv:2643-2671` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/events.jsonl:1-6720`

| Condition | Samples | First CST | Last CST | Duration (s) | Evidence |
| --- | --- | --- | --- | --- | --- |

1,077 reservation guard polls, 1,062 with owned GPU PIDs and 1 before reservation. Maximum poll gap 9.286502 s. Maximum gap ending inside the replay window 9.027076 s. Maximum NVML sampling gap 11.941 s. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10.checkpoints.jsonl:1077-1078` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10.checkpoints.jsonl:552-553` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/physical.tsv:100-2680`

Foreign GPU PIDs [], unresolved GPU PIDs [], runner health rows 89, guard stalls {}. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10.checkpoints.jsonl:1-1079` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/health.jsonl:1-89`

| Release sample | Compute | Graphics | SM (%) | Evidence |
| --- | --- | --- | --- | --- |
| After scheduler release | [] | [] | 0 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10.terminal-gpu-verification.log:1-2` |
| Follow-up | [] | [] | 0 | `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10.post-release-gpu.log:1-2` |

## Measurement definitions and telemetry coverage

Makespan uses the replay endpoint difference. JCT uses slot admit-to-finish intervals. TTFT uses exclusive P95/P99. TPOT is response latency less TTFT, divided by output token count less one, with inclusive P95 and responses of at least two tokens. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/events.jsonl:1-6720` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/run_stage_b_v2.py:76-115`

The terminal scrape recorded 158,974,815 prefix-cache query tokens, 112,576,912 HBM hits and 32,507,776 external hits. All three rates divide by prefix-cache queries. Cold responses have zero cached tokens. The request trace contains 158,974,813 input tokens, 145,084,688 cached tokens and 13,890,125 uncached tokens. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/events.jsonl:1-6720` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/terminal.metrics:41-574`

The ready-to-terminal step count was 126,898. The engine recorded 13,890,127 local-compute prompt tokens and 2,121.544 s of summed request prefill time. The engine interval includes the two-token client round-trip before the replay window. Summed per-request time can overlap across requests. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/terminal.metrics:41-574` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/events.jsonl:1-6720` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/ready.metrics:133-493` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/terminal.metrics:140-500` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/ready.metrics:231-231` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/terminal.metrics:238-238` `/data/zx/agent-kvc/results/qwen38-agentx64-mori-20261201/client.py:45-58`

Completed H2D was 31,789 blocks. The complete D2H count is unavailable from the exported metrics. The pending-store gauge counts live work, and the hybrid completed-block total lives on the controller. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/terminal.metrics:41-50` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/terminal.metrics:1-634` `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/offload.py:399-414`

Source turn >0 uses source_request_index in the frozen trace joined on source_key. Of 2,087 later-turn responses, 192 were cold with 8,609,888 uncached tokens. All later-turn responses used 12,325,293 uncached tokens. Grouping by the runtime program ID instead yields 136 cold continuation responses and 5,990,461 uncached tokens. `/data/zx/agent-kvc/results/mori-figure5-l20x-20261120/concurrency-20/agentx-short64-20261122/replay-ir/requests.jsonl:1-2151` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/events.jsonl:1-6720`

Checkpoint offload observations were peak pending-store gauge 0 blocks, terminal pending-store gauge 0 blocks and 0 log mentions of _host_p3_fail_state. The cache configuration reported enable_mamba_shared_prefix_checkpoint=False. State transitions, checkpoint-specific writeback counts, memoized failure hits and successful checkpoints were unavailable in the raw export. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/engine.metrics:1-55929` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/engine.log:1-3869` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/terminal.metrics:574-574` `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/offload.py:244-290`

Direct host-writeback and engine-idle stall ms/step are unavailable. Intervals bracketed by 0% SM samples total 108.130 s for all causes (0.852102 ms/step), including 104.129 s when both samples had no in-flight request (0.820572 ms/step). These are sample-based activity estimates. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/physical.tsv:100-2680` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/events.jsonl:1-6720` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/ready.metrics:231-231` `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10/terminal.metrics:238-238` `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/policy_trace.py:56-79` `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/policy_trace.py:686-703`

Final joint verification, with the scheduler and NVML snapshots after both blocking tracks completed. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/v28_dual_codex_final_verification.log:1-50`

Full-precision recomputation and baseline evidence. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-10.audit-metrics.json:1-12295`
