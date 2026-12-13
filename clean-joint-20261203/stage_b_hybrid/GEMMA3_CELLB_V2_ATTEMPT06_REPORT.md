# Gemma 3 12B IT AgentX 40/20 Cell B · CleanJoint v2.2 Attempt 06

**Attempt 06 was invalid for clean-GPU acceptance due to foreign GPU compute contexts.** The scheduler exited with status 1. `gemma3-40x20-cellB-v2-clean_joint-06/report-metrics.json:2-15`, `gemma3-40x20-cellB-v2-clean_joint-06/health.jsonl:1-117`, `gemma3-40x20-cellB-v2-clean_joint-06.checkpoints.jsonl:1-120`.

The runner raised `AssertionError: GPU ownership violation` before writing `summary.json`. The results below are diagnostic and were derived from the raw replay, readiness, engine and NVML receipts. `gemma3-40x20-cellB-v2-clean_joint-06.gpu-run.log:1-16`, `gemma3-40x20-cellB-v2-clean_joint-06/events.jsonl:1-4400`, `gemma3-40x20-cellB-v2-clean_joint-06/ready.metrics:567-567`.

The replay recorded **1,402 responses** across **40 completed programs**, with **0 failed responses** and **49,151 usable slots**. `gemma3-40x20-cellB-v2-clean_joint-06/events.jsonl:1-4400`, `gemma3-40x20-cellB-v2-clean_joint-06/ready.metrics:567-567`.

| Numerical threshold | Outcome | Evidence |
| --- | --- | --- |
| Makespan < 3,038.60 s (Vanilla) | **FAIL** | `gemma3-40x20-cellB-v2-clean_joint-06/events.jsonl:1-1`, `gemma3-40x20-cellB-v2-clean_joint-06/events.jsonl:4400-4400` |
| Makespan < 3,114.32 s (PT) | **FAIL** | `gemma3-40x20-cellB-v2-clean_joint-06/events.jsonl:1-1`, `gemma3-40x20-cellB-v2-clean_joint-06/events.jsonl:4400-4400` |
| Total cache hit rate ≥ 80% | **PASS** | `gemma3-40x20-cellB-v2-clean_joint-06/terminal.metrics:92-92`, `gemma3-40x20-cellB-v2-clean_joint-06/terminal.metrics:98-98`, `gemma3-40x20-cellB-v2-clean_joint-06/terminal.metrics:110-110` |

## Probe and run contract

Probe 08 passed cold, HBM and host-restored bit parity for 32 generated tokens. CleanJoint restored **398 blocks** and recorded **1,248 external hit tokens**. Vanilla restored 398 blocks and recorded 1,248 external hit tokens. `probe-v2-gemma3-08/comparison.json:2-8`, `probe-v2-gemma3-08.probe-gate.log:1-12`.

Both submissions used physical GPU 2 (NVIDIA L20X), outside the 23:00–05:00 CST curfew. The preflight checks recorded an available scheduler slot, 0% GPU utilization and zero compute contexts. The worktree was clean on `local/clean-joint-stage-b-v2` at `90889ba92fa79d1a3e673801bc7e560a8419aa91` before both submissions. `probe-v2-gemma3-08.preflight.log:1-19`, `probe-v2-gemma3-08.preflight.log:109-111`, `gemma3-40x20-cellB-v2-clean_joint-06.preflight.log:1-25`, `gemma3-40x20-cellB-v2-clean_joint-06.preflight.log:117-119`.

The replay ran Gemma 3 12B IT at concurrency 20 with 51,539,607,552 bytes of GPU KV cache and 111,247,360,000 bytes of host KV cache. The plan fingerprint was `b2461b95d6c819e58808056842201631b71e60425ea74a86e20c565565b5c2cf`. The plan fingerprint and cohort hash matched all six comparison runs. `gemma3-40x20-cellB-v2-clean_joint-06/contract.json:1-20`, `gemma3-40x20-cellB-v2-clean_joint-06/events.jsonl:1-1`, `gemma3-40x20-cellB-v2-clean_joint-06/report-metrics.json:10-10`.

```bash
/usr/bin/gpu run -G 2 -t 20m -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe_gemma3_v2.py 08
/usr/bin/gpu run -G 2 -t 2h -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/run_stage_b_v2.py gemma3-40x20-cellB clean_joint 06
```

`probe-v2-gemma3-08.gpu-run.log:1-15`, `gemma3-40x20-cellB-v2-clean_joint-06.gpu-run.log:1-4`, `gemma3-40x20-cellB-v2-clean_joint-06.gpu-run.log:15-15`.

## Makespan and latency

| Arm | Makespan (s) | Δ vs arm (s) | Δ vs arm (%) | Mean JCT (s) | TTFT P50 / P95 (s) | TPOT P50 / P95 (ms) | Evidence |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Attempt 06 (`90889ba`) | 6,889.23 | — | — | 2,973.56 | 14.31 / 125.20 | 107.316 / 159.240 | `gemma3-40x20-cellB-v2-clean_joint-06/ready.metrics:567-567`, `gemma3-40x20-cellB-v2-clean_joint-06/events.jsonl:59-4396`, `gemma3-40x20-cellB-v2-clean_joint-06/events.jsonl:1-1`, `gemma3-40x20-cellB-v2-clean_joint-06/events.jsonl:4400-4400` |
| Attempt 05 (`eae9b05`) | 2,939.05 | +3,950.18 | +134.40% | 1,162.92 | 0.62 / 81.63 | 26.129 / 62.860 | `gemma3-40x20-cellB-v2-clean_joint-05/summary.json:4-13`, `gemma3-40x20-cellB-v2-clean_joint-05/events.jsonl:59-4396` |
| Vanilla | 3,038.60 | +3,850.63 | +126.72% | 1,191.28 | 8.44 / 22.63 | 32.412 / 89.957 | `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/summary.json:4-13`, `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/events.jsonl:60-4305` |
| PT | 3,114.32 | +3,774.92 | +121.21% | 1,238.78 | 0.56 / 60.01 | 23.817 / 73.063 | `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/summary.json:4-13`, `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/events.jsonl:64-4305` |
| Attempt 03 (`7b960e1`) | 3,389.97 | +3,499.26 | +103.22% | 1,391.28 | 0.83 / 86.58 | 36.943 / 70.241 | `gemma3-40x20-cellB-v2-clean_joint-03/summary.json:4-13`, `gemma3-40x20-cellB-v2-clean_joint-03/events.jsonl:61-4396` |
| Attempt 01 (`ef0cdec`) | 3,947.57 | +2,941.66 | +74.52% | 1,612.87 | 9.38 / 62.28 | 45.481 / 109.892 | `gemma3-40x20-cellB-v2-clean_joint-01/summary.json:4-13`, `gemma3-40x20-cellB-v2-clean_joint-01/events.jsonl:59-4396` |
| MORI 07 | 5,226.46 | +1,662.78 | +31.81% | 2,219.82 | 6.15 / 132.98 | 67.355 / 145.450 | `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-07/summary.json:4-13`, `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-07/events.jsonl:59-4396` |

Δ is Attempt 06 minus the comparison arm, calculated from unrounded makespans. TPOT is (response latency − TTFT) / (output tokens − 1), using successful responses with at least two output tokens and inclusive interpolation for P95. `run_stage_b_v2.py:76-118`, `GEMMA3_CELLB_V2_ATTEMPT05_REPORT.md:62-73`.

## Cache and replay GPU utilization

| Arm | HBM hit | External hit | Total hit | H2D blocks | Preemptions | Peak logged KV | Mean replay NVML SM | Evidence |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Attempt 06 | 26.24% | 55.55% | 81.80% | 3,548,126 | 1 | 99.8% | 39.10% | `gemma3-40x20-cellB-v2-clean_joint-06/terminal.metrics:41-128`, `gemma3-40x20-cellB-v2-clean_joint-06/engine.log:1735-1735`, `gemma3-40x20-cellB-v2-clean_joint-06/physical.tsv:100-3537` |
| Attempt 05 | 50.86% | 32.10% | 82.96% | 1,647,026 | 1 | 99.1% | 91.19% | `gemma3-40x20-cellB-v2-clean_joint-05/terminal.metrics:41-128`, `gemma3-40x20-cellB-v2-clean_joint-05/engine.log:292-292`, `gemma3-40x20-cellB-v2-clean_joint-05/physical.tsv:85-1553` |
| Vanilla | 11.51% | 66.12% | 77.63% | 4,607,136 | 15 | 99.4% | 95.94% | `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/terminal.metrics:41-128`, `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/engine.log:1708-1708`, `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/physical.tsv:108-1612` |
| PT | 25.73% | 53.99% | 79.72% | 3,734,411 | 1 | 98.6% | 93.71% | `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/terminal.metrics:41-128`, `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/engine.log:1246-1246`, `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/physical.tsv:90-1627` |
| Attempt 03 | 45.59% | 35.64% | 81.23% | 1,929,253 | 0 | 99.9% | 79.84% | `gemma3-40x20-cellB-v2-clean_joint-03/terminal.metrics:41-128`, `gemma3-40x20-cellB-v2-clean_joint-03/engine.log:2113-2113`, `gemma3-40x20-cellB-v2-clean_joint-03/physical.tsv:89-1781` |
| Attempt 01 | 9.71% | 50.00% | 59.70% | 3,049,457 | 0 | 99.9% | 94.08% | `gemma3-40x20-cellB-v2-clean_joint-01/terminal.metrics:41-128`, `gemma3-40x20-cellB-v2-clean_joint-01/engine.log:1407-1407`, `gemma3-40x20-cellB-v2-clean_joint-01/physical.tsv:124-2095` |
| MORI 07 | 18.03% | 52.33% | 70.36% | 2,018,028 | 0 | 98.4% | 62.50% | `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-07/terminal.metrics:41-128`, `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-07/engine.log:862-862`, `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-07/physical.tsv:83-2690` |

Attempt 06 recorded 27,161,856 HBM and 57,497,984 external hit tokens over 103,498,962 prefix-query tokens. H2D is the completed restore-block counter. `gemma3-40x20-cellB-v2-clean_joint-06/terminal.metrics:41-41`, `gemma3-40x20-cellB-v2-clean_joint-06/terminal.metrics:92-92`, `gemma3-40x20-cellB-v2-clean_joint-06/terminal.metrics:98-98`, `gemma3-40x20-cellB-v2-clean_joint-06/terminal.metrics:110-110`, `gemma3-40x20-cellB-v2-clean_joint-06/terminal.metrics:128-128`.

The replay window contained 3,438 two-second NVML samples. 335 were at 0% SM, 2,369 at 1–89% and 734 at ≥90%. NVML SM is GPU utilization reported by NVML. `gemma3-40x20-cellB-v2-clean_joint-06/physical.tsv:100-3537`, `gemma3-40x20-cellB-v2-clean_joint-06/events.jsonl:1-1`, `gemma3-40x20-cellB-v2-clean_joint-06/events.jsonl:4400-4400`, `../../qwen38-agentx64-mori-20261201/observe.py:21-33`.

## GPU ownership and terminal audit

The runner logged 117 health samples and the external guard logged 119 GPU checkpoints. Foreign PID sample counts were 10 and 13, respectively. The guard recorded 0 confirmed stalls and 0 unresolved PID samples. `gemma3-40x20-cellB-v2-clean_joint-06/health.jsonl:1-117`, `gemma3-40x20-cellB-v2-clean_joint-06.checkpoints.jsonl:1-120`.

Foreign PIDs in runner health were `[1055410, 1074306]`. Foreign PIDs in guard checkpoints were `[1055410, 1074306]`. The read-only guard first observed PID 1055410 during warm-up, and the scheduler marked GPU 2 foreign while the reservation was held. `gemma3-40x20-cellB-v2-clean_joint-06.checkpoints.jsonl:3-3`, `gemma3-40x20-cellB-v2-clean_joint-06.gpu-ownership.log:1-8`.

After the scheduler exited, the terminal audit recorded GPU 2 as available with no compute contexts and no live owned processes. The worktree stayed clean at the pinned revision. SHA-256 digests for the Attempt 01, 03 and 05 reports matched preflight. `gemma3-40x20-cellB-v2-clean_joint-06.terminal-audit.log:1-41`, `gemma3-40x20-cellB-v2-clean_joint-06.preflight.log:1-9`.

The engine log contained 0 explicit ERROR, FATAL or CUDA-error lines and 5 traceback headers. `gemma3-40x20-cellB-v2-clean_joint-06/engine.log:1-3411`.

The response error count comes from auditing completion, HTTP status, token count and error flags. The parser also verifies successful program releases. The parsed JSON preserves unrounded metrics, gate outcomes and source line indexes. `gemma3-40x20-cellB-v2-clean_joint-06/events.jsonl:1-4400`, `gemma3-40x20-cellB-v2-clean_joint-06/report-metrics.json:1-995`, `gemma3-40x20-cellB-v2-clean_joint-06/report_metrics.py:1-303`.
