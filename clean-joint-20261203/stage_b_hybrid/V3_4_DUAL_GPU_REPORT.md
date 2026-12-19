# CleanJoint Stage B v3.4 · Round 2 on NVIDIA L20X

**Both probes and both full replays passed integrity.** Gemma passed 11/11 checks and Qwen passed 13/13. All 3,553 requests completed. `v34_dual_tools/audit.log:1-30` `v34_dual_tools/verified.log:1-9`

**Hold the performance rollout.** Both runs had zero preemptions, future-oracle reads and safety violations. Both recorded CUDA DMA samples and a terminal `q_pcie_1` of 0.0. Cold TTFT P99 improved by 46.65% on Gemma and 55.78% on Qwen versus v3.0. The improvements persist on the subset of requests that were cold in every arm. The share of low-KV samples with at least five waiters fell from 9.47% to 5.45% on Gemma and from 71.79% to 28.39% on Qwen. `v34_dual_tools/comparison.csv:26-41` `v34_dual_tools/comparison.csv:69-84` `gemma3-40x20-cellB-v3-clean_joint-02/v3-terminal-policy.json:1-55` `qwen38-64x32-v3-clean_joint-02/v3-terminal-policy.json:1-54`

**Gemma** finished 18.93 s sooner than v3.0. Mean JCT fell 11.47 s. HBM hit rate fell 15.93 percentage points to **44.07%**, missing the 64% target. Replay SM was **88.21%**, below 90%. Gemma beat v2.13 on JCT and makespan, while cold TTFT P99 was 104.13 s higher. `v34_dual_tools/comparison.csv:7-38`

**Qwen** missed all four performance targets. Mean JCT rose 57.46 s and makespan rose 306.58 s versus v3.0. Both times exceeded all three baselines despite the shorter tail for cold requests. The total hit rate fell 2.24 points and prefill computation grew by 3,560,928 tokens. `v34_dual_tools/comparison.csv:47-81`

Attempt 02 ran on 19 December 2026, Asia/Shanghai (UTC+8), at `9f0c38f28b5f5d6c3e95d0d0bfaed70680249b2e` on `local/clean-joint-stage-b-v2`. `v34_dual_tools/final-state.log:1-30` `v34_dual_tools/orchestration.log:1-17`

## Performance targets

| Workload | Measure | Target | v3.4 | Verdict |
| --- | --- | --- | --- | --- |
| Gemma | Replay-window NVML SM (%) | ≥ 90 | 88.214 | MISS |
| Gemma | HBM hit (%) | ≥ 64 | 44.073 | MISS |
| Gemma | Preemptions | ≤ 2 | 0 | PASS |
| Gemma | Makespan (s) | < 2,750 | 2,638.789 | PASS |
| Qwen | Replay-window NVML SM (%) | ≥ 95 | 93.498 | MISS |
| Qwen | Total hit (%) | ≥ 90 | 89.577 | MISS |
| Qwen | Mean JCT (s) | < 2,000 | 2,116.327 | MISS |
| Qwen | Makespan (s) | < 5,200 | 5,535.416 | MISS |

Targets follow the v2.13 reports. The Qwen integrity audit also requires zero preemptions. The gate values use full precision. `GEMMA3_CELLB_V2_ATTEMPT24_REPORT.md:36-45` `QWEN38_64X32_V2_ATTEMPT16_REPORT.md:35-46` `v34_dual_tools/audit.log:13-13` `v34_dual_tools/audit.log:29-29`

## Head-to-head replay results

All four runs of each workload matched on the input pairs, plan and cohort. Each column represents one run. Run order and physical GPU varied, so these observations cannot isolate the contribution of any one fix. Deltas are v3.4 minus each baseline, with percentage differences in percentage points. [Unrounded comparisons with source lines](v34_dual_tools/comparison.csv) · [Measured values](v34_dual_tools/comparison.json) · `v34_dual_tools/comparison.log:1-10`

### Gemma-3 12B IT Cell B · 40 programs, 20 slots

| Measure | v3.4 | v3.0 | v2.13 Att24 | MORI 11 | Δ v3.0 | Δ v2.13 | Δ MORI |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Makespan (s) | 2,638.79 | 2,657.72 | 2,661.81 | 3,005.33 | -18.93 | -23.02 | -366.54 |
| Mean JCT (s) | 1,014.04 | 1,025.51 | 1,036.09 | 1,191.85 | -11.47 | -22.05 | -177.81 |
| Replay-window NVML SM (%) | 88.21 | 90.25 | 90.54 | 92.93 | -2.04 | -2.32 | -4.72 |
| In-flight NVML SM (%) | 91.66 | 92.62 | 92.12 | 95.08 | -0.96 | -0.46 | -3.42 |
| HBM hit (%) | 44.07 | 60.00 | 64.55 | 58.38 | -15.93 | -20.48 | -14.30 |
| External hit (%) | 46.03 | 30.21 | 25.07 | 26.12 | +15.82 | +20.97 | +19.91 |
| Total hit (%) | 90.10 | 90.21 | 89.62 | 84.50 | -0.11 | +0.49 | +5.61 |
| Preemptions | 0 | 0 | 3 | 0 | +0 | -3 | +0 |
| KV <70% and waiting ≥5 (%) | 5.45 | 9.47 | 10.23 | 0.34 | -4.02 | -4.78 | +5.11 |
| Cold responses | 198 | 195 | 203 | 257 | +3 | -5 | -59 |
| Cold TTFT P99 (s) | 211.51 | 396.46 | 107.38 | 989.81 | -184.95 | +104.13 | -778.30 |
| Matched cold TTFT P99 (s) | 223.57 | 410.84 | 135.16 | 1,030.29 | -187.26 | +88.41 | -806.72 |
| Cold TTFT max (s) | 236.92 | 427.82 | 174.75 | 1,141.46 | -190.91 | +62.17 | -904.54 |
| TTFT P50 (s) | 1.554 | 0.895 | 0.449 | 0.429 | +0.659 | +1.106 | +1.126 |
| TTFT P95 (s) | 22.700 | 20.172 | 57.293 | 38.080 | +2.528 | -34.593 | -15.380 |
| TTFT P99 (s) | 106.049 | 183.970 | 88.601 | 343.972 | -77.921 | +17.448 | -237.923 |
| TTFT max (s) | 236.917 | 427.823 | 174.747 | 1,141.461 | -190.906 | +62.170 | -904.544 |
| TPOT P50 (ms) | 26.120 | 25.257 | 25.086 | 22.551 | +0.864 | +1.035 | +3.570 |
| TPOT P95 (ms) | 61.992 | 60.962 | 51.134 | 64.174 | +1.030 | +10.858 | -2.183 |
| Completed H2D blocks | 2,464,784 | 1,348,189 | 1,399,985 | 1,129,791 | +1,116,595 | +1,064,799 | +1,334,993 |
| Prefill compute tokens | 10,241,266 | 10,129,602 | 10,747,538 | 16,042,514 | +111,664 | -506,272 | -5,801,248 |
| Engine steps | 110,107 | 116,293 | 111,417 | 130,675 | -6,186 | -1,310 | -20,568 |
| No in-flight request samples | 53 | 35 | 25 | 36 | +18 | +28 | +17 |

The matched cold subset contains 151 requests. Queue samples meeting both conditions, in column order, were 14/257, 25/264, 27/264, 1/297. `v34_dual_tools/comparison.log:1-5`

| Run | GPU | Revision | Raw artifacts | Source lines |
| --- | --- | --- | --- | --- |
| v3.4 | 4 | `9f0c38f28b5f` | [Events](gemma3-40x20-cellB-v3-clean_joint-02/events.jsonl) · [NVML](gemma3-40x20-cellB-v3-clean_joint-02/physical.tsv) · [Counters](gemma3-40x20-cellB-v3-clean_joint-02/terminal.metrics) · [Queue log](gemma3-40x20-cellB-v3-clean_joint-02/engine.log) | `gemma3-40x20-cellB-v3-clean_joint-02/events.jsonl:1-4400` `gemma3-40x20-cellB-v3-clean_joint-02/physical.tsv:90-1408` `gemma3-40x20-cellB-v3-clean_joint-02/terminal.metrics:41-128` |
| v3.0 | 3 | `12e746dd817f` | [Events](gemma3-40x20-cellB-v3-clean_joint-01/events.jsonl) · [NVML](gemma3-40x20-cellB-v3-clean_joint-01/physical.tsv) · [Counters](gemma3-40x20-cellB-v3-clean_joint-01/terminal.metrics) · [Queue log](gemma3-40x20-cellB-v3-clean_joint-01/engine.log) | `gemma3-40x20-cellB-v3-clean_joint-01/events.jsonl:1-4400` `gemma3-40x20-cellB-v3-clean_joint-01/physical.tsv:115-1443` `gemma3-40x20-cellB-v3-clean_joint-01/terminal.metrics:41-128` |
| v2.13 | 4 | `5589521c314a` | [Events](gemma3-40x20-cellB-v2-clean_joint-24/events.jsonl) · [NVML](gemma3-40x20-cellB-v2-clean_joint-24/physical.tsv) · [Counters](gemma3-40x20-cellB-v2-clean_joint-24/terminal.metrics) · [Queue log](gemma3-40x20-cellB-v2-clean_joint-24/engine.log) | `gemma3-40x20-cellB-v2-clean_joint-24/events.jsonl:1-4400` `gemma3-40x20-cellB-v2-clean_joint-24/physical.tsv:93-1370` `gemma3-40x20-cellB-v2-clean_joint-24/terminal.metrics:41-128` |
| MORI 11 | 4 | `e13f4214f41d` | [Events](/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/events.jsonl) · [NVML](/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/physical.tsv) · [Counters](/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/terminal.metrics) · [Queue log](/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/engine.log) | `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/events.jsonl:1-4400` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/physical.tsv:91-1586` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/terminal.metrics:41-128` |

### Qwen3.8-27B AgentX 64/32 · 64 programs, 32 slots

| Measure | v3.4 | v3.0 | v2.13 Att16 | MORI 11 | Δ v3.0 | Δ v2.13 | Δ MORI |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Makespan (s) | 5,535.42 | 5,228.84 | 5,170.45 | 5,314.82 | +306.58 | +364.97 | +220.60 |
| Mean JCT (s) | 2,116.33 | 2,058.87 | 2,038.37 | 2,105.10 | +57.46 | +77.96 | +11.22 |
| Replay-window NVML SM (%) | 93.50 | 94.69 | 96.36 | 97.04 | -1.19 | -2.87 | -3.55 |
| In-flight NVML SM (%) | 97.02 | 99.07 | 98.52 | 99.64 | -2.05 | -1.49 | -2.61 |
| HBM hit (%) | 63.26 | 67.35 | 75.23 | 70.72 | -4.08 | -11.96 | -7.45 |
| External hit (%) | 26.31 | 24.47 | 15.62 | 18.37 | +1.84 | +10.70 | +7.94 |
| Total hit (%) | 89.58 | 91.82 | 90.84 | 89.09 | -2.24 | -1.26 | +0.49 |
| Preemptions | 0 | 0 | 0 | 0 | +0 | +0 | +0 |
| KV <70% and waiting ≥5 (%) | 28.39 | 71.79 | 41.88 | 1.34 | -43.41 | -13.49 | +27.04 |
| Cold responses | 271 | 232 | 266 | 292 | +39 | +5 | -21 |
| Cold TTFT P99 (s) | 860.14 | 1,944.99 | 1,572.89 | 2,134.57 | -1,084.85 | -712.76 | -1,274.43 |
| Matched cold TTFT P99 (s) | 815.82 | 1,579.16 | 2,111.08 | 1,886.53 | -763.34 | -1,295.26 | -1,070.70 |
| Cold TTFT max (s) | 901.11 | 2,053.89 | 2,239.30 | 2,647.26 | -1,152.78 | -1,338.19 | -1,746.15 |
| TTFT P50 (s) | 1.723 | 1.234 | 0.877 | 0.523 | +0.489 | +0.846 | +1.200 |
| TTFT P95 (s) | 167.002 | 85.739 | 172.007 | 95.622 | +81.263 | -5.005 | +71.380 |
| TTFT P99 (s) | 538.319 | 925.806 | 561.377 | 869.832 | -387.487 | -23.058 | -331.513 |
| TTFT max (s) | 901.108 | 2,053.893 | 2,239.295 | 2,647.261 | -1,152.785 | -1,338.187 | -1,746.153 |
| TPOT P50 (ms) | 45.114 | 34.406 | 37.436 | 41.401 | +10.708 | +7.678 | +3.713 |
| TPOT P95 (ms) | 128.073 | 82.217 | 120.886 | 124.805 | +45.856 | +7.187 | +3.269 |
| Completed H2D blocks | 40,674 | 34,637 | 23,729 | 33,751 | +6,037 | +16,945 | +6,923 |
| Prefill compute tokens | 16,569,839 | 13,008,911 | 14,559,663 | 17,346,783 | +3,560,928 | +2,010,176 | -776,944 |
| Engine steps | 126,757 | 140,340 | 129,730 | 115,223 | -13,583 | -2,973 | +11,534 |
| No in-flight request samples | 103 | 118 | 55 | 71 | -15 | +48 | +32 |

The matched cold subset contains 209 requests. Queue samples meeting both conditions, in column order, were 153/539, 364/507, 214/511, 7/521. `v34_dual_tools/comparison.log:6-10`

| Run | GPU | Revision | Raw artifacts | Source lines |
| --- | --- | --- | --- | --- |
| v3.4 | 7 | `9f0c38f28b5f` | [Events](qwen38-64x32-v3-clean_joint-02/events.jsonl) · [NVML](qwen38-64x32-v3-clean_joint-02/physical.tsv) · [Counters](qwen38-64x32-v3-clean_joint-02/terminal.metrics) · [Queue log](qwen38-64x32-v3-clean_joint-02/engine.log) | `qwen38-64x32-v3-clean_joint-02/events.jsonl:1-6720` `qwen38-64x32-v3-clean_joint-02/physical.tsv:99-2858` `qwen38-64x32-v3-clean_joint-02/terminal.metrics:41-128` |
| v3.0 | 2 | `12e746dd817f` | [Events](qwen38-64x32-v3-clean_joint-01/events.jsonl) · [NVML](qwen38-64x32-v3-clean_joint-01/physical.tsv) · [Counters](qwen38-64x32-v3-clean_joint-01/terminal.metrics) · [Queue log](qwen38-64x32-v3-clean_joint-01/engine.log) | `qwen38-64x32-v3-clean_joint-01/events.jsonl:1-6720` `qwen38-64x32-v3-clean_joint-01/physical.tsv:103-2710` `qwen38-64x32-v3-clean_joint-01/terminal.metrics:41-128` |
| v2.13 | 7 | `5589521c314a` | [Events](qwen38-64x32-v2-clean_joint-16/events.jsonl) · [NVML](qwen38-64x32-v2-clean_joint-16/physical.tsv) · [Counters](qwen38-64x32-v2-clean_joint-16/terminal.metrics) · [Queue log](qwen38-64x32-v2-clean_joint-16/engine.log) | `qwen38-64x32-v2-clean_joint-16/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-16/physical.tsv:97-2606` `qwen38-64x32-v2-clean_joint-16/terminal.metrics:41-128` |
| MORI 11 | 6 | `e13f4214f41d` | [Events](/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/qwen38-64x32-p0-11/events.jsonl) · [NVML](/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/qwen38-64x32-p0-11/physical.tsv) · [Counters](/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/qwen38-64x32-p0-11/terminal.metrics) · [Queue log](/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/qwen38-64x32-p0-11/engine.log) | `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/qwen38-64x32-p0-11/events.jsonl:1-6720` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/qwen38-64x32-p0-11/physical.tsv:94-2741` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/qwen38-64x32-p0-11/terminal.metrics:41-128` |

### Measurement definitions

Makespan spans the replay window. JCT runs from each slot admission to its completion. SM is the arithmetic mean of physical NVML samples inside the window. In-flight SM includes only samples with an outstanding request. The KV metric counts engine log samples in that window where GPU KV usage was below 70% and at least five requests were waiting. It is a sample share. HBM and host hit rates use the same terminal prefix-query denominator. `v34_dual_tools/metrics.py:146-191` `v34_dual_tools/metrics.py:311-340` `v34_dual_tools/metrics.py:355-384`

Cold means a successful response reported zero cached tokens. The matched subset uses source keys cold in all four runs of the workload. TTFT P99 uses the historical exclusive quantile convention on the selected responses. This tail is sensitive to a small number of long waits. [Per-request cold TTFT and event lines](v34_dual_tools/comparison-cold.csv) · `v34_dual_tools/compare.py:31-63` `v34_dual_tools/metrics.py:106-110`

### What changed in the cache

Gemma shifted hits from HBM to host memory. It lost 16,486,128 local hits and gained 16,374,464 host hits on the same 103,498,962 queries. H2D block loads rose 82.82%. The HBM drop was already present in the first roughly 660 seconds, with 40.34% local hits versus 61.89% in v3.0. Qwen lost 6,493,088 local hits and recovered 2,932,160 on the host. These counts reconcile with the terminal scrapes. [Cache mix over time](v34_dual_tools/mix.csv) · `v34_dual_tools/mix.log:1-6` `v34_dual_tools/mix.csv:2-11`

**A possible mechanism** is the lower transfer cost assigned to host-backed evictions. The unchanged pricing code multiplies a return-probability term by `h2d(1) / (1 - q_restore)`. With terminal Gemma bandwidth and restore estimates the transfer term is 35.62 µs per page. In v3.0 the excess alone contributed 71.86 µs per page after the same scaling, before adding raw transfer time. The older export lacks bandwidth. These terminal values cannot reconstruct each eviction decision or separate the three simultaneous changes. An isolated replay of DMA pricing would test this explanation. `v34_dual_tools/cache.py:28-41` `v34_dual_tools/mix.log:1-6` `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/hiradix.py:3745-3766`

### SM coverage

Gemma recorded 1,319 samples, with 49 of 87 zero-SM samples taken while no request was in flight. Qwen recorded 2,760 samples, with 100 of 105 zero-SM samples taken while no request was in flight. Qwen in-flight SM also fell from 99.07% to 97.02%. The longest sampling gaps were 2.064 s and 15.447 s respectively. The whole-window means use the same sample-based estimator as the historical reports. `gemma3-40x20-cellB-v3-clean_joint-02.audit-metrics.json:61-80` `gemma3-40x20-cellB-v3-clean_joint-02.audit-metrics.json:155-156` `qwen38-64x32-v3-clean_joint-02.audit-metrics.json:61-80` `qwen38-64x32-v3-clean_joint-02.audit-metrics.json:132-133` `v34_dual_tools/comparison.csv:69-71`

## Policy telemetry

| Model | Run | CUDA events | H2D GB/s | q_pcie_1 s/page | Restore events | H2D blocks | D2H blocks | Overhead ms | fast | μ fast s | q_restore | Queued shrink | HBM demotion |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Gemma | v3.4 | True | 39.790 | 0.0 | 595 | 2,464,784 | 1,207,450 | 88.361 | 0.6563 | 1.6567 | 0.2602 | 0 | 48 |
| Gemma | v3.0 | — | — | 3.59678537e-05 | 405 | 1,348,189 | 1,196,975 | 60.752 | 0.4829 | 1.4767 | 0.4995 | 2 | 30 |
| Qwen | v3.4 | True | 52.950 | 0.0 | 848 | 40,674 | 75,436 | 376.957 | 0.7238 | 1.5999 | 0.3133 | 92 | 52 |
| Qwen | v3.0 | — | — | 0.00351630356 | 980 | 34,637 | 43,729 | 205.528 | 0.5564 | 1.7844 | 0.4634 | 33 | 69 |

The terminal snapshots report the learned bandwidth in decimal GB/s after conversion. The overhead EMA includes the wait for a completion poll. A valid CUDA sample sets the PCIe excess to zero while wall observations continue to update restore accounting. The shared Prometheus scrapes omit completed D2H blocks in all four arms. The v3 columns use the policy export for this count. A dash marks an unavailable measurement. `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/joint_v3.py:307-336` `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/offload.py:728-756`

| Model | Aged attempts | Aged admissions | Drain activations | Oracle reads | Safety violations | Scheduler P99 ms | Banker P99 µs |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Gemma | 4020 | 25 | 1 | 0 | 0 | 37.781 | 9.257 |
| Qwen | 32355 | 83 | 0 | 0 | 0 | 13.462 | 4.856 |

Aged attempts include retries. Drain activations count the transition into a drain. The policy counter omits an event that never occurred. Scheduler and Banker samples retain up to the last 100,000 measurements each. The admission count includes a warm-up request outside each replay. `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/scheduler.py:1734-1746` `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/scheduler.py:1867-1884` `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/joint_v3.py:411-420` `v34_dual_tools/verify.py:58-71`

Gemma terminal policies — [v3.4](gemma3-40x20-cellB-v3-clean_joint-02/v3-terminal-policy.json) `gemma3-40x20-cellB-v3-clean_joint-02/v3-terminal-policy.json:1-55` · [v3.0](gemma3-40x20-cellB-v3-clean_joint-01/v3-terminal-policy.json) `gemma3-40x20-cellB-v3-clean_joint-01/v3-terminal-policy.json:1-50`

Qwen terminal policies — [v3.4](qwen38-64x32-v3-clean_joint-02/v3-terminal-policy.json) `qwen38-64x32-v3-clean_joint-02/v3-terminal-policy.json:1-54` · [v3.0](qwen38-64x32-v3-clean_joint-01/v3-terminal-policy.json) `qwen38-64x32-v3-clean_joint-01/v3-terminal-policy.json:1-50`

## Probes and replay integrity

| Probe | Checks | Token parity | Token IDs | Host hits | v3.4 H2D blocks | q_pcie_1 | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Gemma | 36/36 | PASS | 32 per path | 1,248 per arm | 398 | 0.0 | [Gate](probe-v3-gemma3-02.final-gate.log) `probe-v3-gemma3-02.final-gate.log:1-8` `probe-v3-gemma3-02/clean_joint/v3-terminal-policy.json:36-45` |
| Qwen | 50/50 | PASS | 16 per branch | 12,544 per branch | 38 | 0.0 | [Gate](probe-v3-qwen38-02.final-gate.log) `probe-v3-qwen38-02.final-gate.log:1-9` `probe-v3-qwen38-02/v3-terminal-policy.json:36-45` |

Gemma compared cold, HBM and forced restore outputs with vanilla. Qwen tested both salted host branches, then checked immediate HBM repeats separately. Those extra requests yielded 25,088 HBM hits and zero external hits. All probe diagnostics ran outside the full replay windows. [Gemma comparison](probe-v3-gemma3-02/comparison.json) · [Qwen branches](probe-v3-qwen38-02/generation-host.json) · [Qwen HBM check](probe-v3-qwen38-02/hbm-diagnostic.json) · `probe-v3-qwen38-02/hbm-diagnostic.json:1-20`

The replay logs include Triton cache reload warnings (five on Gemma and eleven on Qwen). Both engines exited 0. `gemma3-40x20-cellB-v3-clean_joint-02.audit-metrics.json:632-638` `qwen38-64x32-v3-clean_joint-02.audit-metrics.json:619-631`

The archived checker separates Triton cache reload warnings from fatal errors. The probe engines continued after the warnings and exited successfully. `probe-v3-gemma3-02/clean_joint/engine.log:53-65` `probe-v3-qwen38-02/engine.log:139-148` `v34_dual_tools/checks.py:63-72`

| Replay | Integrity | Extra v3 checks | Requests | Programs | Releases | Usable slots | Crash indicators | Exit codes | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Gemma | 11/11 | 15/15 | 1402 | 40 | 92 | 49151 | 0 | {'client': 0, 'observer': -2, 'engine': 0} | [Audit JSON](gemma3-40x20-cellB-v3-clean_joint-02.audit-metrics.json) |
| Qwen | 13/13 | 15/15 | 2151 | 64 | 137 | 1483 | 0 | {'client': 0, 'observer': -2, 'engine': 0} | [Audit JSON](qwen38-64x32-v3-clean_joint-02.audit-metrics.json) |

The full checklists cover the probe, GPU assignment, reservations, revision and configuration, event sequence, trace pairing, capacity, summary reconciliation, counters, exits, ownership and release. Qwen adds preemption and frozen-turn checks. The observer receives SIGINT at shutdown. `/data/zx/agent-kvc/results/mori-figure5-l20x-20261120/run_cell.py:212-228` [All 24 integrity checks](v34_dual_tools/audit.log) · `v34_dual_tools/audit.log:1-30` `v34_dual_tools/verified.log:1-9`

| Job | GPU | Guard polls | Max gap s | Foreign PIDs | Unresolved PIDs | Exit | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- |
| probe-v3-gemma3-02 | 4 | 52 | 5.00 | 0 | 0 | 0 | [Receipt](probe-v3-gemma3-02.completion.json) · [Guard](probe-v3-gemma3-02.checkpoints.jsonl) · [Reservations](probe-v3-gemma3-02.reservation.jsonl) · [NVML](probe-v3-gemma3-02.post-release-gpu.log) `probe-v3-gemma3-02.post-release-gpu.log:1-2` |
| probe-v3-qwen38-02 | 7 | 109 | 12.39 | 0 | 0 | 0 | [Receipt](probe-v3-qwen38-02.completion.json) · [Guard](probe-v3-qwen38-02.checkpoints.jsonl) · [Reservations](probe-v3-qwen38-02.reservation.jsonl) · [NVML](probe-v3-qwen38-02.post-release-gpu.log) `probe-v3-qwen38-02.post-release-gpu.log:1-2` |
| gemma3-40x20-cellB-v3-clean_joint-02 | 4 | 568 | 11.18 | 0 | 0 | 0 | [Receipt](gemma3-40x20-cellB-v3-clean_joint-02.completion.json) · [Guard](gemma3-40x20-cellB-v3-clean_joint-02.checkpoints.jsonl) · [Reservations](gemma3-40x20-cellB-v3-clean_joint-02.reservation.jsonl) · [NVML](gemma3-40x20-cellB-v3-clean_joint-02.post-release-gpu.log) `gemma3-40x20-cellB-v3-clean_joint-02.post-release-gpu.log:1-2` |
| qwen38-64x32-v3-clean_joint-02 | 7 | 1149 | 11.21 | 0 | 0 | 0 | [Receipt](qwen38-64x32-v3-clean_joint-02.completion.json) · [Guard](qwen38-64x32-v3-clean_joint-02.checkpoints.jsonl) · [Reservations](qwen38-64x32-v3-clean_joint-02.reservation.jsonl) · [NVML](qwen38-64x32-v3-clean_joint-02.post-release-gpu.log) `qwen38-64x32-v3-clean_joint-02.post-release-gpu.log:1-2` |

All four reservations retired. Each post-release NVML check showed no compute or graphics PIDs and 0% SM. The independent process check found no surviving tracked sessions. Ownership observations are sampled, with the maximum interval shown above. `v34_dual_tools/verified.log:1-9` `v34_dual_tools/final-status.log:1-5`

## CPU checks and implementation

Ruff lint and formatting, Git whitespace, and the five SHA-256 comparisons against Git base `5589521` passed. The two requested pytest modules passed all 223 tests with 14 PyTorch deprecation warnings. An initial new clamp test expected saturation after 100 bursts. It reached 0.9453, so the final test uses 200 observations to exercise the 0.95 ceiling. The full repository suite and the ablation matrix were outside this focused validation. `/data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/v3.4_cpu_check/checks.log:10-26` `/data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/v3.4_cpu_check/checks.log:37-57` `/data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/v3.4_cpu_check/targeted.log:1-21`

| CPU overlap | Version | Completed | HBM % | Mean JCT s | Makespan s | Preemptions | Violations | Oracle reads | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gemma | v3.4 | 1402 | 57.034 | 983.46 | 2,634.51 | 0 | 0 | 0 | [Native JSON](/data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/v3.4_cpu_check/gemma-v3-overlap-native.json) |
| gemma | pre-fix | 1402 | 55.024 | 957.81 | 2,584.22 | 0 | 0 | 0 | [Native JSON](/data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/v3.3/final/paired/gemma-v3-overlap-native.json) |
| gemma | v2.13 | 1402 | 78.342 | 1,055.44 | 2,644.90 | 0 | — | — | [Native JSON](/data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/v3.3/final/paired/gemma-v213-overlap-native.json) |
| qwen | v3.4 | 2151 | 61.300 | 1,978.49 | 5,139.82 | 0 | 0 | 0 | [Native JSON](/data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/v3.4_cpu_check/qwen-v3-overlap-native.json) |
| qwen | pre-fix | 2151 | 60.449 | 2,010.20 | 5,086.23 | 0 | 0 | 0 | [Native JSON](/data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/v3.3/final/paired/qwen-v3-overlap-native.json) |
| qwen | v2.13 | 2151 | 72.852 | 2,182.68 | 5,524.45 | 1 | — | — | [Native JSON](/data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/v3.3/final/paired/qwen-v213-overlap-native.json) |

Compared with the pre-fix CPU simulation, Gemma gained 2.01 points of HBM hits, while JCT and makespan rose. Qwen JCT fell 31.71 s and makespan rose 53.59 s. Both CPU time metrics beat v2.13 on each model. The real GPU measurements above take precedence for the performance decision. `/data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/v3.4_cpu_check/comparison.csv:1-7`

The CPU plant uses a synthetic service model and independent FIFO transfers. The pre-fix reference comes from the archived v3.3 final paired CPU experiment. Both new simulations used the original driver with opaque identifiers and an unreadable output cap. The CPU wall estimator can still see excess on restores lasting at least three steps. `/data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/v3.4_cpu_check/comparison.csv:1-7` `/data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/v3.4_cpu_check/native.py:1-42` `/data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/bench_and_replay_v3.py:816-846`

**R1.** Each transfer carries its scheduler submission step. The first valid CUDA sample clears learned excess. `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/offload.py:669-676` `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/scheduler.py:2595-2600` `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/tests/agentcache/mori/test_clean_joint_stage_b_v3.py:1187-1205` `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/tests/agentcache/mori/test_clean_joint_stage_b_v3.py:1239-1271`

**R2.** At 80 s the oldest cold request alone gains priority over Tier 2 and Tier 3, after resident work and HBM hits. Its wait credit is capped at raw transfer time. After 160 s a failed Banker check can trigger a drain if solo completion fits above the watermark and more than two requests are running. Decode, chunked prefill and Tier 0/1 work remain eligible. The admission cache wakes at both deadlines and includes the drain owner in its key. `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/scheduler.py:1644-1683` `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/scheduler.py:1734-1762` `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/scheduler.py:1867-1884` `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/joint_v3.py:486-503` `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/tests/agentcache/mori/test_clean_joint_stage_b_v3.py:581-653` `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/tests/agentcache/mori/test_clean_joint_stage_b_v3.py:1136-1162`

**R3.** Acting probability is capped at 0.99. Waiting tips keep probability 1. The burst weight stays in [0.65, 0.95]. The pooled and per-program burst means stay in [1.25, 6.0] seconds. The patch leaves HiRadix ordering and P4 refinement unchanged. `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/joint_v3.py:82-93` `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/joint_v3.py:474-478` `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/tests/agentcache/mori/test_clean_joint_stage_b_v3.py:555-571` `/data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/v3.4_cpu_check/commit.log:1-17`

## Commands and reproducibility

Scheduler timestamps use Asia/Shanghai. The wrapper checks the physical card and runs `TZ=Asia/Shanghai date` immediately before each blocking submission. The probes ran in parallel, then both release and parity checks passed before either replay. `v34_dual_tools/launch.py:62-75` `v34_dual_tools/launch.py:350-375` `stage_b_v235_guard.py:20-32` `v34_dual_tools/orchestration.log:8-17`

The following commands record this run. Attempt 02 is occupied. The launcher rejects existing paths. All previous scripts and run artifacts stayed in place. [Launcher and audit changes](v34_dual_tools/round2.diff) · [Historical checksums](v34_dual_tools/all-history.check) · `v34_dual_tools/final-state.log:1-30`

```bash
cd /data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2
D=/data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/v3.4_cpu_check
PY=/data/zx-envs/agentinfer-vllm-0.31.0/bin/python
bash "$D/checks.sh"
bash "$D/overlap.sh"
"$PY" -B "$D/summarize.py"
git add -- agentinfer/agentcache/mori/{joint_v3,offload,scheduler}.py tests/agentcache/mori/test_clean_joint_stage_b_v3.py
git -c user.name="Zhang Xuan" -c user.email="xuanzhang@mail.ustc.edu.cn" commit -s -m 'feat(mori): calibrate v3.4 async DMA excess, aged-cold drain, and burst retention'
A=/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/v34_dual_tools
"$PY" -B "$A/prepare.py" "$(git rev-parse HEAD)"
cd "$A"
TZ=Asia/Shanghai date
bash launch.sh 2>&1 | tee run.log
bash closeout.sh > closeout.log 2>&1
"$PY" -B cache.py | tee mix.log
"$PY" -B report.py
```

The launch script ran `check_flags.py`, `validate_baseline.py`, `launch.py`, `audit.py` and `verify.py` with bytecode writes disabled. The closeout recomputed four arms per model and checked historical file digests. `v34_dual_tools/launch.sh:1-17` `v34_dual_tools/closeout.sh:1-27` `v34_dual_tools/check_flags.log:1-5` `v34_dual_tools/validate_baseline.log:1-18` `/data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/v3.4_cpu_check/commit.log:1-28`

The [CPU check script](/data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/v3.4_cpu_check/checks.sh) executes the following commands from the worktree after loading [the CPU environment](/data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/v3.4_cpu_check/env.sh). `/data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/v3.4_cpu_check/checks.sh:1-14` `/data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/v3.4_cpu_check/overlap.sh:1-15` `/data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/v3.4_cpu_check/overlap.log:1-22`

```bash
source "$D/env.sh"
files=("$M"/{joint_v3,offload,scheduler}.py "$T/test_clean_joint_stage_b_v3.py")
ruff check "${files[@]}"
ruff format --check "${files[@]}"
git diff --check
bash "$D/frozen.sh"
taskset -c 68 pytest "$T/test_clean_joint_stage_b_v2.py" "$T/test_clean_joint_stage_b_v3.py"
```

### Exact GPU submissions

[probe-v3-gemma3-02](probe-v3-gemma3-02.launch.log) · `probe-v3-gemma3-02.launch.log:1-4` · [Preflight](probe-v3-gemma3-02.preflight.log) · [Exit check](probe-v3-gemma3-02.terminal-gpu-verification.log)

[probe-v3-qwen38-02](probe-v3-qwen38-02.launch.log) · `probe-v3-qwen38-02.launch.log:1-4` · [Preflight](probe-v3-qwen38-02.preflight.log) · [Exit check](probe-v3-qwen38-02.terminal-gpu-verification.log)

[gemma3-40x20-cellB-v3-clean_joint-02](gemma3-40x20-cellB-v3-clean_joint-02.launch.log) · `gemma3-40x20-cellB-v3-clean_joint-02.launch.log:1-4` · [Preflight](gemma3-40x20-cellB-v3-clean_joint-02.preflight.log) · [Exit check](gemma3-40x20-cellB-v3-clean_joint-02.terminal-gpu-verification.log)

[qwen38-64x32-v3-clean_joint-02](qwen38-64x32-v3-clean_joint-02.launch.log) · `qwen38-64x32-v3-clean_joint-02.launch.log:1-4` · [Preflight](qwen38-64x32-v3-clean_joint-02.preflight.log) · [Exit check](qwen38-64x32-v3-clean_joint-02.terminal-gpu-verification.log)

```bash
# TZ=Asia/Shanghai date 2026-12-19T08:02:00.821270105+08:00 CST physical_gpu=4 allowed=True
/usr/bin/gpu run -G 4 -t 20m -n CleanJoint-v3.4-gemma3-probe -w 60s -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe_gemma3_v3.py 02
# TZ=Asia/Shanghai date 2026-12-19T08:02:00.837624621+08:00 CST physical_gpu=7 allowed=True
/usr/bin/gpu run -G 7 -t 20m -n CleanJoint-v3.4-qwen38-probe -w 60s -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe_qwen38_v3.py 02
# TZ=Asia/Shanghai date 2026-12-19T08:11:18.193172497+08:00 CST physical_gpu=4 allowed=True
/usr/bin/gpu run -G 4 -t 2h -n CleanJoint-v3.4-gemma3-replay -w 60s -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/run_stage_b_v3.py gemma3-40x20-cellB clean_joint 02
# TZ=Asia/Shanghai date 2026-12-19T08:11:18.157894152+08:00 CST physical_gpu=7 allowed=True
/usr/bin/gpu run -G 7 -t 3h -n CleanJoint-v3.4-qwen38-replay -w 60s -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/run_stage_b_v3.py qwen38-64x32 clean_joint 02
```
