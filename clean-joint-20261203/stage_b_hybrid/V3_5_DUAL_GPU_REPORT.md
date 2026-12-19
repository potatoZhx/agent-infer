# CleanJoint Stage B v3.5 on NVIDIA L20X

**Round 3 · Attempt 03 · 3/8 performance gates passed.** Both probes and both full replays passed integrity. The two workloads completed 3,553 requests with zero preemptions, safety violations or future-oracle reads. `v35_dual_tools/audit.log:1-32` `v35_dual_tools/verified.log:1-9`

**Gemma** ran at 89.617% mean SM. Relative to v3.4, mean JCT changed by -9.377 s and makespan by -8.126 s. HBM hit rate changed by +14.361 percentage points and total hit rate by +0.129 points. `v35_dual_tools/comparison.csv:2-44`

**Qwen** ran at 92.947% mean SM. Relative to v3.4, mean JCT changed by -110.162 s and makespan by -263.904 s. HBM hit rate changed by +0.638 percentage points and total hit rate by +1.731 points. `v35_dual_tools/comparison.csv:45-90`

Local revision `9f88328f9165e2fbdcc3691c1e18de770018780e` on `local/clean-joint-stage-b-v2`, parent `9f0c38f28b5f5d6c3e95d0d0bfaed70680249b2e`. The signed commit has no co-author trailer. `/data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/v3.5_cpu_check/commit.log:1-85`

## Performance gates

| Model | Measure | Target | v3.5 | Result |
| --- | --- | --- | --- | --- |
| Gemma | Replay-window NVML SM (%) | ≥ 90 | 89.616730 | MISS |
| Gemma | HBM hit (%) | ≥ 64 | 58.434596 | MISS |
| Gemma | Preemptions | ≤ 2 | 0 | PASS |
| Gemma | Makespan (s) | < 2750 | 2,630.662924 | PASS |
| Qwen | Replay-window NVML SM (%) | ≥ 95 | 92.946768 | MISS |
| Qwen | Total hit (%) | ≥ 90 | 91.308058 | PASS |
| Qwen | Mean JCT (s) | < 2000 | 2,006.165147 | MISS |
| Qwen | Makespan (s) | < 5200 | 5,271.511931 | MISS |

The historical gates use unrounded measurements. Qwen also requires zero preemptions for integrity. One replay per model and version supports descriptive comparisons only. `v35_dual_tools/metrics.py:47-50` `GEMMA3_CELLB_V2_ATTEMPT24_REPORT.md:36-45` `QWEN38_64X32_V2_ATTEMPT16_REPORT.md:35-46`

## What changed against v3.4

**Keep v3.5 in validation.** Both models recorded the lowest mean JCT among these five runs. Gemma also had the shortest makespan. Qwen remained 101.065 s slower than v2.13 on makespan. Both missed their SM targets, and cold TTFT P99 increased on both models, including on matched cold requests. `v35_dual_tools/comparison.csv:7-38` `v35_dual_tools/comparison.csv:50-84`

Gemma recovered 14,863,856 HBM hits while giving up 14,729,904 Host hits. This reduced H2D loads by 890,934 blocks (36.15%). Net prefill savings were much smaller at 133,952 tokens. Cold TTFT P99 rose 54.834 s. `v35_dual_tools/mix-physical.log:1-4` `v35_dual_tools/comparison.csv:20-38`

Qwen reduced D2H transfers from 75,436 to 43,352 blocks and queued shrink from 92 to 38. Prefill work fell 2,751,840 tokens. Of those savings, 1,366,512 came from gaps under 20 s and 1,251,264 from 20 to under 180 s. Cold TTFT P99 rose 260.613 s. The share of samples with KV usage below 70% and five or more waiters increased from 28.39% to 59.88%. The combined run cannot isolate the contribution of each policy change. `v35_dual_tools/comparison.csv:68-84` `v35_dual_tools/comparison-gaps.csv:52-66` `v35_dual_tools/comparison.log:7-8` `qwen38-64x32-v3-clean_joint-03/v3-terminal-policy.json:1-20` `qwen38-64x32-v3-clean_joint-02/v3-terminal-policy.json:1-20`

## Matched replays

All versions matched the trace, cohort and plan for their workload. The comparison uses v3.4 Attempt 02, v3.0 Attempt 01, v2.13 Attempts 24 and 16, and MORI 11. [Exact values, deltas and raw evidence](v35_dual_tools/comparison.csv) · [Policy data and source paths](v35_dual_tools/comparison.json) · `v35_dual_tools/comparison.log:1-12`

### Gemma-3 12B IT Cell B 40/20

| Measure | v3.5 | v3.4 | v3.0 | v2.13 | MORI 11 | Δ vs v3.4 |
| --- | --- | --- | --- | --- | --- | --- |
| Replay SM (%) | 89.617 | 88.214 | 90.250 | 90.537 | 92.933 | +1.403 |
| In-flight SM (%) | 92.990 | 91.660 | 92.622 | 92.123 | 95.077 | +1.330 |
| Mean JCT (s) | 1,004.663 | 1,014.039 | 1,025.507 | 1,036.088 | 1,191.849 | -9.377 |
| Makespan (s) | 2,630.663 | 2,638.789 | 2,657.715 | 2,661.810 | 3,005.329 | -8.126 |
| Preemptions | 0 | 0 | 0 | 3 | 0 | +0 |
| HBM hit (%) | 58.435 | 44.073 | 60.002 | 64.551 | 58.377 | +14.361 |
| Host hit (%) | 31.800 | 46.032 | 30.211 | 25.065 | 26.123 | -14.232 |
| Total hit (%) | 90.234 | 90.105 | 90.213 | 89.616 | 84.500 | +0.129 |
| Prefix queries | 103,498,962 | 103,498,962 | 103,498,962 | 103,498,962 | 103,498,962 | +0 |
| HBM hit tokens | 60,479,200 | 45,615,344 | 62,101,472 | 66,809,136 | 60,419,536 | +14,863,856 |
| Host hit tokens | 32,912,448 | 47,642,352 | 31,267,888 | 25,942,288 | 27,036,912 | -14,729,904 |
| Prefill compute tokens | 10,107,314 | 10,241,266 | 10,129,602 | 10,747,538 | 16,042,514 | -133,952 |
| Summed prefill time (s) | 715.512 | 730.917 | 740.649 | 841.216 | 889.788 | -15.405 |
| Completed H2D blocks | 1,573,850 | 2,464,784 | 1,348,189 | 1,399,985 | 1,129,791 | -890,934 |
| Completed D2H blocks | 1,194,850 | 1,207,450 | 1,196,975 | — | — | -12,600 |
| Cold responses | 196 | 198 | 195 | 203 | 257 | -2 |
| Cold TTFT P99 (s) | 266.347 | 211.513 | 396.463 | 107.379 | 989.810 | +54.834 |
| Matched cold TTFT P99 (s) | 313.046 | 223.573 | 410.836 | 135.159 | 1,030.292 | +89.473 |
| TTFT P50 (s) | 0.816 | 1.554 | 0.895 | 0.449 | 0.429 | -0.738 |
| TTFT P95 (s) | 24.410 | 22.700 | 20.172 | 57.293 | 38.080 | +1.710 |
| TTFT P99 (s) | 144.459 | 106.049 | 183.970 | 88.601 | 343.972 | +38.410 |
| TPOT P95 (ms) | 59.629 | 61.992 | 60.962 | 51.134 | 64.174 | -2.362 |
| KV below 70% with ≥5 waiting (%) | 10.769 | 5.447 | 9.470 | 10.227 | 0.337 | +5.322 |
| SM samples | 1,315 | 1,319 | 1,329 | 1,278 | 1,496 | -4 |
| Longest sampling gap (s) | 2.066 | 2.064 | 2.105 | 17.451 | 12.123 | +0.002 |

1,402 successful responses from 40 programs with 49,151 usable GPU slots. The matched cold subset has 151 requests cold in all five runs. `v35_dual_tools/comparison.csv:2-44` `gemma3-40x20-cellB-v3-clean_joint-03/summary.json:1-24`

Raw evidence for v3.5 includes `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v3-clean_joint-03/events.jsonl:1-4400`, `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v3-clean_joint-03/terminal.metrics:41-128`, `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v3-clean_joint-03/physical.tsv:91-1405`, `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v3-clean_joint-03/terminal.metrics:500-568`.

### Qwen3.8-27B AgentX 64/32

| Measure | v3.5 | v3.4 | v3.0 | v2.13 | MORI 11 | Δ vs v3.4 |
| --- | --- | --- | --- | --- | --- | --- |
| Replay SM (%) | 92.947 | 93.498 | 94.688 | 96.363 | 97.043 | -0.551 |
| In-flight SM (%) | 98.621 | 97.024 | 99.069 | 98.517 | 99.636 | +1.597 |
| Mean JCT (s) | 2,006.165 | 2,116.327 | 2,058.865 | 2,038.367 | 2,105.104 | -110.162 |
| Makespan (s) | 5,271.512 | 5,535.416 | 5,228.837 | 5,170.447 | 5,314.816 | -263.904 |
| Preemptions | 0 | 0 | 0 | 0 | 0 | +0 |
| HBM hit (%) | 63.901 | 63.263 | 67.347 | 75.226 | 70.716 | +0.638 |
| Host hit (%) | 27.407 | 26.314 | 24.470 | 15.616 | 18.373 | +1.093 |
| Total hit (%) | 91.308 | 89.577 | 91.817 | 90.842 | 89.088 | +1.731 |
| Prefix queries | 158,974,815 | 158,974,815 | 158,974,815 | 158,974,815 | 158,974,815 | +0 |
| HBM hit tokens | 101,586,800 | 100,572,304 | 107,065,392 | 119,589,792 | 112,420,112 | +1,014,496 |
| Host hit tokens | 43,570,016 | 41,832,672 | 38,900,512 | 24,825,360 | 29,207,920 | +1,737,344 |
| Prefill compute tokens | 13,817,999 | 16,569,839 | 13,008,911 | 14,559,663 | 17,346,783 | -2,751,840 |
| Summed prefill time (s) | 2,215.753 | 2,588.094 | 2,131.394 | 2,206.054 | 2,432.730 | -372.341 |
| Completed H2D blocks | 38,056 | 40,674 | 34,637 | 23,729 | 33,751 | -2,618 |
| Completed D2H blocks | 43,352 | 75,436 | 43,729 | — | — | -32,084 |
| Cold responses | 241 | 271 | 232 | 266 | 292 | -30 |
| Cold TTFT P99 (s) | 1,120.751 | 860.138 | 1,944.987 | 1,572.895 | 2,134.565 | +260.613 |
| Matched cold TTFT P99 (s) | 1,142.702 | 816.428 | 1,581.428 | 2,121.185 | 1,885.433 | +326.274 |
| TTFT P50 (s) | 1.287 | 1.723 | 1.234 | 0.877 | 0.523 | -0.436 |
| TTFT P95 (s) | 88.044 | 167.002 | 85.739 | 172.007 | 95.622 | -78.957 |
| TTFT P99 (s) | 796.115 | 538.319 | 925.806 | 561.377 | 869.832 | +257.796 |
| TPOT P95 (ms) | 99.745 | 128.073 | 82.217 | 120.886 | 124.805 | -28.328 |
| KV below 70% with ≥5 waiting (%) | 59.881 | 28.386 | 71.795 | 41.879 | 1.344 | +31.496 |
| SM samples | 2,630 | 2,760 | 2,608 | 2,510 | 2,648 | -130 |
| Longest sampling gap (s) | 10.484 | 15.447 | 12.350 | 17.344 | 16.480 | -4.963 |

2,151 successful responses from 64 programs with 1,483 usable GPU slots. The matched cold subset has 208 requests cold in all five runs. `v35_dual_tools/comparison.csv:45-90` `qwen38-64x32-v3-clean_joint-03/summary.json:1-24`

Raw evidence for v3.5 includes `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v3-clean_joint-03/events.jsonl:1-6720`, `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v3-clean_joint-03/terminal.metrics:41-128`, `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v3-clean_joint-03/physical.tsv:105-2734`, `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v3-clean_joint-03/terminal.metrics:500-568`.

JCT measures slot admission to completion. Makespan covers the replay window. SM averages physical NVML samples in that window. In-flight SM uses only samples with outstanding requests. HBM and Host hit rates share the terminal prefix-query denominator. Cold means zero cached tokens. TTFT P99 uses the historical exclusive quantile convention. [Matched cold responses](v35_dual_tools/comparison-cold.csv) · [Ten-minute cache mix](v35_dual_tools/mix.csv) · `v35_dual_tools/metrics.py:146-195` `v35_dual_tools/metrics.py:271-390` `v35_dual_tools/mix-physical.log:1-8`

The SM gate includes time without outstanding requests. In the Gemma replay, 46 of 70 zero-SM samples occurred with no request in flight. In Qwen, this was 150 of 154, up from 100 of 105 in v3.4. Qwen averaged 98.621% SM with work in flight and 92.947% across the window. The longest interval between Qwen samples was 10.484 s, so these shares describe sampled activity. `gemma3-40x20-cellB-v3-clean_joint-03.audit-metrics.json:59-82` `qwen38-64x32-v3-clean_joint-03.audit-metrics.json:59-82` `qwen38-64x32-v3-clean_joint-03.audit-metrics.json:132-133` `qwen38-64x32-v3-clean_joint-02.audit-metrics.json:59-82` `v35_dual_tools/metrics.py:175-195`

## Transfer and eviction telemetry

The v3 terminal policy records completed D2H blocks. Earlier versions lack some counters. A dash means the archived measurement is unavailable. Bandwidth uses decimal GB/s. Transfer times use microseconds per physical slot. The v3.5 P3 cost includes both DMA directions and the capped excess, divided by one minus the estimated restore fraction. `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/joint_v3.py:301-342` `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/hiradix.py:3758-3782`

**Physical slot check.** Gemma uses 1 MiB per slot. Qwen uses 49 MiB from 16 tensors × 784 tokens × 4 KV heads × 256 dimensions × 2 for K and V × 2 bytes. The Host pool fits 2,165 slots at that size. The inherited CPU template assumes 48 MiB for Qwen. Its stricter upper bound passed in the initial DMA check. The following GPU cost estimates use the worker geometry and supersede the preliminary estimates in mix.log. The runtime gets its slot size from the connector. [Physical cost calculations](v35_dual_tools/physical-costs.csv) · `v35_dual_tools/geometry.log:1-12` `v35_dual_tools/geometry.py:11-51` `qwen38-64x32-v3-clean_joint-03/engine.log:209-214` `qwen38-64x32-v3-clean_joint-03/v3-terminal.metrics:53-53` `/data/models/Qwen3.8-27B/config.json:13-16` `/data/models/Qwen3.8-27B/config.json:98-99` `/data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/bench_and_replay_v3.py:23-23` `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/connector.py:104-119` `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/program_lifecycle.py:64-67`

| Model | Run | H2D GB/s | D2H GB/s | q_pcie_1 µs | q_restore | v3.5 P3 µs | Queued shrink | Fast weight | μ fast s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Gemma | v3.5 | 44.063430 | 36.201854 | 4.203585 | 0.445739 | 102.777 | 1 | 0.474671 | 1.5668 |
| Gemma | v3.4 | 39.790482 | — | 0.000000 | 0.260233 | — | 0 | 0.656269 | 1.6567 |
| Gemma | v3.0 | — | — | 35.967854 | 0.499480 | — | 2 | 0.482937 | 1.4767 |
| Qwen | v3.5 | 50.108356 | 47.378379 | 426.772995 | 0.460231 | 4,699.458 | 38 | 0.536092 | 1.7403 |
| Qwen | v3.4 | 52.950053 | — | 0.000000 | 0.313343 | — | 92 | 0.723820 | 1.5999 |
| Qwen | v3.0 | — | — | 3,516.303563 | 0.463412 | — | 33 | 0.556434 | 1.7844 |

| Model | Run | Matured slots | Redeemed slots | Lifetime % | Aged attempts | Admitted aged | Drains | EMA pages | Sched P99 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Gemma | v3.5 | 1,953,757 | 1,178,373 | 60.313 | 6061 | 25 | 3 | 3,713.045 | 26.305 |
| Gemma | v3.4 | 2,987,675 | 2,158,730 | 72.255 | 4020 | 25 | 1 | 3,713.327 | 37.781 |
| Gemma | v3.0 | 1,730,509 | 1,004,167 | 58.027 | — | — | — | 3,577.695 | 29.796 |
| Qwen | v3.5 | 44,918 | 24,556 | 54.669 | 26865 | 58 | 0 | 40.828 | 13.055 |
| Qwen | v3.4 | 47,250 | 20,901 | 44.235 | 32355 | 83 | 0 | 67.801 | 13.462 |
| Qwen | v3.0 | 40,354 | 20,321 | 50.357 | — | — | — | 31.639 | 15.561 |

Both terminal policy receipts show zero safety violations and zero future-oracle reads. Gemma recorded zero P4 lower-bound approximations. Qwen recorded 2,218. The small-tree HBM differential tests check exact search with refinement uncapped. Production can use bounded refinement. `gemma3-40x20-cellB-v3-clean_joint-03/v3-terminal-policy.json:1-12` `qwen38-64x32-v3-clean_joint-03/v3-terminal-policy.json:1-12` `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/hiradix.py:4428-4451` `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/tests/agentcache/mori/test_clean_joint_stage_b_v3.py:367-394`

The lifetime slot ratio and the time-decayed q_restore have different time windows. Aged attempts include retries. The policy omits counters with no events. `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/joint_v3.py:465-500` `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/joint_v3.py:579-601`

Gemma policy snapshots in table order · `gemma3-40x20-cellB-v3-clean_joint-03/v3-terminal-policy.json:1-57` `gemma3-40x20-cellB-v3-clean_joint-02/v3-terminal-policy.json:1-57` `gemma3-40x20-cellB-v3-clean_joint-01/v3-terminal-policy.json:1-57`

Qwen policy snapshots in table order · `qwen38-64x32-v3-clean_joint-03/v3-terminal-policy.json:1-57` `qwen38-64x32-v3-clean_joint-02/v3-terminal-policy.json:1-57` `qwen38-64x32-v3-clean_joint-01/v3-terminal-policy.json:1-57`

## Where prefill work occurred

Each response contributes input tokens minus cached tokens. For elapsed tool gaps, the interval runs from the previous response to the next send with the same opaque program key. First sends have their own column. The middle interval includes 20 s and excludes 180 s. A large partial hit has cached tokens and more than 4,096 uncached tokens. It overlaps the gap columns. The CSV also gives counts and the decimal threshold of 4,000. `v35_dual_tools/gaps.py:1-77`

### Gemma

| Run | First | <20 s | 20–180 s | ≥180 s | Partial >4k | Cold | Warm-up | Total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v3.5 | 3,161,699 | 4,632,610 | 1,809,161 | 503,842 | 528,304 | 8,642,844 | 2 | 10,107,314 |
| v3.4 | 3,163,939 | 4,739,874 | 1,898,633 | 438,818 | 530,544 | 8,771,820 | 2 | 10,241,266 |
| v3.0 | 3,274,979 | 4,535,858 | 1,879,945 | 438,818 | 562,618 | 8,633,028 | 2 | 10,129,602 |
| v2.13 | 3,163,059 | 5,176,562 | 1,969,097 | 438,818 | 544,260 | 9,269,891 | 2 | 10,747,538 |
| MORI 11 | 3,362,659 | 8,262,466 | 2,697,673 | 1,719,714 | 1,573,789 | 13,411,742 | 2 | 16,042,514 |

| By frozen source gap | <20 s | 20–180 s | ≥180 s |
| --- | --- | --- | --- |
| v3.5 | 7,297,605 | 2,305,660 | 504,047 |
| v3.4 | 7,407,109 | 2,395,132 | 439,023 |
| v3.0 | 7,212,533 | 2,478,044 | 439,023 |
| v2.13 | 7,842,533 | 2,465,948 | 439,055 |
| MORI 11 | 11,123,205 | 3,194,524 | 1,724,783 |

| v3.5 gap (s) | Requests | Cold tokens | Partial >4k | Partial ≤4k | Work tokens | Δ vs v3.4 |
| --- | --- | --- | --- | --- | --- | --- |
| first | 92 | 3,149,558 | 9,772 | 2,369 | 3,161,699 | -2,240 |
| <20 | 1,190 | 3,251,511 | 506,355 | 874,744 | 4,632,610 | -107,264 |
| 20-180 | 88 | 1,757,377 | 12,177 | 39,607 | 1,809,161 | -89,472 |
| >=180 | 32 | 484,398 | 0 | 19,444 | 503,842 | +65,024 |
| all | 1,402 | 8,642,844 | 528,304 | 936,164 | 10,107,312 | -133,952 |

`v35_dual_tools/comparison-gaps.csv:2-51` `v35_dual_tools/comparison-requests.csv:2-7011` `gemma3-40x20-cellB-v3-clean_joint-03/probe.json:1-25`

### Qwen

| Run | First | <20 s | 20–180 s | ≥180 s | Partial >4k | Cold | Warm-up | Total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v3.5 | 4,220,824 | 6,352,856 | 1,713,625 | 1,530,692 | 2,030,131 | 9,605,799 | 2 | 13,817,999 |
| v3.4 | 4,221,608 | 7,719,368 | 2,964,889 | 1,663,972 | 2,736,663 | 11,632,259 | 2 | 16,569,839 |
| v3.0 | 4,258,456 | 5,859,720 | 1,530,169 | 1,360,564 | 2,009,856 | 8,818,281 | 2 | 13,008,911 |
| v2.13 | 4,548,536 | 6,936,152 | 2,244,393 | 830,580 | 1,408,628 | 11,020,017 | 2 | 14,559,663 |
| MORI 11 | 5,000,904 | 6,864,808 | 3,099,737 | 2,381,332 | 1,290,639 | 13,994,680 | 2 | 17,346,783 |

| By frozen source gap | <20 s | 20–180 s | ≥180 s |
| --- | --- | --- | --- |
| v3.5 | 10,205,305 | 2,036,675 | 1,576,017 |
| v3.4 | 11,675,305 | 3,185,235 | 1,709,297 |
| v3.0 | 9,785,081 | 1,817,939 | 1,405,889 |
| v2.13 | 10,836,425 | 2,784,611 | 938,625 |
| MORI 11 | 11,320,153 | 3,599,971 | 2,426,657 |

| v3.5 gap (s) | Requests | Cold tokens | Partial >4k | Partial ≤4k | Work tokens | Δ vs v3.4 |
| --- | --- | --- | --- | --- | --- | --- |
| first | 137 | 4,194,081 | 9,756 | 16,987 | 4,220,824 | -784 |
| <20 | 1,817 | 2,970,268 | 1,366,206 | 2,016,382 | 6,352,856 | -1,366,512 |
| 20-180 | 146 | 1,200,375 | 393,379 | 119,871 | 1,713,625 | -1,251,264 |
| >=180 | 51 | 1,241,075 | 260,790 | 28,827 | 1,530,692 | -133,280 |
| all | 2,151 | 9,605,799 | 2,030,131 | 2,182,067 | 13,817,997 | -2,751,840 |

`v35_dual_tools/comparison-gaps.csv:52-101` `v35_dual_tools/comparison-requests.csv:7012-17766` `qwen38-64x32-v3-clean_joint-03/probe.json:1-1`

Frozen source gaps come from the replay trace by exact source key, including initial zero gaps. Elapsed gaps can change between runs. The engine total adds two warm-up tokens to the sum of response work. They are excluded from the gap bins. [Per-request joins](v35_dual_tools/comparison-requests.csv) · [Gap and partial-hit counts](v35_dual_tools/comparison-gaps.csv) · `v35_dual_tools/gaps.log:1-10` `/data/zx/agent-kvc/results/mori-figure5-l20x-20261120/concurrency-20/agentx-short64-20261122/replay-ir/requests.jsonl:1-2151`

## Probe and release evidence

| Probe | Checks | Parity | IDs per output | Host hits | H2D blocks | H2D GB/s | D2H GB/s | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Gemma | 36/36 | PASS | 32 | 1,248 per arm | 398 | 26.786299 | 52.150824 | `probe-v3-gemma3-03.final-gate.log:1-9` |
| Qwen | 50/50 | PASS | 16 | 12,544 per branch | 38 | 30.492591 | 48.956680 | `probe-v3-qwen38-03.final-gate.log:1-10` |

Gemma compared cold, HBM and restored tokens across vanilla and CleanJoint. Qwen verified distinct salted continuations, both Host restores and a separate HBM repeat. The DMA check requires non-default bandwidth in both directions, positive completed transfer counts and bounded excess. `probe-v3-gemma3-03/comparison.json:1-9` `probe-v3-qwen38-03/generation-host.json:1-185` `probe-v3-qwen38-03/hbm-diagnostic.json:1-167` `v35_dual_tools/checks.py:1-103`

| Model | Phase | GPU | Owned polls | Foreign PIDs | Live sessions | Release SM | Reservation | Receipt |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Gemma | probe | 4 | 22 | 0 | 0 | 0% | Retired | `probe-v3-gemma3-03.completion.json:1-110` |
| Gemma | replay | 4 | 547 | 0 | 0 | 0% | Retired | `gemma3-40x20-cellB-v3-clean_joint-03.completion.json:1-105` |
| Qwen | probe | 7 | 91 | 0 | 0 | 0% | Retired | `probe-v3-qwen38-03.completion.json:1-97` |
| Qwen | replay | 7 | 1081 | 0 | 0 | 0% | Retired | `qwen38-64x32-v3-clean_joint-03.completion.json:1-105` |

**Gemma** passed 11/11 integrity checks and 15/15 v3 checks. `gemma3-40x20-cellB-v3-clean_joint-03.audit-metrics.json:1-6209` `gemma3-40x20-cellB-v3-clean_joint-03.exit-observations.jsonl:1-6` `gemma3-40x20-cellB-v3-clean_joint-03.release-gpu-status.log:1-122`

**Qwen** passed 13/13 integrity checks and 15/15 v3 checks. `qwen38-64x32-v3-clean_joint-03.audit-metrics.json:1-6211` `qwen38-64x32-v3-clean_joint-03.exit-observations.jsonl:1-6` `qwen38-64x32-v3-clean_joint-03.release-gpu-status.log:1-118`

All four scheduler exits had empty compute and graphics PID lists. NVML still showed 100% at Qwen probe scheduler exit, 57% for the Gemma replay and 29% for the Qwen replay. The first 0% readings came 252, 283 and 263 ms after the respective server exits. All follow-up samples confirmed 0% SM. The Gemma probe was already at 0% at server exit. `v35_dual_tools/geometry.log:1-12` `probe-v3-qwen38-03.exit-observations.jsonl:1-6` `probe-v3-gemma3-03.exit-observations.jsonl:1-5` `gemma3-40x20-cellB-v3-clean_joint-03.post-release-gpu.log:1-2` `qwen38-64x32-v3-clean_joint-03.post-release-gpu.log:1-2`

The engines logged Triton cache reload warnings during startup and then completed all requests. The observer receives SIGINT at shutdown. Both clients and engines exited with code zero. `gemma3-40x20-cellB-v3-clean_joint-03/engine.log:54-60` `qwen38-64x32-v3-clean_joint-03/engine.log:123-131` `/data/zx/agent-kvc/results/mori-figure5-l20x-20261120/run_cell.py:212-228` `v35_dual_tools/audit.log:9-13` `v35_dual_tools/audit.log:24-28`

The guards checked physical UUIDs, scheduler continuity, child exits and ownership. Both probe leases retired before the replays. Release is measured at exit and in follow-up samples. Another user may book a released device later. [Integrity and gate log](v35_dual_tools/audit.log) · [Exit verification](v35_dual_tools/verified.log) · `v35_dual_tools/probe-selection.log:1-37` `v35_dual_tools/replay-selection.log:1-37` `v35_dual_tools/final-status.log:1-5`

## CPU validation and implementation

All 241 tests in the requested modules passed with 14 PyTorch deprecation warnings. Ruff lint and formatting passed on six files. Git whitespace and SHA-256 comparison of all five Stage A files with 5589521 passed. The scope covers the two affected modules and two native overlap replays. The full repository suite and a separate ablation matrix were outside this focused check. `/data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/v3.5_cpu_check/checks.log:14-30` `/data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/v3.5_cpu_check/checks.log:40-61` `/data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/v3.5_cpu_check/overlap.log:1-24`

| Model | Version | Done | Preemptions | Safety | Oracle | HBM % | JCT s | Makespan s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gemma | v3.5 | 1402 | 0 | 0 | 0 | 67.012 | 994.874 | 2,691.786 |
| gemma | v3.4 | 1402 | 0 | 0 | 0 | 57.034 | 983.456 | 2,634.510 |
| gemma | v2.13 | 1402 | 0 | — | — | 78.342 | 1,055.438 | 2,644.895 |
| qwen | v3.5 | 2151 | 0 | 0 | 0 | 69.923 | 2,010.985 | 5,248.677 |
| qwen | v3.4 | 2151 | 0 | 0 | 0 | 61.300 | 1,978.493 | 5,139.817 |
| qwen | v2.13 | 2151 | 1 | — | — | 72.852 | 2,182.676 | 5,524.446 |

CPU HBM hit rate increased by 9.98 points for Gemma and 8.62 for Qwen against v3.4. Mean JCT and makespan increased for both. Relative to v2.13, both recorded lower JCT and HBM hit rate. Gemma took longer overall, while Qwen finished sooner. `/data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/v3.5_cpu_check/comparison.csv:2-7`

The CPU plant uses guarded requests and an opaque program key. Its timings are simulated service times. `/data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/v3.5_cpu_check/native.py:1-42` `/data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/v3.5_cpu_check/comparison.csv:1-7` `/data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/v3.5_cpu_check/gemma-v3-overlap-native.json:1-78` `/data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/v3.5_cpu_check/qwen-v3-overlap-native.json:1-78`

F1 charges round-trip transfer for P3 while restoration and wait relief retain one-way costs. A one-step observation uses the poll window alone. Longer or unspecified intervals discount the larger of polling and two decode steps. Both caches track D2H price changes. `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/joint_v3.py:301-342` `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/joint_v3.py:508-539` `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/hiradix.py:2532-2559` `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/hiradix.py:3408-3420`

F2 protects live waiting backups at P4, ranks non-waiting unpinned backups by ascending return probability and uses LRU for ties. The v3 Host P3 budget charge is zero. `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/hiradix.py:3555-3574` `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/hiradix.py:3852-3965` `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/hiradix.py:4275-4301` `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/hiradix.py:4882-4918` `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/offload.py:152-189`

F3 prioritizes Host restores over the 80 s head. The 160 s head goes first and can start a safety drain. F4 allows the burst weight to reach 0.20. `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/scheduler.py:1665-1687` `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/scheduler.py:1735-1752` `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/scheduler.py:1839-1896` `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/joint_v3.py:81-94` `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/tests/agentcache/mori/test_clean_joint_stage_b_v3.py:1628-1756`

## Reproduction and archive

The CPU scripts record the environment, exact pytest command, workload checksums and core affinities. The GPU launcher checks availability and Shanghai time before each submission. Commands below document completed runs. Use fresh output names for any future run. `/data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/v3.5_cpu_check/checks.sh:1-14` `/data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/v3.5_cpu_check/env.sh:1-8` `/data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/v3.5_cpu_check/overlap.sh:1-15` `v35_dual_tools/launch.sh:1-18` `v35_dual_tools/launch.py:60-81`

```bash
cd /data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2
bash /data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/v3.5_cpu_check/checks.sh
timeout 1800 bash /data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/v3.5_cpu_check/overlap.sh
/data/zx-envs/agentinfer-vllm-0.31.0/bin/python -B /data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/v3.5_cpu_check/summarize.py
```

**Gemma probe** · `probe-v3-gemma3-03.launch.log:1-5` `probe-v3-gemma3-03.preflight.log:1-8` `probe-v3-gemma3-03.reservation.jsonl:1-10`

```bash
# TZ=Asia/Shanghai date 2026-12-19T10:13:29.032748988+08:00 CST physical_gpu=4 allowed=True
TZ=Asia/Shanghai date
/usr/bin/gpu run -G 4 -t 20m -n CleanJoint-v3.5-gemma3-probe -w 60s -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe_gemma3_v3.py 03
```

**Qwen probe** · `probe-v3-qwen38-03.launch.log:1-5` `probe-v3-qwen38-03.preflight.log:1-8` `probe-v3-qwen38-03.reservation.jsonl:1-20`

```bash
# TZ=Asia/Shanghai date 2026-12-19T10:13:28.989493659+08:00 CST physical_gpu=7 allowed=True
TZ=Asia/Shanghai date
/usr/bin/gpu run -G 7 -t 20m -n CleanJoint-v3.5-qwen38-probe -w 60s -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe_qwen38_v3.py 03
```

**Gemma replay** · `gemma3-40x20-cellB-v3-clean_joint-03.launch.log:1-5` `gemma3-40x20-cellB-v3-clean_joint-03.preflight.log:1-8` `gemma3-40x20-cellB-v3-clean_joint-03.reservation.jsonl:1-96`

```bash
# TZ=Asia/Shanghai date 2026-12-19T10:22:48.600196102+08:00 CST physical_gpu=4 allowed=True
TZ=Asia/Shanghai date
/usr/bin/gpu run -G 4 -t 2h -n CleanJoint-v3.5-gemma3-replay -w 60s -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/run_stage_b_v3.py gemma3-40x20-cellB clean_joint 03
```

**Qwen replay** · `qwen38-64x32-v3-clean_joint-03.launch.log:1-5` `qwen38-64x32-v3-clean_joint-03.preflight.log:1-8` `qwen38-64x32-v3-clean_joint-03.reservation.jsonl:1-184`

```bash
# TZ=Asia/Shanghai date 2026-12-19T10:22:48.616113662+08:00 CST physical_gpu=7 allowed=True
TZ=Asia/Shanghai date
/usr/bin/gpu run -G 7 -t 3h -n CleanJoint-v3.5-qwen38-replay -w 60s -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/run_stage_b_v3.py qwen38-64x32 clean_joint 03
```

The post-run audit checks the saved receipts, then reconstructs the worker slot sizes and per-slot transfer costs. The initial launch manifest is verified from its archive. The current scripts have a separate final manifest. `v35_dual_tools/verify.py:1-76` `v35_dual_tools/geometry.py:1-75` `v35_dual_tools/verify_report.py:1-54`

The launch-time scripts and their SHA-256 manifest are preserved under [as-launched](v35_dual_tools/as-launched/). The final physical-size check, reporting and verification tools are in [v35_dual_tools](v35_dual_tools/). [Commands and audit pipeline](v35_dual_tools/closeout.sh) · `v35_dual_tools/verified-script-hashes.log:1-18`

All 3,607 pre-existing files in the Stage B artifact directory matched the initial SHA-256 manifest, including Attempts 01 and 02, their tools and reports. `v35_dual_tools/all-history.check:1-3607` `v35_dual_tools/final-state.log:1-30`
