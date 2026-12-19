# CleanJoint Stage B v3.6 on NVIDIA L20X

**Round 4 · Attempt 04 · 2/8 performance gates passed.** Both probes and both full replays passed integrity. The runs completed 3,553 requests. `v36_dual_tools/audit.log:1-32` `v36_dual_tools/verified.log:1-9`

**Gemma** averaged 89.875% SM. Relative to v3.5, mean JCT changed by +19.444 s, makespan by +16.327 s and cold TTFT P99 by -92.298 s. HBM hit rate changed by -1.563 percentage points and total hit rate by -0.403 points. Preemptions, safety violations and future-oracle reads were 0, 0 and 0. `v36_dual_tools/comparison.csv:2-44` `gemma3-40x20-cellB-v3-clean_joint-04/v3-terminal-policy.json:1-21103`

**Qwen** averaged 92.891% SM. Relative to v3.5, mean JCT changed by +273.467 s, makespan by +518.934 s and cold TTFT P99 by -745.874 s. HBM hit rate changed by -0.801 percentage points and total hit rate by -2.979 points. Preemptions, safety violations and future-oracle reads were 0, 0 and 0. `v36_dual_tools/comparison.csv:45-90` `qwen38-64x32-v3-clean_joint-04/v3-terminal-policy.json:1-32338`

Commit `006c116d79d56791cd387c9dcece60a81cb03f71` on `local/clean-joint-stage-b-v2` has parent `9f88328f9165e2fbdcc3691c1e18de770018780e`. The local DCO commit carries Zhang Xuan’s sign-off and no co-author trailer. No push was made. `/data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/v3.6_cpu_check/commit.log:60-100`

## Performance gates

| Model | Measure | Target | v3.6 | Result |
| --- | --- | --- | --- | --- |
| Gemma | Replay-window NVML SM (%) | ≥ 90 | 89.875189 | MISS |
| Gemma | HBM hit (%) | ≥ 64 | 56.871542 | MISS |
| Gemma | Preemptions | ≤ 2 | 0 | PASS |
| Gemma | Makespan (s) | < 2750 | 2,646.989628 | PASS |
| Qwen | Replay-window NVML SM (%) | ≥ 95 | 92.891003 | MISS |
| Qwen | Total hit (%) | ≥ 90 | 88.329372 | MISS |
| Qwen | Mean JCT (s) | < 2000 | 2,279.632073 | MISS |
| Qwen | Makespan (s) | < 5200 | 5,790.445486 | MISS |

Gate decisions use unrounded values. Qwen also requires zero preemptions for integrity. Each model and version has one run. Differences are descriptive, and this paired change cannot isolate the effect of G1 or G2. `v36_dual_tools/metrics.py:47-50` `v36_dual_tools/audit.py:53-66`

## What changed from v3.5

**Keep v3.6 in validation.** It cut cold-request P99 on both models, including on the subset cold in every run. Both mean JCT and makespan increased. Qwen lost its total-hit gate, taking the score from 3/8 to 2/8. `V3_5_DUAL_GPU_REPORT.md:11-22` `v36_dual_tools/comparison.csv:7-38` `v36_dual_tools/comparison.csv:50-84`

**Gemma** cut the worst cold TTFT from 367.009 to 184.403 s, while all-request P99 rose from 144.459 to 162.825 s. The terminal PCIe excess rose from 4.204 to 13.448 µs per slot and P3 from 102.777 to 115.223 µs. HBM hit rate fell 1.563 points. This replay did not reach the projected 170 µs P3 cost or 64% HBM target. `v36_dual_tools/physical-costs.csv:5-6` `v36_dual_tools/comparison.csv:11-36`

**Qwen** cut the worst cold TTFT from 1,159.960 to 417.145 s. Aged admissions rose from 58 to 140. The six slowest requests overall all had partial hits. The slowest, replay-000015 at IR line 1008, took 810.643 s to first token with 65,072 cached and 29,668 uncached tokens. Idle zero-SM samples fell from 150 to 87, but in-flight SM also fell from 98.621% to 95.771%. `v36_dual_tools/all-outliers.csv:38-43` `v36_dual_tools/comparison-idle.csv:8-9` `v36_dual_tools/comparison.csv:72-84` `qwen38-64x32-v3-clean_joint-04/v3-terminal-policy.json:1-24` `qwen38-64x32-v3-clean_joint-03/v3-terminal-policy.json:1-24`

Qwen processed 4,735,360 more prefill tokens. Elapsed gaps under 20 s contributed 1,774,976 more tokens and gaps from 20 to under 180 s contributed 1,848,672 more. Summed prefill time rose 698.158 s. This sum can overlap other work and cannot be added directly to makespan. D2H transfers rose from 43,352 to 84,609 slots. The terminal P3 price fell from 4.699 to 3.816 ms as q_restore reached 0.25, even though the PCIe excess rose. `v36_dual_tools/comparison-gaps.csv:62-76` `v36_dual_tools/comparison.csv:61-70` `v36_dual_tools/physical-costs.csv:10-11`

## Matched replays

All six runs for each model use the same trace pairs, plan and cohort. The v3 attempts in order are 04, 03, 02 and 01. The v2.13 reference uses Gemma Attempt 24 and Qwen Attempt 16. MORI 11 uses the corresponding p0-11 trace. [Unrounded values, five deltas and evidence](v36_dual_tools/comparison.csv) · [Policy counters and raw paths](v36_dual_tools/comparison.json) · `v36_dual_tools/comparison.log:1-14`

### Gemma-3 12B IT Cell B 40/20

| Measure | v3.6 | v3.5 | v3.4 | v3.0 | v2.13 | MORI 11 | Δ vs v3.5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Replay SM (%) | 89.875 | 89.617 | 88.214 | 90.250 | 90.537 | 92.933 | +0.258 |
| In-flight SM (%) | 93.255 | 92.990 | 91.660 | 92.622 | 92.123 | 95.077 | +0.265 |
| Mean JCT (s) | 1,024.107 | 1,004.663 | 1,014.039 | 1,025.507 | 1,036.088 | 1,191.849 | +19.444 |
| Makespan (s) | 2,646.990 | 2,630.663 | 2,638.789 | 2,657.715 | 2,661.810 | 3,005.329 | +16.327 |
| Preemptions | 0 | 0 | 0 | 0 | 3 | 0 | +0 |
| HBM hit (%) | 56.872 | 58.435 | 44.073 | 60.002 | 64.551 | 58.377 | -1.563 |
| Host hit (%) | 32.959 | 31.800 | 46.032 | 30.211 | 25.065 | 26.123 | +1.160 |
| Total hit (%) | 89.831 | 90.234 | 90.105 | 90.213 | 89.616 | 84.500 | -0.403 |
| Prefix queries | 103,498,962 | 103,498,962 | 103,498,962 | 103,498,962 | 103,498,962 | 103,498,962 | +0 |
| HBM hit tokens | 58,861,456 | 60,479,200 | 45,615,344 | 62,101,472 | 66,809,136 | 60,419,536 | -1,617,744 |
| Host hit tokens | 34,112,640 | 32,912,448 | 47,642,352 | 31,267,888 | 25,942,288 | 27,036,912 | +1,200,192 |
| Prefill compute tokens | 10,524,866 | 10,107,314 | 10,241,266 | 10,129,602 | 10,747,538 | 16,042,514 | +417,552 |
| Summed prefill time (s) | 738.718 | 715.512 | 730.917 | 740.649 | 841.216 | 889.788 | +23.206 |
| Completed H2D blocks | 1,740,937 | 1,573,850 | 2,464,784 | 1,348,189 | 1,399,985 | 1,129,791 | +167,087 |
| Completed D2H blocks | 1,137,087 | 1,194,850 | 1,207,450 | 1,196,975 | — | — | -57,763 |
| Cold responses | 201 | 196 | 198 | 195 | 203 | 257 | +5 |
| Cold TTFT P99 (s) | 174.049 | 266.347 | 211.513 | 396.463 | 107.379 | 989.810 | -92.298 |
| Cold TTFT max (s) | 184.403 | 367.009 | 236.917 | 427.823 | 174.747 | 1,141.461 | -182.606 |
| TTFT max (s) | 184.403 | 367.009 | 236.917 | 427.823 | 174.747 | 1,141.461 | -182.606 |
| Matched cold TTFT P99 (s) | 179.140 | 314.084 | 223.830 | 411.163 | 135.921 | 1,032.430 | -134.943 |
| TTFT P50 (s) | 0.953 | 0.816 | 1.554 | 0.895 | 0.449 | 0.429 | +0.136 |
| TTFT P95 (s) | 23.114 | 24.410 | 22.700 | 20.172 | 57.293 | 38.080 | -1.296 |
| TTFT P99 (s) | 162.825 | 144.459 | 106.049 | 183.970 | 88.601 | 343.972 | +18.366 |
| TPOT P95 (ms) | 58.603 | 59.629 | 61.992 | 60.962 | 51.134 | 64.174 | -1.026 |
| KV below 70% with ≥5 waiting (%) | 9.231 | 10.769 | 5.447 | 9.470 | 10.227 | 0.337 | -1.538 |
| SM samples | 1,322 | 1,315 | 1,319 | 1,329 | 1,278 | 1,496 | +7 |
| SM 1–89% samples | 173 | 169 | 172 | 184 | 228 | 150 | +4 |
| Longest sampling gap (s) | 2.074 | 2.066 | 2.064 | 2.105 | 17.451 | 12.123 | +0.008 |

1,402 successful responses from 40 programs with 49,151 usable GPU slots. The matched cold subset has 150 requests cold in all six runs. `v36_dual_tools/comparison.csv:2-44` `gemma3-40x20-cellB-v3-clean_joint-04/summary.json:1-24`

Raw evidence for v3.6 includes `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v3-clean_joint-04/events.jsonl:1-4400`, `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v3-clean_joint-04/terminal.metrics:41-128`, `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v3-clean_joint-04/physical.tsv:92-1413`, `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v3-clean_joint-04/terminal.metrics:500-568`.

### Qwen3.8-27B AgentX 64/32

| Measure | v3.6 | v3.5 | v3.4 | v3.0 | v2.13 | MORI 11 | Δ vs v3.5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Replay SM (%) | 92.891 | 92.947 | 93.498 | 94.688 | 96.363 | 97.043 | -0.056 |
| In-flight SM (%) | 95.771 | 98.621 | 97.024 | 99.069 | 98.517 | 99.636 | -2.850 |
| Mean JCT (s) | 2,279.632 | 2,006.165 | 2,116.327 | 2,058.865 | 2,038.367 | 2,105.104 | +273.467 |
| Makespan (s) | 5,790.445 | 5,271.512 | 5,535.416 | 5,228.837 | 5,170.447 | 5,314.816 | +518.934 |
| Preemptions | 0 | 0 | 0 | 0 | 0 | 0 | +0 |
| HBM hit (%) | 63.100 | 63.901 | 63.263 | 67.347 | 75.226 | 70.716 | -0.801 |
| Host hit (%) | 25.229 | 27.407 | 26.314 | 24.470 | 15.616 | 18.373 | -2.178 |
| Total hit (%) | 88.329 | 91.308 | 89.577 | 91.817 | 90.842 | 89.088 | -2.979 |
| Prefix queries | 158,974,815 | 158,974,815 | 158,974,815 | 158,974,815 | 158,974,815 | 158,974,815 | +0 |
| HBM hit tokens | 100,313,584 | 101,586,800 | 100,572,304 | 107,065,392 | 119,589,792 | 112,420,112 | -1,273,216 |
| Host hit tokens | 40,107,872 | 43,570,016 | 41,832,672 | 38,900,512 | 24,825,360 | 29,207,920 | -3,462,144 |
| Prefill compute tokens | 18,553,359 | 13,817,999 | 16,569,839 | 13,008,911 | 14,559,663 | 17,346,783 | +4,735,360 |
| Summed prefill time (s) | 2,913.911 | 2,215.753 | 2,588.094 | 2,131.394 | 2,206.054 | 2,432.730 | +698.158 |
| Completed H2D blocks | 40,338 | 38,056 | 40,674 | 34,637 | 23,729 | 33,751 | +2,282 |
| Completed D2H blocks | 84,609 | 43,352 | 75,436 | 43,729 | — | — | +41,257 |
| Cold responses | 294 | 241 | 271 | 232 | 266 | 292 | +53 |
| Cold TTFT P99 (s) | 374.877 | 1,120.751 | 860.138 | 1,944.987 | 1,572.895 | 2,134.565 | -745.874 |
| Cold TTFT max (s) | 417.145 | 1,159.960 | 901.108 | 2,053.893 | 2,239.295 | 2,647.261 | -742.815 |
| TTFT max (s) | 810.643 | 1,159.960 | 901.108 | 2,053.893 | 2,239.295 | 2,647.261 | -349.317 |
| Matched cold TTFT P99 (s) | 374.723 | 1,142.702 | 816.428 | 1,581.428 | 2,121.185 | 1,885.433 | -767.978 |
| TTFT P50 (s) | 2.299 | 1.287 | 1.723 | 1.234 | 0.877 | 0.523 | +1.012 |
| TTFT P95 (s) | 214.385 | 88.044 | 167.002 | 85.739 | 172.007 | 95.622 | +126.340 |
| TTFT P99 (s) | 352.716 | 796.115 | 538.319 | 925.806 | 561.377 | 869.832 | -443.399 |
| TPOT P95 (ms) | 138.789 | 99.745 | 128.073 | 82.217 | 120.886 | 124.805 | +39.044 |
| KV below 70% with ≥5 waiting (%) | 33.392 | 59.881 | 28.386 | 71.795 | 41.879 | 1.344 | -26.489 |
| SM samples | 2,890 | 2,630 | 2,760 | 2,608 | 2,510 | 2,648 | +260 |
| SM 1–89% samples | 252 | 85 | 162 | 57 | 108 | 13 | +167 |
| Longest sampling gap (s) | 9.879 | 10.484 | 15.447 | 12.350 | 17.344 | 16.480 | -0.605 |

2,151 successful responses from 64 programs with 1,483 usable GPU slots. The matched cold subset has 208 requests cold in all six runs. `v36_dual_tools/comparison.csv:45-90` `qwen38-64x32-v3-clean_joint-04/summary.json:1-24`

Raw evidence for v3.6 includes `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v3-clean_joint-04/events.jsonl:1-6720`, `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v3-clean_joint-04/terminal.metrics:41-128`, `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v3-clean_joint-04/physical.tsv:105-2994`, `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v3-clean_joint-04/terminal.metrics:500-568`.

JCT measures slot admission to completion. Makespan covers the replay window. SM averages physical NVML samples in that window. In-flight SM uses only samples with outstanding requests. HBM and Host hit rates share the terminal prefix-query denominator. Cold means zero cached tokens. TTFT P99 uses the historical exclusive quantile convention. [Matched cold responses](v36_dual_tools/comparison-cold.csv) · [Ten-minute cache mix](v36_dual_tools/mix-physical.csv) · `v36_dual_tools/metrics.py:146-195` `v36_dual_tools/metrics.py:271-390` `v36_dual_tools/mix.log:1-10`

## How cache changes affected prefill work

A hit means at least one cached prompt token. Each pair has identical input length and source key. In Qwen, 64 requests lost their entire cached prefix, adding 4,664,800 uncached tokens. Eleven moved from cold to hit, saving 743,232 tokens. The remaining 813,792 extra tokens came from shorter prefixes in aggregate among requests with hits in both runs. `v36_dual_tools/cache-transitions.csv:1-9` `v36_dual_tools/outliers.py:1-51`

| Model | v3.5 | v3.6 | Requests | v3.5 uncached | v3.6 uncached | Δ tokens |
| --- | --- | --- | --- | --- | --- | --- |
| Gemma | cold | cold | 188 | 7,970,323 | 7,970,323 | +0 |
| Gemma | cold | hit | 8 | 672,521 | 45,545 | -626,976 |
| Gemma | hit | cold | 13 | 10,892 | 1,062,364 | +1,051,472 |
| Gemma | hit | hit | 1,193 | 1,453,576 | 1,446,632 | -6,944 |
| Qwen | cold | cold | 230 | 8,794,021 | 8,794,021 | +0 |
| Qwen | cold | hit | 11 | 811,778 | 68,546 | -743,232 |
| Qwen | hit | cold | 64 | 279,269 | 4,944,069 | +4,664,800 |
| Qwen | hit | hit | 1,846 | 3,932,929 | 4,746,721 | +813,792 |

## Cold requests and the completion tail

TTFT includes waiting, transfer and processing through the first token. It does not identify time spent waiting for admission. A task’s finish gap below is the difference between the last two task completion timestamps. The idle count uses only samples with no outstanding requests and 0% SM. `v36_dual_tools/metrics.py:146-196` `v36_dual_tools/tail_detail.py:1-45`

### Gemma

| Version | SM samples | 0% SM | Idle at 0% | In flight at 0% | Last task | Finish gap s | Last finish s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v3.6 | 1322 | 67 | 47 | 20 | replay-000038 | 94.560 | 2,646.989 |
| v3.5 | 1315 | 70 | 46 | 24 | replay-000038 | 59.276 | 2,630.663 |
| v3.4 | 1319 | 87 | 49 | 38 | replay-000038 | 15.721 | 2,638.789 |
| v3.0 | 1329 | 54 | 33 | 21 | replay-000038 | 69.179 | 2,657.715 |
| v2.13 | 1278 | 38 | 22 | 16 | replay-000038 | 65.779 | 2,661.809 |
| MORI 11 | 1496 | 48 | 33 | 15 | replay-000038 | 71.573 | 3,005.328 |

The first six rows rank v3.6 cold requests by TTFT. The next six track the v3.5 outliers, including those with cache hits in v3.6. Each row matches the same request by source key. The IR line identifies the exact request in the frozen trace.

| Ranked in | # | Task | Turn | IR line | Input | v3.6 s | v3.5 s | Δ s | Cached in other run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v3.6 | 1 | replay-000016 | 22 | 863 | 106,533 | 184.403 | 171.024 | +13.379 | 0 |
| v3.6 | 2 | replay-000017 | 33 | 1755 | 99,809 | 174.084 | 113.934 | +60.150 | 0 |
| v3.6 | 3 | replay-000016 | 1 | 842 | 71,325 | 172.324 | 367.009 | -194.685 | 0 |
| v3.6 | 4 | replay-000007 | 26 | 1578 | 106,186 | 172.099 | 116.729 | +55.370 | 0 |
| v3.6 | 5 | replay-000011 | 1 | 414 | 66,321 | 166.824 | 263.234 | -96.410 | 0 |
| v3.6 | 6 | replay-000015 | 30 | 1027 | 108,424 | 165.830 | 148.233 | +17.596 | 0 |
| v3.5 | 1 | replay-000016 | 1 | 842 | 71,325 | 172.324 | 367.009 | -194.685 | 0 |
| v3.5 | 2 | replay-000011 | 1 | 414 | 66,321 | 166.824 | 263.234 | -96.410 | 0 |
| v3.5 | 3 | replay-000008 | 11 | 286 | 76,136 | 164.870 | 248.455 | -83.585 | 0 |
| v3.5 | 4 | replay-000014 | 1 | 723 | 63,765 | 163.855 | 211.231 | -47.376 | 0 |
| v3.5 | 5 | replay-000019 | 0 | 619 | 63,475 | 156.618 | 205.159 | -48.541 | 0 |
| v3.5 | 6 | replay-000009 | 9 | 1355 | 57,330 | 61.869 | 204.319 | -142.451 | 0 |

`v36_dual_tools/comparison-matched.csv:2-73` `v36_dual_tools/comparison-idle.csv:2-7` `v36_dual_tools/comparison-stragglers.csv:2-1251` `/data/zx/agent-kvc/results/mori-figure5-l20x-20261120/concurrency-20/agentx-short64-20261122/replay-ir/requests.jsonl:1-2151`

### Qwen

| Version | SM samples | 0% SM | Idle at 0% | In flight at 0% | Last task | Finish gap s | Last finish s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v3.6 | 2890 | 92 | 87 | 5 | replay-000053 | 170.099 | 5,790.445 |
| v3.5 | 2630 | 154 | 150 | 4 | replay-000056 | 196.368 | 5,271.512 |
| v3.4 | 2760 | 105 | 100 | 5 | replay-000053 | 162.346 | 5,535.415 |
| v3.0 | 2608 | 116 | 115 | 1 | replay-000056 | 105.183 | 5,228.836 |
| v2.13 | 2510 | 58 | 54 | 4 | replay-000053 | 6.293 | 5,170.447 |
| MORI 11 | 2648 | 72 | 68 | 4 | replay-000053 | 137.216 | 5,314.816 |

The first six rows rank v3.6 cold requests by TTFT. The next six track the v3.5 outliers, including those with cache hits in v3.6. Each row matches the same request by source key. The IR line identifies the exact request in the frozen trace.

| Ranked in | # | Task | Turn | IR line | Input | v3.6 s | v3.5 s | Δ s | Cached in other run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v3.6 | 1 | replay-000003 | 25 | 1865 | 101,848 | 417.145 | 60.018 | +357.127 | 100,352 |
| v3.6 | 2 | replay-000050 | 1 | 665 | 61,393 | 376.473 | 850.823 | -474.350 | 0 |
| v3.6 | 3 | replay-000049 | 2 | 2055 | 57,938 | 374.793 | 715.757 | -340.963 | 0 |
| v3.6 | 4 | replay-000051 | 1 | 392 | 49,011 | 374.015 | 27.366 | +346.649 | 0 |
| v3.6 | 5 | replay-000029 | 28 | 2028 | 103,781 | 370.180 | 816.148 | -445.968 | 0 |
| v3.6 | 6 | replay-000048 | 9 | 1172 | 50,661 | 368.686 | 12.516 | +356.171 | 43,120 |
| v3.5 | 1 | replay-000016 | 1 | 842 | 71,325 | 261.531 | 1,159.960 | -898.429 | 0 |
| v3.5 | 2 | replay-000011 | 1 | 414 | 66,321 | 245.941 | 1,148.688 | -902.748 | 0 |
| v3.5 | 3 | replay-000014 | 1 | 723 | 63,765 | 226.008 | 1,082.171 | -856.163 | 0 |
| v3.5 | 4 | replay-000002 | 2 | 179 | 55,960 | 185.075 | 1,063.904 | -878.829 | 0 |
| v3.5 | 5 | replay-000024 | 1 | 1187 | 61,209 | 216.836 | 1,019.238 | -802.402 | 0 |
| v3.5 | 6 | replay-000017 | 29 | 1751 | 98,974 | 205.392 | 1,006.339 | -800.947 | 0 |

`v36_dual_tools/comparison-matched.csv:74-145` `v36_dual_tools/comparison-idle.csv:8-13` `v36_dual_tools/comparison-stragglers.csv:1252-2847` `/data/zx/agent-kvc/results/mori-figure5-l20x-20261120/concurrency-20/agentx-short64-20261122/replay-ir/requests.jsonl:1-2151`

### Qwen highest TTFT including cache hits

| Rank | Task | IR line | Cached | Uncached | v3.6 TTFT s | v3.5 TTFT s |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | replay-000015 | 1008 | 65,072 | 29,668 | 810.643 | 44.361 |
| 2 | replay-000020 | 308 | 72,912 | 21,814 | 628.422 | 117.611 |
| 3 | replay-000033 | 1328 | 62,720 | 45,523 | 565.762 | 31.060 |
| 4 | replay-000034 | 97 | 95,648 | 8,072 | 532.654 | 0.808 |
| 5 | replay-000007 | 1567 | 59,584 | 43,194 | 486.721 | 1.961 |
| 6 | replay-000040 | 583 | 99,568 | 5,338 | 464.225 | 7.178 |

[Six highest TTFTs for every model and run](v36_dual_tools/all-outliers.csv) · `v36_dual_tools/all-outliers.csv:38-43`

### Qwen task replay-000056

The same 63,035-token cold request improved from 640.536 to 321.527 s TTFT. Task admission moved 448.326 s later in the window. Its JCT fell 99.491 s, yet its absolute finish moved 348.835 s later. Task replay-000053 finished last in v3.6, 170.099 s behind replay-000056. `v36_dual_tools/comparison-stragglers.csv:1265-1265` `v36_dual_tools/comparison-stragglers.csv:1593-1593` `v36_dual_tools/comparison-tails.csv:242-243` `v36_dual_tools/comparison-tails.csv:306-307`

| Version | Finish rank from last | Admitted s | Finished s | JCT s | Cold n | Max TTFT s | Max cold TTFT s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v3.6 | 2 | 3,043.692 | 5,620.346 | 2,576.655 | 7 | 321.527 | 321.527 |
| v3.5 | 1 | 2,595.366 | 5,271.512 | 2,676.146 | 6 | 640.536 | 640.536 |
| v3.4 | 2 | 3,052.788 | 5,373.069 | 2,320.281 | 6 | 553.618 | 553.618 |
| v3.0 | 1 | 2,612.545 | 5,228.836 | 2,616.291 | 6 | 731.651 | 731.651 |
| v2.13 | 2 | 2,605.796 | 5,164.155 | 2,558.358 | 5 | 782.079 | 782.079 |
| MORI 11 | 2 | 2,859.785 | 5,177.600 | 2,317.815 | 6 | 110.171 | 17.613 |

The v3.5 task finished 196.368 s after the penultimate task. Its largest observed single-request TTFT was 640.536 s. The event stream does not directly establish a 791.4 s admission wait. `v36_dual_tools/comparison-tails.csv:242-625` [Matched outliers across all versions](v36_dual_tools/comparison-matched.csv) · [All task completions](v36_dual_tools/comparison-tails.csv) · [All cold requests](v36_dual_tools/comparison-stragglers.csv)

## Transfer and eviction telemetry

The probe and replay receipts establish 1 MiB per Gemma slot and 49 MiB (51,380,224 bytes) per Qwen slot. Qwen uses 16 tensors × 784 tokens × 4 KV heads × 256 dimensions × 2 for K and V × 2 bytes, with 2,165 Host slots. Both the DMA bounds and transfer costs use these sizes. `v36_dual_tools/geometry.py:13-51` `v36_dual_tools/physical-costs.csv:1-11` `v36_dual_tools/checks.py:97-103`

Terminal P3 costs use the final bandwidth estimates. For v3.5 and v3.6 the calculation is (raw H2D + raw D2H + capped excess) / (1 − q_restore). The v3.4 formula used only H2D and excess in the numerator. A dash marks unavailable data. Bandwidth uses decimal GB/s. `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/joint_v3.py:301-338` `v36_dual_tools/geometry.log:1-14`

| Model | Run | H2D GB/s | D2H GB/s | q_pcie_1 µs | q_restore | Round-trip P3 µs | Queued shrink | Fast weight | μ fast s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Gemma | v3.6 | 39.352184 | 35.534953 | 13.448080 | 0.395933 | 115.223 | 2 | 0.483429 | 1.5958 |
| Gemma | v3.5 | 44.063430 | 36.201854 | 4.203585 | 0.445739 | 102.777 | 1 | 0.474671 | 1.5668 |
| Gemma | v3.4 | 39.790482 | — | 0.000000 | 0.260233 | — | 0 | 0.656269 | 1.6567 |
| Gemma | v3.0 | — | — | 35.967854 | 0.499480 | — | 2 | 0.482937 | 1.4767 |
| Qwen | v3.6 | 50.478222 | 47.380051 | 759.953171 | 0.250000 | 3,816.333 | 110 | 0.623659 | 1.7050 |
| Qwen | v3.5 | 50.108356 | 47.378379 | 426.772995 | 0.460231 | 4,699.458 | 38 | 0.536092 | 1.7403 |
| Qwen | v3.4 | 52.950053 | — | 0.000000 | 0.313343 | — | 92 | 0.723820 | 1.5999 |
| Qwen | v3.0 | — | — | 3,516.303563 | 0.463412 | — | 33 | 0.556434 | 1.7844 |

| Model | Run | Matured slots | Redeemed slots | Lifetime % | Aged attempts | Admitted aged | Drains | EMA pages | Sched P99 ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Gemma | v3.6 | 2,156,631 | 1,259,077 | 58.382 | 5378 | 26 | 0 | 3,268.117 | 30.876 |
| Gemma | v3.5 | 1,953,757 | 1,178,373 | 60.313 | 6061 | 25 | 3 | 3,713.045 | 26.305 |
| Gemma | v3.4 | 2,987,675 | 2,158,730 | 72.255 | 4020 | 25 | 1 | 3,713.327 | 37.781 |
| Gemma | v3.0 | 1,730,509 | 1,004,167 | 58.027 | — | — | — | 3,577.695 | 29.796 |
| Qwen | v3.6 | 46,104 | 12,508 | 27.130 | 36163 | 140 | 0 | 58.471 | 12.916 |
| Qwen | v3.5 | 44,918 | 24,556 | 54.669 | 26865 | 58 | 0 | 40.828 | 13.055 |
| Qwen | v3.4 | 47,250 | 20,901 | 44.235 | 32355 | 83 | 0 | 67.801 | 13.462 |
| Qwen | v3.0 | 40,354 | 20,321 | 50.357 | — | — | — | 31.639 | 15.561 |

Aged attempts include retries. The counters cover waiters aged at least 80 s and do not isolate the 160 s head. The lifetime redeemed fraction and the decayed estimate use different windows. `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/joint_v3.py:464-501` `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/scheduler.py:1839-1852`

Gemma recorded 0 Banker drains and 0 P4 lower-bound approximations. Against v3.5, HBM hits changed by -1,617,744 tokens, Host hits by +1,200,192, H2D by +167,087 slots, D2H by -57,763 slots and prefill work by +417,552 tokens. `v36_dual_tools/mix.log:1-10` `v36_dual_tools/comparison.csv:2-44`

Gemma policy snapshots in table order · `gemma3-40x20-cellB-v3-clean_joint-04/v3-terminal-policy.json:1-21103` `gemma3-40x20-cellB-v3-clean_joint-03/v3-terminal-policy.json:1-21104` `gemma3-40x20-cellB-v3-clean_joint-02/v3-terminal-policy.json:1-21103` `gemma3-40x20-cellB-v3-clean_joint-01/v3-terminal-policy.json:1-21098`

Qwen recorded 0 Banker drains and 3,424 P4 lower-bound approximations. Against v3.5, HBM hits changed by -1,273,216 tokens, Host hits by -3,462,144, H2D by +2,282 slots, D2H by +41,257 slots and prefill work by +4,735,360 tokens. `v36_dual_tools/mix.log:1-10` `v36_dual_tools/comparison.csv:45-90`

Qwen policy snapshots in table order · `qwen38-64x32-v3-clean_joint-04/v3-terminal-policy.json:1-32338` `qwen38-64x32-v3-clean_joint-03/v3-terminal-policy.json:1-32338` `qwen38-64x32-v3-clean_joint-02/v3-terminal-policy.json:1-32337` `qwen38-64x32-v3-clean_joint-01/v3-terminal-policy.json:1-32333`

## Where prefill work occurred

Each response contributes input tokens minus cached tokens. For elapsed tool gaps, the interval runs from the previous response to the next send with the same opaque program key. First sends have their own column. The middle interval includes 20 s and excludes 180 s. A large partial hit has cached tokens and more than 4,096 uncached tokens. It overlaps the gap columns. The CSV also gives counts and the decimal threshold of 4,000. `v36_dual_tools/gaps.py:1-77`

### Gemma

| Run | First | <20 s | 20–180 s | ≥180 s | Partial >4096 | Cold | Warm-up | Total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v3.6 | 3,155,027 | 4,748,674 | 1,875,465 | 745,698 | 559,215 | 9,032,687 | 2 | 10,524,866 |
| v3.5 | 3,161,699 | 4,632,610 | 1,809,161 | 503,842 | 528,304 | 8,642,844 | 2 | 10,107,314 |
| v3.4 | 3,163,939 | 4,739,874 | 1,898,633 | 438,818 | 530,544 | 8,771,820 | 2 | 10,241,266 |
| v3.0 | 3,274,979 | 4,535,858 | 1,879,945 | 438,818 | 562,618 | 8,633,028 | 2 | 10,129,602 |
| v2.13 | 3,163,059 | 5,176,562 | 1,969,097 | 438,818 | 544,260 | 9,269,891 | 2 | 10,747,538 |
| MORI 11 | 3,362,659 | 8,262,466 | 2,697,673 | 1,719,714 | 1,573,789 | 13,411,742 | 2 | 16,042,514 |

| By frozen source gap | <20 s | 20–180 s | ≥180 s |
| --- | --- | --- | --- |
| v3.6 | 7,406,997 | 2,371,964 | 745,903 |
| v3.5 | 7,297,605 | 2,305,660 | 504,047 |
| v3.4 | 7,407,109 | 2,395,132 | 439,023 |
| v3.0 | 7,212,533 | 2,478,044 | 439,023 |
| v2.13 | 7,842,533 | 2,465,948 | 439,055 |
| MORI 11 | 11,123,205 | 3,194,524 | 1,724,783 |

| v3.6 gap (s) | Requests | Cold tokens | Partial >4096 | Partial ≤4096 | Work tokens | Δ vs v3.5 |
| --- | --- | --- | --- | --- | --- | --- |
| first | 92 | 3,149,558 | 0 | 5,469 | 3,155,027 | -6,672 |
| <20 | 1,190 | 3,329,838 | 547,038 | 871,798 | 4,748,674 | +116,064 |
| 20-180 | 88 | 1,824,424 | 12,177 | 38,864 | 1,875,465 | +66,304 |
| >=180 | 32 | 728,867 | 0 | 16,831 | 745,698 | +241,856 |
| all | 1,402 | 9,032,687 | 559,215 | 932,962 | 10,524,864 | +417,552 |

`v36_dual_tools/comparison-gaps.csv:2-61` `v36_dual_tools/comparison-requests.csv:2-8413` `gemma3-40x20-cellB-v3-clean_joint-04/probe.json:1-25`

### Qwen

| Run | First | <20 s | 20–180 s | ≥180 s | Partial >4096 | Cold | Warm-up | Total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v3.6 | 4,467,000 | 8,127,832 | 3,562,297 | 2,396,228 | 2,643,277 | 13,738,090 | 2 | 18,553,359 |
| v3.5 | 4,220,824 | 6,352,856 | 1,713,625 | 1,530,692 | 2,030,131 | 9,605,799 | 2 | 13,817,999 |
| v3.4 | 4,221,608 | 7,719,368 | 2,964,889 | 1,663,972 | 2,736,663 | 11,632,259 | 2 | 16,569,839 |
| v3.0 | 4,258,456 | 5,859,720 | 1,530,169 | 1,360,564 | 2,009,856 | 8,818,281 | 2 | 13,008,911 |
| v2.13 | 4,548,536 | 6,936,152 | 2,244,393 | 830,580 | 1,408,628 | 11,020,017 | 2 | 14,559,663 |
| MORI 11 | 5,000,904 | 6,864,808 | 3,099,737 | 2,381,332 | 1,290,639 | 13,994,680 | 2 | 17,346,783 |

| By frozen source gap | <20 s | 20–180 s | ≥180 s |
| --- | --- | --- | --- |
| v3.6 | 12,046,921 | 4,064,883 | 2,441,553 |
| v3.5 | 10,205,305 | 2,036,675 | 1,576,017 |
| v3.4 | 11,675,305 | 3,185,235 | 1,709,297 |
| v3.0 | 9,785,081 | 1,817,939 | 1,405,889 |
| v2.13 | 10,836,425 | 2,784,611 | 938,625 |
| MORI 11 | 11,320,153 | 3,599,971 | 2,426,657 |

| v3.6 gap (s) | Requests | Cold tokens | Partial >4096 | Partial ≤4096 | Work tokens | Δ vs v3.5 |
| --- | --- | --- | --- | --- | --- | --- |
| first | 137 | 4,443,192 | 16,282 | 7,526 | 4,467,000 | +246,176 |
| <20 | 1,817 | 3,980,445 | 2,102,199 | 2,045,188 | 8,127,832 | +1,774,976 |
| 20-180 | 146 | 3,066,531 | 400,057 | 95,709 | 3,562,297 | +1,848,672 |
| >=180 | 51 | 2,247,922 | 124,739 | 23,567 | 2,396,228 | +865,536 |
| all | 2,151 | 13,738,090 | 2,643,277 | 2,171,990 | 18,553,357 | +4,735,360 |

`v36_dual_tools/comparison-gaps.csv:62-121` `v36_dual_tools/comparison-requests.csv:8414-21319` `qwen38-64x32-v3-clean_joint-04/probe.json:1-1`

Frozen source gaps come from the replay trace by exact source key, including initial zero gaps. Elapsed gaps can change between runs. The engine total adds two warm-up tokens to the sum of response work. They are excluded from the gap bins. [Per-request joins](v36_dual_tools/comparison-requests.csv) · [Gap and partial-hit counts](v36_dual_tools/comparison-gaps.csv) · `v36_dual_tools/gaps.log:1-12` `/data/zx/agent-kvc/results/mori-figure5-l20x-20261120/concurrency-20/agentx-short64-20261122/replay-ir/requests.jsonl:1-2151`

## Probe and release evidence

| Probe | Checks | Parity | IDs per output | Host hits | H2D blocks | H2D GB/s | D2H GB/s | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Gemma | 36/36 | PASS | 32 | 1,248 per arm | 398 | 26.731682 | 53.807808 | `probe-v3-gemma3-04.final-gate.log:1-9` |
| Qwen | 50/50 | PASS | 16 | 12,544 per branch | 38 | 30.003182 | 47.728365 | `probe-v3-qwen38-04.final-gate.log:1-10` |

Gemma compared cold, HBM and restored tokens across vanilla and CleanJoint. Qwen verified distinct salted continuations, both Host restores and a separate HBM repeat. The DMA check requires non-default bandwidth in both directions, positive completed transfer counts and bounded excess. `probe-v3-gemma3-04/comparison.json:1-9` `probe-v3-qwen38-04/generation-host.json:1-185` `probe-v3-qwen38-04/hbm-diagnostic.json:1-167` `v36_dual_tools/checks.py:1-103`

| Model | Phase | GPU | Owned polls | Foreign PIDs | Live sessions | Release SM | Reservation | Receipt |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Gemma | probe | 4 | 21 | 0 | 0 | 0% | Retired | `probe-v3-gemma3-04.completion.json:1-110` |
| Gemma | replay | 4 | 550 | 0 | 0 | 0% | Retired | `gemma3-40x20-cellB-v3-clean_joint-04.completion.json:1-105` |
| Qwen | probe | 7 | 92 | 0 | 0 | 0% | Retired | `probe-v3-qwen38-04.completion.json:1-97` |
| Qwen | replay | 7 | 1185 | 0 | 0 | 0% | Retired | `qwen38-64x32-v3-clean_joint-04.completion.json:1-105` |

**Gemma** passed 11/11 integrity checks and 15/15 v3 checks. `gemma3-40x20-cellB-v3-clean_joint-04.audit-metrics.json:1-6193` `gemma3-40x20-cellB-v3-clean_joint-04.exit-observations.jsonl:1-3` `gemma3-40x20-cellB-v3-clean_joint-04.release-gpu-status.log:1-138`

**Qwen** passed 13/13 integrity checks and 15/15 v3 checks. `qwen38-64x32-v3-clean_joint-04.audit-metrics.json:1-6219` `qwen38-64x32-v3-clean_joint-04.exit-observations.jsonl:1-7` `qwen38-64x32-v3-clean_joint-04.release-gpu-status.log:1-134`

| Model | Phase | Server exit SM % | Scheduler exit SM % | Server exit to idle ms | Follow-up SM % | Evidence |
| --- | --- | --- | --- | --- | --- | --- |
| Gemma | probe | 0 | 0 | 0 | 0 | `probe-v3-gemma3-04.post-release-gpu.log:1-2` |
| Gemma | replay | 0 | 0 | 0 | 0 | `gemma3-40x20-cellB-v3-clean_joint-04.post-release-gpu.log:1-2` |
| Qwen | probe | 100 | 100 | 286 | 0 | `probe-v3-qwen38-04.post-release-gpu.log:1-2` |
| Qwen | replay | 100 | 100 | 492 | 0 | `qwen38-64x32-v3-clean_joint-04.post-release-gpu.log:1-2` |

The guard recorded physical GPU UUIDs, child PIDs, scheduler reservations and the first idle reading after each engine exited. The immediate NVML utilization reading can retain activity from the prior sample. The release check also required an empty compute and graphics PID list, a 0% SM follow-up and retirement of the reservation. Both probe releases preceded the replays. `v36_dual_tools/verified.log:1-9` `v36_dual_tools/geometry.log:1-14` `v36_dual_tools/final-status.log:1-5`

Each client and engine exited with status 0. Both observers ended on SIGINT (−2), accepted by the integrity check. The engine and client logs had no fatal matches. `v36_dual_tools/audit.log:9-13` `v36_dual_tools/audit.log:24-30` `v36_dual_tools/audit.py:180-193`

## CPU validation and implementation

The two requested pytest modules passed all 247 tests with 14 PyTorch deprecation warnings. Ruff lint and formatting passed for all three changed files, as did git diff --check. The five frozen files matched the SHA-256 digests of revision 5589521. hiradix.py, offload.py and delta_first were unchanged. `/data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/v3.6_cpu_check/checks.log:1-60` `/data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/v3.6_cpu_check/scope.log:1-6` `/data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/v3.6_cpu_check/frozen.base:1-5`

| Model | Version | Done | Preemptions | Safety | Oracle | HBM % | JCT s | Makespan s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gemma | v3.6 | 1402 | 0 | 0 | 0 | 63.697 | 991.902 | 2,635.824 |
| gemma | v3.5 | 1402 | 0 | 0 | 0 | 67.012 | 994.874 | 2,691.786 |
| gemma | v3.4 | 1402 | 0 | 0 | 0 | 57.034 | 983.456 | 2,634.510 |
| gemma | v2.13 | 1402 | 0 | — | — | 78.342 | 1,055.438 | 2,644.895 |
| qwen | v3.6 | 2151 | 0 | 0 | 0 | 59.422 | 2,335.583 | 5,781.509 |
| qwen | v3.5 | 2151 | 0 | 0 | 0 | 69.923 | 2,010.985 | 5,248.677 |
| qwen | v3.4 | 2151 | 0 | 0 | 0 | 61.300 | 1,978.493 | 5,139.817 |
| qwen | v2.13 | 2151 | 1 | — | — | 72.852 | 2,182.676 | 5,524.446 |

The native CPU plant uses simulated service times, a guarded output cap, opaque program keys and the inherited 48 MiB Qwen fixture. The CPU comparison preserves this setup across runs. No CPU estimate enters the GPU gates. `/data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/bench_and_replay_v3.py:23-23` `/data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/v3.6_cpu_check/native.py:1-42` `/data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/v3.6_cpu_check/overlap.log:1-24` `/data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/v3.6_cpu_check/comparison.csv:1-9` `/data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/v3.6_cpu_check/gemma-v3-overlap-native.json:1-78` `/data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/v3.6_cpu_check/qwen-v3-overlap-native.json:1-78`

G1 grants the oldest cold head at 160 s the P3 transfer price plus 1.5 times the first-demotion cost, limited by wait divided by width. The 80 s head retains its raw H2D cap until 160 s. Ordinary requests retain half the raw cap. The credit still has to clear a real quote after the Banker check. The focused test protects the live unbacked P4 fixture. `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/joint_v3.py:505-533` `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/scheduler.py:1674-1686` `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/scheduler.py:1736-1801` `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/tests/agentcache/mori/test_clean_joint_stage_b_v3.py:598-645`

G2 subtracts the observed poll window and raw H2D time from restore wall time. The per-slot estimate stays between zero and raw H2D. The restore callback still accepts elapsed steps. `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/joint_v3.py:310-336` `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/agentinfer/agentcache/mori/offload.py:731-757` `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2/tests/agentcache/mori/test_clean_joint_stage_b_v3.py:1249-1322`

The native CPU results and the hardware replays both showed an increase in Qwen makespan over v3.5. Gemma CPU makespan improved while the hardware replay took longer. The measured L20X timings determine the gate scores. `/data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/v3.6_cpu_check/comparison.csv:1-9` `v36_dual_tools/comparison.csv:7-8` `v36_dual_tools/comparison.csv:50-51`

## Commands and archive

The commands below document completed runs. Choose fresh attempt names and destinations for any repetition. `/data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/v3.6_cpu_check/env.sh:1-8` `/data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/v3.6_cpu_check/checks.sh:1-14` `/data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/v3.6_cpu_check/overlap.sh:1-15` `v36_dual_tools/launch.sh:1-21` `v36_dual_tools/launch.py:59-81`

```bash
cd /data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2
bash /data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/v3.6_cpu_check/checks.sh
bash /data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/v3.6_cpu_check/overlap.sh
/data/zx-envs/agentinfer-vllm-0.31.0/bin/python -B /data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/v3.6_cpu_check/summarize.py
```

**Gemma probe** · `probe-v3-gemma3-04.launch.log:1-5` `probe-v3-gemma3-04.preflight.log:1-8` `probe-v3-gemma3-04.submit-status.log:1-29` `probe-v3-gemma3-04.reservation.jsonl:1-10`

```bash
# TZ=Asia/Shanghai date 2026-12-19T12:16:39.340222066+08:00 CST physical_gpu=4 allowed=True
/usr/bin/gpu status
TZ=Asia/Shanghai date
/usr/bin/gpu run -G 4 -t 20m -n CleanJoint-v3.6-gemma3-probe -w 60s -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe_gemma3_v3.py 04
```

**Qwen probe** · `probe-v3-qwen38-04.launch.log:1-5` `probe-v3-qwen38-04.preflight.log:1-8` `probe-v3-qwen38-04.submit-status.log:1-29` `probe-v3-qwen38-04.reservation.jsonl:1-20`

```bash
# TZ=Asia/Shanghai date 2026-12-19T12:16:39.330215240+08:00 CST physical_gpu=7 allowed=True
/usr/bin/gpu status
TZ=Asia/Shanghai date
/usr/bin/gpu run -G 7 -t 20m -n CleanJoint-v3.6-qwen38-probe -w 60s -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe_qwen38_v3.py 04
```

**Gemma replay** · `gemma3-40x20-cellB-v3-clean_joint-04.launch.log:1-5` `gemma3-40x20-cellB-v3-clean_joint-04.preflight.log:1-8` `gemma3-40x20-cellB-v3-clean_joint-04.submit-status.log:1-29` `gemma3-40x20-cellB-v3-clean_joint-04.reservation.jsonl:1-96`

```bash
# TZ=Asia/Shanghai date 2026-12-19T12:25:58.541606299+08:00 CST physical_gpu=4 allowed=True
/usr/bin/gpu status
TZ=Asia/Shanghai date
/usr/bin/gpu run -G 4 -t 2h -n CleanJoint-v3.6-gemma3-replay -w 60s -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/run_stage_b_v3.py gemma3-40x20-cellB clean_joint 04
```

**Qwen replay** · `qwen38-64x32-v3-clean_joint-04.launch.log:1-5` `qwen38-64x32-v3-clean_joint-04.preflight.log:1-8` `qwen38-64x32-v3-clean_joint-04.submit-status.log:1-29` `qwen38-64x32-v3-clean_joint-04.reservation.jsonl:1-202`

```bash
# TZ=Asia/Shanghai date 2026-12-19T12:25:58.551998105+08:00 CST physical_gpu=7 allowed=True
/usr/bin/gpu status
TZ=Asia/Shanghai date
/usr/bin/gpu run -G 7 -t 3h -n CleanJoint-v3.6-qwen38-replay -w 60s -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/run_stage_b_v3.py qwen38-64x32 clean_joint 04
```

The audit recomputes metrics from raw events, physical samples and engine counters. The scripts and manifests preserve the launch inputs and final analysis. [Round 4 tools](v36_dual_tools/) · `v36_dual_tools/closeout.sh:1-33` `v36_dual_tools/verified-script-hashes.log:1-18` `v36_dual_tools/check_flags.log:1-5` `v36_dual_tools/validate_baseline.log:1-18`

```bash
cd /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/v36_dual_tools
export PYTHONDONTWRITEBYTECODE=1
py=/data/zx-envs/agentinfer-vllm-0.31.0/bin/python
"$py" -B audit.py
"$py" -B verify.py
bash closeout.sh
"$py" -B tail_detail.py
"$py" -B outliers.py
"$py" -B report.py
"$py" -B verify_report.py
```

SHA-256 matched all 3,892 pre-existing Stage B artifacts including Attempts 01–03, tools and reports. `v36_dual_tools/all-history.check:1-3892`

SHA-256 matched all 1,778 existing CPU artifacts. `/data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/v3.6_cpu_check/cpu-history.check:1-1778`

SHA-256 matched all 49 MORI 11 inputs and the frozen source trace. `v36_dual_tools/reference.check:1-49`

Final git state, implementation hashes and scheduler status · `v36_dual_tools/final-state.log:1-61`
