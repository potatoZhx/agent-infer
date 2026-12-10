# Phase B0 empirical report

**State · RUNNING**

Scope covers D1, D2, D4, D5 and D6 on NVIDIA L20X. The GPU broker reserves one physical GPU. The native arms invoke the stock vLLM 0.31.0 executable and its asynchronous scheduler and CUDA worker with local read-only observation. Evidence `evidence/wheel-preflight.log:1-12`, `run_b0_suite.py:1-612`, `b0_native.py:1-394`.

## Reproduction

```bash
gpu run --gpu-ids 5 --idle-timeout 0 --note phase-b0-native-a02 -- /usr/local/bin/python -B run_b0_suite.py --gpu 5 --attempt a02 --scope all
```

Broker, CPU tests, and input verification `evidence/a02.broker.log:1-1`, `evidence/a02-pytest.log:1-2`, `evidence/preflight.json:1-7`, `evidence/replay-import.log:1-5`, `evidence/source-sha256.txt:1-6`, `run-a02/manifest.json:1-35`.

Run monitoring and cleanup evidence `evidence/a02-monitor.log:1-103`.

## Attempt ledger

| Attempt | Physical GPU | State | Evidence |
| --- | --- | --- | --- |
| a01 | 4 | Stopped when an 8-second telemetry poll expired during Gemma restore startup | `run-a01/status.json:1-7`, `run-a01/d5-gemma-restore/engine.log:1-48` |
| a02 queue request | 4 | Canceled before allocation when GPU 5 became available | `evidence/a02-gpu4-queue.command:1-1`, `evidence/a02-gpu4-queue.broker.log:1-25`, `evidence/a02-monitor.log:1-36` |
| a02 execution | 5 | Running full scope | `run-a02/manifest.json:1-35`, `evidence/a02.broker.log:1-1` |

GPU 5 remeasured DMA and Gemma roofline. A separate CPU seed check verified 27 byte-identical a01 receipts. Evidence `evidence/a02-seed-preflight.log:1-4`, `run-a02/d1-dma/device.json:1-8`.

The Gemma N=32 HBM replay and diagnostics completed. The paired eager arm is in progress. Evidence `run-a02/d2-gemma-full-n32-hbm/status.json:1-3`, `run-a02/d2-gemma-full-n32-hbm/agentbench-summary.json:1-48`, `run-a02/d1-d2-gates.json:1-47`.

## Go / Pivot gates

| Gate | Verdict | Evidence and decision rule |
| --- | --- | --- |
| D1 holder + entry | PENDING | Pivot if every pressure cell has <10% blocked ready time. `run-a02/d1-d2-gates.json:1-47` |
| D2 native cliff + orphan | GO | Pivot below 3% of forward GPU-s above the sampled full-HBM crossover. `run-a02/d1-d2-gates.json:1-47` |
| D4 protection waste | GO for release sensitivity | Masked minus explicit classified byte-seconds across measured cell/tier pairs = 41,944,322,733,283. The protocol gives no numeric kill threshold. Each diagnostic receipt lists its four causes. |
| D2 B3 split restore | UNDETERMINED | Largest missed split-restore cost share = 0.00%. Threshold ≥5% of forward GPU-s. |
| D5 deterministic restore | GO | 2/2 completed model probes. Greedy tokens must match and native DRAM load blocks and external-hit tokens must be positive. Logprob deltas are reported per branch. `run-a02/d5-gemma-restore/restore-result.json:1-16`, `run-a02/d5-qwen38-restore/restore-result.json:1-30` |
| D6 closure oracle | UNDETERMINED | Pivot below 5% at half peak. A 10% headroom requires at least 15% zombie + orphan for strong GO. run-a02/d6-verdicts.json (pending) |

Gate definitions `../knowledge_base/04_phase_b0_experiment_protocol_and_gates.md:33-61` and `../stage_b_converged_design.md:168-185`.

## AgentBench

| Cell | Roots | Requests | Makespan s | Mean JCT s | TTFT p50 / p95 / p99 s | Input tokens | Output tokens | Cached tokens | Sampled peak MiB | Preemptions | Receipt |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| d2-gemma-full-n32-hbm | 64 | 2151 | 8,785.911 | 3,748.225 | 38.935 / 59.189 / 64.582 | 158974813 | 922280 | 17709040 | 131,733 | 0 | `run-a02/d2-gemma-full-n32-hbm/agentbench-summary.json:1-48` |

## D1 geometry and calibration

| Model calibration | Slots | Groups | MiB/slot | Pool GiB | Hash stride | Reference cold / active / parked slots at 32,144 tokens | Geometry |
| --- | --- | --- | --- | --- | --- | --- | --- |
| d1-gemma-roofline | 106129 | 6 | 1.000 | 103.642 | 16 | 7454/2334/2329 | `run-a02/d1-gemma-roofline/geometry.json:1-223` |
| d1-qwen38-roofline | 1473 | 4 | 49.000 | 70.485 | 16 | 44/50/44 | `run-a02/d1-qwen38-roofline/geometry.json:1-219` |

DMA gemma

| Direction | KiB/copy | Copies | Median ms | GB/s |
| --- | --- | --- | --- | --- |
| H2D | 128 | 1 | 0.016 | 8.159 |
| H2D | 128 | 8 | 0.070 | 14.881 |
| H2D | 128 | 32 | 0.256 | 16.365 |
| D2H | 128 | 1 | 0.016 | 8.300 |
| D2H | 128 | 8 | 0.068 | 15.420 |
| D2H | 128 | 32 | 0.248 | 16.940 |

`run-a02/d1-dma/dma.json:1-614`

DMA qwen38

| Direction | KiB/copy | Copies | Median ms | GB/s |
| --- | --- | --- | --- | --- |
| H2D | 3072 | 1 | 0.068 | 46.055 |
| H2D | 3072 | 8 | 0.489 | 51.450 |
| H2D | 3072 | 32 | 1.931 | 52.136 |
| D2H | 3072 | 1 | 0.068 | 46.217 |
| D2H | 3072 | 8 | 0.489 | 51.514 |
| D2H | 3072 | 32 | 1.948 | 51.675 |

`run-a02/d1-dma/dma.json:1-614`

### d1-gemma-roofline

| Mix | Width | Prefill tokens bucket | Decode context bucket | Steps | CUDA forward p50 / p99 ms | Pipeline p50 ms |
| --- | --- | --- | --- | --- | --- | --- |
| decode | 1 | 0 | 2048 | 8 | 12.353 / 47.324 | 16.894 |
| decode | 1 | 0 | 4096 | 43 | 8.046 / 47.233 | 16.958 |
| decode | 1 | 0 | 8192 | 1 | 8.043 / 8.043 | 294.102 |
| decode | 1 | 0 | 10240 | 41 | 8.140 / 184.169 | 17.109 |
| decode | 1 | 0 | 32768 | 23 | 8.550 / 345.652 | 17.851 |
| decode | 1 | 0 | 34816 | 23 | 8.592 / 353.043 | 17.869 |
| decode | 2 | 0 | 10240 | 3 | 9.829 / 9.833 | 17.037 |
| decode | 3 | 0 | 4096 | 1 | 8.287 / 8.287 | 17.321 |
| decode | 3 | 0 | 10240 | 4 | 9.279 / 9.884 | 17.451 |
| decode | 4 | 0 | 4096 | 35 | 8.296 / 9.422 | 17.361 |
| decode | 4 | 0 | 10240 | 33 | 8.687 / 10.351 | 18.114 |
| decode | 5 | 0 | 4096 | 4 | 94.076 / 219.583 | 18.190 |
| decode | 5 | 0 | 8192 | 4 | 308.544 / 321.252 | 20.803 |
| decode | 5 | 0 | 10240 | 2 | 10.209 / 10.902 | 19.013 |
| decode | 6 | 0 | 10240 | 2 | 10.233 / 10.958 | 20.235 |
| decode | 7 | 0 | 4096 | 2 | 9.231 / 9.694 | 18.642 |
| decode | 7 | 0 | 10240 | 3 | 9.498 / 10.960 | 19.711 |
| decode | 8 | 0 | 4096 | 32 | 8.761 / 9.982 | 18.144 |
| decode | 8 | 0 | 10240 | 28 | 9.495 / 11.998 | 19.507 |
| decode | 9 | 0 | 4096 | 4 | 186.873 / 298.854 | 20.306 |
| decode | 9 | 0 | 8192 | 4 | 312.662 / 321.908 | 23.895 |
| decode | 9 | 0 | 10240 | 1 | 11.068 / 11.068 | 22.028 |
| decode | 10 | 0 | 10240 | 1 | 11.130 / 11.130 | 22.054 |
| decode | 11 | 0 | 4096 | 1 | 9.723 / 9.723 | 19.943 |
| decode | 11 | 0 | 10240 | 1 | 10.983 / 10.983 | 22.105 |
| decode | 12 | 0 | 10240 | 1 | 10.996 / 10.996 | 22.163 |
| decode | 13 | 0 | 10240 | 1 | 11.146 / 11.146 | 22.118 |
| decode | 14 | 0 | 4096 | 1 | 9.715 / 9.715 | 20.193 |
| decode | 14 | 0 | 10240 | 1 | 11.140 / 11.140 | 22.544 |
| decode | 15 | 0 | 4096 | 1 | 187.731 / 187.731 | 39.598 |
| decode | 15 | 0 | 10240 | 2 | 11.154 / 11.156 | 22.231 |
| decode | 16 | 0 | 4096 | 33 | 9.717 / 316.005 | 19.920 |
| decode | 16 | 0 | 10240 | 23 | 11.185 / 317.361 | 22.693 |
| mixed | 2 | 8192 | 8192 | 3 | 8.275 / 8.746 | 586.039 |
| mixed | 3 | 8192 | 10240 | 3 | 8.284 / 8.989 | 619.100 |
| mixed | 4 | 6144 | 2048 | 1 | 8.135 / 8.135 | 293.844 |
| mixed | 4 | 8192 | 10240 | 3 | 8.194 / 8.299 | 632.286 |
| mixed | 5 | 3072 | 4096 | 1 | 8.127 / 8.127 | 318.276 |
| mixed | 5 | 4096 | 10240 | 1 | 304.611 / 304.611 | 435.086 |
| mixed | 5 | 8192 | 2048 | 1 | 8.478 / 8.478 | 349.836 |
| mixed | 5 | 8192 | 10240 | 2 | 314.374 / 320.043 | 622.515 |
| mixed | 6 | 8192 | 2048 | 1 | 8.490 / 8.490 | 417.604 |
| mixed | 6 | 8192 | 10240 | 2 | 305.185 / 306.324 | 617.893 |
| mixed | 7 | 8192 | 10240 | 2 | 318.930 / 320.514 | 628.909 |
| mixed | 8 | 8192 | 10240 | 1 | 319.429 / 319.429 | 629.597 |
| mixed | 9 | 2048 | 4096 | 1 | 8.132 / 8.132 | 346.237 |
| mixed | 9 | 4096 | 10240 | 1 | 308.210 / 308.210 | 425.241 |
| mixed | 9 | 8192 | 4096 | 1 | 8.265 / 8.265 | 613.321 |
| mixed | 9 | 8192 | 10240 | 1 | 318.532 / 318.532 | 617.101 |
| mixed | 10 | 8192 | 4096 | 1 | 8.149 / 8.149 | 589.324 |
| mixed | 10 | 8192 | 8192 | 1 | 307.184 / 307.184 | 611.776 |
| mixed | 11 | 8192 | 8192 | 1 | 314.946 / 314.946 | 626.381 |
| mixed | 12 | 8192 | 8192 | 1 | 316.461 / 316.461 | 626.444 |
| mixed | 13 | 8192 | 8192 | 1 | 304.774 / 304.774 | 619.238 |
| mixed | 13 | 8192 | 10240 | 1 | 310.894 / 310.894 | 627.949 |
| mixed | 14 | 8192 | 4096 | 1 | 8.143 / 8.143 | 633.603 |
| mixed | 14 | 8192 | 10240 | 1 | 319.395 / 319.395 | 630.006 |
| mixed | 15 | 8192 | 10240 | 1 | 311.022 / 311.022 | 622.095 |
| mixed | 16 | 2048 | 4096 | 1 | 11.475 / 11.475 | 86.613 |
| mixed | 16 | 4096 | 10240 | 1 | 319.779 / 319.779 | 447.698 |
| mixed | 16 | 6144 | 4096 | 1 | 147.875 / 147.875 | 507.667 |
| mixed | 16 | 8192 | 10240 | 1 | 312.262 / 312.262 | 646.923 |
| prefill | 1 | 1024 | 0 | 2 | 2,007.020 / 3,678.976 | 463.268 |
| prefill | 1 | 2048 | 0 | 3 | 8.480 / 8.519 | 76.837 |
| prefill | 1 | 4096 | 0 | 1 | 8.675 / 8.675 | 119.202 |
| prefill | 1 | 8192 | 0 | 12 | 8.156 / 8.732 | 458.708 |
| prefill | 2 | 4096 | 0 | 1 | 8.672 / 8.672 | 148.693 |

`run-a02/d1-gemma-roofline/engine.command:1-1`, `run-a02/d1-gemma-roofline/native-events.jsonl:1-1076`, `run-a02/d1-gemma-roofline/gpu-steps.jsonl:1-451`, `run-a02/d1-gemma-roofline/probe-events.jsonl:1-138`, `run-a02/d1-gemma-roofline/live-lcp.json:1-7`

### d1-qwen38-roofline

| Mix | Width | Prefill tokens bucket | Decode context bucket | Steps | CUDA forward p50 / p99 ms | Pipeline p50 ms |
| --- | --- | --- | --- | --- | --- | --- |
| decode | 1 | 0 | 2048 | 8 | 22.273 / 370.803 | 30.159 |
| decode | 1 | 0 | 4096 | 43 | 14.541 / 102.517 | 30.240 |
| decode | 1 | 0 | 8192 | 1 | 14.525 / 14.525 | 18.690 |
| decode | 1 | 0 | 10240 | 41 | 14.628 / 412.764 | 30.421 |
| decode | 1 | 0 | 32768 | 23 | 15.049 / 756.919 | 31.268 |
| decode | 1 | 0 | 34816 | 23 | 15.060 / 617.899 | 31.243 |
| decode | 2 | 0 | 10240 | 4 | 15.714 / 16.054 | 30.891 |
| decode | 3 | 0 | 4096 | 2 | 15.357 / 15.713 | 31.142 |
| decode | 3 | 0 | 10240 | 3 | 16.038 / 16.733 | 31.439 |
| decode | 4 | 0 | 4096 | 34 | 14.999 / 23.653 | 31.037 |
| decode | 4 | 0 | 10240 | 33 | 15.388 / 19.993 | 31.792 |
| decode | 5 | 0 | 4096 | 5 | 135.067 / 580.148 | 37.564 |
| decode | 5 | 0 | 8192 | 4 | 461.843 / 648.259 | 37.772 |
| decode | 5 | 0 | 10240 | 2 | 16.481 / 16.484 | 32.645 |
| decode | 6 | 0 | 10240 | 3 | 16.474 / 17.371 | 33.545 |
| decode | 7 | 0 | 4096 | 1 | 15.718 / 15.718 | 32.237 |
| decode | 7 | 0 | 10240 | 3 | 17.110 / 17.247 | 34.078 |
| decode | 8 | 0 | 4096 | 32 | 15.717 / 20.897 | 32.333 |
| decode | 8 | 0 | 10240 | 28 | 16.483 / 21.556 | 33.845 |
| decode | 9 | 0 | 4096 | 5 | 191.294 / 616.229 | 33.071 |
| decode | 9 | 0 | 8192 | 4 | 585.801 / 621.862 | 40.462 |
| decode | 9 | 0 | 10240 | 1 | 18.259 / 18.259 | 35.066 |
| decode | 10 | 0 | 10240 | 1 | 18.364 / 18.364 | 34.889 |
| decode | 11 | 0 | 4096 | 1 | 16.726 / 16.726 | 33.546 |
| decode | 11 | 0 | 10240 | 1 | 18.365 / 18.365 | 36.010 |
| decode | 12 | 0 | 10240 | 1 | 18.061 / 18.061 | 36.957 |
| decode | 13 | 0 | 10240 | 1 | 18.199 / 18.199 | 37.440 |
| decode | 14 | 0 | 10240 | 2 | 18.201 / 18.205 | 37.002 |
| decode | 15 | 0 | 4096 | 2 | 311.638 / 600.653 | 70.176 |
| decode | 15 | 0 | 10240 | 1 | 18.212 / 18.212 | 36.959 |
| decode | 16 | 0 | 4096 | 32 | 16.718 / 645.264 | 34.147 |
| decode | 16 | 0 | 10240 | 22 | 18.202 / 622.835 | 37.089 |
| mixed | 3 | 8192 | 8192 | 3 | 14.984 / 15.575 | 1,383.477 |
| mixed | 4 | 8192 | 10240 | 3 | 14.870 / 14.874 | 1,309.320 |
| mixed | 5 | 2048 | 10240 | 1 | 698.756 / 698.756 | 262.694 |
| mixed | 5 | 3072 | 2048 | 1 | 14.618 / 14.618 | 589.809 |
| mixed | 5 | 4096 | 10240 | 1 | 643.108 / 643.108 | 715.492 |
| mixed | 5 | 8192 | 10240 | 2 | 655.911 / 660.244 | 1,259.034 |
| mixed | 6 | 8192 | 10240 | 2 | 700.897 / 702.226 | 1,246.830 |
| mixed | 7 | 8192 | 10240 | 2 | 618.969 / 620.143 | 1,239.789 |
| mixed | 8 | 8192 | 10240 | 1 | 650.208 / 650.208 | 1,205.670 |
| mixed | 9 | 1024 | 4096 | 1 | 133.316 / 133.316 | 191.348 |
| mixed | 9 | 2048 | 10240 | 1 | 617.111 / 617.111 | 410.583 |
| mixed | 9 | 3072 | 4096 | 1 | 14.614 / 14.614 | 633.012 |
| mixed | 9 | 7168 | 10240 | 1 | 628.579 / 628.579 | 942.313 |
| mixed | 9 | 8192 | 2048 | 2 | 14.892 / 14.894 | 1,201.675 |
| mixed | 9 | 8192 | 10240 | 1 | 653.295 / 653.295 | 1,266.489 |
| mixed | 10 | 8192 | 8192 | 1 | 617.447 / 617.447 | 1,283.285 |
| mixed | 10 | 8192 | 10240 | 1 | 629.440 / 629.440 | 1,309.772 |
| mixed | 11 | 8192 | 8192 | 1 | 624.160 / 624.160 | 1,265.015 |
| mixed | 12 | 8192 | 8192 | 1 | 622.275 / 622.275 | 1,282.062 |
| mixed | 13 | 8192 | 4096 | 1 | 14.622 / 14.622 | 1,298.966 |
| mixed | 13 | 8192 | 8192 | 1 | 676.337 / 676.337 | 1,261.414 |
| mixed | 13 | 8192 | 10240 | 1 | 630.365 / 630.365 | 1,242.104 |
| mixed | 14 | 8192 | 10240 | 1 | 626.176 / 626.176 | 1,242.768 |
| mixed | 15 | 8192 | 10240 | 1 | 657.376 / 657.376 | 1,243.236 |
| mixed | 16 | 1024 | 4096 | 1 | 30.063 / 30.063 | 140.462 |
| mixed | 16 | 1024 | 10240 | 1 | 621.138 / 621.138 | 284.768 |
| mixed | 16 | 2048 | 4096 | 2 | 386.479 / 592.571 | 359.940 |
| mixed | 16 | 5120 | 10240 | 1 | 620.954 / 620.954 | 808.677 |
| mixed | 16 | 8192 | 4096 | 1 | 130.721 / 130.721 | 1,044.111 |
| mixed | 16 | 8192 | 10240 | 1 | 622.849 / 622.849 | 1,162.539 |
| prefill | 1 | 1024 | 0 | 9 | 697.699 / 1,621.583 | 137.115 |
| prefill | 1 | 2048 | 0 | 4 | 15.119 / 15.371 | 339.987 |
| prefill | 1 | 8192 | 0 | 12 | 14.764 / 15.650 | 1,109.972 |
| prefill | 2 | 8192 | 0 | 3 | 14.989 / 15.696 | 1,332.013 |
| prefill | 5 | 8192 | 0 | 1 | 14.623 / 14.623 | 754.697 |
| prefill | 6 | 8192 | 0 | 2 | 15.038 / 15.186 | 926.173 |

`run-a02/d1-qwen38-roofline/engine.command:1-1`, `run-a02/d1-qwen38-roofline/native-events.jsonl:1-1097`, `run-a02/d1-qwen38-roofline/gpu-steps.jsonl:1-466`, `run-a02/d1-qwen38-roofline/probe-events.jsonl:1-138`, `run-a02/d1-qwen38-roofline/live-lcp.json:1-7`

## D1/D2/D5 replay diagnostics

| Cell | Wpeak GiB | Wait s holder / entry / compute / DMA | Blocked share | Orphan / full loss / align / hit | HBM orphan B·s | DRAM orphan B·s | #61281 / E+15 | B3 opportunities | Cliff GPU share | Scheduler p99 ns | Quote underestimates | Receipt |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| d2-gemma-full-n32-hbm | 174.069 | 0.000 / 1,649.528 / 65,714.650 / 0.000 | 2.45% | 118 / 1610 / 0 / 156 | 669,908,311,500,000 | — | 0 / 1968 | 0 | 58.99% | 14,407,081 | 0 | `run-a02/d2-gemma-full-n32-hbm/diagnostics.json:1-124008` |

DMA dispatch is measured by physical slot class. Eager store dispositions and transfer completions are in the labeled terminal metrics. The agent trace records send, first token, completion, program completion and observed lifecycle release. The native arms observe release metadata locally. Evidence `analyze_b0.py:1-734`, `b0_client.py:1-393`.

- d2-gemma-full-n32-hbm `run-a02/d2-gemma-full-n32-hbm/engine.command:1-1`, `run-a02/d2-gemma-full-n32-hbm/client.command:1-1`, `run-a02/d2-gemma-full-n32-hbm/events.jsonl:1-8871`, `run-a02/d2-gemma-full-n32-hbm/native-events.jsonl:1-276897`, `run-a02/d2-gemma-full-n32-hbm/gpu-steps.jsonl:1-95129`, `run-a02/d2-gemma-full-n32-hbm/ready.metrics:1-594`, `run-a02/d2-gemma-full-n32-hbm/terminal.metrics:1-617`, `run-a02/d2-gemma-full-n32-hbm/health.jsonl:1-1676`

## Native transfer and store dispositions

| Cell | H2D dispatched B by class | D2H dispatched B by class | H2D completed B | D2H completed B | BoundaryStoreStats | Native allocation refusals |
| --- | --- | --- | --- | --- | --- | --- |
| d2-gemma-full-n32-hbm | {} | {} | 0 | 0 | {} | 21365 |

## D4 Explicit and Masked Release

| Cell | Release | Tier | Expired prior to return B·s | Shrank while queued B·s | Diverged LCP B·s | Terminal/no return B·s | Right-censored B·s | Future reads | KM / Lomax receipt |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| d2-gemma-full-n32-hbm | explicit | HBM | 25,457,587,646,212 | 35,526,918,721 | 21,838,275,499,590 | 284,797,550,514 | 0 | 0 | `run-a02/d2-gemma-full-n32-hbm/diagnostics.json:1-124008` |
| d2-gemma-full-n32-hbm | masked | HBM | 25,457,587,646,212 | 35,526,918,721 | 21,838,275,499,590 | 42,229,120,283,798 | 0 | 0 | `run-a02/d2-gemma-full-n32-hbm/diagnostics.json:1-124008` |

D4 runs offline with release events either visible or masked. The protection ledger uses observed closure residence. The cure calibration records causal prefix checks and right censoring. Evidence `analyze_b0.py:1-734`.

## D5 deterministic restore

| Cell | Branch | Boundary | Equal token IDs | Exact logprobs | Max abs logprob Δ | Loaded blocks | External tokens | Receipt |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| d5-gemma-restore | 0 | 1104 | True | False | 0.1236038 | 389.0 | 1104.0 | `run-a02/d5-gemma-restore/restore-result.json:1-16` |
| d5-qwen38-restore | 0 | 3136 | True | True | 0.0000000 | 7.0 | 3136.0 | `run-a02/d5-qwen38-restore/restore-result.json:1-30` |
| d5-qwen38-restore | 1 | 3136 | True | True | 0.0000000 | 7.0 | 3136.0 | `run-a02/d5-qwen38-restore/restore-result.json:1-30` |

The D5 GO applies to the configured token-parity and native-restore checks. Gemma's maximum selected-token logprob delta was 0.1236038, and Qwen's was 0 on both branches. Evidence `run-a02/d5-gemma-restore/restore-result.json:1-16`, `run-a02/d5-qwen38-restore/restore-result.json:1-30`.

## D6 Closure-Cure Oracle

The offline solver uses one whole closure on at most one tier during each observed idle interval. It enforces both tier capacities at each boundary and publishes headroom only when solver gap is zero. Simultaneous returns are judged on the fixed replay timeline. Native prefill GPU-s is attributed by scheduled token count and DRAM restore time uses measured H2D bandwidth. Evidence `analyze_b0.py:1-734`, run-a02/d6-pressure-contract.json (pending), run-a02/d6-verdicts.json (pending).

## Validation and limits

- CPU validation command `PYTHONDONTWRITEBYTECODE=1 pytest -q -p no:cacheprovider test_b0_suite.py`. Evidence `evidence/a02-pytest.log:1-2`.
- The paired sweep uses AgentX 64 roots at N=16/32/48/64. The Gemma SWE N=16 pair reuses the archived 32-root serialization and its own serialization and concurrency contract. Evidence `../../mori-hybrid-gemma3-traces-20261201/swe.py:26-69`, `../stage_a_v4/run_v8_anygpu.sh:128-151`.
- The exact optimization claim is for the recorded fixed-return closure model. Timing and modeled working-set peaks are reported with their source measurements. Source `analyze_b0.py:1-734`.

## Archived trace validation

The local D4 survival analyzer processed completed historical reference traces. Successful terminal responses provided simulated release timing for this check. These observations validate the analyzer and carry no B0 gate verdict.

| Archive | Roots | Requests | Return intervals over 60 s | Max return interval s | Evidence |
| --- | --- | --- | --- | --- | --- |
| gemma3-40x20-cellB-vanilla-01 | 40 | 1402 | 76 | 410.388 | `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/events.jsonl:1-4308` |
| vllm-03 | 64 | 2151 | 111 | 2,095.817 | `../../qwen38-agentx64-mori-20261201/vllm-03/events.jsonl:1-6583` |

Calibration and causality receipts `evidence/historical-d4-calibration.json:1-146`.

GPU completion is pending or stopped as shown above. Empty cells and unmeasured gates have no empirical verdict.

