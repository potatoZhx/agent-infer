# D3 CleanJoint V9 Stage A empirical report

## Status

Both final L20X replays completed and passed the replay audit. **D3 failed the 1% makespan guard in both workloads.** SWE ran in **4,741.22 s (+97.81%)** on GPU 7 and AgentX ran in **5,936.14 s (+169.09%)** on GPU 6 against the published V8.8 references. Both recorded zero preemptions and zero future-oracle reads. Their terminal plan p99 values were 0.809 ms and 0.882 ms. Evidence `d3/swe-v9.json:2-36`, `d3/agentx-v9.json:2-36`, `d3/swe-v9.json:65-88`, `d3/agentx-v9.json:65-88`.

## Frozen contract

- Source branch `local/clean-joint-v9-delta-j`, initial V9 commit `32d562dc1d9dada85c19f2507b99964e6b2fadae`, DCO-signed on top of V8.8 anchor `25fbab0`. The runner records the commit and its own SHA-256 before launching a cell. Evidence `../stage_a_v4/run_v9_anygpu.sh:413-426`, `../stage_a_v4/gpu_v9_20261208T133530Z_341055/experiment.json:1-16`.
- SWE-bench 32/16 uses Qwen3-Coder-30B-A3B-FP8, 2,435 requests, 32 tasks, 122,192 HBM tokens, and 349,504 DRAM tokens. AgentX 64/32 uses Qwen2.5-7B-Instruct-1M, 2,151 requests, 64 tasks, 1,940,000 HBM tokens, and 1,940,016 DRAM tokens. The runner reuses the Stage A clients, cache settings, input hashes, and fresh-engine contract. Evidence `../stage_a_v4/run_v9_anygpu.sh:129-183`, `d3/frozen-dry-run.log:1-309`.
- The worker checks the broker's single physical GPU assignment before importing the benchmark code. The China Standard Time blackout uses `hour >= 23 || hour < 5` so both sides of midnight are covered. The model process receives the verified UUID. Evidence `d3/runner-guard.log:1-12`, `../stage_a_v4/run_v9_anygpu.sh:48-72`, `../stage_a_v4/run_v9_anygpu.sh:215-219`, `../stage_a_v4/run_v9_anygpu.sh:296-323`.

```bash
/data/zx/agent-kvc/results/clean-joint-20261203/stage_a_v4/run_v9_anygpu.sh --execute --gpu-id 7 --workload swe --port 43761 --repeats 1 --note d3-v9-swe-32-16
/data/zx/agent-kvc/results/clean-joint-20261203/stage_a_v4/run_v9_anygpu.sh --execute --gpu-id 6 --workload agentx64 --port 43762 --repeats 1 --note d3-v9-agentx-64-32
```

## CPU validation

All 575 tests passed in `tests/agentcache/mori/`, `tests/scheduling/`, and `tests/agentcache/core/`. Ruff lint and formatting passed across `agentinfer` and `tests`. The targeted coverage includes the two-slot counterexample, deduplication of reclaimed physical slots, once-only release credit, KM/Lomax continuation, four waste outcomes, native decisions under perturbed future output, explicit release preserving anonymous hits, and 49 successive admission-cache hits during an active drain. Evidence `d3/pytest.log:1-22`, `d3/ruff-check.log:1`, `d3/ruff-format-check.log:1`, `tests/scheduling/test_clean_joint_v9.py:29-102`, `tests/agentcache/mori/test_clean_joint_v8_engine.py:1232-1317`.

```bash
CUDA_VISIBLE_DEVICES= /data/zx-envs/agentinfer-vllm-0.31.0/bin/python -m pytest tests/agentcache/mori/ tests/scheduling/ tests/agentcache/core/ -q
/data/zx-envs/tokencake-vllm022/bin/ruff check agentinfer tests
/data/zx-envs/tokencake-vllm022/bin/ruff format --check agentinfer tests
```

## Timing and performance gates

The immediate single-run signal is a makespan over the published V8.8 reference by more than 1%, any native preemption, a native progress watchdog trip, or comparator `plan_ns` p99 above 1 ms. The locked decision gate uses the mean of two paired runs. The initial execution launches one candidate per workload against archived references. The AgentX V8.8 reference came from physical GPU 4 and serves as an archival comparison. Evidence `../knowledge_base/04_phase_b0_experiment_protocol_and_gates.md:7-14`, `../knowledge_base/04_phase_b0_experiment_protocol_and_gates.md:52-61`, `../stage_a_v8_milestone_report.md:36-47`, `d3/watch.py:57-103`.

The comparator clock covers economic evaluation. Native offer and cover construction are measured separately as `native_quote_ns`, and `step_ns` includes both plus native batch selection and commit. The experiment models dense HiRadix suffixes and observed completion/DMA evidence. Pre-backing uses the existing native ACK publication path. Return probabilities use causal turn and observed hit strata, with pooled estimates for sparse strata. Evidence `agentinfer/agentcache/mori/clean_joint_v9.py:243-393`, `agentinfer/agentcache/mori/clean_joint_v9.py:495-579`, `agentinfer/agentcache/mori/scheduler.py:1264-1323`, `agentinfer/agentcache/mori/offload.py:293-313`, `agentinfer/scheduling/clean_joint/v9.py:257-302`.

Live monitoring is in `d3/health.jsonl`. The runner's passive GPU/Prometheus samples and raw engine/client logs are stored inside each cell directory. The watcher writes a timestamped diagnostic artifact on each first observed anomaly. Evidence `d3/watch.py:20-124`, `../stage_a_v4/run_v9_anygpu.sh:225-293`.

## SWE attempt 1 failure

The engine acquired GPU 7, resolved the frozen capacity, and entered replay. Under physical pressure in the first release calendar, an even-sized history produced a floating-point median output estimate. Flooring a float with `//` left a float, which raised a `TypeError` at the block-table slice. The engine exited before the full request roster and the cell is invalid for timing comparison. The root-cause stack and terminal status are preserved. Evidence `d3/swe-attempt-01-root-cause.log:1-30`, `../stage_a_v4/gpu_v9_20261208T133530Z_341055/pair-01/swe/clean_joint/cell.json:1-7`.

The recovery rounds the projected output to integral tokens before locating the radix page boundary. The CPU regression covers a 20.5-token estimate with an attached running request and verifies the projected priced supply. The full CPU suite passed 576 tests, and the recovery commit is DCO-signed. The SWE retry uses a fresh engine and output directory with the same input and placement contract. Evidence `agentinfer/agentcache/mori/clean_joint_v9.py:357-378`, `tests/agentcache/mori/test_clean_joint_v8_engine.py:1320-1339`, `d3/pytest-retry.log:1-23`, `d3/dco.log:1-6`, `../stage_a_v4/gpu_v9_20261208T134752Z_424826/experiment.json:1-16`.

```bash
/data/zx/agent-kvc/results/clean-joint-20261203/stage_a_v4/run_v9_anygpu.sh --execute --gpu-id 7 --workload swe --port 43761 --repeats 1 --note d3-v9-swe-retry
```

## Archived control results

The comparison uses raw replay data through the same reducer for all controls. SWE makespan uses the replay summary clock. AgentX makespan uses the client process clock, in agreement with the milestone. Linear interpolation gives archived AgentX V8.8 TTFT p99 of 25.66 s. The milestone reported 26.86 s. The two published SWE V8.8 makespans are 2,396.83 and 2,421.97 s. The replay-summary values differ by 0.03 s and 0.01 s. The gate retains the published references. Evidence `../stage_a_v8_milestone_report.md:36-47`, `d3/reduce.py:29-83`, `d3/metric-table.md:1-8`.

The archived controls lack protection-waste telemetry and the V9 timing counters. These cells have no measured value for those metrics. Evidence `d3/swe-relief.json:30-37`, `d3/swe-v88-gpu7.json:30-37`, `d3/agentx-v88-gpu4.json:32-39`.

## AgentX planning-latency anomaly

At the first confirmed pressure checkpoint, AgentX had 129 completed requests, 27,484 generation tokens, and zero native preemptions. `plan_ns` p99 reached 1.842 ms against the 1 ms guard. Native quotation and total scheduler-step p99 reached 112.863 ms and 140.160 ms respectively. The timed path may copy whole physical-slot sets when evaluating residual units. Outside that timer, the release calendar walks the attached block table for each forecast and each quote. These are investigation targets, with costs preserved separately in telemetry. Evidence `d3/anomaly-gpu_v9_20261208T134925Z_432824-agentx64-plan-p99-over-1ms.json:1-47`, `agentinfer/scheduling/clean_joint/v9.py:149-191`, `agentinfer/agentcache/mori/clean_joint_v9.py:353-377`, `agentinfer/agentcache/mori/scheduler.py:855-872`.

The SWE retry passed the fractional-median boundary and completed its first 60 requests. It also crossed the 1 ms planning p99 guard at 1.360 ms. Both jobs were stopped through their owning broker sessions after the gate was confirmed. This preserves the failing checkpoints and frees the cards for a measured recovery. Evidence `d3/anomaly-gpu_v9_20261208T134752Z_424826-swe-plan-p99-over-1ms.json:13-44`, `d3/health.jsonl:39-50`.

## Planning-budget recovery

The recovery keeps the exact slot counts and closure identities of disjoint native covers, eliminating physical-set copies and scans during economic evaluation. General overlap still uses the physical union. Release forecasts quote only the demand-sized suffix and preserve the boundary at pinned or shared pages. The steady-decode cache check now runs before creating a waiting-queue list. Evidence `agentinfer/scheduling/clean_joint/v9.py:145-226`, `agentinfer/agentcache/mori/clean_joint_v9.py:355-430`, `agentinfer/agentcache/mori/scheduler.py:1386-1402`.

On a CPU fixture of six independent 6,000-slot closures and three release events, comparator p99 fell from 4.295 ms to 0.082 ms, with the same selected physical cover and score. This measurement excludes native quotation and GPU execution. The full CPU test suite passed 577 tests. Evidence `d3/comparator-profile.json:1-24`, `d3/profile_comparator.py:19-43`, `d3/pytest-budget.log:1-24`, `d3/dco.log:1-2`.

```bash
/data/zx/agent-kvc/results/clean-joint-20261203/stage_a_v4/run_v9_anygpu.sh --execute --gpu-id 7 --workload swe --port 43761 --repeats 1 --note d3-v9-swe-budget-retry
/data/zx/agent-kvc/results/clean-joint-20261203/stage_a_v4/run_v9_anygpu.sh --execute --gpu-id 6 --workload agentx64 --port 43762 --repeats 1 --note d3-v9-agentx-budget-retry
```

The separate MORI compatibility suite passed 11 tests. The V8 scheduler module has the same Git blob at the historical anchor and the current branch head. Evidence `d3/pytest-mori-compat.log:1-8`, `d3/v8-preservation.log:1-4`.

The broker allocated both budget-fix reruns at 00:35 CST. Both manifests pin `5d14b6d397ca5d94f3e42da3963aec83133d8b42` and the same runner digest. SWE runs on L20X 7 and AgentX runs on L20X 6. Evidence `d3/swe-gpu7-launch.log:486-489`, `d3/agentx-gpu6-launch.log:345-348`, `../stage_a_v4/gpu_v9_20261208T163520Z_1909748/experiment.json:1-16`, `../stage_a_v4/gpu_v9_20261208T163520Z_1909751/experiment.json:1-16`.

On the budget-fix AgentX rerun, the first pressure checkpoint measured plan p99 of 1.095 ms, with an individual maximum of 13.072 ms over 301 plans. Native quote p99 was 4.988 ms and scheduler-step p99 was 21.757 ms at the same observation. The anomaly capture includes 107 completed requests, zero preemptions, and zero oracle reads. The replay continued to advance and the terminal distribution determines the performance result. Evidence `d3/anomaly-gpu_v9_20261208T163520Z_1909751-agentx64-plan-p99-over-1ms.json:13-44`, `d3/health.jsonl`.

## Confirmed live makespan regression

AgentX response timestamps had already spanned 2,246.03 s with 1,048 of 2,151 requests completed. The 1% ceiling from the published 2,206.02 s V8.8 reference is 2,228.08 s, so the final AgentX makespan must miss that single-run ceiling. The live checkpoint had zero preemptions and a cumulative plan p99 of 0.882 ms. The client continued to advance, so it ran to completion to deliver the full comparative metrics and separate performance regression from validity. Evidence `d3/anomaly-gpu_v9_20261208T163520Z_1909751-agentx64-live-makespan-lower-bound-over-1pct.json:13-45`.

SWE also exceeded the live single-run ceiling. During the running replay its observed request span reached 2,450.03 s at 1,395 completed requests, beyond the 2,420.80 s ceiling from the published 2,396.83 s V8.8 reference. Its plan p99 was 0.844 ms with zero preemptions. Evidence `d3/anomaly-gpu_v9_20261208T163520Z_1909748-swe-live-makespan-lower-bound-over-1pct.json:13-45`.

### SWE completes with a cache-reuse regression

SWE completed all 2,435 requests and 32 tasks. Its valid makespan was **4,741.22 s**. Total prefix reuse fell from **88.11% to 9.97%**, and vLLM recorded **74.183 million locally computed prompt tokens**. Decode width rose from **1.77 to 2.42**, while throughput fell from **188.94 to 95.51 output tokens/s**. The reduction in H2D and D2H accompanied lost reuse and extra prefill work. Evidence `d3/swe-v9.json:2-38`, `d3/swe-v88-gpu7.json:2-36`, `../stage_a_v4/gpu_v9_20261208T163520Z_1909748/pair-01/swe/clean_joint/metrics-after.prom:98-142`.

The holder price multiplies the loss by the previous request's realized native hit fraction. A cold first turn therefore supplies zero price after it completes, and a later eviction-induced miss can lower that owner's next quote. The data is consistent with this feedback. The full experiment does not isolate its contribution from chunk interference, coverage selection, or the pressure writeback policy. Evidence `agentinfer/agentcache/mori/clean_joint_v9.py:135-146`, `agentinfer/agentcache/mori/clean_joint_v9.py:222-243`, `agentinfer/agentcache/mori/clean_joint_v9.py:273-303`, `agentinfer/agentcache/mori/clean_joint_v9.py:404-424`.

SWE's raw counters confirm 74.183 million local prefill tokens against 9.799 million in the same-GPU V8.8 run. V9 issued a victim cover on 2,416 of 2,435 admissions. Positive comparisons accounted for 2,317 of those actions and nonpositive progress decisions for 99. The measured drain state occupied 6.84% of the client window, against 0.21% on V8.8. Those traces show a substantial change in cache treatment even outside the drain windows. Evidence `d3/action-counts-at-swe-terminal.json:2-12`, `d3/swe-drain-full.json`, `../stage_a_v4/gpu_ab_20261207T193612Z_430836/pair-01/swe/clean_joint/metrics-after.prom:134-142`, `../stage_a_v4/gpu_v9_20261208T163520Z_1909748/pair-01/swe/clean_joint/metrics-after.prom:134-142`.

## Terminal D3 results

Candidate commit `5d14b6d397ca5d94f3e42da3963aec83133d8b42`.

- **swe** completed 2,435 requests across 32 tasks at **4,741.22 s** (**+97.81%** vs V8.8, **+95.80%** vs mori_safe_relief). The replay audit passed. Evidence `../stage_a_v4/gpu_v9_20261208T163520Z_1909748/pair-01/swe/clean_joint/cell.json:1-8`, `d3/swe-v9.json:2-10`, `d3/swe-v9.json:210-216`.
- **agentx64** completed 2,151 requests across 64 tasks at **5,936.14 s** (**+169.09%** vs V8.8, **+170.35%** vs mori_safe). The replay audit passed. Evidence `../stage_a_v4/gpu_v9_20261208T163520Z_1909751/pair-01/agentx64/clean_joint/cell.json:1-8`, `d3/agentx-v9.json:2-10`, `d3/agentx-v9.json:210-216`.

| Workload | Policy | MK (s) | Slot JCT (s) | Common JCT (s) | OutTPS | TTFT mean/p50/p90/p95/p99/max (s) | HBM/DRAM/total (%) | H2D/D2H (GB) | DecB (bs) | Preempt | Evidence |
|---|---|---:|---:|---:|---:|---|---|---|---|---:|---|
| SWE | V8.8 GPU 7 | 2396.86 | 898.34 | 1283.01 | 188.94 | 5.45 / 0.35 / 12.30 / 37.55 / 74.97 / 84.90 | 68.89 / 19.22 / 88.11 | 1556.5 / 2032.6 | 254,327 (1.77) | 0 | `d3/swe-v88-gpu7.json:2-35` |
| SWE | V8.8 GPU 6 | 2421.98 | 904.79 | 1293.01 | 186.98 | 5.61 / 0.43 / 13.58 / 36.54 / 73.35 / 86.82 | 66.10 / 22.00 / 88.10 | 1782.0 / 2273.7 | 254,816 (1.77) | 0 | `d3/swe-v88-gpu6.json:2-35` |
| SWE | mori_safe_relief | 2421.44 | 892.66 | 1285.00 | 187.02 | 5.31 / 0.21 / 10.74 / 20.89 / 80.42 / 744.57 | 67.65 / 20.99 / 88.64 | 1700.0 / 2643.3 | 243,933 (1.85) | 0 | `d3/swe-relief.json:2-35` |
| SWE | V9 | 4741.22 | 2025.19 | 3043.86 | 95.51 | 18.67 / 12.09 / 45.72 / 58.52 / 84.43 / 111.60 | 9.10 / 0.87 / 9.97 | 70.3 / 318.5 | 185,793 (2.42) | 0 | `d3/swe-v9.json:2-35` |
| AgentX | V8.8 GPU 4 | 2206.02 | 783.98 | 1199.69 | 418.07 | 1.18 / 0.25 / 1.93 / 3.41 / 25.66 / 72.61 | 87.66 / 6.95 / 94.61 | 633.2 / 732.4 | 119,601 (7.69) | 0 | `d3/agentx-v88-gpu4.json:2-35` |
| AgentX | mori_safe GPU baseline | 2195.72 | 775.81 | 1185.80 | 420.04 | 1.22 / 0.24 / 1.52 / 2.78 / 32.80 / 73.83 | 86.54 / 8.27 / 94.82 | 778.0 / 1191.0 | 119,653 (7.69) | 0 | `d3/agentx-mori-safe-01.json:2-35` |
| AgentX | mori_safe GPU replicate | 2194.34 | 776.04 | 1186.65 | 420.30 | 1.22 / 0.24 / 1.43 / 2.82 / 32.82 / 73.86 | 86.89 / 7.92 / 94.82 | 741.0 / 1154.3 | 119,479 (7.70) | 0 | `d3/agentx-mori-safe-02.json:2-35` |
| AgentX | V9 | 5936.14 | 2553.58 | 3800.80 | 155.37 | 44.25 / 43.19 / 85.50 / 99.04 / 135.09 / 178.84 | 68.68 / 0.15 / 68.83 | 13.8 / 174.9 | 165,209 (5.57) | 0 | `d3/agentx-v9.json:2-35` |

| Workload | Plan p50/p99/max (ms) | Native quote p50/p99/max (ms) | Scheduler step p50/p99/max (ms) | Admission miss hits | Oracle reads | Evidence |
|---|---|---|---|---:|---:|---|
| swe | 0.000 / 0.809 / 44.890 | 0.058 / 5.209 / 99.463 | 0.126 / 16.066 / 114.230 | 143,276 | 0 | `d3/swe-v9.json:65-88` |
| agentx64 | 0.312 / 0.882 / 230.427 | 1.923 / 8.389 / 344.568 | 0.202 / 94.906 / 418.148 | 56,068 | 0 | `d3/agentx-v9.json:65-88` |

| Workload | Expired before return | Shrank while queued | Diverged LCP | Never returned or terminal | Total | Evidence |
|---|---:|---:|---:|---:|---:|---|
| swe | 2.115e+12 | 2.800e+10 | 3.213e+13 | 8.592e+11 | 3.513e+13 | `d3/swe-v9.json:202-207` |
| agentx64 | 1.302e+13 | 6.818e+12 | 7.353e+13 | 1.254e+12 | 9.463e+13 | `d3/agentx-v9.json:202-207` |

Protection costs are in byte-seconds. Archived controls lack this instrumentation.


## Interpretation and limits

AgentX used **49.558 million locally computed prompt tokens** against **8.570 million** on V8.8. Total prefix reuse fell from **94.61% to 68.83%**, and decode width fell from **7.69 to 5.57**. The policy requested 11,083 pressure-triggered pre-backs covering 175,459 pages, or 15.8 pages per request to the copy queue on average. The drain state occupied 10.52% of the client window. The result combines reduced reuse, smaller decode batches, and scheduler overhead. The data does not assign a causal fraction of the slowdown to any one of these. Evidence `d3/agentx-v9.json:2-38`, `d3/agentx-v88-gpu4.json:2-38`, `d3/action-counts-final.json:13-23`, `d3/agentx-drain-full.json:1-15`, `../stage_a_v4/gpu_v9_20261208T163520Z_1909751/pair-01/agentx64/clean_joint/metrics-after.prom:134-142`, `../stage_a_v4/gpu_ab_20261207T212012Z_1236651/pair-01/agentx64/clean_joint/metrics-after.prom:134-142`.

The comparator uses cooperative deadline checks. Terminal p99 met the 1 ms target, and individual wall-time samples reached 44.89 ms on SWE and 230.43 ms on AgentX. The separate native-quote and scheduler-step counters record allocator work outside the comparator clock. Percentiles use logarithmic timing buckets and maxima are observed values. Protection waste is based on native consumption of the tracked owner boundary. Evidence `d3/swe-v9.json:65-88`, `d3/agentx-v9.json:65-88`, `agentinfer/scheduling/clean_joint/v9.py:279-306`, `agentinfer/agentcache/mori/clean_joint_v9.py:135-145`.

The empirical scope is one completed V9 candidate per workload with archived controls. The formal two-pair mean and the masked-release arm were outside these completed cells. The observed makespan failures warrant the D3 diagnosis hold specified by the locked protocol. Both broker commands exited successfully and released their reservations. Evidence `../knowledge_base/04_phase_b0_experiment_protocol_and_gates.md:7-14`, `../knowledge_base/04_phase_b0_experiment_protocol_and_gates.md:42-44`, `../knowledge_base/04_phase_b0_experiment_protocol_and_gates.md:52-61`, `d3/allowed-gpu-checkpoints.jsonl:1-2`, `d3/report-terminal.log:1-2`.


## R5 CleanJoint V9.1 D3 replay

Candidate `2d41fd5989cc77257287587d9e35ab1a2b214e98` implements the R5 scheduler. Replay supervisor commit `aa6fbeaf0d8fb26040c367548cfc5052bbfc43c0` adds per-cell resubmission after broker quota rejection. Both commits carry the DCO sign-off. Candidate and supervisor have identical scheduler, test, and geometry benchmark sources. `d3-v91-validation-8Q6bhOpa/candidate-commit.txt:1-9`, `d3-v91-validation-8Q6bhOpa/supervisor-commit.txt:1-9`.

V9.1 compares backed HBM drops, live writeback and cold drops in the indexed reclaim stream. It verifies final prefix reachability before applying either tier's changes. The admission calendar compares discounted costs over legal suffix prefixes and released closures. Transfer costs assume full exposure and repeated KV reads use a one-block marginal from the calibrated prefill curve. `agentinfer/agentcache/mori/clean_joint_v9.py:169-250`, `agentinfer/agentcache/mori/clean_joint_v9.py:568-703`, `agentinfer/agentcache/mori/clean_joint_v9.py:933-1017`, `agentinfer/agentcache/mori/hiradix.py:895-987`.

### CPU gates

| Check | Result | Evidence |
|---|---:|---|
| MORI, scheduling, and core CPU suites | 592 passed | `d3-v91-validation-8Q6bhOpa/cpu-pytest.log:24-24` |
| MORI compatibility | 11 passed | `d3-v91-validation-8Q6bhOpa/mori-compat.log:8-8` |
| Ruff check and formatter | Passed | `d3-v91-validation-8Q6bhOpa/ruff-check.log:1-1`, `d3-v91-validation-8Q6bhOpa/ruff-format.log:1-1` |
| V8 blob against `25fbab0` | `93dab54a56a658f744ab3c0e0e18a4a81969242b` | `d3-v91-validation-8Q6bhOpa/v8-blob.txt:1-1` |

The CPU harness ran 500 warmup ticks and 10,000 measured ticks per geometry. It used the MORI scheduler and allocator, a populated slot pool, and synthetic disjoint group tables for release projection. Both p99 gates use all measured ticks. Pressured rows count ticks that reached reclaim or crowding evaluation. `tools/calibration/bench_clean_joint_v91.py:46-175`.

| Geometry | Ticks / pressured | Metric | All p99 (ns) | All max (ns) | Pressure p99 (ns) | Pressure max (ns) |
|---|---:|---|---:|---:|---:|---:|
| gemma (106,129 slots / 6 groups) | 10,000 / 7,999 | `sched_cpu_ns` | 944,095 | 4,728,833 | 949,350 | 2,086,693 |
| gemma (106,129 slots / 6 groups) | 10,000 / 7,999 | `native_quote_ns` | 629,936 | 1,897,142 | 633,666 | 1,897,142 |
| qwen38 (1,473 slots / 4 groups) | 10,000 / 7,999 | `sched_cpu_ns` | 929,417 | 1,547,882 | 934,132 | 1,547,882 |
| qwen38 (1,473 slots / 4 groups) | 10,000 / 7,999 | `native_quote_ns` | 538,033 | 1,423,768 | 546,178 | 1,423,768 |

Both geometry p99 gates passed. Gemma admitted 5,757 waiters on pressured ticks and Qwen admitted 7,492. The first 10,000-tick run missed scheduler CPU p99 at 1,084,435 ns and 1,207,664 ns. The final candidate batches leaf-first retirement and reserves part of the 700 µs step budget using measured native commit cost. `d3-v91-validation-lW1F4KvG/geometry/geometry-summary.json:1-37`, `d3-v91-validation-8Q6bhOpa/geometry/geometry-summary.json:1-72`, `d3-v91-validation-8Q6bhOpa/geometry/gemma-ticks.csv:1-10001`, `d3-v91-validation-8Q6bhOpa/geometry/qwen38-ticks.csv:1-10001`.

Validation commands from the worktree

```bash
CUDA_VISIBLE_DEVICES= /data/zx-envs/agentinfer-vllm-0.31.0/bin/python -m pytest tests/agentcache/mori/ tests/scheduling/ tests/agentcache/core/ -q
CUDA_VISIBLE_DEVICES= /data/zx-envs/agentinfer-vllm-0.31.0/bin/python -m pytest tests/agentcache/test_mori_compat.py -q
/data/zx-envs/tokencake-vllm022/bin/ruff check agentinfer tests
/data/zx-envs/tokencake-vllm022/bin/ruff format --check agentinfer tests
CUDA_VISIBLE_DEVICES= taskset -c 124 /data/zx-envs/agentinfer-vllm-0.31.0/bin/python -m tools.calibration.bench_clean_joint_v91 /data/zx/agent-kvc/results/clean-joint-20261203/b0_diagnostics/d3-v91-validation-8Q6bhOpa/geometry
test "$(git rev-parse HEAD:agentinfer/scheduling/clean_joint/v8.py)" = "$(git rev-parse 25fbab0:agentinfer/scheduling/clean_joint/v8.py)"
```

### Stage A submissions

| Workload | GPU | Makespan guard | Parity | Reuse floor |
|---|---:|---:|---:|---:|
| SWE | 7 | 2,420.83 s | 2,396.86 s | 80% |
| AgentX | 6 | 2,228.08 s | 2,206.02 s | 90% |

The initial broker submissions returned exit 1 at the account's four-task limit. The supervisor checks only the two submitted cells, preserves each broker log, and retries a quota rejection after 60 seconds. It watches for native preemption, oracle reads, the observed makespan lower bound, and whether the final reuse floor remains attainable even if every remaining input token hits. `d3-v91-2d41fd5/swe/broker.log:178-178`, `d3-v91-2d41fd5/agentx64/broker.log:189-189`, `d3-v91-aa6fbea/checkpoints.jsonl:1-4`, `tools/calibration/replay_clean_joint_v91.py:122-209`.

Replay supervisor command

```bash
CUDA_VISIBLE_DEVICES= /data/zx-envs/agentinfer-vllm-0.31.0/bin/python -m tools.calibration.replay_clean_joint_v91 /data/zx/agent-kvc/results/clean-joint-20261203 /data/zx/agent-kvc/results/clean-joint-20261203/b0_diagnostics/d3-v91-aa6fbea
```

The per-cell broker commands and immutable input digests are in `d3-v91-aa6fbea/contracts.json`.

### Idle-pressure recovery and replay candidate

A SWE-sized CPU pool with 87 unused pages and an 8,000-token prompt reproduced an idle quote restart on all 20 ticks. The quota-waiting supervisor was stopped before any allocation. The scheduler now resumes proposal construction across idle ticks while its physical and estimator snapshot holds, then applies the certified plan when ready. The prompt scheduled 8,000 tokens on tick 5 after four resumptions. The first four ticks left unused capacity at 87 pages. `d3-v91-validation-8Q6bhOpa/stage-a-idle-pressure-probe.log:2-24`, `d3-v91-aa6fbea/prestart-cancellation.json:1-23`, `d3-v91-validation-gP71xmGp/stage-a-idle-pressure-probe.log:2-7`.

Replay commit `9148a4c71036218ffcff81d312547e5619e72b10` passed 593 CPU tests and 11 MORI compatibility tests. Ruff, formatter, and the V8 blob check passed again. `d3-v91-validation-gP71xmGp/candidate-commit.txt:1-9`, `d3-v91-validation-gP71xmGp/cpu-pytest.log:24-24`, `d3-v91-validation-gP71xmGp/mori-compat.log:8-8`, `d3-v91-validation-gP71xmGp/ruff-check.log:1-1`, `d3-v91-validation-gP71xmGp/ruff-format.log:1-1`, `d3-v91-validation-gP71xmGp/v8-blob.txt:1-1`.

| Geometry | Ticks / pressured | Metric | All p99 (ns) | All max (ns) | Pressure p99 (ns) | Pressure max (ns) |
|---|---:|---|---:|---:|---:|---:|
| gemma (106,129 slots / 6 groups) | 10,000 / 8,000 | `sched_cpu_ns` | 942,232 | 2,839,832 | 947,045 | 2,012,204 |
| gemma (106,129 slots / 6 groups) | 10,000 / 8,000 | `native_quote_ns` | 629,071 | 2,473,778 | 637,600 | 1,609,410 |
| qwen38 (1,473 slots / 4 groups) | 10,000 / 8,000 | `sched_cpu_ns` | 931,923 | 1,527,043 | 937,170 | 1,527,043 |
| qwen38 (1,473 slots / 4 groups) | 10,000 / 8,000 | `native_quote_ns` | 524,647 | 1,185,474 | 527,314 | 1,185,474 |

The final geometry rerun used the same commands and 500 warmup ticks per geometry, with output at `/data/zx/agent-kvc/results/clean-joint-20261203/b0_diagnostics/d3-v91-validation-gP71xmGp/geometry`. `d3-v91-validation-gP71xmGp/geometry/geometry-summary.json:1-72`, `d3-v91-validation-gP71xmGp/geometry/gemma-ticks.csv:1-10001`, `d3-v91-validation-gP71xmGp/geometry/qwen38-ticks.csv:1-10001`.

The replay supervisor restarted against the new signed commit.

```bash
CUDA_VISIBLE_DEVICES= /data/zx-envs/agentinfer-vllm-0.31.0/bin/python -m tools.calibration.replay_clean_joint_v91 /data/zx/agent-kvc/results/clean-joint-20261203 /data/zx/agent-kvc/results/clean-joint-20261203/b0_diagnostics/d3-v91-9148a4c
```

Frozen commands, input hashes, and GPU assignments are in `d3-v91-9148a4c/contracts.json`. Each broker attempt has its own log under the workload directory.

### Broker availability checkpoint

The broker continued to reject both workload submissions at four running tasks against its four-task limit. SWE and AgentX had zero GPU allocations and zero replay results at this checkpoint. The retry supervisor and terminal report collector remained active. `d3-v91-9148a4c/checkpoints.jsonl:319-319` `d3-v91-9148a4c/checkpoints.jsonl:320-320` `d3-v91-validation-gP71xmGp/broker-availability-checkpoint.json:1-31`.

## R6 Occam's Razor, 2026-12-09

### `4939194` SWE postmortem

The watchdog stopped SWE on GPU 6 at a live makespan lower bound of **2,422.716555 s**, above the **2,420.83 s** guard. The client and native runtimes had both completed **1,856 / 2,435** requests. Across 1,857 first steps, HBM, DRAM, and total prefix hit rates were **37.0494%**, **42.3271%**, and **79.3765%**. The run had **0** preemptions and **0** future-oracle reads. Evidence `d3-v91-run3-4939194/swe-partial-metrics.json:13-31`, `d3-v91-run3-4939194/swe-partial-metrics.json:90-100`.

The decode counters give **1.005163** sequences per decode batch. Positive-surplus busy pressured admissions were **0 / 1,857**. D2H and H2D traffic reached **3,248.481632 GB** and **2,388.071547 GB**, respectively. Quote p50/p99/max were **1 / 2,493,948 / 155,603,182 ns**. Scheduler CPU p50/p99/max were **961,548 / 3,846,194 / 222,185,646 ns**. Pressured scheduler CPU p50/p99/max were **1,194,106 / 70,080,027 / 222,185,646 ns**. Evidence `d3-v91-run3-4939194/swe-partial-metrics.json:32-89`, `../paper/CLEAN_JOINT_METHOD_PAPER.md:225-228`.

Three coupled mechanisms explain the result. The serial delay calculation and the width-dependent 0.025 prefill multiplier suppressed continuous-batching gain. Victim pricing added the whole H2D backlog to each page's restore charge, distorting the cost of dropping already backed pages. Page-action materialization, release-calendar enumeration, and crowding evaluation expanded the pressured CPU path. The historical line numbers refer to the file at commit `4939194`. Evidence `4939194:agentinfer/agentcache/mori/clean_joint_v9.py:528-532`, `4939194:agentinfer/agentcache/mori/clean_joint_v9.py:569-726`, `4939194:agentinfer/agentcache/mori/clean_joint_v9.py:819-905`, `4939194:agentinfer/agentcache/mori/clean_joint_v9.py:916-1037`.

The scheduler confirmed cancellation of the stale AgentX reservation `00d76abf` on GPU 6. Evidence `d3-r6-cpu-aE2k9li1/stale-job.txt:1-23`.

### R6 CPU validation

Signed candidate `8771106c2903f98c2bf945e77542dbeebd90e7a2` has **498 production lines** across the two V9 files. Ruff and formatter checks passed, **589** CPU tests passed, and the V8 blob matched `25fbab0`. The fixtures cover the batching endpoints, the 100/96 release accounting, the 6.2 closed cover, owner-counter transitions, distinct host victims, a reachable cold discard, and single-winner staging. Evidence `d3-r6-cpu-aE2k9li1/candidate-commit.txt:1-12`, `d3-r6-cpu-aE2k9li1/static-gates-final.log:1-44`, `tests/scheduling/test_clean_joint_v9.py:19-59`, `tests/agentcache/mori/test_clean_joint_v8_engine.py:1282-1409`.

The closed loop used all 32 frozen SWE tasks with 16 concurrent tasks, recorded request lengths and caps, dependency-paced arrivals, and reconstructed prefix hashes. It drove the native CPU scheduler and allocator with an emulated worker clock and transfer ACKs. All **2,435 / 2,435** requests completed with **0** preemptions and **0** future reads. The mean decode batch was **2.383045**, with **2,262** positive busy pressured commits. Search called no loser plans and at most one winner plan per admission tick. The virtual elapsed time was **4506.316440 s**. The model clock uses synthetic step, prefill, and DMA costs. Evidence `tools/calibration/virtual_clean_joint_r6.py:40-46`, `tools/calibration/virtual_clean_joint_r6.py:96-202`, `d3-r6-cpu-aE2k9li1/virtual-final/summary.json:2-57`, `d3-r6-cpu-aE2k9li1/virtual-final/requests.jsonl:1-2435`.

Both Stage B geometries ran 500 warmup steps and 10,000 sampled steps, including 8,000 pressured admissions per geometry. The benchmark projected the resident table across the requested group counts while retaining the native Stage A allocator. Latencies below are in ns and ordered p50 / p99 / max. The virtual replay reports histogram percentiles. Stage B percentiles come from the raw step samples. Scheduler CPU uses thread time with inline writeback accounted separately. Evidence `tools/calibration/bench_clean_joint_v91.py:36-175`, `d3-r6-cpu-aE2k9li1/r6-gates.json:16-77`, `d3-r6-cpu-aE2k9li1/geometry-final/geometry-summary.json:2-71`, `agentinfer/agentcache/mori/clean_joint_v9.py:94-109`.

| CPU run | Quote | Scheduler CPU | Pressured scheduler CPU | Strict p99 gate |
|---|---:|---:|---:|---|
| SWE virtual clock | 1 / 101,070 / 1,607,858 | 81,386 / 4,776,426 / 836,349,567 | 262,144 / 29,465,022 / 836,349,567 | Fail |
| Gemma 106,129 / 6 | 26,426 / 37,317 / 127,741 | 671,567 / 988,018 / 13,104,506 | 699,082 / 1,043,599 / 13,104,506 | Fail |
| Qwen3.8 1,473 / 4 | 27,227 / 35,065 / 74,210 | 580,099 / 723,753 / 4,649,377 | 599,054 / 754,476 / 4,649,377 | Fail |

Finite release, prefix memoization, and native leaf selection were exercised in successive runs. The final virtual native plan alone took **1,246,974 ns** at p50 and **6,754,886 ns** at p99. The latency gates require a quote p99 below **20,000 ns** and scheduler CPU p99 below **500,000 ns**. All three final CPU runs exceeded both limits. Evidence `d3-r6-cpu-aE2k9li1/virtual-final/summary.json:15-45`, `d3-r6-cpu-aE2k9li1/geometry-final/geometry-summary.json:11-65`, `d3-r6-cpu-aE2k9li1/replay-commands.txt:1-5`.

### R6 D3 GPU status

The CPU latency gates blocked GPU submission for both cells. No R6 GPU makespan, decode batch, HBM/DRAM reuse, DMA, or scheduler latency measurements were collected. The SWE guard and parity targets remain **2,420.83 s** and **2,396.86 s**. The AgentX guard and parity targets are **2,228.08 s** and **2,206.02 s**. Evidence `d3-r6-cpu-aE2k9li1/r6-gates.json:78-99`, `d3-r6-cpu-aE2k9li1/final-broker.txt:1-24`, `tools/calibration/replay_clean_joint_v91.py:23-26`.

## R6 Bugfix & Speedup Pass, Run 2 (2026-12-09)

The signed-off candidate `57a0d031bdbd16fe09e5bfb968def480b7eade37` passed 596 CPU tests, Ruff lint and format, the 500-line limit (177 + 323), and the V8 blob check against `25fbab0`. The worktree is clean. Tests cover quote order and distinct host credits, the 828 s return gap, and store-walk equivalence at host-capacity, shared, held, and pinned boundaries. Evidence `d3-r6-run2-cpu-tc1Bo7Q3/candidate-commit.txt:1-23`, `d3-r6-run2-cpu-tc1Bo7Q3/pytest.log:24-24`, `d3-r6-run2-cpu-tc1Bo7Q3/ruff-check.log:1-1`, `d3-r6-run2-cpu-tc1Bo7Q3/ruff-format.log:1-1`, `tests/scheduling/test_clean_joint_v9.py:36-70`, `tests/agentcache/mori/test_clean_joint_v8_engine.py:1411-1453`.

The replay unified the admission and scheduler clocks, checked all arrival timestamps and 2,240 observed return ages, then measured a maximum return age of 1,979.916826 s and final survival scale of 0.5 s. It completed all 2,435 SWE requests with 0 preemptions, 0 future-oracle reads, 0 loser plans, and a maximum of 1 winner plan per tick. The mean decode batch was 2.268578 and there were 2,232 positive busy pressured admissions. Evidence `tools/calibration/virtual_clean_joint_r6.py:80-95`, `tools/calibration/virtual_clean_joint_r6.py:174-185`, `d3-r6-run2-cpu-tc1Bo7Q3/virtual/summary.json:2-16`, `d3-r6-run2-cpu-tc1Bo7Q3/virtual/summary.json:58-62`, `d3-r6-run2-cpu-tc1Bo7Q3/virtual/requests.jsonl:1-2435`.

| SWE virtual metric | Measured | Run 2 gate | Result |
|---|---:|---:|---|
| Makespan (s) | 3,425.359381 | ≤ 3,078.0 | Fail |
| Quote p50 / p99 / max (ns) | 1 / 115,098 / 789,936 | p99 < 20,000 | Fail |
| Scheduler CPU p50 / p99 / max (ns) | 81,386 / 10,417,458 / 591,706,040 | p99 < 500,000 | Fail |
| Pressured scheduler CPU p50 / p99 / max (ns) | 220,436 / 23,726,566 / 580,516,031 | | Measured |
| Native plan p50 / p99 / max (ns) | 3,526,975 / 16,777,216 / 573,794,857 | | Measured |

Virtual makespan fell 23.99% from the `8771106` run and exceeded the Run 2 ceiling by 347.359381 s. Quote and scheduler CPU p99 rose. The replay called 8,060 native plans versus 2,734 on `8771106`. It moved 2,638,234 D2H and 2,208,624 H2D pages versus 1,058,953 and 1,054,374, respectively. These end-to-end measurements combine the clock correction, changed reclaim pricing, and planner changes. Evidence `d3-r6-run2-cpu-tc1Bo7Q3/virtual/summary.json:2-45`, `d3-r6-cpu-aE2k9li1/virtual-final/summary.json:2-45`.

The native quote builds cost-ordered supplies across the reclaimable buckets and caches curves by snapshot and protected-host count. This removes the previous truncation by insertion order. The planner walks eligible same-owner store parents while host slots are available and keeps heap priority at the boundary. Stage B now computes exact p50, p99, and max, with a strict 1 ms scheduler CPU p99 gate and a strict 20 µs quote p99 gate. Evidence `agentinfer/agentcache/mori/clean_joint_v9.py:17-61`, `agentinfer/agentcache/mori/clean_joint_v9.py:191-206`, `agentinfer/agentcache/mori/hiradix.py:946-1005`, `tools/calibration/bench_clean_joint_v91.py:49-56`, `tools/calibration/bench_clean_joint_v91.py:203-211`.

The SWE virtual gate exited 1. The ordered CPU sequence stopped before the Gemma and Qwen3.8 geometry runs. Neither SWE 32/16 nor AgentX 64/32 was submitted to the GPU broker. The command script records the frozen source and both input hashes. The progress log and raw request trace are retained. Evidence `d3-r6-run2-cpu-tc1Bo7Q3/cpu-gates.sh:2-34`, `d3-r6-run2-cpu-tc1Bo7Q3/static.log:2-8`, `d3-r6-run2-cpu-tc1Bo7Q3/virtual.log:1-11`, `d3-r6-run2-cpu-tc1Bo7Q3/virtual-checkpoint.log:1-17`, `d3-r6-run2-cpu-tc1Bo7Q3/run2-gates.json:55-84`.

## R6.1 Run 3, 2026-12-09

The signed candidate `93902fc` passed all **600 CPU tests**, Ruff lint and format, the **500-line** V9 limit (164 + 336), and the V8 blob comparison against `25fbab0`. The command script records both frozen input hashes, the exact CPU commands, and a digest of the patch that became the signed commit. Both benchmarks ran with CUDA hidden and CPU affinity 124. Evidence `d3-r61-run3-cpu-bZ9316se/candidate-commit.txt:1-14`, `d3-r61-run3-cpu-bZ9316se/pytest.log:24-24`, `d3-r61-run3-cpu-bZ9316se/ruff-check.log:1-1`, `d3-r61-run3-cpu-bZ9316se/ruff-format.log:1-1`, `d3-r61-run3-cpu-bZ9316se/static.log:3-9`, `d3-r61-run3-cpu-bZ9316se/cpu-gates.sh:6-40`.

The implementation keeps the four-argument batching gain, uses right-censored return exposure and observed restores for retention, assigns Host credits by store savings, and compares an immediate plan with its feasible delayed prefix. It records physical rejections by admission price snapshot and protection. A fixed cohort reserves room for the head waiter while viable younger work proceeds. HiRadix batches resident reclaim, drops released suffixes, and walks full-Host reclaim chains in physical reclaim order. Evidence `agentinfer/scheduling/clean_joint/v9.py:18-42`, `agentinfer/agentcache/mori/clean_joint_v9.py:18-63`, `agentinfer/agentcache/mori/clean_joint_v9.py:204-329`, `agentinfer/agentcache/mori/hiradix.py:894-937`, `agentinfer/agentcache/mori/hiradix.py:1079-1118`, `agentinfer/agentcache/mori/hiradix.py:1223-1234`, `agentinfer/agentcache/mori/hiradix.py:1542-1564`.

| CPU gate | Initial attempt | Signed candidate | Threshold |
|---|---:|---:|---:|
| SWE virtual makespan (s) | 3,536.94 | **3,576.06** | ≤ 3,195.8 |
| SWE quote p99 (ns) | 71,468 | **74,632** | < 20,000 |
| SWE scheduler CPU p99 (ns) | 6,754,886 | **6,468,501** | < 500,000 |
| Gemma quote p99 (ns) | 111,432 | **48,990** | < 20,000 |
| Gemma scheduler CPU p99 (ns) | 1,224,417 | **1,198,621** | < 1,000,000 |
| Qwen3.8 quote p99 (ns) | 71,491 | **50,412** | < 20,000 |
| Qwen3.8 scheduler CPU p99 (ns) | 657,038 | 716,305 | < 1,000,000 |

The second attempt reused owner prices across queue-only revisions, charged protected Host supply at the matched leaf, skipped quote evaluation for equal shortages, and extended the same-owner Host walk. Both geometry runs on the signed candidate recorded 500 warmup ticks and 10,000 sampled ticks, with 8,000 pressured admissions per geometry. Raw tick samples and both attempt summaries are retained. Evidence `d3-r61-run3-cpu-hVXBg7kX/virtual/summary.json:14-51`, `d3-r61-run3-cpu-hVXBg7kX/geometry/geometry-summary.json:2-81`, `d3-r61-run3-cpu-bZ9316se/virtual/summary.json:14-51`, `d3-r61-run3-cpu-bZ9316se/geometry/geometry-summary.json:2-81`, `d3-r61-run3-cpu-bZ9316se/geometry/gemma-ticks.csv:1-10001`, `d3-r61-run3-cpu-bZ9316se/geometry/qwen38-ticks.csv:1-10001`.

SWE completed **2,435/2,435** with 0 preemptions, 0 future-oracle reads, 0 loser plans, at most 1 winner plan per tick, decode batch **2.346**, and **1,986** positive busy pressured admissions. Physical rejections were **140/2,309 (6.06%)** and the certificate skipped **347** retries. The maximum first-service wait across **717** prompts of at least 42,000 tokens was **80.27 s**. The final return-survival scale was **17.86 s**. Evidence `d3-r61-run3-cpu-bZ9316se/virtual/summary.json:2-26`, `d3-r61-run3-cpu-bZ9316se/virtual/summary.json:63-72`, `d3-r61-run3-cpu-bZ9316se/virtual/requests.jsonl:1-2435`, `d3-r61-run3-cpu-bZ9316se/run3-gates.json:23-28`.

The signed candidate exceeded the 3,164.17 s unified-clock V8.8 baseline by **411.89 s**. Virtual phases were **92.38 s idle**, **1,969.21 s decode**, **1,124.55 s prefill**, and **389.92 s DMA**. Prefill was the largest phase increase against that baseline, rising about **540.65 s**. It moved **3,480,901 D2H** and **2,716,768 H2D** pages. The replay recorded transfer counts and did not track repeated transfers by hash. The **47** explicit GC passes consumed **17.79 CPU s** outside the scheduler timing window. Native plan p99 remained **140.16 ms**. Evidence `../system_design/clean_joint_system_design_v1_0.md:301-301`, `d3-r61-run3-cpu-bZ9316se/virtual/summary.json:7-26`, `d3-r61-run3-cpu-bZ9316se/virtual/summary.json:65-70`, `tools/calibration/virtual_clean_joint_r6.py:185-196`, `tools/calibration/virtual_clean_joint_r6.py:237-241`.

**D3 GPU stopped at the CPU gates.** The SWE 32/16 and AgentX 64/32 cells had zero GPU submissions. The CPU runs exited 1 for both the SWE and geometry gates. GPU makespan, parity, scheduler p99, preemptions, and cache and DMA measurements are unmeasured for Run 3. Evidence `d3-r61-run3-cpu-bZ9316se/exit-status.txt:1-2`, `d3-r61-run3-cpu-bZ9316se/run3-gates.json:5-34`.

## R6.2 Run 4 · CPU replay and D3 submission gate

The tested patch matched DCO-signed commit `427f0a0`. All **605 CPU tests** and both Ruff checks passed. The two V9 files have **500 lines**, and the V8 blob is `93dab54a56a658f744ab3c0e0e18a4a81969242b`. The worktree was clean. Commands, frozen replay input hashes, and checkpoint observations are recorded under the fresh Run 4 directory. Evidence `d3-r62-run4-cpu-si8PNPqt/candidate-commit.txt:1-14`, `d3-r62-run4-cpu-si8PNPqt/pytest.log:24-24`, `d3-r62-run4-cpu-si8PNPqt/ruff-check.log:1-1`, `d3-r62-run4-cpu-si8PNPqt/ruff-format.log:1-1`, `d3-r62-run4-cpu-si8PNPqt/static.log:1-9`, `d3-r62-run4-cpu-si8PNPqt/cpu-gates.sh:1-41`, `d3-r62-run4-cpu-si8PNPqt/cpu-checkpoints.log:1-20`.

The quote and winner validation charge the feasible delayed prefix at the horizon-capped return probability times its hit cost. Displaced Host pages use their own buckets. Open and closed spells cap each exposure at 120 s, closed observations decay by 0.98, and recent restores boost HBM only. HiRadix checks Host affordability before walking parents and requeues a deferred cold parent at its cold price. The rejection key uses the snapshot and integer admission fields, including `first`. Evidence `/data/zx/agent-kvc/.worktrees/clean-joint-v9-delta-j/agentinfer/scheduling/clean_joint/v9.py:26-42`, `/data/zx/agent-kvc/.worktrees/clean-joint-v9-delta-j/agentinfer/agentcache/mori/clean_joint_v9.py:18-57`, `/data/zx/agent-kvc/.worktrees/clean-joint-v9-delta-j/agentinfer/agentcache/mori/clean_joint_v9.py:90-98`, `/data/zx/agent-kvc/.worktrees/clean-joint-v9-delta-j/agentinfer/agentcache/mori/clean_joint_v9.py:153-223`, `/data/zx/agent-kvc/.worktrees/clean-joint-v9-delta-j/agentinfer/agentcache/mori/clean_joint_v9.py:303-332`, `/data/zx/agent-kvc/.worktrees/clean-joint-v9-delta-j/agentinfer/agentcache/mori/hiradix.py:875-939`, `/data/zx/agent-kvc/.worktrees/clean-joint-v9-delta-j/agentinfer/agentcache/mori/hiradix.py:1011-1090`.

| CPU gate | Run 3 | Run 4 | Gate | Result |
|---|---:|---:|---:|---|
| SWE virtual makespan (s) | 3,576.06 | 3,556.66 | ≤ 3,195.8 | Fail |
| SWE quote p99 (ns) | 74,632 | 136,875 | < 20,000 | Fail |
| SWE scheduler CPU p99 (ns) | 6,468,501 | 6,194,258 | < 500,000 | Fail |
| Gemma quote p99 (ns) | 48,990 | 57,543 | < 20,000 | Fail |
| Gemma scheduler CPU p99 (ns) | 1,198,621 | 818,087 | < 1,000,000 | Pass |
| Qwen3.8 quote p99 (ns) | 50,412 | 61,091 | < 20,000 | Fail |
| Qwen3.8 scheduler CPU p99 (ns) | 716,305 | 820,884 | < 1,000,000 | Pass |

Both geometry runs used 500 warmup ticks and 10,000 measured ticks, with 8,000 pressured admissions each. Evidence `d3-r62-run4-cpu-si8PNPqt/virtual/summary.json:14-51`, `d3-r62-run4-cpu-si8PNPqt/geometry/geometry-summary.json:2-81`, `d3-r62-run4-cpu-si8PNPqt/geometry/gemma-ticks.csv:1-10001`, `d3-r62-run4-cpu-si8PNPqt/geometry/qwen38-ticks.csv:1-10001`, `d3-r61-run3-cpu-bZ9316se/virtual/summary.json:14-51`, `d3-r61-run3-cpu-bZ9316se/geometry/geometry-summary.json:2-81`.

SWE completed **2,435/2,435** with zero preemptions, future-oracle reads, and loser plans. Winner plans stayed at most one per tick. Decode batch size was **2.348**, and **2,008** pressured admissions had positive surplus. Rejections were **224/2,421 (9.25%)**, and the certificate skipped **650** retries. The maximum first-service wait across 717 prompts of at least 42,000 tokens dropped from **80.27 s** to **58.67 s**. Native plan p99 fell from **140.160 ms** to **38.211 ms**. Evidence `d3-r62-run4-cpu-si8PNPqt/virtual/summary.json:2-26`, `d3-r62-run4-cpu-si8PNPqt/virtual/summary.json:71-72`, `d3-r62-run4-cpu-si8PNPqt/virtual/requests.jsonl:1-2435`, `d3-r62-run4-cpu-si8PNPqt/run4-gates.json:36-42`, `d3-r61-run3-cpu-bZ9316se/run3-gates.json:25-28`.

SWE came in **360.86 s** over the CPU gate and **392.49 s** over unified-clock V8.8. Against Run 3, prefill fell **78.72 s** and decode fell **1.29 s**, while idle rose **39.36 s** and DMA rose **21.24 s**. The net improvement was **19.41 s**. The replay counted **3,642,830 D2H pages** and **2,892,412 H2D pages**. Evidence `d3-r62-run4-cpu-si8PNPqt/virtual/summary.json:7-14`, `d3-r62-run4-cpu-si8PNPqt/virtual/summary.json:63-72`, `d3-r62-run4-cpu-si8PNPqt/run4-gates.json:27-35`.

In a separate 24-bucket probe with both quote tables cached, lookup p99 was **769 ns** across 20,000 queries. Building the base table from prepriced rows took **36,645 ns p99** across 1,000 builds. The mandatory tick-level quote metric includes rebuilding and remained above the gate for all three workloads. Evidence `d3-r62-run4-cpu-si8PNPqt/quote-table-probe.command:1-38`, `d3-r62-run4-cpu-si8PNPqt/quote-table-probe.json:1-12`, `/data/zx/agent-kvc/.worktrees/clean-joint-v9-delta-j/agentinfer/agentcache/mori/clean_joint_v9.py:197-207`.

**D3 GPU submissions were blocked by the CPU gates.** Both CPU benchmark commands exited 1. SWE 32/16 and AgentX 64/32 received zero `gpu run` submissions, leaving L20X makespan, parity, preemptions, scheduler p99, cache reuse, and transfers unmeasured for Run 4. Evidence `d3-r62-run4-cpu-si8PNPqt/exit-status.txt:1-2`, `d3-r62-run4-cpu-si8PNPqt/run4-gates.json:43-47`.

## R6.3b Run 6c · CPU Gate Pass (`Commit bfe64bd`)

The converged R6.3b implementation is recorded in DCO-signed commit `bfe64bd746e6910d2503c02eb5e91a55a573e768` (`bfe64bd`, clean worktree). Across Run 6 -> Run 6b -> Run 6c, root-cause fixes aligned `v9` config defaults (`0.0, 65.0, 80.0`) in `config.py`, removed destructive non-warm `bypass=True`, fixed zero-loss tier-0 reclaim (`loss == inf or loss > 0 and loss >= gain`), added per-request unscheduled decode retry with `protect_hot=False` in `scheduler.py`, memoized prefix waits (`index.prefix_revision` + `wait_next_hashes`) and monotonic `no_admit`, and unified `quote_orders` / `host_quote_order` over `index.reclaimable` with `bucket not in self.v9.prices` guarding `track_reclaimable` in `hiradix.py`. Evidence `d3-r63b-run6c-cpu-6fa8ca41/candidate-commit.txt:1-22`, `d3-r63b-run6c-cpu-6fa8ca41/static.log:1-4`, `d3-r63b-run6c-cpu-6fa8ca41/pytest.log:1-27`, `d3-r63b-run6-cpu-sr7qxsUS/gates.json:5-101`, `d3-r63b-run6b-cpu-A8jDAVMH/gate-results.json:5-70`.

- **Static & Integrity**: `v8.py` bit-exact `93dab54a56a658f744ab3c0e0e18a4a81969242b` (0 diff vs `25fbab0`), `v9.py` (`149`) + `clean_joint_v9.py` (`350`) = **`499` lines** (`<= 500`), `ruff check` & `ruff format --check` exit `0` across all `392` files, focused pytest **`103 passed`**, and `ALL_CPU_GATES_PASSED=1`. Evidence `d3-r63b-run6c-cpu-6fa8ca41/static.log:1-4`, `d3-r63b-run6c-cpu-6fa8ca41/ruff-check.log`, `d3-r63b-run6c-cpu-6fa8ca41/ruff-format.log`, `d3-r63b-run6c-cpu-6fa8ca41/pytest.log:27-27`, `d3-r63b-run6c-cpu-6fa8ca41/exit-status.txt:1-1`.

| CPU gate (`taskset -c 124`, solo) | Run 6 (`sr7qxsUS`) | Run 6b (`A8jDAVMH`) | **Run 6c (`bfe64bd` / `6fa8ca41`)** | Gate | Result |
|---|---:|---:|---:|---|---|
| SWE virtual makespan (s) | 3,308.23 | 3,221.02 | **3,141.38** | `<= 3,164.17` | **Pass (`-22.79 s` vs V8.8)** |
| SWE quote p99 (ns) | 20,347 | 11,585 | **16,384** | `< 20,000` | **Pass** |
| SWE scheduler CPU p95 (ns) | 136,875 | 185,364 | **142,935** | `< 500,000` | **Pass** |
| SWE scheduler CPU p99 (ns) | 4,380,002 | 4,573,921 | **4,380,002** | `< 5,000,000` | **Pass** |
| Gemma quote p99 (ns) | 7,139 | 14,577 | **7,171** | `< 20,000` | **Pass** |
| Gemma scheduler CPU p99 (ns) | 795,494 | 868,961 | **791,733** | `< 1,000,000` | **Pass** |
| Qwen3.8 quote p99 (ns) | 13,102 | 20,227 | **12,320** | `< 20,000` | **Pass** |
| Qwen3.8 scheduler CPU p99 (ns) | 803,830 | 811,525 | **789,954** | `< 1,000,000` | **Pass** |

- **SWE 2,435 Virtual Replay Breakdown (`Run 6c`)**: `completed = 2,435/2,435`, `preemptions = 0`, `failed_decodes = 0`, `future_oracle_reads = 0`, `loser_plans = 0`, `max_winner_plans = 1` (`winner_plans_total = 2,001`, `plan_rejections = 53`, `pos = 676`), `decode_batch_size = 1.945`, `d2h_pages = 1,301,123`, `h2d_pages = 974,372`, phases: `idle = 130.89 s`, `prefill = 563.84 s`, `decode = 2,303.49 s`, `dma = 143.16 s`, `passed = true`. Both geometry workloads recorded `500` warmup ticks, `10,000` measured ticks, `8,367` winner plans, `0` loser plans, `40` grouped drain projections, and `0` preemptions/failed decodes/oracle reads. Evidence `d3-r63b-run6c-cpu-6fa8ca41/virtual/summary.json:1-86`, `d3-r63b-run6c-cpu-6fa8ca41/geometry/geometry-summary.json:1-94`.
- **Stage A GPU Status at Run 6c CPU Commit**: `SWE 32/16` and `AgentX 64/32` live L20X validation on commit `bfe64bd` was handed off to Codex Worker B after all CPU gates passed and is currently in progress (results pending).

### R6.3b Run 6c · Stage A L20X GPU 7 Abort & Tri-Party Forensics

Stage A live L20X validation of `bfe64bd` ran on free GPU 7 (`GPU-0e488755`, `7,638` GPU blocks = `122,192` tok, `21,844` CPU blocks = `349,504` tok, `--async-scheduling`) and was stopped cleanly by the supervisor watchdog at `2,410 / 2,435` first steps when `live_makespan_lower_bound_s` reached **`2,461.88 s`** (`+41.05 s` over the `2,420.83 s` guard). `AgentX 64/32` was skipped under the stop-on-failure rule; cleanup verified zero leftover GPU processes or broker reservations. Evidence `d3-r63b-run6c-gpu-2239b1c2/swe-abort-metrics.json:1-53`, `d3-r63b-run6c-gpu-2239b1c2/swe/verdicts.json:1-15`, `d3-r63b-run6c-gpu-2239b1c2/stage-a-report.txt:1-35`, `gpu_v9_20261209T174613Z_2743017/pair-01/swe/clean_joint/policy-events.jsonl:55651`.

- **Live SWE GPU 7 Telemetry through Abort (`Run 6c`) vs `V8.8 (25fbab0)`**:
  - `reuse = 86.04%` (`hbm = 63.88%`, `dram = 22.15%`, `2,411` first steps) vs `V8.8 = 88.11%` (`68.89% / 19.22%`); matched request IDs lost **`+1,592,000`** cached prompt tokens (`+65.90 s` GPU prefill, with `+1,263,936` concentrated in first steps `1,001–2,000`), and transfers rose to **`1,542,346` D2H / `1,128,946` H2D / `413,388` host_evictions** (vs `V8.8`: `1,292,314 / 989,566 / 302,733`).
  - `preemptions = 0`, `future_oracle_reads = 0`, `loser_plans = 0`, `max_winner_plans = 1`, `pos = 772`, `gpu_isolation = 500/500`, `prometheus_counters = 168 scrapes (0 decreases)`.
  - `sched_cpu_ns`: `p50 = 125,515 ns`, `p95 = 325,546 ns`, `p99 = 7,366,255 ns`; `quote_ns`: `p99 = 110,218 ns` (`max = 932,503 ns`).
- **Tri-Party (`Carbon + Opus + Astra`) Forensic Root Causes for `R6.3c`**:
  1. `schedule_batch.py:227` dequeued `request_id` from `state.queued` before `offload.py:299-305` invoked `release_load` + `collect_restored_host`, so batched H2D restore ownership (`state.restored[program]`) was lost.
  2. `note_completion` added total context depth (including ~70% HBM hits) to `context_pages`, depressing `h_hbm` (`median 2.32 s`, hitting the `2.0 s` floor late-run) while `ch` still used hardcoded `5.0 s` rather than marginal `h_hbm`.
  3. `_reset_idle_ratio()` (`scheduler.py:292`) did not clear `policy.previous_forward`, allowing production idle gaps into step calibration (`t0/cb` spikes); `quote()` used wall-clock `perf_counter_ns()` instead of `thread_time_ns()`, and `replay_clean_joint_v91.py:329` retained a legacy `< 1 ms` whole-`schedule()` p99 threshold below vLLM's `3.61 ms` allocator floor.

## R6.3c Run 7c · CPU Gate Pass (`Commit 1c465ce`)

The converged `R6.3c` fixes are committed in DCO-signed `1c465ce21fcd899d67e9a72ebff1362261137853` (`1c465ce`, clean worktree): (1) `hiradix.py` tracks `_load_programs` across `reserve_load` -> `collect_restored_host` (even after `schedule_batch.py` dequeues `request_id`) and credits valid H2D pages to `context_pages`; (2) `clean_joint_v9.py` + `v9.py` count exogenous prompt additions/output completions (`horizons` floor `max(4.0, hbm / (context_flux + hbm / 15))`) and use a fixed `10.0 s` marginal host displacement horizon (`ch = -expm1(-rate * 10.0) * max(0.0, recompute - load)`); (3) `scheduler.py:_reset_idle_ratio()` resets `v9.previous_forward = False`, `NativeV9.quote()` measures `thread_time_ns()`, and `replay_clean_joint_v91.py` enforces live GPU `cpu_p95 < 500,000 ns` and `cpu_p99 < 8,000,000 ns`. Evidence `d3-r63c-run7c-cpu-71d57e88/candidate-commit.txt:1-14`, `d3-r63c-run7c-cpu-71d57e88/validated.patch:1-198`.

- **Static & Integrity**: `v8.py` git blob `93dab54a56a658f744ab3c0e0e18a4a81969242b` (exact `25fbab0`), `v9.py` (`149`) + `clean_joint_v9.py` (`350`) = **`499` lines** (`<= 500`), `ruff check` & `ruff format --check` exit `0` across all `392` files, focused pytest **`105 passed`** (`tests/scheduling/test_clean_joint_v8.py`, `test_clean_joint_v9.py`, `tests/agentcache/mori/test_clean_joint_v8_engine.py`, including 2 new R6.3c regression tests).
- **Stage B Geometry CPU Gate (`taskset -c 124`, solo, 10,000 measured ticks + 500 warmup)**:
  - Gemma (`106,129` slots / `6` groups): `quote_ns.p99 = 7,316 ns` (`< 20,000`), `sched_cpu_ns.p99 = 803,200 ns` (`< 1,000,000`), `loser_plans = 0`, `max_winner_plans = 1`, `grouped_drain_projections = 40`, `preemptions = 0`, `failed_decodes = 0`, `future_oracle_reads = 0`.
  - Qwen3.8 (`1,473` slots / `4` groups): `quote_ns.p99 = 13,655 ns` (`< 20,000`), `sched_cpu_ns.p99 = 824,759 ns` (`< 1,000,000`), `loser_plans = 0`, `max_winner_plans = 1`, `grouped_drain_projections = 40`, `preemptions = 0`, `failed_decodes = 0`, `future_oracle_reads = 0`.
- **SWE 2,435 Unified-Clock Virtual Gate (`taskset -c 124`, solo)**: `passed = true`, `virtual_makespan_s = 3,149.57` (`<= 3,164.17`, `-14.60 s` vs V8.8), `completed = 2,435/2,435`, `preemptions = 0`, `failed_decodes = 0`, `future_oracle_reads = 0`, `loser_plans = 0`, `winner_plans = 1` (`winner_plans_total = 1,886`, `plan_rejections = 284`, `pos = 626`), `decode_batch_size = 1.926`, `d2h_pages = 1,278,180`, `h2d_pages = 959,127`, `turnover_horizon_s = {"hbm": 13.474, "dram": 113.545}`, phases (`idle = 124.55 s`, `prefill = 562.74 s`, `decode = 2,321.52 s`, `dma = 140.76 s`), `quote_ns.p99 = 16,384 ns` (`< 20,000`), `sched_cpu_ns.p95 = 142,935 ns` (`< 500,000`), `sched_cpu_ns.p99 = 4,380,002 ns` (`< 5,000,000`). Evidence `d3-r63c-run7c-cpu-71d57e88/geometry/geometry-summary.json`, `d3-r63c-run7c-cpu-71d57e88/virtual/summary.json`.
- **Stage A GPU Status at `1c465ce` Commit**: Dispatched to Codex Worker B for live L20X validation (`SWE 32/16` + `AgentX 64/32`) under free-GPU `{6, 7}` blackout isolation (results pending).

### R6.3c Run 7c · Stage A L20X GPU 7 SWE 32/16 Results (`1c465ce`)

`SWE 32/16` completed all **2,435 / 2,435** requests (32 tasks) on isolated L20X GPU 7 (`GPU-0e488755`, worker `7`) in **`2,342.501 s`** — beating the `V8.8 (25fbab0)` parity target (`<= 2,396.86 s`, baseline `2,396.83 / 2,421.97 s`) by **`-54.33 s`** and clearing the `2,420.83 s` guard by **`-78.33 s`**. Evidence `d3-r63c-run7c-gpu-2ac60605/stage-a-report.txt:1-37`, `d3-r63c-run7c-gpu-2ac60605/swe/verdicts.json:1-24`, `d3-r63c-run7c-gpu-2ac60605/swe/swe/attempt-01/metrics.json:1-132`.

- **SWE 32/16 Metrics & Gate Verdicts (`1c465ce`, GPU 7)**:
  - `mk_s = 2,342.501 s` (`<= 2,396.86` **Parity PASS**, `<= 2,420.83` **Guard PASS**), `slot_jct_s = 897.91 s`, `common_jct_s = 1,290.60 s`, `out_tps = 193.32 tok/s`, `decode_batch_size = 1.805` (`249,484` decode batches vs V8.8 `1.77`).
  - `hits_pct.total = 87.813%` (`hbm = 66.439%`, `dram = 21.374%`, gate `>= 80%` **PASS**), `gb = {h2d: 1,731.26 GB, d2h: 2,237.48 GB}`, `pos = 777`, `winner_plans_total = 1,747`, `plan_rejections = 0`, `loser_plans = 0`.
  - `preemptions = 0`, `prom_preemptions = 0.0`, `future_oracle_reads = 0`, `prometheus_counters = true` (**PASS**).
  - `sched_cpu_ns`: `p50 = 125,515 ns`, `p95 = 311,744 ns` (`< 500,000` **PASS**), `p99 = 7,053,950 ns` (`< 8,000,000` **PASS**); `quote_ns`: `p99 = 125,515 ns`, `plan_ns`: `p99 = 20,834,917 ns`; `turnover_horizon_s = {"hbm": 13.136, "dram": 107.895}`; `calibration = {"t0": 0.00318, "cb": 0.00207, "s_pf": 5.880, "bw_h2d": 49.22 GB/s, "bw_d2h": 42.94 GB/s}`.
  - `gpu_isolation = false` (**FAIL — telemetry poll timeout only**): `475 / 476` telemetry samples succeeded (`99.79%` coverage) with **0 competing PIDs** (`competing_pids_detected = false`, `unclassified_compute_observations = 0`), while 1 single `nvidia-smi --id=7` poll (`gpu-telemetry.jsonl:67`) exceeded its `12 s` timeout, creating an `18.311 s` unverified gap.
- **AgentX 64/32 & Cleanup**: `AgentX 64/32` was **SKIPPED** under the strict all-gates-pass precondition (`d3-r63c-run7c-gpu-2ac60605/stage-a-report.txt:25`). Post-run audit confirmed `0` owned broker reservations/queued requests/GPU or CPU processes (`d3-r63c-run7c-gpu-2ac60605/cleanup-verification.log:1-12`).

### R6.3c Run 7c · Stage A L20X GPU 7 AgentX 64/32 Abort (`1c465ce`)

`AgentX 64/32` (`--workload agentx64`) was dispatched separately on free L20X GPU 7 (`GPU-0e488755`, broker task `f506f911`, `1c465ce`) ahead of a planned `SWE` telemetry confirmation rerun. At `2,150 / 2,151` first steps (`2,149` native completions), the watchdog triggered an **ABORT** when `live_makespan_lower_bound_s` reached **`2,246.321 s`** (`+18.24 s` above the `2,228.08 s` guard and `+40.30 s` above V8.8 `2,206.02 s`), skipping the confirmation `SWE` run. Evidence `d3-r63c-run7c-agentx-gpu-e18fc19e/stage-a-report.txt:1-27`, `d3-r63c-run7c-agentx-gpu-e18fc19e/agentx-abort-metrics.json:1-94`, `d3-r63c-run7c-agentx-gpu-e18fc19e/cleanup-verification.log:1-9`.

- **AgentX 64/32 Telemetry at Abort (`1c465ce`, GPU 7, `2,150 / 2,151` steps)**:
  - `live_makespan_lower_bound_s = 2,246.321 s` (**Guard/Parity FAIL**), `partial_reuse_pct = 94.540%` (`final_reuse_upper_bound_pct = 94.544%`, `150,188,880 / 158,862,073` tokens; vs V8.8 `94.61%`), `preemptions = 0` (`prom = 0.0`), `future_oracle_reads = 0`.
  - **Scheduler & Quote CPU Spike**: `sched_cpu_ns` (`123,301` calls): `p50 = 177,505 ns`, **`p95 = 3,377,443 ns`** (exceeds `< 500,000 ns` guard by `6.75×`), **`p99 = 15,384,775 ns`** (exceeds `< 8,000,000 ns` guard by `1.92×`, `max = 295,093,368 ns`); `native_quote_ns`: `p50 = 1 ns`, **`p95 = 13,777 ns`**, **`p99 = 404,281 ns`** (`max = 973,698 ns`).
  - `gpu_isolation` unverified at abort (one pre-abort `nvidia-smi` timeout); `0` owned GPU processes or broker reservations remained after cleanup.

## R6.3d Run 8h · CPU Gate Pass & Live GPU Paused (`Commit a1ffb99`)

Following tri-party forensics (`Carbon + Opus + Astra`) on the `1c465ce` `AgentX 64/32` abort (where `batching_gain == 0.0` at `bs = 7.58` caused `80.2 s` stalls on high-hit DRAM returns while limit jitter invalidated `index.offers` / `last_match`), **Run 8g** introduced systems prefix/offer/quote caching plus `d_cover` + `b_dma` DRAM-warm grace (`3,167.76 s` on `SWE CPU_std`, `+3.59 s` over V8.8), and **Run 8h (`a1ffb99ae139714c659ff0d4569921e4a4b172d5` / `a1ffb99`, clean worktree)** converged to the tri-party-approved `R6.3d` candidate (`C3`):
1. **Shared Critical-Path Overlap (`clean_joint_v9.py`)**: Replace `batching_gain` / `d_cover` with `first = min((self.remaining(r) for r in scheduler.running), default=0)` and `gain = min(self.remaining(request), first) * model.t0` (identical to `batching_gain` at `bs == 1`, non-zero at `bs >= 2`).
2. **Epoch-Aligned DRAM-Warm Grace (`clean_joint_v9.py`)**: For `>= 50%` DRAM-only full-suffix returns with `host_free >= needed`, gate bounded `gain = max(gain, b_dma + 1e-9)` behind `wait_thr = max(4.0, b_dma)`.
3. **Line-319 `no_admit` + `released_ready` Skip (`clean_joint_v9.py`)**: Skip `quote()` when `needed <= index.released_ready`, and let `_commit()` rejections fall through with `wake_at = min(wake_at, now + 4.0)` into `self.no_admit` (`plan_rejections` `414 -> 26`).
4. **Systems CPU Churn Fixes (`hiradix.py`, `scheduler.py`)**: Key per-request `index.matches` by `index.prefix_revision`, pop only `request_id` on `forget_v8_child`, skip empty buckets & use C Timsort when `len(changed) > 4` in `quote_orders`, filter `start_step` by `index.reclaimable`, and remove `global_factors.revision` and raw `limit` from `index.offer_revision`.

- **Static & Unit Checks (`d3-r63d-run8h-cpu-e29a7c14`)**: `v8.py` git blob `93dab54a56a658f744ab3c0e0e18a4a81969242b` (exact `25fbab0`), `v9.py` (`149`) + `clean_joint_v9.py` (`351`) = **`500` lines** (`<= 500`), `ruff check` & `ruff format --check` exit `0` across all `392` files, focused pytest **`175 passed`** (`test_clean_joint_v8.py`, `test_clean_joint_v9.py`, `test_clean_joint_v8_engine.py`, `test_hiradix.py`, `test_scheduler.py`). Evidence `d3-r63d-run8h-cpu-e29a7c14/static.log`, `d3-r63d-run8h-cpu-e29a7c14/pytest.log`, `d3-r63d-run8h-cpu-e29a7c14/candidate-commit.txt`.
- **Stage B Geometry CPU Gate (`taskset -c 124`, solo, 10,000 measured ticks + 500 warmup)**:
  - Initial `geometry/` run showed Gemma PASS (`quote p99 = 6,783 ns`, `sched p99 = 801,748 ns`) and Qwen3.8 at `quote p99 = 17,378 ns` with a transient `sched p99 = 1,387,839 ns` (while counts `admissions=19,920`, `winner_plans_total=8,367`, `loser_plans=0` were unchanged). Solo determinism recheck `geometry-recheck/` exited `0` and passed BOTH geometries:
    - Gemma (`106,129` / `6`): `quote_ns.p99 = 6,764 ns` (`< 20,000`), `sched_cpu_ns.p99 = 810,806 ns` (`< 1,000,000`), `loser_plans = 0`, `max_winner_plans = 1`, `preemptions = 0`, `future_oracle_reads = 0`.
    - Qwen3.8 (`1,473` / `4`): `quote_ns.p99 = 12,016 ns` (`< 20,000`), `sched_cpu_ns.p99 = 795,399 ns` (`< 1,000,000`), `loser_plans = 0`, `max_winner_plans = 1`, `preemptions = 0`, `future_oracle_reads = 0`.
- **SWE 2,435 Unified-Clock Virtual Gate (`taskset -c 124`, solo)**: **`passed = true`**, `virtual_makespan_s = 3,073.128 s` (`<= 3,164.17`, **`-91.04 s` vs V8.8**!), `completed = 2,435/2,435`, `preemptions = 0`, `failed_decodes = 0`, `future_oracle_reads = 0`, `loser_plans = 0`, `winner_plans = 1` (`winner_plans_total = 1,558`, `plan_rejections = 26`, `pos = 698`), `decode_batch_size = 1.949`, `d2h_pages = 1,298,689`, `h2d_pages = 974,382`, phases (`idle = 67.72 s`, `prefill = 563.04 s`, `decode = 2,299.36 s`, `dma = 143.01 s`), `quote_ns.p99 = 10,173 ns` (`< 20,000`), `sched_cpu_ns.p95 = 136,875 ns` (`< 500,000`), `sched_cpu_ns.p99 = 3,846,194 ns` (`< 5,000,000`). Evidence `d3-r63d-run8h-cpu-e29a7c14/virtual/summary.json`, `d3-r63d-run8h-cpu-e29a7c14/geometry-recheck/geometry-summary.json`.
- **Calibrated Multi-Workload Virtual Matrix (Non-Gate Diagnostic, Same Commit Policy)**: On calibrated AgentX64 L20X (`121,250 / 121,251` blocks, `64/32`), `R6.3d` (`a1ffb99`) cuts virtual makespan **`-65.17 s`** vs `1c465ce` (`1,883.16 -> 1,817.99 s`), cuts total first-service queue wait by **`84.2%`** (`2,937.6 -> 462.8 s`), eliminates all `>= 60 s` stalls (`14 -> 0`), drops `quote p99` to `1 ns` and `sched p95` to `193.6 µs` (though GC-free virtual `sched p99` remains `9.55 ms` vs live `< 8 ms` gate due to core `allocate_slots` / `block_pool.touch` on 100K-token prompts), while `SWE L20X_realmax` holds parity at `2,613.17 s` (`rej = 4`).
- **Stage A GPU Status (`a1ffb99`)**: **PAUSED before live L20X launch** per user instruction for design/paper review and confirmation on whether to launch `AgentX 64/32` + `SWE 32/16` directly or optimize `block_pool.touch` first.
