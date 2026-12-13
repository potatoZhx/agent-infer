# Gemma 3 12B IT AgentX 40/20 Cell B · CleanJoint attempt 01

## Outcome

**Aborted during replay on L20X GPU 1.** The replay recorded **910 valid responses out of 1,402 planned requests** and **16 completed programs out of 40**. There were **954 sends, 954 response records, and 44 invalid responses**. The final valid response arrived at **3,351.465080 s**. EngineCore received SIGTERM at **17:00:02 CST**, approximately **3,352.45 s** after replay start, and recorded **17 in-flight aborts**. The API later reported EngineDeadError. The replay has no window-end event or valid makespan. Evidence `gemma3-40x20-cellB-clean_joint-01/events.jsonl:1-2930`, `gemma3-40x20-cellB-clean_joint-01/events.jsonl:2853-2855`, `gemma3-40x20-cellB-clean_joint-01/engine.log:1956-1962`, `gemma3-40x20-cellB-clean_joint-01/engine.log:2024-2037`, `gemma3-40x20-cellB-clean_joint-01.terminal-audit.log:11-13`.

The experiment produced two launches. The first passed readiness and ended before replay because of a missing Python dependency. The recovered launch passed readiness and ran until the engine shutdown. Its measurements below cover the observed partial window. Evidence `gemma3-40x20-cellB-clean_joint-01.pre-replay-failure-20261210T1554CST/client.log:1-8`, `gemma3-40x20-cellB-clean_joint-01.recovery.log:1-20`, `gemma3-40x20-cellB-clean_joint-01.checkpoints.log:8-23`.

## Reservation, environment, and startup

| Launch | Scheduler reservation | Result | Evidence |
| --- | --- | --- | --- |
| Initial | GPU 7, 15:49:35 CST | Ready with 49,152 blocks. Standalone probe completed. Client exited 1 on missing `orjson`, before `window_start`. | `gemma3-40x20-cellB-clean_joint-01.pre-replay-failure-20261210T1554CST/gemma3-40x20-cellB-clean_joint-01.scheduler.log:9-12`, `gemma3-40x20-cellB-clean_joint-01.pre-replay-failure-20261210T1554CST/ready.metrics:567-567`, `gemma3-40x20-cellB-clean_joint-01.pre-replay-failure-20261210T1554CST/probe.json:14-23`, `gemma3-40x20-cellB-clean_joint-01.pre-replay-failure-20261210T1554CST/process-exits.json:1-5` |
| Recovered | GPU 1, 16:00:02 CST | Ready with 49,152 blocks and 49,151 usable slots. Replay began at 16:04:09.552734 CST. EngineCore received SIGTERM at 17:00:02 CST. | `gemma3-40x20-cellB-clean_joint-01.scheduler.log:8-10`, `gemma3-40x20-cellB-clean_joint-01.broker.log:1-2`, `gemma3-40x20-cellB-clean_joint-01/ready.metrics:567-567`, `gemma3-40x20-cellB-clean_joint-01/events.jsonl:1-1`, `gemma3-40x20-cellB-clean_joint-01/engine.log:1960-1962` |

I installed `orjson==3.11.9` in the requested venv, matching the version present in the archived baseline client's interpreter. The package diff recorded one addition. The CPU preflight validated the frozen workload digests, the 40-program roster, concurrency 20, and 1,402 planned requests. It rendered the first, longest, and last prompts at 441, 117,835, and 95,036 tokens. I archived the failed launch artifacts and start marker before rerunning attempt 01 into a fresh directory with the requested name. Evidence `gemma3-40x20-cellB-clean_joint-01.recovery.log:1-20`, `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-07/client.command:1-1`.

The recovered launch used the following scheduler command with `PYTHONDONTWRITEBYTECODE=1`. `gpu status --json` showed GPU 1 as `AVAILABLE`, model L20X, with zero compute processes. GPU 1 was reserved from 16:00:02 until 17:00:28 CST, outside the 23:00–05:00 CST restricted window. Evidence `gemma3-40x20-cellB-clean_joint-01.scheduler.log:3-10`, `gemma3-40x20-cellB-clean_joint-01/health.jsonl:1-3`, `gemma3-40x20-cellB-clean_joint-01.terminal-audit.log:2-3`.

```bash
gpu run --nonblock --gpus 1 --gpu-ids 1 --note gemma3-40x20-cellB-clean_joint-01 -- \
  /data/zx-envs/agentinfer-vllm-0.31.0/bin/python \
  /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/run_stage_b_clean_joint.py \
  gemma3-40x20-cellB clean_joint 01
```

The contract recorded revision `61eb36b8011f0d9800ff3d068b4a5b272a7ffbdf`, Gemma 3 12B IT, `hybrid_p0=true`, `clean_joint=true`, context 131,072, device KV budget 51,539,607,552 bytes, and host KV budget 111,247,360,000 bytes. The vLLM command specified 16-token blocks, 128 maximum sequences, and an 8,192-token batch cap. The strict startup gate computes usable slots as `num_gpu_blocks - 1`. Evidence `gemma3-40x20-cellB-clean_joint-01/contract.json:2-18`, `gemma3-40x20-cellB-clean_joint-01/engine.command:1-1`, `gemma3-40x20-cellB-clean_joint-01/ready.metrics:567-567`, `run_stage_b_clean_joint.py:60-65`, `run_stage_b_clean_joint.py:252-263`.

Replay cohort SHA-256 was `7e53f307af91783691c7da623329eef27e0202accc4c17c90cbd89e467b3da90` and plan fingerprint was `b2461b95d6c819e58808056842201631b71e60425ea74a86e20c565565b5c2cf`. All 954 observed sends matched each archived baseline by source request key, input and output targets, and rendered prompt hash. Evidence `gemma3-40x20-cellB-clean_joint-01/events.jsonl:1-2930`, `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/events.jsonl:1-4308`, `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/events.jsonl:1-4308`, `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-07/events.jsonl:1-4400`.

## Partial measurements

The recovered launch has no `summary.json`, `terminal.metrics`, or `process-exits.json`. The last successful full Prometheus scrape is the **16:59:19.969492 CST** block in `engine.metrics`. The next scrape logged connection refused. Its parsed counterpart is `metrics.jsonl` row 55. Each time histogram counted **902 requests**, including the startup probe. These cumulative sums measure request-seconds across concurrent requests and end before engine shutdown. Evidence `gemma3-40x20-cellB-clean_joint-01.terminal-audit.log:11-11`, `gemma3-40x20-cellB-clean_joint-01/engine.metrics:34950-35588`, `gemma3-40x20-cellB-clean_joint-01/metrics.jsonl:55-55`, `gemma3-40x20-cellB-clean_joint-01/engine.metrics:35391-35392`, `gemma3-40x20-cellB-clean_joint-01/engine.metrics:35449-35450`, `gemma3-40x20-cellB-clean_joint-01/engine.metrics:35478-35479`, `gemma3-40x20-cellB-clean_joint-01/probe.json:14-23`.

| Metric | Exact observation or stated rounding | Evidence |
| --- | ---: | --- |
| Σ_q, `request_queue_time_seconds_sum` | 26,032.10168166645 request·s | `gemma3-40x20-cellB-clean_joint-01/engine.metrics:35391-35392` |
| Σ_pf, `request_prefill_time_seconds_sum` | 994.8310013283044 request·s | `gemma3-40x20-cellB-clean_joint-01/engine.metrics:35449-35450` |
| Σ_dec, `request_decode_time_seconds_sum` | 26,855.080425532535 request·s | `gemma3-40x20-cellB-clean_joint-01/engine.metrics:35478-35479` |
| HBM hit share | 4.47075% (2,840,384 / 63,532,585 query tokens) | `gemma3-40x20-cellB-clean_joint-01/engine.metrics:35042-35048` |
| External hit share | 69.75870% (44,319,504 / 63,532,585 query tokens) | `gemma3-40x20-cellB-clean_joint-01/engine.metrics:35042-35060` |
| Total hit share | 74.22945% (47,159,888 / 63,532,585 query tokens) | `gemma3-40x20-cellB-clean_joint-01/engine.metrics:35042-35060` |
| H2D blocks completed at last scrape | 1,948,097 | `gemma3-40x20-cellB-clean_joint-01/engine.metrics:34989-34991` |
| H2D blocks scheduled through shutdown | 1,961,379 | `gemma3-40x20-cellB-clean_joint-01/engine.log:2014-2014` |
| D2H blocks scheduled through shutdown | 876,835 | `gemma3-40x20-cellB-clean_joint-01/engine.log:2014-2014` |
| Preemptions | 0 through shutdown | `gemma3-40x20-cellB-clean_joint-01/engine.metrics:35078-35078`, `gemma3-40x20-cellB-clean_joint-01/engine.log:2014-2014` |
| Replay SM at 0%, before SIGTERM | 9.59808% (160 / 1,667 samples) | `gemma3-40x20-cellB-clean_joint-01/physical.tsv:125-1791`, `gemma3-40x20-cellB-clean_joint-01/events.jsonl:1-1`, `gemma3-40x20-cellB-clean_joint-01/engine.log:1960-1960` |
| Replay mean sampled SM, before SIGTERM | 45.89202% | `gemma3-40x20-cellB-clean_joint-01/physical.tsv:125-1791` |
| Peak device memory, two-second NVML | 76,213.06 MiB | `gemma3-40x20-cellB-clean_joint-01/physical.tsv:1790-1792` |
| Peak device memory, runner health | 75,609 MiB | `gemma3-40x20-cellB-clean_joint-01/health.jsonl:57-57` |
| TTFT P50 / P95 / P99 / max among valid responses | 5.29 / 179.56 / 261.71 / 316.77 s | `gemma3-40x20-cellB-clean_joint-01/events.jsonl:1-2853`, `gemma3-40x20-cellB-clean_joint-01/events.jsonl:1987-1987` |
| Mean JCT among 16 completed programs | 1,734.01 s | `gemma3-40x20-cellB-clean_joint-01/events.jsonl:1-2930` |

HBM, external, and total hit shares use `prefix_cache_queries_total` as the denominator, as in the baseline report. External cache hit share conditional on an external lookup was **73.02339%** (44,319,504 / 60,692,201). The observer samples NVML GPU utilization every two seconds. Replay 0%-SM includes samples from `window_start` up to the first SIGTERM timestamp, excluding shutdown samples. Evidence `gemma3-40x20-cellB-clean_joint-01/engine.metrics:35042-35060`, `../../mori-hybrid-safe-20261207/codex_attempt07_report.md:34-41`, `../../qwen38-agentx64-mori-20261201/observe.py:21-34`, `gemma3-40x20-cellB-clean_joint-01/physical.tsv:125-1792`.

## CleanJoint hybrid counters

EngineCore emitted this counter record during teardown at 17:00:04 CST. The transfer counters count connector metadata blocks and batches scheduled by the hybrid scheduler. The vLLM H2D series counts finished loads at scrape time. The available D2H gauge reports pending stores, which was zero at the last successful scrape. A cumulative completed-D2H series is unavailable. Evidence `gemma3-40x20-cellB-clean_joint-01/engine.log:2014-2014`, `gemma3-40x20-cellB-clean_joint-01/engine.metrics:34989-35000`, `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-hybrid/agentinfer/agentcache/mori/engine/hybrid_scheduler.py:391-397`, `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-hybrid/agentinfer/agentcache/mori/engine/hybrid_scheduler.py:467-473`.

| Counter | Count |
| --- | ---: |
| `preemptions` | 0 |
| `h2d_blocks` | 1,961,379 |
| `d2h_blocks` | 876,835 |
| `h2d_batches` | 608 |
| `d2h_batches` | 2,632 |
| `physical_admission_rejections` | 243,030 |
| `running_allocation_deferrals` | 838 |
| `economic_admission_rejections` | 11,736 |
| `allocation_failures` | 735 |

Physical admission rejections dominated the scheduler's rejection counters. These are decision counts over scheduling steps, so the same waiting request can contribute multiple increments. The runner's minute samples peaked at **98.78334% KV occupancy**, and the last successful scrape recorded **10 running and 8 waiting**. The final pre-signal server log at 16:59:53 still showed **9 running and 8 waiting** with **65.1 generation tokens/s**. Evidence `gemma3-40x20-cellB-clean_joint-01/metrics.jsonl:19-19`, `gemma3-40x20-cellB-clean_joint-01/engine.metrics:35024-35027`, `gemma3-40x20-cellB-clean_joint-01/engine.log:1956-1962`, `gemma3-40x20-cellB-clean_joint-01/engine.log:2014-2014`, `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-hybrid/agentinfer/agentcache/mori/engine/hybrid_scheduler.py:261-299`.

## Historical Cell B baselines

The baseline makespans and preemptions were verified directly from each archived summary and also agree with the attempt 07 report. CleanJoint measurements above are partial and are excluded from completed-run makespan comparisons. Evidence `../../mori-hybrid-safe-20261207/codex_attempt07_report.md:50-53`, `../../mori-hybrid-safe-20261207/codex_attempt07_report.md:66-69`, `gemma3-40x20-cellB-clean_joint-01.terminal-audit.log:11-12`.

| Completed arm | Makespan | Preemptions | HBM | External | Total | H2D blocks | Replay 0% SM | Exact numeric baseline evidence |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Vanilla | 3,038.60 s | 15 | 11.51% | 66.12% | 77.63% | 4,607,136 | 2.46% | `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-vanilla-01/summary.json:4-21` |
| PT | 3,114.32 s | 1 | 25.73% | 53.99% | 79.72% | 3,734,411 | 4.62% | `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-pt-01/summary.json:4-21` |
| MORI 07 | 5,226.46 s | 0 | 18.03% | 52.33% | 70.36% | 2,018,028 | 16.26% | `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-07/summary.json:4-21` |

## Failure chronology and cleanup

- The last valid response completed approximately **0.98 s** before the first SIGTERM timestamp. The longest pre-shutdown gap between first-token, valid-response, or program-finish events was **19.94 s**. The run was making progress at shutdown. Evidence `gemma3-40x20-cellB-clean_joint-01/events.jsonl:2415-2419`, `gemma3-40x20-cellB-clean_joint-01/events.jsonl:2853-2854`, `gemma3-40x20-cellB-clean_joint-01/engine.log:1953-1962`.
- Events after SIGTERM contained 17 HTTP 200 responses with shortened output and failed token matches, 18 HTTP 200 responses with streamed engine errors, two HTTP 500 responses, and seven connection failures. The first shortened completion returned 134 of 151 target tokens. There were 48 successful actor releases and one release error. Evidence `gemma3-40x20-cellB-clean_joint-01/events.jsonl:2855-2930`, `gemma3-40x20-cellB-clean_joint-01/events.jsonl:2887-2887`, `gemma3-40x20-cellB-clean_joint-01.terminal-audit.log:12-13`.
- The startup log includes cached Triton cubin reload warnings. The engine reconstructed the AOT artifacts, completed CUDA graph capture, and accepted replay traffic. The EngineCore signal occurred at the same wall-clock second as the reservation start one hour earlier. The launch specified no scheduler timeout, and the installed scheduler help describes SIGINT for its configurable timeout. The signal sender remains unverified. The attempt ended without a verified recovery for this shutdown. Evidence `gemma3-40x20-cellB-clean_joint-01/engine.log:47-95`, `gemma3-40x20-cellB-clean_joint-01/engine.log:1960-1962`, `gemma3-40x20-cellB-clean_joint-01.scheduler.log:9-10`, `gemma3-40x20-cellB-clean_joint-01.terminal-audit.log:9-10`, `gemma3-40x20-cellB-clean_joint-01.terminal-audit.log:15-15`.
- The 58 health samples recorded zero foreign GPU PIDs and zero failed GPU queries. The broker released the reservation at 17:00:28.646 CST. The surviving API process remained in shutdown after EngineCore exited. I verified its ownership and terminated it, then checked that the runner, EngineCore, client, observer, and API PIDs had all exited. Evidence `gemma3-40x20-cellB-clean_joint-01/health.jsonl:1-58`, `gemma3-40x20-cellB-clean_joint-01.checkpoints.log:2-23`, `gemma3-40x20-cellB-clean_joint-01/engine.log:3397-3407`, `gemma3-40x20-cellB-clean_joint-01.terminal-audit.log:2-6`, `gemma3-40x20-cellB-clean_joint-01.terminal-audit.log:14-14`.
- My external supervisor stopped after the engine failure when its invalid-response counter tried to sum an error string. The audit reconstructed the terminal state from durable artifacts and scheduler status. The tracked Stage B worktree was clean at the same revision after cleanup. Evidence `gemma3-40x20-cellB-clean_joint-01.terminal-audit.log:5-12`, `gemma3-40x20-cellB-clean_joint-01/events.jsonl:2855-2930`, `gemma3-40x20-cellB-clean_joint-01/engine.log:1960-1962`.

Evidence paths are relative to this report unless given as absolute paths.
