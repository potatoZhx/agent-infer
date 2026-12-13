# Qwen3.8-27B AgentX 64/32 · CleanJoint v2.1d Attempt 01

Attempt 01 completed 2,151 requests across 64 programs in **9,566.39 s** with zero invalid responses and **1,483 usable GPU slots**. `qwen38-64x32-v2-clean_joint-01.terminal-audit.log:1-18`, `qwen38-64x32-v2-clean_joint-01/ready.metrics:567-567`, `qwen38-64x32-v2-clean_joint-01/events.jsonl:1-6720`.

**Validity: failed.** GPU ownership assertion failed. The ownership gate prevented summary.json from being written. The replay measurements below are descriptive. `qwen38-64x32-v2-clean_joint-01/health.jsonl:1-68`, `run_stage_b_v2.py:95-117`, `qwen38-64x32-v2-clean_joint-01.gpu-run.log:1-15`.

## Probe and run contract

Probe 01 passed external restore, full external coverage of both shared boundaries, cold/restored continuation bit parity on both branches, and distinct cold outputs. The shared boundary was 12,544 tokens. The probe had 1,483 usable GPU slots. `probe-v2-qwen38-01/generation-host.json:1-185`, `probe-v2-qwen38-01/ready.metrics:567-567`.

| Branch | Prompt tokens | Continuation tokens | Pressure requests | Cold / restored cached tokens | External hit tokens | H2D blocks |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 12558 | 16 | 12 | 0 / 12,544 | 12544 | 19 |
| 2 | 12556 | 16 | 12 | 0 / 12,544 | 12544 | 19 |

`probe-v2-qwen38-01/generation-host.json:1-185`.

Both submissions verified a clean worktree at `72fc311ab517845f4d0ddb86d80ce0b511237d09`. CleanJoint v9 ran with 32 replay slots and 111,247,360,000 host KV bytes. The plan fingerprint, cohort fingerprint, and all 2,151 per-request pairing keys matched every baseline. `probe-v2-qwen38-01.preflight.log:1-7`, `qwen38-64x32-v2-clean_joint-01.preflight.log:1-7`, `qwen38-64x32-v2-clean_joint-01/contract.json:1-20`, `qwen38-64x32-v2-clean_joint-01/events.jsonl:1-1`.

```bash
/usr/bin/gpu run -g 1 -t 30m -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe_qwen38_v2.py 01
/usr/bin/gpu run -g 1 -t 3h -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/run_stage_b_v2.py qwen38-64x32 clean_joint 01
```

`probe-v2-qwen38-01.gpu-run.log:1-3`, `qwen38-64x32-v2-clean_joint-01.gpu-run.log:1-3`.

## Performance and cache

The HBM and external hit rates use the same prefix-query token denominator. The total hit rate adds both hit-token counts before division. H2D counts completed restores. The connector exports store admission and pending-store metrics. Completed D2H counts are unavailable. `GEMMA3_CELLB_V2_ATTEMPT05_REPORT.md:20-31`, `/data/zx-envs/agentinfer-vllm-0.31.0/lib/python3.12/site-packages/vllm/v1/simple_kv_offload/metrics.py:185-221`.

| Arm | Makespan (s) | Preemptions | HBM hit | External hit | Total hit | H2D blocks | D2H blocks | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CleanJoint v2.1d (01) | 9,566.39 | 0 | 25.63% | 37.01% | 62.64% | 38,839 | — | `qwen38-64x32-v2-clean_joint-01/events.jsonl:1-6720`, `qwen38-64x32-v2-clean_joint-01/terminal.metrics:41-128` |
| Vanilla | 12,535.68 | 55 | 10.42% | 35.34% | 45.76% | 75,775 | — | `../../qwen38-agentx64-mori-20261201/vllm-03/events.jsonl:1-6583`, `../../qwen38-agentx64-mori-20261201/vllm-03/engine.metrics:136638-136725` |
| PT | 6,845.13 | 23 | 15.67% | 63.74% | 79.41% | 135,517 | — | `../../qwen38-agentx64-mori-20261201/pt-04/events.jsonl:1-6583`, `../../qwen38-agentx64-mori-20261201/pt-04/engine.metrics:74886-74973` |
| MORI 04 | 6,306.90 | 0 | 15.79% | 66.64% | 82.43% | 139,355 | — | `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/events.jsonl:1-6720`, `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/terminal.metrics:41-128` |
| MORI 05 | 6,568.14 | 0 | 1.51% | 79.62% | 81.13% | 166,414 | — | `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/events.jsonl:1-6720`, `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/terminal.metrics:41-128` |
| MORI 08 | 6,614.93 | 0 | 69.67% | 11.31% | 80.97% | 13,845 | — | `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/events.jsonl:1-6720`, `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/terminal.metrics:41-128` |

| Baseline | Attempt 01 makespan change (s) | Change | Evidence |
| --- | --- | --- | --- |
| Vanilla | -2,969.29 | -23.69% | `qwen38-64x32-v2-clean_joint-01/events.jsonl:1-6720`, `../../qwen38-agentx64-mori-20261201/vllm-03/events.jsonl:1-6583` |
| PT | +2,721.26 | +39.75% | `qwen38-64x32-v2-clean_joint-01/events.jsonl:1-6720`, `../../qwen38-agentx64-mori-20261201/pt-04/events.jsonl:1-6583` |
| MORI 04 | +3,259.49 | +51.68% | `qwen38-64x32-v2-clean_joint-01/events.jsonl:1-6720`, `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/events.jsonl:1-6720` |
| MORI 05 | +2,998.25 | +45.65% | `qwen38-64x32-v2-clean_joint-01/events.jsonl:1-6720`, `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/events.jsonl:1-6720` |
| MORI 08 | +2,951.45 | +44.62% | `qwen38-64x32-v2-clean_joint-01/events.jsonl:1-6720`, `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/events.jsonl:1-6720` |

Attempt 01 recorded 40,751,536 HBM hit tokens and 58,831,360 external hit tokens over 158,974,815 prefix-query tokens. `qwen38-64x32-v2-clean_joint-01/terminal.metrics:92-110`.

Vanilla and PT use the named terminal scrape from `engine.metrics` for cumulative counters. The other arms use `terminal.metrics`. All six ready scrapes report 1,484 blocks, or 1,483 usable slots. `run_stage_b_v2.py:60-65`. `qwen38-64x32-v2-clean_joint-01/ready.metrics:567-567`, `../../qwen38-agentx64-mori-20261201/vllm-03/engine.metrics:571-571`, `../../qwen38-agentx64-mori-20261201/pt-04/engine.metrics:571-571`, `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/ready.metrics:567-567`, `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/ready.metrics:567-567`, `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/ready.metrics:567-567`.

Engine decode counters include the preflight completion. Client decode totals use replay responses. `../../qwen38-agentx64-mori-20261201/client.py:45-58`.

## Replay GPU utilization

SM is NVML GPU utilization. The table uses two-second samples with Unix timestamps inside the replay window. `../../qwen38-agentx64-mori-20261201/observe.py:21-33`.

| Arm | Samples | Mean SM | 0% SM | 1–89% SM | ≥90% SM | Evidence |
| --- | --- | --- | --- | --- | --- | --- |
| CleanJoint v2.1d (01) | 4,759 | 98.43% | 1.47% | 0.36% | 98.17% | `qwen38-64x32-v2-clean_joint-01/physical.tsv:146-4904` |
| Vanilla | 6,244 | 97.35% | 2.39% | 0.64% | 96.97% | `../../qwen38-agentx64-mori-20261201/vllm-03/physical.tsv:104-6347` |
| PT | 3,420 | 96.79% | 3.07% | 0.29% | 96.64% | `../../qwen38-agentx64-mori-20261201/pt-04/physical.tsv:103-3522` |
| MORI 04 | 3,137 | 97.34% | 2.26% | 1.31% | 96.43% | `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/physical.tsv:90-3226` |
| MORI 05 | 3,263 | 95.82% | 1.90% | 6.74% | 91.36% | `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/physical.tsv:100-3362` |
| MORI 08 | 3,293 | 97.82% | 2.03% | 0.39% | 97.57% | `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/physical.tsv:101-3393` |

Attempt 01 had 70, 17, and 4,672 samples in the three utilization bins, with 139,708.56 MiB peak GPU memory use in the replay samples. `qwen38-64x32-v2-clean_joint-01/physical.tsv:146-4904`.

Health telemetry recorded foreign GPU PID(s) [3456100, 3779407, 3880025, 3895707, 3994898] in 15/160 samples. Mean SM was 96.45% overall and 97.96% in replay, with 5/160 and 3/157 zero-SM samples, respectively. Peak sampled GPU memory was 130,369 MiB. `qwen38-64x32-v2-clean_joint-01/health.jsonl:1-160`.

## Latency and decode

TTFT uses the runner's percentile convention. TPOT is response latency minus TTFT, divided by output tokens minus one, for responses with at least two output tokens. TPOT P95 uses inclusive interpolation. Client Σdec sums response latency minus TTFT in request-seconds. Engine Σdec uses the terminal Prometheus decode-time sum. `run_stage_b_v2.py:91-115`, `GEMMA3_CELLB_V2_ATTEMPT05_REPORT.md:62-68`.

| Arm | Mean JCT (s) | TTFT P50 / P95 / P99 / max (s) | TPOT P50 / P95 (ms) | Client Σdec (s) | Engine Σdec (s) | Evidence |
| --- | --- | --- | --- | --- | --- | --- |
| CleanJoint v2.1d (01) | 4,106.77 | 42.28 / 203.83 / 482.69 / 1111.55 | 107.104 / 227.412 | 94,318.19 | 94,099.39 | `qwen38-64x32-v2-clean_joint-01/events.jsonl:88-6717`, `qwen38-64x32-v2-clean_joint-01/terminal.metrics:529-529` |
| Vanilla | 5,583.20 | 93.07 / 163.01 / 178.50 / 196.30 | 184.530 / 402.910 | 158,989.11 | 159,032.08 | `../../qwen38-agentx64-mori-20261201/vllm-03/events.jsonl:96-6581`, `../../qwen38-agentx64-mori-20261201/vllm-03/engine.metrics:137126-137126` |
| PT | 2,762.88 | 1.99 / 313.69 / 328.02 / 344.53 | 69.858 / 212.338 | 74,085.44 | 74,125.87 | `../../qwen38-agentx64-mori-20261201/pt-04/events.jsonl:92-6581`, `../../qwen38-agentx64-mori-20261201/pt-04/engine.metrics:75374-75374` |
| MORI 04 | 2,495.19 | 10.41 / 224.77 / 299.23 / 343.24 | 69.617 / 156.149 | 64,582.08 | 64,304.72 | `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/events.jsonl:91-6717`, `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/terminal.metrics:529-529` |
| MORI 05 | 2,621.85 | 10.88 / 208.11 / 326.11 / 416.51 | 80.920 / 161.168 | 72,937.70 | 72,625.36 | `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/events.jsonl:91-6717`, `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/terminal.metrics:529-529` |
| MORI 08 | 2,672.52 | 0.47 / 101.93 / 1251.73 / 3255.25 | 62.543 / 179.377 | 66,515.66 | 66,431.95 | `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/events.jsonl:120-6717`, `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/terminal.metrics:529-529` |

## Per-request cache recovery

Pairs match workload and cohort fingerprints, source key, request ID, and input and output token counts. Weighted hit-share change divides net response-cached tokens by paired input tokens. `GEMMA3_CELLB_V2_ATTEMPT03_REPORT.md:51-58`.

| Baseline | Paired | Gained / same / lost | Zero to hit / hit to zero | Gross gained / lost tokens | Net tokens | Weighted change | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Vanilla | 2,151 | 481 / 1,560 / 110 | 474 / 108 | 34,854,288 / 8,016,400 | +26,837,888 | +16.88 pp | `qwen38-64x32-v2-clean_joint-01/events.jsonl:1-6720`, `../../qwen38-agentx64-mori-20261201/vllm-03/events.jsonl:1-6583` |
| PT | 2,151 | 80 / 1,643 / 428 | 77 / 427 | 5,690,272 / 32,344,704 | -26,654,432 | -16.77 pp | `qwen38-64x32-v2-clean_joint-01/events.jsonl:1-6720`, `../../qwen38-agentx64-mori-20261201/pt-04/events.jsonl:1-6583` |
| MORI 04 | 2,151 | 62 / 1,630 / 459 | 53 / 457 | 3,596,208 / 35,048,720 | -31,452,512 | -19.78 pp | `qwen38-64x32-v2-clean_joint-01/events.jsonl:1-6720`, `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/events.jsonl:1-6720` |
| MORI 05 | 2,151 | 92 / 1,628 / 431 | 43 / 429 | 3,005,856 / 32,398,800 | -29,392,944 | -18.49 pp | `qwen38-64x32-v2-clean_joint-01/events.jsonl:1-6720`, `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/events.jsonl:1-6720` |
| MORI 08 | 2,151 | 104 / 1,560 / 487 | 101 / 485 | 7,648,704 / 36,790,768 | -29,142,064 | -18.33 pp | `qwen38-64x32-v2-clean_joint-01/events.jsonl:1-6720`, `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/events.jsonl:1-6720` |

## Engine log and GPU release

Peak logged GPU KV usage was **94.2%** across 951 throughput samples. The terminal Prometheus scrape counted **0 preemptions**. The engine log had 0 explicit preemption messages, 0 ERROR, FATAL or CUDA-error lines, 11 traceback headers, and 0 HTTP 4xx/5xx response lines. `qwen38-64x32-v2-clean_joint-01/engine.log:433-433`, `qwen38-64x32-v2-clean_joint-01/engine.log:1-4951`, `qwen38-64x32-v2-clean_joint-01/terminal.metrics:128-128`.

The engine log recorded 10 other warning-level messages. `qwen38-64x32-v2-clean_joint-01/engine.log:1-4951`.

TorchInductor logged 11 missing-cubin warnings at startup. `qwen38-64x32-v2-clean_joint-01/engine.log:113-192`.

- `(EngineCore pid=3696734) WARNING 12-11 09:08:46 [qwen_gdn_linear_attn.py:184] FlashInfer GDN prefill is JIT-compiled; first run may take a while. Set --gdn-prefill-backend triton to skip JIT.` `qwen38-64x32-v2-clean_joint-01/engine.log:20-20`.

- `<frozen importlib._bootstrap_external>:1301: FutureWarning: The cuda.cudart module is deprecated and will be removed in a future release, please switch to use the cuda.bindings.runtime module instead.` `qwen38-64x32-v2-clean_joint-01/engine.log:25-25`.

- `<frozen importlib._bootstrap_external>:1301: FutureWarning: The cuda.nvrtc module is deprecated and will be removed in a future release, please switch to use the cuda.bindings.nvrtc module instead.` `qwen38-64x32-v2-clean_joint-01/engine.log:26-26`.

- `(EngineCore pid=3696734) WARNING 12-11 09:09:56 [base.py:209] Initializing KVConnectorBase_V1. This API is experimental and subject to change in the future as we iterate the design.` `qwen38-64x32-v2-clean_joint-01/engine.log:204-204`.

- `(EngineCore pid=3696734) WARNING 12-11 09:11:29 [scheduler.py:245] Using custom scheduler class agentinfer.agentcache.mori.bridge.MoriAsyncSchedulerBridge. This scheduler interface is not public and compatibility may not be maintained. If you have subclassed Scheduler instead of AsyncScheduler, you will see degraded performance due to async scheduling being disabled.` `qwen38-64x32-v2-clean_joint-01/engine.log:218-218`.

- `(EngineCore pid=3696734) WARNING 12-11 09:11:29 [base.py:209] Initializing KVConnectorBase_V1. This API is experimental and subject to change in the future as we iterate the design.` `qwen38-64x32-v2-clean_joint-01/engine.log:222-222`.

- `(APIServer pid=3688380) WARNING 12-11 09:11:30 [model.py:1850] Default vLLM sampling parameters have been overridden by the model's 'generation_config.json': '{'temperature': 1.0, 'top_k': 20, 'top_p': 0.95}'. If this is not intended, please relaunch vLLM instance with '--generation-config vllm'.` `qwen38-64x32-v2-clean_joint-01/engine.log:228-228`.

- `(APIServer pid=3688380) WARNING 12-11 11:51:02 [utils.py:658] [shutdown] Process manager: force killing remaining processes count=1` `qwen38-64x32-v2-clean_joint-01/engine.log:4939-4939`.

- `(APIServer pid=3688380) WARNING 12-11 11:51:02 [utils.py:663] [shutdown] Process manager: force killing remaining process EngineCore pid 3696734` `qwen38-64x32-v2-clean_joint-01/engine.log:4940-4940`.

- `/usr/lib/python3.12/multiprocessing/resource_tracker.py:279: UserWarning: resource_tracker: There appear to be 1 leaked semaphore objects to clean up at shutdown` `qwen38-64x32-v2-clean_joint-01/engine.log:4950-4950`.

The stall guard examined newly written events and engine logs every 15 seconds and recorded checkpoints approximately once per minute. The final checkpoint recorded 2,151 responses, zero failures, and 64 completed programs. `qwen38-64x32-v2-clean_joint-01.checkpoints.jsonl:1-171`, `qwen38-64x32-v2-clean_joint-01/stall_guard.py:98-111`.

The final audit found 0 live owned processes and 0 compute contexts on GPU 0 after scheduler exit 1. `qwen38-64x32-v2-clean_joint-01.terminal-audit.log:1-18`.

Full-precision metrics and their raw artifact line numbers are in `qwen38-64x32-v2-clean_joint-01/report-metrics.json`.

The first post-exit check observed the scheduler helper and its nvidia-smi subprocess. Both had exited by the follow-up. The first check and follow-up each recorded zero compute contexts. `qwen38-64x32-v2-clean_joint-01.terminal-audit.log:1-18`.
