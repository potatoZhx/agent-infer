# Qwen3.8-27B AgentX 64/32 · CleanJoint v2.2 Attempt 02

Attempt 02 completed **2,151 requests across 64 programs** in **6,103.79 s** with zero invalid or failed responses, zero GPU ownership violations and **1,483 usable GPU slots**. `qwen38-64x32-v2-clean_joint-02/summary.json:1-24`, `qwen38-64x32-v2-clean_joint-02/events.jsonl:1-6720`, `qwen38-64x32-v2-clean_joint-02/health.jsonl:1-104`.

## Probe and run contract

Probe 02 passed all five gates. External restore, full external coverage of both shared boundaries, bit-identical cold and restored continuations, and distinct cold outputs all evaluated true. The shared boundary was 12,544 tokens and the probe had 1,483 usable GPU slots. `probe-v2-qwen38-02/generation-host.json:1-185`, `probe-v2-qwen38-02/ready.metrics:567-567`, `probe-v2-qwen38-02.gates.log:1-12`.

| Branch | Prompt tokens | Continuation tokens | Pressure requests | Cold / restored cached tokens | External hit tokens | H2D blocks |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 12558 | 16 | 12 | 0 / 12,544 | 12,544 | 19 |
| 2 | 12556 | 16 | 12 | 0 / 12,544 | 12,544 | 19 |

`probe-v2-qwen38-02/generation-host.json:1-185`.

Both submissions verified a clean worktree at `90889ba92fa79d1a3e673801bc7e560a8419aa91` and a single eligible GPU. Attempt 02 replay used GPU 2, 32 concurrent program slots, a 131,072-token context and 111,247,360,000 host KV bytes. `probe-v2-qwen38-02.preflight.log:1-113`, `qwen38-64x32-v2-clean_joint-02.preflight.log:1-123`, `qwen38-64x32-v2-clean_joint-02/contract.json:1-20`.

The plan fingerprint, cohort fingerprint and all 2,151 request pairing keys matched across the seven arms. `qwen38-64x32-v2-clean_joint-02/events.jsonl:1-1`, `qwen38-64x32-v2-clean_joint-02/report-metrics.json:1-3232`.

```bash
/usr/bin/gpu run -G 2 -t 30m -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe_qwen38_v2.py 02
/usr/bin/gpu run -G 2 -t 3h -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-02.guard.py /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-02 /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/run_stage_b_v2.py qwen38-64x32 clean_joint 02
```

`probe-v2-qwen38-02.gpu-run.log:1-189`, `qwen38-64x32-v2-clean_joint-02.gpu-run.log:1-27`.

## Performance and cache

HBM hit rate and external hit rate use the same prefix-query token denominator. Total hit rate sums their numerators. H2D counts completed restores. The connector exports store admission and pending-store metrics. Completed D2H counts are unavailable. `GEMMA3_CELLB_V2_ATTEMPT05_REPORT.md:20-31`, `/data/zx-envs/agentinfer-vllm-0.31.0/lib/python3.12/site-packages/vllm/v1/simple_kv_offload/metrics.py:185-221`.

Attempt 01 has descriptive measurements. It recorded foreign GPU PIDs in 15 health samples and the ownership assertion prevented its summary from being written. `QWEN38_64X32_V2_ATTEMPT01_REPORT.md:3-5`, `qwen38-64x32-v2-clean_joint-01/health.jsonl:1-160`.

| Arm | Makespan (s) | Preemptions | HBM hit | External hit | Total hit | H2D blocks | D2H blocks | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CleanJoint v2.2 (02) | 6,103.79 | 0 | 26.81% | 57.04% | 83.85% | 51,425 | — | `qwen38-64x32-v2-clean_joint-02/events.jsonl:1-6720`, `qwen38-64x32-v2-clean_joint-02/terminal.metrics:41-128` |
| CleanJoint v2.1d (01) | 9,566.39 | 0 | 25.63% | 37.01% | 62.64% | 38,839 | — | `qwen38-64x32-v2-clean_joint-01/events.jsonl:1-6720`, `qwen38-64x32-v2-clean_joint-01/terminal.metrics:41-128` |
| Vanilla | 12,535.68 | 55 | 10.42% | 35.34% | 45.76% | 75,775 | — | `../../qwen38-agentx64-mori-20261201/vllm-03/events.jsonl:1-6583`, `../../qwen38-agentx64-mori-20261201/vllm-03/engine.metrics:136638-136725` |
| PT | 6,845.13 | 23 | 15.67% | 63.74% | 79.41% | 135,517 | — | `../../qwen38-agentx64-mori-20261201/pt-04/events.jsonl:1-6583`, `../../qwen38-agentx64-mori-20261201/pt-04/engine.metrics:74886-74973` |
| MORI 04 | 6,306.90 | 0 | 15.79% | 66.64% | 82.43% | 139,355 | — | `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/events.jsonl:1-6720`, `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/terminal.metrics:41-128` |
| MORI 05 | 6,568.14 | 0 | 1.51% | 79.62% | 81.13% | 166,414 | — | `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/events.jsonl:1-6720`, `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/terminal.metrics:41-128` |
| MORI 08 | 6,614.93 | 0 | 69.67% | 11.31% | 80.97% | 13,845 | — | `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/events.jsonl:1-6720`, `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/terminal.metrics:41-128` |

| Baseline | Attempt 02 makespan change (s) | Change | Evidence |
| --- | --- | --- | --- |
| CleanJoint v2.1d (01) | -3,462.60 | -36.20% | `qwen38-64x32-v2-clean_joint-02/events.jsonl:1-6720`, `qwen38-64x32-v2-clean_joint-01/events.jsonl:1-6720` |
| Vanilla | -6,431.89 | -51.31% | `qwen38-64x32-v2-clean_joint-02/events.jsonl:1-6720`, `../../qwen38-agentx64-mori-20261201/vllm-03/events.jsonl:1-6583` |
| PT | -741.34 | -10.83% | `qwen38-64x32-v2-clean_joint-02/events.jsonl:1-6720`, `../../qwen38-agentx64-mori-20261201/pt-04/events.jsonl:1-6583` |
| MORI 04 | -203.11 | -3.22% | `qwen38-64x32-v2-clean_joint-02/events.jsonl:1-6720`, `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/events.jsonl:1-6720` |
| MORI 05 | -464.35 | -7.07% | `qwen38-64x32-v2-clean_joint-02/events.jsonl:1-6720`, `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/events.jsonl:1-6720` |
| MORI 08 | -511.14 | -7.73% | `qwen38-64x32-v2-clean_joint-02/events.jsonl:1-6720`, `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/events.jsonl:1-6720` |

Attempt 02 recorded 42,619,024 HBM hit tokens and 90,675,872 external hit tokens over 158,974,815 prefix-query tokens. `qwen38-64x32-v2-clean_joint-02/terminal.metrics:92-110`.

Vanilla and PT use the named terminal scrape in `engine.metrics`. The other arms use `terminal.metrics`. All seven ready scrapes report 1,484 blocks and 1,483 usable slots. `run_stage_b_v2.py:60-65`, `qwen38-64x32-v2-clean_joint-02/ready.metrics:567-567`, `qwen38-64x32-v2-clean_joint-01/ready.metrics:567-567`, `../../qwen38-agentx64-mori-20261201/vllm-03/engine.metrics:571-571`, `../../qwen38-agentx64-mori-20261201/pt-04/engine.metrics:571-571`, `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/ready.metrics:567-567`, `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/ready.metrics:567-567`, `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/ready.metrics:567-567`.

## Replay GPU utilization

The table uses two-second NVML GPU utilization samples whose timestamps fall inside the replay window. The three bins are shares of sampled observations. `../../qwen38-agentx64-mori-20261201/observe.py:21-33`.

| Arm | Samples | Mean SM | 0% SM | 1–89% SM | ≥90% SM | Evidence |
| --- | --- | --- | --- | --- | --- | --- |
| CleanJoint v2.2 (02) | 3,036 | 96.86% | 2.87% | 0.79% | 96.34% | `qwen38-64x32-v2-clean_joint-02/physical.tsv:121-3156` |
| CleanJoint v2.1d (01) | 4,759 | 98.43% | 1.47% | 0.36% | 98.17% | `qwen38-64x32-v2-clean_joint-01/physical.tsv:146-4904` |
| Vanilla | 6,244 | 97.35% | 2.39% | 0.64% | 96.97% | `../../qwen38-agentx64-mori-20261201/vllm-03/physical.tsv:104-6347` |
| PT | 3,420 | 96.79% | 3.07% | 0.29% | 96.64% | `../../qwen38-agentx64-mori-20261201/pt-04/physical.tsv:103-3522` |
| MORI 04 | 3,137 | 97.34% | 2.26% | 1.31% | 96.43% | `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/physical.tsv:90-3226` |
| MORI 05 | 3,263 | 95.82% | 1.90% | 6.74% | 91.36% | `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/physical.tsv:100-3362` |
| MORI 08 | 3,293 | 97.82% | 2.03% | 0.39% | 97.57% | `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/physical.tsv:101-3393` |

Attempt 02 had 87, 24 and 2,925 observations in the three utilization bins. Peak NVML memory was 129,969.12 MiB. `qwen38-64x32-v2-clean_joint-02/physical.tsv:121-3156`.

All 104 health samples reported zero foreign GPU PIDs. Overall and replay-window mean SM utilization were 95.15% and 97.98%, with 5/104 and 2/101 zero-SM samples. Peak memory in the health samples was 129,365 MiB. `qwen38-64x32-v2-clean_joint-02/health.jsonl:1-104`.

## Engine queue and GPU KV utilization

Queue depth, running requests and KV usage are means and peaks across engine throughput lines inside the replay window. Waiting includes the deferred subset. `/data/zx-envs/agentinfer-vllm-0.31.0/lib/python3.12/site-packages/vllm/v1/metrics/loggers.py:274-304`.

Mean queue time is the terminal Prometheus WAITING histogram sum divided by its count. That count includes the preflight completion. `../../qwen38-agentx64-mori-20261201/client.py:45-58`.

| Arm | Samples | Waiting mean / peak | Deferred mean / peak | Running mean / peak | KV mean / peak | Mean queue time (s) | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CleanJoint v2.2 (02) | 597 | 11.26 / 44 | 0.36 / 5 | 10.67 / 19 | 71.32% / 94.1% | 31.16 | `qwen38-64x32-v2-clean_joint-02/engine.log:320-4049`, `qwen38-64x32-v2-clean_joint-02/terminal.metrics:419-442` |
| CleanJoint v2.1d (01) | 950 | 15.45 / 47 | 0.86 / 7 | 10.60 / 20 | 74.32% / 94.2% | 68.10 | `qwen38-64x32-v2-clean_joint-01/engine.log:317-4919`, `qwen38-64x32-v2-clean_joint-01/terminal.metrics:419-442` |
| Vanilla | 1246 | 13.87 / 44 | 0.12 / 2 | 13.58 / 20 | 86.34% / 100.0% | 80.44 | `../../qwen38-agentx64-mori-20261201/vllm-03/engine.log:322-5324`, `../../qwen38-agentx64-mori-20261201/vllm-03/engine.metrics:137016-137039` |
| PT | 676 | 1.30 / 33 | 0.25 / 5 | 11.54 / 21 | 75.63% / 99.8% | 36.84 | `../../qwen38-agentx64-mori-20261201/pt-04/engine.log:328-4359`, `../../qwen38-agentx64-mori-20261201/pt-04/engine.metrics:75264-75287` |
| MORI 04 | 624 | 0.50 / 29 | 0.18 / 2 | 10.82 / 19 | 80.24% / 95.2% | 32.81 | `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/engine.log:305-4095`, `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/terminal.metrics:419-442` |
| MORI 05 | 653 | 0.53 / 29 | 0.24 / 2 | 11.64 / 19 | 76.27% / 94.1% | 32.61 | `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/engine.log:324-4181`, `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/terminal.metrics:419-442` |
| MORI 08 | 652 | 0.54 / 27 | 0.05 / 2 | 10.69 / 35 | 68.30% / 93.3% | 37.32 | `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/engine.log:321-4184`, `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/terminal.metrics:419-442` |

## Latency and decode

TTFT uses the runner percentile convention. TPOT divides response latency minus TTFT by output tokens minus one for responses with at least two output tokens. TPOT P95 uses inclusive interpolation. Client Σdec sums response latency minus TTFT in request-seconds. Engine Σdec is the terminal Prometheus decode-time sum and includes the preflight completion. `run_stage_b_v2.py:91-115`, `GEMMA3_CELLB_V2_ATTEMPT05_REPORT.md:62-73`, `../../qwen38-agentx64-mori-20261201/client.py:45-58`.

| Arm | Mean JCT (s) | TTFT P50 / P95 / P99 / max (s) | TPOT P50 / P95 (ms) | Client Σdec (s) | Engine Σdec (s) | Evidence |
| --- | --- | --- | --- | --- | --- | --- |
| CleanJoint v2.2 (02) | 2,375.35 | 4.47 / 223.85 / 365.09 / 598.53 | 55.456 / 160.377 | 60,851.39 | 60,674.56 | `qwen38-64x32-v2-clean_joint-02/events.jsonl:92-6717`, `qwen38-64x32-v2-clean_joint-02/terminal.metrics:529-529` |
| CleanJoint v2.1d (01) | 4,106.77 | 42.28 / 203.83 / 482.69 / 1111.55 | 107.104 / 227.412 | 94,318.19 | 94,099.39 | `qwen38-64x32-v2-clean_joint-01/events.jsonl:88-6717`, `qwen38-64x32-v2-clean_joint-01/terminal.metrics:529-529` |
| Vanilla | 5,583.20 | 93.07 / 163.01 / 178.50 / 196.30 | 184.530 / 402.910 | 158,989.11 | 159,032.08 | `../../qwen38-agentx64-mori-20261201/vllm-03/events.jsonl:96-6581`, `../../qwen38-agentx64-mori-20261201/vllm-03/engine.metrics:137126-137126` |
| PT | 2,762.88 | 1.99 / 313.69 / 328.02 / 344.53 | 69.858 / 212.338 | 74,085.44 | 74,125.87 | `../../qwen38-agentx64-mori-20261201/pt-04/events.jsonl:92-6581`, `../../qwen38-agentx64-mori-20261201/pt-04/engine.metrics:75374-75374` |
| MORI 04 | 2,495.19 | 10.41 / 224.77 / 299.23 / 343.24 | 69.617 / 156.149 | 64,582.08 | 64,304.72 | `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/events.jsonl:91-6717`, `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/terminal.metrics:529-529` |
| MORI 05 | 2,621.85 | 10.88 / 208.11 / 326.11 / 416.51 | 80.920 / 161.168 | 72,937.70 | 72,625.36 | `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/events.jsonl:91-6717`, `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/terminal.metrics:529-529` |
| MORI 08 | 2,672.52 | 0.47 / 101.93 / 1251.73 / 3255.25 | 62.543 / 179.377 | 66,515.66 | 66,431.95 | `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/events.jsonl:120-6717`, `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/terminal.metrics:529-529` |

## Per-request cache recovery

Pairs match workload and cohort fingerprints, source key, request ID, and input and output token counts. Weighted hit-share change divides net response-cached tokens by paired input tokens. `GEMMA3_CELLB_V2_ATTEMPT05_REPORT.md:75-82`.

| Baseline | Paired | Gained / same / lost | Zero to hit / hit to zero | Gross gained / lost tokens | Net tokens | Weighted change | Evidence |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CleanJoint v2.1d (01) | 2,151 | 471 / 1,652 / 28 | 470 / 27 | 35,693,168 / 1,981,168 | +33,712,000 | +21.21 pp | `qwen38-64x32-v2-clean_joint-02/events.jsonl:1-6720`, `qwen38-64x32-v2-clean_joint-01/events.jsonl:1-6720` |
| Vanilla | 2,151 | 841 / 1,284 / 26 | 832 / 23 | 62,378,960 / 1,829,072 | +60,549,888 | +38.09 pp | `qwen38-64x32-v2-clean_joint-02/events.jsonl:1-6720`, `../../qwen38-agentx64-mori-20261201/vllm-03/events.jsonl:1-6583` |
| PT | 2,151 | 151 / 1,945 / 55 | 147 / 54 | 11,231,584 / 4,174,016 | +7,057,568 | +4.44 pp | `qwen38-64x32-v2-clean_joint-02/events.jsonl:1-6720`, `../../qwen38-agentx64-mori-20261201/pt-04/events.jsonl:1-6583` |
| MORI 04 | 2,151 | 119 / 1,962 / 70 | 106 / 67 | 7,513,072 / 5,253,584 | +2,259,488 | +1.42 pp | `qwen38-64x32-v2-clean_joint-02/events.jsonl:1-6720`, `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-04/events.jsonl:1-6720` |
| MORI 05 | 2,151 | 171 / 1,927 / 53 | 107 / 50 | 7,973,280 / 3,654,224 | +4,319,056 | +2.72 pp | `qwen38-64x32-v2-clean_joint-02/events.jsonl:1-6720`, `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-05/events.jsonl:1-6720` |
| MORI 08 | 2,151 | 187 / 1,839 / 125 | 182 / 123 | 13,610,240 / 9,040,304 | +4,569,936 | +2.87 pp | `qwen38-64x32-v2-clean_joint-02/events.jsonl:1-6720`, `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-08/events.jsonl:1-6720` |

## Engine log and GPU release

Peak logged GPU KV usage was **94.1%** over 597 throughput lines. The terminal scrape counted **0 preemptions**. The engine log contained 0 explicit preemption lines, 0 ERROR, FATAL or CUDA-error lines, 11 traceback headers, and 0 HTTP 4xx/5xx lines. `qwen38-64x32-v2-clean_joint-02/engine.log:2264-2264`, `qwen38-64x32-v2-clean_joint-02/engine.log:1-4078`, `qwen38-64x32-v2-clean_joint-02/terminal.metrics:128-128`.

The engine emitted 10 warning-level lines and 11 TorchInductor missing-cubin messages. `qwen38-64x32-v2-clean_joint-02/engine.log:1-4078`.

The missing-cubin messages occurred during startup. `qwen38-64x32-v2-clean_joint-02/engine.log:117-195`.

- `(EngineCore pid=597210) WARNING 12-11 12:41:35 [qwen_gdn_linear_attn.py:184] FlashInfer GDN prefill is JIT-compiled; first run may take a while. Set --gdn-prefill-backend triton to skip JIT.` `qwen38-64x32-v2-clean_joint-02/engine.log:20-20`.

- `<frozen importlib._bootstrap_external>:1301: FutureWarning: The cuda.cudart module is deprecated and will be removed in a future release, please switch to use the cuda.bindings.runtime module instead.` `qwen38-64x32-v2-clean_joint-02/engine.log:25-25`.

- `<frozen importlib._bootstrap_external>:1301: FutureWarning: The cuda.nvrtc module is deprecated and will be removed in a future release, please switch to use the cuda.bindings.nvrtc module instead.` `qwen38-64x32-v2-clean_joint-02/engine.log:26-26`.

- `(EngineCore pid=597210) WARNING 12-11 12:42:33 [base.py:209] Initializing KVConnectorBase_V1. This API is experimental and subject to change in the future as we iterate the design.` `qwen38-64x32-v2-clean_joint-02/engine.log:207-207`.

- `(EngineCore pid=597210) WARNING 12-11 12:43:52 [scheduler.py:245] Using custom scheduler class agentinfer.agentcache.mori.bridge.MoriAsyncSchedulerBridge. This scheduler interface is not public and compatibility may not be maintained. If you have subclassed Scheduler instead of AsyncScheduler, you will see degraded performance due to async scheduling being disabled.` `qwen38-64x32-v2-clean_joint-02/engine.log:221-221`.

- `(EngineCore pid=597210) WARNING 12-11 12:43:52 [base.py:209] Initializing KVConnectorBase_V1. This API is experimental and subject to change in the future as we iterate the design.` `qwen38-64x32-v2-clean_joint-02/engine.log:225-225`.

- `(APIServer pid=593934) WARNING 12-11 12:43:53 [model.py:1850] Default vLLM sampling parameters have been overridden by the model's 'generation_config.json': '{'temperature': 1.0, 'top_k': 20, 'top_p': 0.95}'. If this is not intended, please relaunch vLLM instance with '--generation-config vllm'.` `qwen38-64x32-v2-clean_joint-02/engine.log:231-231`.

- `(APIServer pid=593934) WARNING 12-11 14:25:41 [utils.py:658] [shutdown] Process manager: force killing remaining processes count=1` `qwen38-64x32-v2-clean_joint-02/engine.log:4066-4066`.

- `(APIServer pid=593934) WARNING 12-11 14:25:41 [utils.py:663] [shutdown] Process manager: force killing remaining process EngineCore pid 597210` `qwen38-64x32-v2-clean_joint-02/engine.log:4067-4067`.

- `/usr/lib/python3.12/multiprocessing/resource_tracker.py:279: UserWarning: resource_tracker: There appear to be 1 leaked semaphore objects to clean up at shutdown` `qwen38-64x32-v2-clean_joint-02/engine.log:4077-4077`.

The guard sampled new event and engine log records every 15 seconds and logged checkpoints approximately once a minute. It issued zero early aborts. The final checkpoint recorded 2,151 responses, zero failed responses and 64 completed programs. `qwen38-64x32-v2-clean_joint-02.checkpoints.jsonl:1-108`, `qwen38-64x32-v2-clean_joint-02.guard.py:1-162`.

The runner verified 137 successful program releases. The scheduler exited 0 and the terminal audit found zero live owned processes and zero compute contexts on GPU 2. The audit recorded matching SHA-256 digests for the Attempt 01 report. `qwen38-64x32-v2-clean_joint-02/events.jsonl:1-6720`, `qwen38-64x32-v2-clean_joint-02/programs-terminal.json:1-1`, `qwen38-64x32-v2-clean_joint-02.terminal-audit.log:1-10`, `qwen38-64x32-v2-clean_joint-02.post-release-gpu.log:1-21`.

Full-precision parsed metrics and source line numbers are in `qwen38-64x32-v2-clean_joint-02/report-metrics.json:1-3232`.
