# CleanJoint Stage B v2.6 · dual-model L20X validation

Revision `85b951b3b21c4c21586d7013615fc2196398180b` on `local/clean-joint-stage-b-v2`. Both probes were submitted concurrently on distinct L20X GPUs. Each replay used the physical GPU assigned to its probe. `v26_dual_codex_execution.log:1-78`

- **Gemma 3 12B IT Cell B, GPU 7**. Probe PASS. Replay completed and missed the historical 85% mean SM gate. `GEMMA3_CELLB_V2_ATTEMPT16_REPORT.md:46-50`
- **Qwen3.8-27B AgentX 64/32, GPU 5**. Probe PASS. A host KV block allocation assertion aborted the replay. `QWEN38_64X32_V2_ATTEMPT08_REPORT.md:1-3` `qwen38-64x32-v2-clean_joint-08/engine.log:3526-3539`

| Metric | Gemma Attempt 16 | Qwen Attempt 08 (partial) |
| --- | --- | --- |
| Successful requests / completed programs / slots | 1,402 / 40 / 49,151 | 1,848 / 43 / 1,483 |
| Makespan / mean JCT (s) | 2,840.08 / 1,098.07 | — / — |
| TTFT P50 / P95 / P99 / max (s) | 0.55 / 61.84 / 85.68 / 99.73 | 1.37 / 292.01 / 572.42 / 2,371.55 |
| TPOT P50 / P95 (ms) | 27.307 / 57.431 | 54.783 / 147.877 |
| HBM / external / total cache hit (%) | 66.25 / 23.38 / 89.63 | 74.92 / 11.90 / 86.82 |
| H2D / D2H blocks / preemptions | 1,369,128 / — / 3 | 15,467 / — / 0 |
| Cold responses | 204 | 299 |
| Replay / in-flight mean SM (%) | 83.19 / 86.57 | 82.91 / 82.91 |
| 1–89% SM samples | 280 | 692 |
| Decoding samples at SM 0% | 50 | 41 |
| Longest consecutive 0% SM span (s) | 72.017 | 4.001 |
| KV <70% and waiting ≥5 (%) | 8.63 | 48.62 |
| Ownership polls / maximum interval (s) | 606 / 5.001 | 1,065 / 12.366 |
| Foreign / unresolved PIDs | [] / [] | [] / [] |
| Terminal and delayed NVML release | compute [], graphics [], SM 0% | compute [], graphics [], SM 0% |

Gemma 3 12B IT Cell B metrics. `gemma3-40x20-cellB-v2-clean_joint-16/events.jsonl:1-4400` `gemma3-40x20-cellB-v2-clean_joint-16/terminal.metrics:41-128` `gemma3-40x20-cellB-v2-clean_joint-16/physical.tsv:87-1502` `gemma3-40x20-cellB-v2-clean_joint-16/ready.metrics:567-567` `gemma3-40x20-cellB-v2-clean_joint-16/summary.json:1-24` `gemma3-40x20-cellB-v2-clean_joint-16.checkpoints.jsonl:1-607` `gemma3-40x20-cellB-v2-clean_joint-16/health.jsonl:1-50`

Qwen3.8-27B AgentX 64/32 metrics. `qwen38-64x32-v2-clean_joint-08/events.jsonl:1-6160` `qwen38-64x32-v2-clean_joint-08/engine.metrics:1-54024` `qwen38-64x32-v2-clean_joint-08/physical.tsv:1-2651` `qwen38-64x32-v2-clean_joint-08/ready.metrics:567-567` `qwen38-64x32-v2-clean_joint-08/summary.json` (absent) `qwen38-64x32-v2-clean_joint-08.checkpoints.jsonl:1-1066` `qwen38-64x32-v2-clean_joint-08/health.jsonl:1-87`

Qwen failed 5,077.838 s after replay start. Before failure, sampled SM averaged 82.91% overall and 82.91% with requests in flight. Last successful scrape HBM / external / total hits were 74.92 / 11.90 / 86.82%. Mean JCT among the 43 completed programs was 2,342.05 s. Full-run deltas are unavailable. `qwen38-64x32-v2-clean_joint-08/physical.tsv:106-2640` `qwen38-64x32-v2-clean_joint-08/engine.metrics:53386-54021` `qwen38-64x32-v2-clean_joint-08/events.jsonl:5794-5794` `QWEN38_64X32_V2_ATTEMPT08_REPORT.md:1-159`

## Candidate minus baseline

| Track and baseline | Makespan Δ (s / %) | Mean JCT Δ (s) | HBM / external / total Δ (pp) | H2D / preemptions Δ | Replay / in-flight SM Δ (pp) | Evidence |
| --- | --- | --- | --- | --- | --- | --- |
| Gemma vs v2.5 Att15 | -2.23 / -0.08 | -2.65 | +2.47 / -1.94 / +0.53 | -98,904 / +1 | -1.58 / -1.10 | `gemma3-40x20-cellB-v2-clean_joint-15/events.jsonl:1-4400` `gemma3-40x20-cellB-v2-clean_joint-15/terminal.metrics:41-128` `gemma3-40x20-cellB-v2-clean_joint-15/physical.tsv:104-1503` |
| Gemma vs v2.4 Att14 | -71.99 / -2.47 | -25.34 | +24.97 / -25.07 / -0.10 | -1,405,901 / -4 | +1.66 / +2.66 | `gemma3-40x20-cellB-v2-clean_joint-14/events.jsonl:1-4400` `gemma3-40x20-cellB-v2-clean_joint-14/terminal.metrics:41-128` `gemma3-40x20-cellB-v2-clean_joint-14/physical.tsv:87-1537` |
| Gemma vs v2.3.8 Att13 | -42.58 / -1.48 | -17.34 | +1.09 / -0.78 / +0.31 | -24,712 / -3 | +0.49 / +0.66 | `gemma3-40x20-cellB-v2-clean_joint-13/events.jsonl:1-4400` `gemma3-40x20-cellB-v2-clean_joint-13/terminal.metrics:41-128` `gemma3-40x20-cellB-v2-clean_joint-13/physical.tsv:85-1524` |
| Gemma vs v2.2 Att12 | +25.62 / +0.91 | +7.61 | +2.25 / -2.64 / -0.38 | -17,410 / -2 | -0.72 / -0.20 | `gemma3-40x20-cellB-v2-clean_joint-12/events.jsonl:1-4400` `gemma3-40x20-cellB-v2-clean_joint-12/terminal.metrics:41-128` `gemma3-40x20-cellB-v2-clean_joint-12/physical.tsv:85-1490` |
| Gemma vs MORI 11 | -165.25 / -5.50 | -93.77 | +7.87 / -2.75 / +5.13 | +239,337 / +3 | -9.75 / -8.51 | `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/events.jsonl:1-4400` `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/terminal.metrics:41-128` `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/physical.tsv:91-1586` |

## Qwen latency deltas for the same successful request IDs

| Qwen baseline | Matched responses | TTFT P50 / P95 / P99 / max Δ (s) | TPOT P50 / P95 Δ (ms) | Evidence |
| --- | --- | --- | --- | --- |
| v2.5 Att07 | 1,848 | -51.58 / +144.62 / +356.01 / +1,866.68 | -31.331 / -63.265 | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` |
| v2.4 Att06 | 1,848 | +0.18 / +110.69 / -124.34 / +99.35 | +9.760 / +13.982 | `qwen38-64x32-v2-clean_joint-06/events.jsonl:1-6720` |
| v2.3.8 Att05 | 1,848 | +0.20 / +125.64 / +18.19 / +731.25 | +10.476 / +38.770 | `qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` |
| MORI 11 | 1,848 | +0.78 / +188.56 / -348.68 / -275.71 | +11.788 / +20.989 | `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/events.jsonl:1-6720` |

Latency and telemetry deltas, trace matching and full-precision values are in the two attempt reports. `GEMMA3_CELLB_V2_ATTEMPT16_REPORT.md:1-171` `QWEN38_64X32_V2_ATTEMPT08_REPORT.md:1-159`

Attempt 12 follows the requested run ID. The archived report identifies that run as Stage B v2.3.5. `GEMMA3_CELLB_V2_ATTEMPT12_REPORT.md:1-3`

## Final verification

GPU 7 release checks. `gemma3-40x20-cellB-v2-clean_joint-16.terminal-gpu-verification.log:1-2` `gemma3-40x20-cellB-v2-clean_joint-16.post-release-gpu.log:1-2`

GPU 5 release checks. `qwen38-64x32-v2-clean_joint-08.terminal-gpu-verification.log:1-2` `qwen38-64x32-v2-clean_joint-08.post-release-gpu.log:1-2`

The final Git check was clean. HEAD `85b951b3b21c4c21586d7013615fc2196398180b`, porcelain `''`. `v26_dual_codex_final_verification.log:2-2`

Final NVML on GPU 5 recorded compute [], graphics [], SM 0%. `v26_dual_codex_final_verification.log:4-4`

Final NVML on GPU 7 recorded compute [2458583, 2458658], graphics [], SM 0%. `v26_dual_codex_final_verification.log:5-5`

GPU 7 was acquired by a later unrelated reservation after the Gemma release. `v26_dual_codex_execution.log:51-53` `v26_dual_codex_execution.log:70-76`
