# CleanJoint Stage B v2.7 · dual-model L20X validation

Revision 31de082b22cb715df64a424d375a695c899b61cb on local/clean-joint-stage-b-v2. Each probe and its replay used the same physical GPU. `v27_dual_codex_execution.log:1-7` `v27_dual_codex_execution.log:86-86`

- **Gemma 3 12B IT Cell B, GPU 5.** Completed and passed integrity checks. 2/4 win bars met. `GEMMA3_CELLB_V2_ATTEMPT17_REPORT.md:1-3`
- **Qwen3.8-27B AgentX 64/32, GPU 4.** Completed and passed integrity checks. 1/4 win bars met. `QWEN38_64X32_V2_ATTEMPT09_REPORT.md:1-3`

Qwen met all five probe gates. A 9.274 s shutdown-stage guard gap paused launch under the historical wrapper. The five gates and clean release were verified independently before Attempt 09 started on GPU 4. `v27_dual_codex_qwen38_gate_resolution.log:1-7` `v27_dual_codex_qwen38_worker.log:1-7`

## Side-by-side results

| Metric | Gemma Attempt 17 | Qwen Attempt 09 |
| --- | --- | --- |
| Probe | PASS | PASS |
| Valid requests / completed programs / usable slots | 1,402 / 40 / 49,151 | 2,151 / 64 / 1,483 |
| Summary checks agreeing | 14/14 | 14/14 |
| Makespan (s) | 2,851.87 | 6,343.38 |
| Mean JCT (s) | 1,109.78 | 2,590.93 |
| TTFT P50 (s) | 0.58 | 3.23 |
| TTFT P95 (s) | 57.01 | 163.76 |
| TTFT P99 (s) | 84.57 | 265.25 |
| TTFT max (s) | 96.63 | 437.56 |
| TPOT P50 (ms) | 27.702 | 54.917 |
| TPOT P95 (ms) | 63.204 | 155.513 |
| HBM hit (%) | 65.76 | 63.79 |
| External hit (%) | 23.10 | 19.04 |
| Total hit (%) | 88.86 | 82.83 |
| Cold responses | 213 | 433 |
| Completed H2D blocks | 1,298,710 | 32,934 |
| Completed D2H blocks | — | — |
| Preemptions | 0 | 0 |
| Replay-window NVML mean SM (%) | 86.05 | 97.35 |
| In-flight NVML mean SM (%) | 88.21 | 99.40 |
| 1–89% SM samples | 250 | 54 |
| Decoding ≥1 and SM = 0% samples | 45 | 1 |
| KV <70% and waiting ≥5 (%) | 10.92 | 12.78 |
| Longest consecutive 0% SM span (s) | 32.011 | 100.168 |
| Consecutive in-flight / decoding freeze spans | 2 / 2 | 0 / 0 |
| Guard polls / max gap (s) | 613 / 12.444414 | 1,315 / 12.286558 |
| Foreign / unresolved GPU PIDs | [] / [] | [] / [] |
| Terminal and follow-up NVML release | compute [], graphics [], SM 0% | compute [], graphics [], SM 0% |

Gemma 3 12B IT Cell B metric and integrity evidence. `gemma3-40x20-cellB-v2-clean_joint-17/events.jsonl:1-4400` `gemma3-40x20-cellB-v2-clean_joint-17/ready.metrics:567-567` `gemma3-40x20-cellB-v2-clean_joint-17/summary.json:1-24` `gemma3-40x20-cellB-v2-clean_joint-17/terminal.metrics:41-128` `gemma3-40x20-cellB-v2-clean_joint-17/physical.tsv:101-1520` `gemma3-40x20-cellB-v2-clean_joint-17.checkpoints.jsonl:1-614` `gemma3-40x20-cellB-v2-clean_joint-17/health.jsonl:1-50` `GEMMA3_CELLB_V2_ATTEMPT17_REPORT.md:1-173`

Qwen3.8-27B AgentX 64/32 metric and integrity evidence. `qwen38-64x32-v2-clean_joint-09/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-09/ready.metrics:567-567` `qwen38-64x32-v2-clean_joint-09/summary.json:1-24` `qwen38-64x32-v2-clean_joint-09/terminal.metrics:41-128` `qwen38-64x32-v2-clean_joint-09/physical.tsv:111-3273` `qwen38-64x32-v2-clean_joint-09.checkpoints.jsonl:1-1316` `qwen38-64x32-v2-clean_joint-09/health.jsonl:1-108` `QWEN38_64X32_V2_ATTEMPT09_REPORT.md:1-224`

## Win bars

| Attempt | Metric | Target | Measured | Result | Evidence |
| --- | --- | --- | --- | --- | --- |
| Gemma Attempt 17 | Replay-window NVML mean SM (%) | ≥ 90% | 86.05% | MISS | `gemma3-40x20-cellB-v2-clean_joint-17/physical.tsv:101-1520` |
| Gemma Attempt 17 | HBM hit (%) | ≥ 64% | 65.76% | PASS | `gemma3-40x20-cellB-v2-clean_joint-17/terminal.metrics:41-128` |
| Gemma Attempt 17 | Preemptions | ≤ 2 | 0 | PASS | `gemma3-40x20-cellB-v2-clean_joint-17/terminal.metrics:41-128` |
| Gemma Attempt 17 | Makespan (s) | < 2,750 s | 2,851.87 s | MISS | `gemma3-40x20-cellB-v2-clean_joint-17/events.jsonl:1-4400` |
| Qwen Attempt 09 | Replay-window NVML mean SM (%) | ≥ 95% | 97.35% | PASS | `qwen38-64x32-v2-clean_joint-09/physical.tsv:111-3273` |
| Qwen Attempt 09 | Total hit (%) | ≥ 90% | 82.83% | MISS | `qwen38-64x32-v2-clean_joint-09/terminal.metrics:41-128` |
| Qwen Attempt 09 | Mean JCT (s) | < 2,000 s | 2,590.93 s | MISS | `qwen38-64x32-v2-clean_joint-09/events.jsonl:1-6720` |
| Qwen Attempt 09 | Makespan (s) | < 5,200 s | 6,343.38 s | MISS | `qwen38-64x32-v2-clean_joint-09/events.jsonl:1-6720` |

## Candidate minus baseline

Rate differences are in percentage points. The Qwen v2.5 trace completed with a foreign GPU PID. The Qwen v2.6 comparison uses the same elapsed cutoff for telemetry and matching successful request IDs for latency. `QWEN38_64X32_V2_ATTEMPT07_REPORT.md:220-225` `QWEN38_64X32_V2_ATTEMPT08_REPORT.md:3-3`

| Attempt | Baseline | Makespan Δ (s / %) | Mean JCT Δ (s) | HBM / external / total Δ (pp) | H2D / D2H / preemptions Δ | Replay / in-flight SM Δ (pp) | Baseline evidence |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Gemma Attempt 17 | v2.6 Att16 | +11.80 / +0.42 | +11.70 | -0.49 / -0.27 / -0.77 | -70,418 / — / -3 | +2.87 / +1.64 | `gemma3-40x20-cellB-v2-clean_joint-16/events.jsonl:1-4400` `gemma3-40x20-cellB-v2-clean_joint-16/terminal.metrics:41-128` `gemma3-40x20-cellB-v2-clean_joint-16/physical.tsv:87-1502` |
| Gemma Attempt 17 | v2.5 Att15 | +9.56 / +0.34 | +9.06 | +1.98 / -2.21 / -0.24 | -169,322 / — / -2 | +1.29 / +0.54 | `gemma3-40x20-cellB-v2-clean_joint-15/events.jsonl:1-4400` `gemma3-40x20-cellB-v2-clean_joint-15/terminal.metrics:41-128` `gemma3-40x20-cellB-v2-clean_joint-15/physical.tsv:104-1503` |
| Gemma Attempt 17 | v2.3.8 Att13 | -30.79 / -1.07 | -5.64 | +0.60 / -1.06 / -0.46 | -95,130 / — / -6 | +3.35 / +2.30 | `gemma3-40x20-cellB-v2-clean_joint-13/events.jsonl:1-4400` `gemma3-40x20-cellB-v2-clean_joint-13/terminal.metrics:41-128` `gemma3-40x20-cellB-v2-clean_joint-13/physical.tsv:85-1524` |
| Gemma Attempt 17 | MORI 11 | -153.46 / -5.11 | -82.07 | +7.38 / -3.02 / +4.36 | +168,919 / — / +0 | -6.88 / -6.87 | `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/events.jsonl:1-4400` `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/terminal.metrics:41-128` `../../mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/physical.tsv:91-1586` |
| Qwen Attempt 09 | v2.5 Att07 | -1,518.07 / -19.31 | -672.31 | +17.31 / -8.51 / +8.80 | -18,449 / — / -4 | +0.72 / -0.05 | `qwen38-64x32-v2-clean_joint-07/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-07/terminal.metrics:41-128` `qwen38-64x32-v2-clean_joint-07/physical.tsv:98-4006` |
| Qwen Attempt 09 | v2.3.8 Att05 | +992.26 / +18.54 | +549.77 | -10.25 / +3.06 / -7.19 | +8,540 / — / +0 | +2.07 / +1.78 | `qwen38-64x32-v2-clean_joint-05/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-05/terminal.metrics:41-128` `qwen38-64x32-v2-clean_joint-05/physical.tsv:96-2769` |
| Qwen Attempt 09 | MORI 11 | +1,028.57 / +19.35 | +485.83 | -6.93 / +0.67 / -6.26 | -817 / — / +0 | +0.31 / -0.23 | `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/events.jsonl:1-6720` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/terminal.metrics:41-128` `../../mori-hybrid-safe-20261207/qwen38-64x32-p0-11/physical.tsv:94-2741` |

Qwen v2.6 Att08 stopped at 5,077.838 s with 1,848 valid responses and 43 completed programs. Pre-crash SM averaged 82.91% and the last clean scrape showed 86.82% total hit. `qwen38-64x32-v2-clean_joint-08/events.jsonl:5794-5794` `qwen38-64x32-v2-clean_joint-08/physical.tsv:106-2640` `qwen38-64x32-v2-clean_joint-08/engine.metrics:53386-54021`

At the same elapsed cutoff, v2.7 recorded 1,915 valid responses (+67) and 49 completed programs (+6). Replay/in-flight SM changed by +16.59 / +16.59 pp and total hit rate changed by -5.95 pp. `qwen38-64x32-v2-clean_joint-09/physical.tsv:111-2641` `qwen38-64x32-v2-clean_joint-08/physical.tsv:106-2640` `qwen38-64x32-v2-clean_joint-09/engine.metrics:53390-54025` `qwen38-64x32-v2-clean_joint-08/engine.metrics:53386-54021` `qwen38-64x32-v2-clean_joint-09/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-08/events.jsonl:1-6160`

| Qwen baseline | Pair count | TTFT P50 / P95 / P99 / max Δ (s) | TPOT P50 / P95 Δ (ms) | Evidence |
| --- | --- | --- | --- | --- |
| v2.6 Att08 pre-crash | 1,848 | +4.55 / -122.49 / -284.74 / -1,933.99 | +4.167 / +15.368 | `qwen38-64x32-v2-clean_joint-09/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-08/events.jsonl:1-6160` |

## Final verification

Gemma 3 12B IT Cell B GPU 5 release. Both samples were compute [], graphics [], SM 0%. `gemma3-40x20-cellB-v2-clean_joint-17.terminal-gpu-verification.log:1-2` `gemma3-40x20-cellB-v2-clean_joint-17.post-release-gpu.log:1-2`

Qwen3.8-27B AgentX 64/32 GPU 4 release. Both samples were compute [], graphics [], SM 0%. `qwen38-64x32-v2-clean_joint-09.terminal-gpu-verification.log:1-2` `qwen38-64x32-v2-clean_joint-09.post-release-gpu.log:1-2`

At the combined close, GPU 4 reported compute [], graphics [], SM 0%. `v27_dual_codex_closeout.log:4-4`

At the combined close, GPU 5 reported compute [141067, 142431, 149324, 153691, 157248], graphics [], SM 0%. `v27_dual_codex_closeout.log:5-5`

GPU 5 had already released cleanly when Attempt 17 ended. The combined scheduler snapshot records a later reservation under another user. `gemma3-40x20-cellB-v2-clean_joint-17.terminal-gpu-verification.log:1-2` `gemma3-40x20-cellB-v2-clean_joint-17.post-release-gpu.log:1-2` `v27_dual_codex_closeout.log:5-5` `v27_dual_codex_closeout.log:14-14`

HEAD 31de082b22cb715df64a424d375a695c899b61cb and porcelain ''. All 17/17 preflight source and config hashes matched at close. `v27_dual_codex_closeout.log:2-3` `v27_dual_codex_closeout.log:41-42`

The completed D2H block totals and the host-writeback versus idle-stall timings are unmeasured. The detailed reports identify the exported counters and sampling limitations. `GEMMA3_CELLB_V2_ATTEMPT17_REPORT.md:1-173` `QWEN38_64X32_V2_ATTEMPT09_REPORT.md:1-224`
