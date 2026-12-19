# CleanJoint Stage B v3.0 · Step 3 dual-model L20X validation

**Both correctness probes and both full replays passed integrity. Performance was mixed.** Gemma passed 11/11 and Qwen passed 13/13. All 3,553 requests completed, with zero preemptions, future-oracle reads and safety violations. The four scheduler jobs exited 0. No foreign GPU PID or lingering process was found. `v30_dual_tools/audit.log:1-30` `v30_dual_tools/verified.log:1-9`

**Gemma** finished 4.09 s faster than v2.13 (0.15%) with three fewer preemptions. HBM hit rate fell 4.55 percentage points to 60.00%, below the 64% target. **Qwen** finished 58.39 s slower than v2.13 (1.13%) and missed the SM, mean JCT and makespan targets. Both finished faster than MORI 11. Both gained total cache hits and improved p95 TTFT versus v2.13, but p99 worsened by 95.37 s on Gemma and 364.43 s on Qwen. See the two comparison tables and `v30_dual_tools/comparison.csv:1-41`.

Run date **19 December 2026**, Asia/Shanghai (UTC+8). Commit `12e746dd817fcc81995d616194c6869cf1873d74` on `local/clean-joint-stage-b-v2`. Results and relative evidence paths are rooted at `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid`. Source paths under `agentinfer/` are relative to `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2`. The checkout was clean before and after each job. Historical wrapper, report and analysis script hashes matched on completion. `v30_dual_tools/verified-inputs.log:1-6` `v30_dual_tools/probe-results.json:1-11` `v30_dual_tools/replay-results.json:1-11` `v30_dual_tools/final-state.log:1-23`

## Performance versus the v2.13 targets

| Workload | Measure | Target | v3.0 | Verdict | Evidence |
| --- | --- | --- | --- | --- | --- |
| Gemma | Replay-window NVML SM (%) | ≥ 90.0 | 90.250 | PASS | `v30_dual_tools/audit.log:13-13` |
| Gemma | HBM hit (%) | ≥ 64.0 | 60.002 | MISS | `v30_dual_tools/audit.log:13-13` |
| Gemma | Preemptions | ≤ 2 | 0 | PASS | `v30_dual_tools/audit.log:13-13` |
| Gemma | Makespan (s) | < 2,750 | 2,657.715 | PASS | `v30_dual_tools/audit.log:13-13` |
| Qwen | Replay-window NVML SM (%) | ≥ 95.0 | 94.688 | MISS | `v30_dual_tools/audit.log:29-29` |
| Qwen | Total hit (%) | ≥ 90.0 | 91.817 | PASS | `v30_dual_tools/audit.log:29-29` |
| Qwen | Mean JCT (s) | < 2,000 | 2,058.865 | MISS | `v30_dual_tools/audit.log:29-29` |
| Qwen | Makespan (s) | < 5,200 | 5,228.837 | MISS | `v30_dual_tools/audit.log:29-29` |

The shared zero-crash requirement and Qwen’s zero-preemption requirement passed. A missed performance target does not invalidate the replay. Historical thresholds and classifications come from `GEMMA3_CELLB_V2_ATTEMPT24_REPORT.md:36-45` and `QWEN38_64X32_V2_ATTEMPT16_REPORT.md:35-46`.

Each model has one new observation. The reference runs used other physical cards on earlier dates. These differences describe the measured traces. They do not establish repeatability or isolate the scheduler as the cause. The v2.13 and MORI columns were recomputed from archived raw traces. The offline check reproduced 30 Gemma and 33 Qwen metrics per historical run. `v30_dual_tools/validate_baseline.log:1-18`

## Head-to-head results

Deltas are v3.0 minus the named baseline, computed before rounding. Percentage deltas are percentage points. Host means external prefix hits. All timings are in seconds except TPOT, which is in milliseconds. The [comparison CSV](v30_dual_tools/comparison.csv) includes unrounded values and source ranges for each row.

### Gemma-3 12B IT Cell B · 40/20

| Measure | v3.0 | v2.13 Att24 | MORI 11 | Δ vs v2.13 | Δ vs MORI |
| --- | --- | --- | --- | --- | --- |
| Makespan (s) | 2,657.72 | 2,661.81 | 3,005.33 | -4.09 | -347.61 |
| Mean JCT (s) | 1,025.51 | 1,036.09 | 1,191.85 | -10.58 | -166.34 |
| Replay-window NVML SM (%) | 90.25 | 90.54 | 92.93 | -0.29 | -2.68 |
| In-flight NVML SM (%) | 92.62 | 92.12 | 95.08 | +0.50 | -2.45 |
| HBM hit (%) | 60.00 | 64.55 | 58.38 | -4.55 | +1.63 |
| Host hit (%) | 30.21 | 25.07 | 26.12 | +5.15 | +4.09 |
| Total hit (%) | 90.21 | 89.62 | 84.50 | +0.60 | +5.71 |
| Completed H2D blocks | 1,348,189 | 1,399,985 | 1,129,791 | -51,796 | +218,398 |
| Preemptions | 0 | 3 | 0 | -3 | +0 |
| TTFT P50 (s) | 0.895 | 0.449 | 0.429 | +0.447 | +0.467 |
| TTFT P95 (s) | 20.172 | 57.293 | 38.080 | -37.121 | -17.908 |
| TTFT P99 (s) | 183.970 | 88.601 | 343.972 | +95.369 | -160.002 |
| TTFT max (s) | 427.823 | 174.747 | 1,141.461 | +253.076 | -713.638 |
| TPOT P50 (ms) | 25.257 | 25.086 | 22.551 | +0.171 | +2.706 |
| TPOT P95 (ms) | 60.962 | 51.134 | 64.174 | +9.828 | -3.213 |
| Cold responses | 195 | 203 | 257 | -8 | -62 |
| Prefill compute tokens | 10,129,602 | 10,747,538 | 16,042,514 | -617,936 | -5,912,912 |
| Engine steps | 116,293 | 111,417 | 130,675 | +4,876 | -14,382 |
| Samples without in-flight requests | 35 | 25 | 36 | +10 | -1 |
| KV <70% and waiting ≥5 (%) | 9.47 | 10.23 | 0.34 | -0.76 | +9.13 |

Host hit rate rose by 5.15 points, offsetting the 4.55-point HBM decline. The total gain was 0.60 points, or 617,936 more cached tokens. Mean JCT improved 10.58 s. Median TTFT nearly doubled and the maximum rose by 253.08 s. `v30_dual_tools/comparison.csv:2-21`

| Trace | Physical GPU | Revision | Raw evidence |
| --- | --- | --- | --- |
| v3.0 | 3 | `12e746dd817f` | `gemma3-40x20-cellB-v3-clean_joint-01/events.jsonl:1-4400` `gemma3-40x20-cellB-v3-clean_joint-01/physical.tsv:115-1443` `gemma3-40x20-cellB-v3-clean_joint-01/terminal.metrics:41-128` |
| v2.13 Att24 | 4 | `5589521c314a` | `gemma3-40x20-cellB-v2-clean_joint-24/events.jsonl:1-4400` `gemma3-40x20-cellB-v2-clean_joint-24/physical.tsv:93-1370` `gemma3-40x20-cellB-v2-clean_joint-24/terminal.metrics:41-128` |
| MORI 11 | 4 | `e13f4214f41d` | `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/events.jsonl:1-4400` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/physical.tsv:91-1586` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/gemma3-40x20-cellB-p0-11/terminal.metrics:41-128` |

### Qwen3.8-27B AgentX 64/32

| Measure | v3.0 | v2.13 Att16 | MORI 11 | Δ vs v2.13 | Δ vs MORI |
| --- | --- | --- | --- | --- | --- |
| Makespan (s) | 5,228.84 | 5,170.45 | 5,314.82 | +58.39 | -85.98 |
| Mean JCT (s) | 2,058.87 | 2,038.37 | 2,105.10 | +20.50 | -46.24 |
| Replay-window NVML SM (%) | 94.69 | 96.36 | 97.04 | -1.68 | -2.36 |
| In-flight NVML SM (%) | 99.07 | 98.52 | 99.64 | +0.55 | -0.57 |
| HBM hit (%) | 67.35 | 75.23 | 70.72 | -7.88 | -3.37 |
| Host hit (%) | 24.47 | 15.62 | 18.37 | +8.85 | +6.10 |
| Total hit (%) | 91.82 | 90.84 | 89.09 | +0.98 | +2.73 |
| Completed H2D blocks | 34,637 | 23,729 | 33,751 | +10,908 | +886 |
| Preemptions | 0 | 0 | 0 | +0 | +0 |
| TTFT P50 (s) | 1.234 | 0.877 | 0.523 | +0.356 | +0.711 |
| TTFT P95 (s) | 85.739 | 172.007 | 95.622 | -86.268 | -9.883 |
| TTFT P99 (s) | 925.806 | 561.377 | 869.832 | +364.429 | +55.974 |
| TTFT max (s) | 2,053.893 | 2,239.295 | 2,647.261 | -185.402 | -593.368 |
| TPOT P50 (ms) | 34.406 | 37.436 | 41.401 | -3.030 | -6.995 |
| TPOT P95 (ms) | 82.217 | 120.886 | 124.805 | -38.669 | -42.587 |
| Cold responses | 232 | 266 | 292 | -34 | -60 |
| Prefill compute tokens | 13,008,911 | 14,559,663 | 17,346,783 | -1,550,752 | -4,337,872 |
| Engine steps | 140,340 | 129,730 | 115,223 | +10,610 | +25,117 |
| Samples without in-flight requests | 118 | 55 | 71 | +63 | +47 |
| KV <70% and waiting ≥5 (%) | 71.79 | 41.88 | 1.34 | +29.92 | +70.45 |

Qwen gained 1,550,752 cached tokens and loaded 10,908 additional H2D blocks versus v2.13. The whole-window SM mean fell 1.68 points even as the in-flight mean rose 0.55 points. There were 118 samples with no request in flight, up from 55. Of 116 zero-SM samples, 115 had no outstanding request. `v30_dual_tools/comparison.csv:22-41` `qwen38-64x32-v3-clean_joint-01.audit-metrics.json:64-79` `qwen38-64x32-v3-clean_joint-01/physical.tsv:103-2710`

| Trace | Physical GPU | Revision | Raw evidence |
| --- | --- | --- | --- |
| v3.0 | 2 | `12e746dd817f` | `qwen38-64x32-v3-clean_joint-01/events.jsonl:1-6720` `qwen38-64x32-v3-clean_joint-01/physical.tsv:103-2710` `qwen38-64x32-v3-clean_joint-01/terminal.metrics:41-128` |
| v2.13 Att16 | 7 | `5589521c314a` | `qwen38-64x32-v2-clean_joint-16/events.jsonl:1-6720` `qwen38-64x32-v2-clean_joint-16/physical.tsv:97-2606` `qwen38-64x32-v2-clean_joint-16/terminal.metrics:41-128` |
| MORI 11 | 6 | `e13f4214f41d` | `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/qwen38-64x32-p0-11/events.jsonl:1-6720` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/qwen38-64x32-p0-11/physical.tsv:94-2741` `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/qwen38-64x32-p0-11/terminal.metrics:41-128` |

## Probe gate

The two probe commands were submitted at 06:00:12. Gemma passed at 06:05:38 and Qwen at 06:10:13. Both release checks finished before either replay submission at 06:10:18. `v30_dual_tools/orchestration.log:2-18` `v30_dual_tools/verified.log:3-9`

| Check | Gemma 3 12B IT | Qwen3.8-27B | Evidence |
| --- | --- | --- | --- |
| Cold / HBM / restored parity | true / true / true, 32 IDs per path | true / true / true, 16 IDs on each branch | `probe-v3-gemma3-01/comparison.json:1-9` `probe-v3-qwen38-01/hbm-diagnostic.json:1-20` |
| Forced host restore | 1,248 tokens and 398 H2D blocks per arm, 0 HBM hits | 12,544 tokens and 19 H2D blocks per branch, distinct cold outputs | `probe-v3-gemma3-01.final-gate.log:2-4` `probe-v3-qwen38-01.final-gate.log:2-5` |
| Terminal registry | {} after 9 releases | {} after 7 releases and again after 2 diagnostic releases | `probe-v3-gemma3-01/clean_joint/v3-terminal-programs.json:1-1` `probe-v3-qwen38-01/probe-end-programs.json:1-1` `probe-v3-qwen38-01/v3-terminal-programs.json:1-1` |
| Probe verdict | PASS, vanilla and candidate exited 0 | PASS, 5/5 original checks, engine and checker exited 0 | `probe-v3-gemma3-01.final-gate.log:1-8` `probe-v3-qwen38-01.final-gate.log:1-9` |

Gemma compared the two arms directly. The unchanged v2.13 Qwen checker compares salted cold continuations with two independent host restores. It does not issue an HBM repeat. To verify the requested HBM parity, the terminal diagnostic first saved the original Qwen probe outputs and policy, then issued one isolated cold and one immediate HBM request per branch using the checker’s generation helper. It checked IDs against the original v3 branches and archived v2.13 controls. These four extra requests added 25,088 native HBM hits with zero external hits or H2D blocks. They ran after the original receipt and outside both replay windows. `probe-v3-qwen38-01/generation-host.json:1-185` `probe-v3-qwen38-01/probe-end-policy.json:1-43` `probe-v3-qwen38-01/hbm-diagnostic.json:1-167` `v30_dual_tools/diagnostics.py:37-86` `/data/zx/agent-kvc/results/qwen38-agentx64-mori-20261201/check_host_branches.py:36-88`

Gemma and Qwen both logged the v3 async bridge inside EngineCore. The two probes had zero fatal log matches, zero future-oracle reads and zero safety violations. `probe-v3-gemma3-01/clean_joint/engine.log:59-59` `probe-v3-qwen38-01/engine.log:86-86` `probe-v3-gemma3-01/clean_joint/v3-terminal-policy.json:1-40` `probe-v3-qwen38-01/v3-terminal-policy.json:1-43`

## Replay integrity

The v2.13 checks retain their original definitions, with the pinned revision, scheduler command and expected v3 configuration updated. The trace pairing includes all seven historical comparators plus the matching v2.13 run. Pairing covers the cohort, plan, source key, request ID, prompt hash and input/output targets. The independent summary checks cover 14 fields. `v30_dual_tools/audit.py:113-201` `v30_dual_tools/metrics.diff:1-39` `stage_b_v234_replay_audit.py:51-52`

### Gemma · 11/11 passed

| Check | Verdict | Observed | Audit line |
| --- | --- | --- | --- |
| Probe gate and physical GPU | PASS | Probe 01 on GPU 3 (GPU-c2bead55-8621-7076-336f-43e4722b6a57) | `v30_dual_tools/audit.log:2-2` |
| Exact blocking reservation | PASS | 97 scheduler RUN samples, scheduler PID 2474585, exit 0 | `v30_dual_tools/audit.log:3-3` |
| Pinned revision and configuration | PASS | HEAD 12e746dd817f, empty porcelain before and after, 12 config fields checked against v2.13 Att24 with v3 config substituted | `v30_dual_tools/audit.log:4-4` |
| Request, slot, release and window integrity | PASS | 1,402/1,402 requests, 40/40 programs, 92/92 releases, 0 invalid responses | `v30_dual_tools/audit.log:5-5` |
| Trace input pairing | PASS | 8/8 complete baseline traces matched | `v30_dual_tools/audit.log:6-6` |
| Usable slots and geometry | PASS | 49,151 usable of 49,152. Cache configuration matched in all three scrapes. | `v30_dual_tools/audit.log:7-7` |
| Independent summary agreement | PASS | All 14 fields matched. No extra fields. | `v30_dual_tools/audit.log:8-8` |
| Terminal counter reconciliation | PASS | Scrapes matched. Trace cached 93,369,360 tokens. Native queries included two preflight tokens. | `v30_dual_tools/audit.log:9-9` |
| Scheduler and process exits | PASS | Scheduler, server and client exited 0. Observer stopped by SIGINT. No fatal errors. | `v30_dual_tools/audit.log:10-10` |
| GPU ownership coverage | PASS | 581 polls, 47 health rows, 0 foreign or unresolved PIDs | `v30_dual_tools/audit.log:11-11` |
| GPU release | PASS | No compute or graphics PIDs and 0% SM at 06:58:39.820 CST. Reservation retired. | `v30_dual_tools/audit.log:12-12` |

Full-precision metrics and source paths for each check are in [gemma3-40x20-cellB-v3-clean_joint-01.audit-metrics.json](gemma3-40x20-cellB-v3-clean_joint-01.audit-metrics.json). `gemma3-40x20-cellB-v3-clean_joint-01.audit-metrics.json:5830-5899` `gemma3-40x20-cellB-v3-clean_joint-01/summary.json:1-24` `gemma3-40x20-cellB-v3-clean_joint-01/engine.metrics:28594-29229`

### Qwen · 13/13 passed

| Check | Verdict | Observed | Audit line |
| --- | --- | --- | --- |
| Probe gate and physical GPU | PASS | Probe 01 on GPU 2 (GPU-cbf66259-f4ab-0ede-1811-82037dde5924) | `v30_dual_tools/audit.log:16-16` |
| Exact blocking reservation | PASS | 182 scheduler RUN samples, scheduler PID 2474606, exit 0 | `v30_dual_tools/audit.log:17-17` |
| Pinned revision and configuration | PASS | HEAD 12e746dd817f, empty porcelain before and after, 12 config fields checked against v2.13 Att16 with v3 config substituted | `v30_dual_tools/audit.log:18-18` |
| Request, slot, release and window integrity | PASS | 2,151/2,151 requests, 64/64 programs, 137/137 releases, 0 invalid responses | `v30_dual_tools/audit.log:19-19` |
| Trace input pairing | PASS | 8/8 complete baseline traces matched | `v30_dual_tools/audit.log:20-20` |
| Usable slots and geometry | PASS | 1,483 usable of 1,484. Cache configuration matched in all three scrapes. | `v30_dual_tools/audit.log:21-21` |
| Independent summary agreement | PASS | All 14 fields matched. No extra fields. | `v30_dual_tools/audit.log:22-22` |
| Terminal counter reconciliation | PASS | Scrapes matched. Trace cached 145,965,904 tokens. Native queries included two preflight tokens. | `v30_dual_tools/audit.log:23-23` |
| Scheduler and process exits | PASS | Scheduler, server and client exited 0. Observer stopped by SIGINT. No fatal errors. | `v30_dual_tools/audit.log:24-24` |
| GPU ownership coverage | PASS | 1,089 polls, 89 health rows, 0 foreign or unresolved PIDs | `v30_dual_tools/audit.log:25-25` |
| GPU release | PASS | No compute or graphics PIDs and 0% SM at 07:41:06.075 CST. Reservation retired. | `v30_dual_tools/audit.log:26-26` |
| Zero preemptions | PASS | 0 | `v30_dual_tools/audit.log:27-27` |
| Frozen trace turn join | PASS | 2,151 successful requests joined, 2,087 later-turn requests | `v30_dual_tools/audit.log:28-28` |

Full-precision metrics and source paths for each check are in [qwen38-64x32-v3-clean_joint-01.audit-metrics.json](qwen38-64x32-v3-clean_joint-01.audit-metrics.json). `qwen38-64x32-v3-clean_joint-01.audit-metrics.json:5846-5927` `qwen38-64x32-v3-clean_joint-01/summary.json:1-24` `qwen38-64x32-v3-clean_joint-01/engine.metrics:55302-55937`

## Terminal v3 telemetry

All five GET requests returned HTTP 200 before shutdown. The four JSON routes were `/programs`, `/agentinfer/mori/policy`, `/agentinfer/mori/metrics` and `/agentinfer/mori/cache`. Native Prometheus counters came from `/metrics`. Each POST to `/programs/release` returns a release receipt. The subsequent GET to `/programs` returned `{}` and cache owners and placements were empty. `v30_dual_tools/verified.log:3-6` `agentinfer/agentcache/mori/admission_api.py:50-55` `agentinfer/agentcache/mori/admission_api.py:299-305`

**External admission timer disabled.** EngineCore logged `CleanJointV3AsyncSchedulerBridge` and the utility returned the enabled `stage_b="v3"` payload. This IPC path requires `uses_periodic_timer=False`, so the engine bypasses timer creation. This is a code-path verification, with no separate timer counter exported. `gemma3-40x20-cellB-v3-clean_joint-01/engine.log:59-59` `qwen38-64x32-v3-clean_joint-01/engine.log:218-218` `agentinfer/agentcache/mori/bridge.py:117-128` `agentinfer/agentcache/mori/ipc.py:118-121` `agentinfer/agentcache/mori/program_lifecycle.py:58-61` `agentinfer/agentcache/mori/program_lifecycle.py:338-344` `agentinfer/agentcache/mori/timer.py:101-113`

| Terminal policy field | Gemma | Qwen |
| --- | --- | --- |
| `stage_b` | v3 | v3 |
| `future_oracle_reads` | 0 | 0 |
| `safety_violations` | 0 | 0 |
| `queued_shrink` | 2 | 33 |
| `hbm_demotion` | 30 | 69 |
| `admitted` | 1,403 | 2,152 |
| `orig_cold` | 198 | 234 |
| `p4_lb_approximations` | 0 | 946 |
| `p3_evicted_cohorts` | 44,022 | 10,082 |
| `p3_restored_cohorts` | 21,607 | 3,804 |
| `restored_blocks` | 1,348,189 | 34,637 |
| `completed_d2h_blocks` | 1,196,975 | 43,729 |
| `restore_samples` | 405 | 980 |
| `q_restore` | 0.4994798806112043 | 0.46341206830132414 |
| `q_pcie_1` | 3.596785365037508e-05 | 0.0035163035629052087 |

| Workload | CPU series (ns) | Sample count | p50 | p95 | p99 | p99.9 | Max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Gemma | `sched_cpu_ns` | 100,000 | 319,338 | 3,581,021 | 29,796,465 | 152,521,789 | 933,333,692 |
| Gemma | `banker_ns` | 78,971 | 801 | 7,358 | 36,127 | 1,364,441 | 2,670,495 |
| Qwen | `sched_cpu_ns` | 100,000 | 379,287 | 8,119,789 | 15,561,027 | 24,217,290 | 88,287,822 |
| Qwen | `banker_ns` | 100,000 | 437 | 851 | 1,128 | 2,776 | 20,114 |

The policy includes the preflight request. Its restored blocks match the Prometheus H2D counter for each workload. D2H counts come from v3 policy telemetry. The historical Prometheus exports have no equivalent completed D2H counter. `q_restore` tracks cohort redemption and `q_pcie_1` estimates excess transfer time in seconds per page. CPU quantiles use the latest 100,000 observations at most, with nearest-rank selection. They cannot be summed to infer whole-run CPU cost. `agentinfer/agentcache/mori/joint_v3.py:306-324` `agentinfer/agentcache/mori/joint_v3.py:363-371` `agentinfer/agentcache/mori/joint_v3.py:384-400` `agentinfer/agentcache/mori/joint_v3.py:441-448` `agentinfer/agentcache/mori/joint_v3.py:532-552`

**Gemma** `gemma3-40x20-cellB-v3-clean_joint-01/v3-terminal-policy.json:1-50` `gemma3-40x20-cellB-v3-clean_joint-01/v3-terminal-http.json:1-27` `gemma3-40x20-cellB-v3-clean_joint-01/v3-terminal-programs.json:1-1` `gemma3-40x20-cellB-v3-clean_joint-01/v3-terminal-cache.json:1-5` `gemma3-40x20-cellB-v3-clean_joint-01/v3-terminal-metrics.json:1-10` `gemma3-40x20-cellB-v3-clean_joint-01/v3-terminal.metrics:41-128`

**Qwen** `qwen38-64x32-v3-clean_joint-01/v3-terminal-policy.json:1-50` `qwen38-64x32-v3-clean_joint-01/v3-terminal-http.json:1-27` `qwen38-64x32-v3-clean_joint-01/v3-terminal-programs.json:1-1` `qwen38-64x32-v3-clean_joint-01/v3-terminal-cache.json:1-5` `qwen38-64x32-v3-clean_joint-01/v3-terminal-metrics.json:1-10` `qwen38-64x32-v3-clean_joint-01/v3-terminal.metrics:41-128`

## Measurement and ownership checks

Makespan spans the client’s window start to end. JCT runs from slot admission to slot completion. TTFT uses the response median and exclusive p95/p99. TPOT divides latency after the first token by output count minus one and uses inclusive p95. HBM and host hits each divide by total native prefix queries. The engine includes a two-token preflight. Removing it reconciles query and prefill totals with the trace. `v30_dual_tools/metrics.py:271-325` `v30_dual_tools/metrics.py:348-390` `v30_dual_tools/audit.log:9-9` `v30_dual_tools/audit.log:23-23`

| Model | Native queries | HBM hits | Host hits | Trace input | Trace cached | Trace output |
| --- | --- | --- | --- | --- | --- | --- |
| Gemma | 103,498,962 | 62,101,472 | 31,267,888 | 103,498,960 | 93,369,360 | 583,593 |
| Qwen | 158,974,815 | 107,065,392 | 38,900,512 | 158,974,813 | 145,965,904 | 922,280 |

The replay SM mean uses the observer’s NVML samples within each client window. The KV and waiting measure is the fraction of engine log samples with KV utilization below 70% and at least five waiting requests. In-flight samples have at least one outstanding request. The independent GPU guard sampled process ownership nominally every five seconds and recorded scheduler status every 30 seconds. No in-flight span had two consecutive zero-SM samples. Monitoring is sampled, and instantaneous activity between samples can be missed. `v30_dual_tools/metrics.py:146-197` `v30_dual_tools/metrics.py:315-341` `v30_dual_tools/launch.py:52-140`

| Model | Window in CST | SM samples | In flight | SM 0% | Max sample gap (s) | Max guard gap (s) | Longest zero-SM span (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Gemma | 06:14:05.583–06:58:23.298 | 1329 | 1294 | 54 | 2.105 | 10.779 | 40.011 |
| Qwen | 06:13:39.688–07:40:48.525 | 2608 | 2490 | 116 | 12.350 | 10.857 | 146.051 |

**Gemma** `gemma3-40x20-cellB-v3-clean_joint-01.checkpoints.jsonl:1-582` `gemma3-40x20-cellB-v3-clean_joint-01/health.jsonl:1-47` `gemma3-40x20-cellB-v3-clean_joint-01.reservation.jsonl:1-98` `gemma3-40x20-cellB-v3-clean_joint-01/physical.tsv:445-446` `gemma3-40x20-cellB-v3-clean_joint-01/physical.tsv:1409-1429`

**Qwen** `qwen38-64x32-v3-clean_joint-01.checkpoints.jsonl:1-1090` `qwen38-64x32-v3-clean_joint-01/health.jsonl:1-89` `qwen38-64x32-v3-clean_joint-01.reservation.jsonl:1-183` `qwen38-64x32-v3-clean_joint-01/physical.tsv:1445-1446` `qwen38-64x32-v3-clean_joint-01/physical.tsv:2562-2635`

The release watcher observed empty compute and graphics PID lists at each server exit. SM fell to 0% within 0.155 s of Gemma’s replay server exit and 0.264 s of Qwen’s. The scheduler retired each reservation. A second check found no residual session, EngineCore, observer, client, checker or scheduler PID. `v30_dual_tools/verified.log:1-9` `v30_dual_tools/final-state.log:24-33`

| Run | GPU | Guard polls | Idle CST | Compute / graphics / SM | Evidence |
| --- | --- | --- | --- | --- | --- |
| probe-v3-gemma3-01 | 3 | 65 | 06:05:28.387 | 0 / 0 / 0% | `probe-v3-gemma3-01.exit-observations.jsonl:1-5` `probe-v3-gemma3-01.post-release-gpu.log:1-2` `probe-v3-gemma3-01.completion.json:1-110` |
| probe-v3-qwen38-01 | 2 | 119 | 06:10:03.814 | 0 / 0 / 0% | `probe-v3-qwen38-01.exit-observations.jsonl:1-6` `probe-v3-qwen38-01.post-release-gpu.log:1-2` `probe-v3-qwen38-01.completion.json:1-97` |
| gemma3-40x20-cellB-v3-clean_joint-01 | 3 | 581 | 06:58:39.820 | 0 / 0 / 0% | `gemma3-40x20-cellB-v3-clean_joint-01.exit-observations.jsonl:1-5` `gemma3-40x20-cellB-v3-clean_joint-01.post-release-gpu.log:1-2` `gemma3-40x20-cellB-v3-clean_joint-01.completion.json:1-105` |
| qwen38-64x32-v3-clean_joint-01 | 2 | 1089 | 07:41:06.075 | 0 / 0 / 0% | `qwen38-64x32-v3-clean_joint-01.exit-observations.jsonl:1-6` `qwen38-64x32-v3-clean_joint-01.post-release-gpu.log:1-2` `qwen38-64x32-v3-clean_joint-01.completion.json:1-105` |

**Shutdown warnings.** After terminal diagnostics, vLLM reported force-stopping its remaining EngineCore and Python reported one semaphore for cleanup in each server log. The same warnings appear in both v2.13 replays. The API servers and clients exited 0. Both observers exited −2 in `time.sleep(2)` when the runner sent SIGINT, as accepted by the v2.13 audit. The Gemma vanilla probe and Qwen replay also logged two and eleven caught Triton cache reload tracebacks respectively. There were no fatal matches, guard stalls or invalid responses. `gemma3-40x20-cellB-v3-clean_joint-01/engine.log:2263-2290` `qwen38-64x32-v3-clean_joint-01/engine.log:3827-3854` `gemma3-40x20-cellB-v2-clean_joint-24/engine.log:2309-2320` `qwen38-64x32-v2-clean_joint-16/engine.log:3846-3857` `gemma3-40x20-cellB-v3-clean_joint-01/observer.log:1-6` `qwen38-64x32-v3-clean_joint-01/observer.log:1-6` `qwen38-64x32-v3-clean_joint-01/engine.log:115-192` `probe-v3-gemma3-01/vanilla/engine.log:60-72`

The probe logs show the same shutdown sequence. `probe-v3-gemma3-01/vanilla/engine.log:154-165` `probe-v3-gemma3-01/clean_joint/engine.log:142-153` `probe-v3-qwen38-01/engine.log:265-276`

## Execution record

The launcher waited until two scheduler-available L20X cards were idle. GPUs 4–7 remained occupied at both submissions. At 06:00 and 06:10 CST, GPUs 3 and 2 were within the permitted 05:00–23:00 window. Each job ran under its own blocking reservation with a 60-second queue limit. Each recorded a fresh Shanghai date check immediately before submission. `v30_dual_tools/probe-selection.log:369-383` `v30_dual_tools/replay-selection.log:1-15` `v30_dual_tools/launch.py:65-74` `v30_dual_tools/launch.py:350-379`

The following commands are transcribed from the four launch logs and grouped by parallel phase. Each comment shows the date check recorded immediately before that command. The launcher used the pinned worktree as the scheduler working directory. Attempt 01 artifacts are immutable and the launcher refuses to reuse them.

### Parallel probes

```text
# TZ=Asia/Shanghai date 2026-12-19T06:00:12.726942101+08:00 CST physical_gpu=3 allowed=True
/usr/bin/gpu run -G 3 -t 20m -n CleanJoint-v3.0-gemma3-probe -w 60s -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe_gemma3_v3.py 01
# TZ=Asia/Shanghai date 2026-12-19T06:00:12.687914149+08:00 CST physical_gpu=2 allowed=True
/usr/bin/gpu run -G 2 -t 20m -n CleanJoint-v3.0-qwen38-probe -w 60s -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe_qwen38_v3.py 01
```

`probe-v3-gemma3-01.launch.log:1-5` `probe-v3-gemma3-01.preflight.log:1-8` `probe-v3-qwen38-01.launch.log:1-5` `probe-v3-qwen38-01.preflight.log:1-8`

### Parallel replays after both gates

```text
# TZ=Asia/Shanghai date 2026-12-19T06:10:18.193538897+08:00 CST physical_gpu=3 allowed=True
/usr/bin/gpu run -G 3 -t 2h -n CleanJoint-v3.0-gemma3-replay -w 60s -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/run_stage_b_v3.py gemma3-40x20-cellB clean_joint 01
# TZ=Asia/Shanghai date 2026-12-19T06:10:18.219087630+08:00 CST physical_gpu=2 allowed=True
/usr/bin/gpu run -G 2 -t 3h -n CleanJoint-v3.0-qwen38-replay -w 60s -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/run_stage_b_v3.py qwen38-64x32 clean_joint 01
```

`gemma3-40x20-cellB-v3-clean_joint-01.launch.log:1-5` `gemma3-40x20-cellB-v3-clean_joint-01.preflight.log:1-8` `qwen38-64x32-v3-clean_joint-01.launch.log:1-5` `qwen38-64x32-v3-clean_joint-01.preflight.log:1-8`

### Environment and workload controls

Python 3.12.13, vLLM 0.31.0+cu129 and PyTorch 2.13.0+cu129 ran offline. The command comparison matched all five engines to their archived v2.13 counterparts after verifying the v3 configuration and normalizing loopback ports. All five ports differed. The Qwen probe used the requested 20-minute reservation in place of the historical 30 minutes and finished in 591 s. `v30_dual_tools/verified-inputs.log:1-79` `v30_dual_tools/check_flags.log:1-5` `v30_dual_tools/verified.log:3-8` `QWEN38_64X32_V2_ATTEMPT16_REPORT.md:9-10`

Both replays used BF16, context 131,072, 128 sequences, 8,192 batched tokens, prefix caching, hybrid KV management and eager CPU offload with 111,247,360,000 host bytes. Gemma Cell B used 51,539,607,552 KV bytes and block size 16. Qwen used GPU memory utilization 0.885 and aligned Mamba caching with float32 SSM state. The Gemma restore probe retained its 600 MiB device and 6 GiB host cache. The Qwen probe retained replay geometry. `run_stage_b_v3.py:123-258` `probe_gemma3_v3.py:28-32` `probe_qwen38_v3.py:63-139`

The wrappers retain the original clients, observer, health checks and teardown. The v3 command sets `--additional-config '{"agentcache": {"strategy": "clean_joint", "stage_b": "v3"}}'`. Review the [wrapper diff](v30_dual_tools/wrappers.diff) and the following exact engine and child commands. `v30_dual_tools/wrappers.diff:1-174` `run_stage_b_v3.py:255-326`

| Job | Port | Recorded argument vectors |
| --- | --- | --- |
| probe-v3-gemma3-01/vanilla | 39449 | `probe-v3-gemma3-01/vanilla/engine.command:1-1` |
| probe-v3-gemma3-01/clean_joint | 39399 | `probe-v3-gemma3-01/clean_joint/engine.command:1-1` |
| probe-v3-qwen38-01 | 47761 | `probe-v3-qwen38-01/engine.command:1-1` `probe-v3-qwen38-01/generation-host.command:1-1` |
| gemma3-40x20-cellB-v3-clean_joint-01 | 35163 | `gemma3-40x20-cellB-v3-clean_joint-01/client.command:1-1` `gemma3-40x20-cellB-v3-clean_joint-01/engine.command:1-1` `gemma3-40x20-cellB-v3-clean_joint-01/observer.command:1-1` |
| qwen38-64x32-v3-clean_joint-01 | 35153 | `qwen38-64x32-v3-clean_joint-01/client.command:1-1` `qwen38-64x32-v3-clean_joint-01/engine.command:1-1` `qwen38-64x32-v3-clean_joint-01/observer.command:1-1` |

### Launch and audit commands

The first command group records the one-time launch. The second group checks existing evidence. Run the report generator after those checks to refresh the report and comparison CSV. The final process check also examines the local process table, so its historical receipt is authoritative if PIDs are later reused.

```bash
cd /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/v30_dual_tools
export TZ=Asia/Shanghai PYTHONDONTWRITEBYTECODE=1
set -o pipefail
/data/zx-envs/agentinfer-vllm-0.31.0/bin/python -B -u launch.py 2>&1 | tee orchestration.log
```

```bash
cd /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/v30_dual_tools
/data/zx-envs/agentinfer-vllm-0.31.0/bin/python -B check_flags.py
/data/zx-envs/agentinfer-vllm-0.31.0/bin/python -B validate_baseline.py
/data/zx-envs/agentinfer-vllm-0.31.0/bin/python -B audit.py
/data/zx-envs/agentinfer-vllm-0.31.0/bin/python -B verify.py
/data/zx-envs/agentinfer-vllm-0.31.0/bin/python -B report.py
```

The launcher and independent audit both exited 0. The raw replay evidence includes `events.jsonl`, `health.jsonl`, `physical.tsv`, `ready.metrics`, `terminal.metrics`, `engine.metrics`, `engine.log`, `process-exits.json`, `summary.json` and the `v3-terminal` snapshots in each run directory. Sibling files carry the scheduler, guard, release and audit evidence. `v30_dual_tools/launch.exit:1-1` `v30_dual_tools/audit.exit:1-1` `v30_dual_tools/orchestration.log:19-23` `v30_dual_tools/audit.log:1-30`
