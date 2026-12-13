Both **CleanJoint Stage B v2.4** replays completed and passed integrity validation. **Gemma Phase A STOP** because replay SM was **81.53%**, 3.47 percentage points below the 85% gate. Its 2,912.07 s makespan met the 3,000 s gate. **Qwen Phase B PASS**, with all 10 named baselines paired. [Gemma verdict:1-19](/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/gemma3-40x20-cellB-v2-clean_joint-14.verdict.log:1) · [Qwen verdict:1-33](/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-06.verdict.log:1)

| Metric | Gemma-3 Attempt 14 | Qwen3.8 Attempt 06 |
|---|---:|---:|
| Probe parity | Probe 16 PASS, all exact gates | Probe 07 PASS, 5/5 |
| Responses / programs | 1,402 / 40 | 2,151 / 64 |
| Makespan | 2,912.07 s | 5,648.65 s |
| Mean JCT | 1,123.42 s | 2,240.32 s |
| HBM / external / total hit | 41.28% / 48.44% / 89.73% | 72.86% / 18.09% / 90.95% |
| H2D blocks / preemptions | 2,775,029 / 7 | 28,715 / 0 |
| TTFT P50 / P95 / P99 / max (s) | 1.86 / 49.35 / 90.17 / 174.33 | 0.97 / 157.10 / 681.21 / 2,272.20 |
| TPOT P50 / P95 (ms) | 30.758 / 66.438 | 43.011 / 123.037 |
| NVML replay / in-flight SM | 81.53% / 83.91% | 86.33% / 88.99% |

[Gemma replay metrics:95-154](/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/GEMMA3_CELLB_V2_ATTEMPT14_REPORT.md:95) · [Qwen replay metrics:94-184](/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/QWEN38_64X32_V2_ATTEMPT06_REPORT.md:94)

| Comparison | Makespan Δ | Mean JCT Δ | HBM / ext / total Δ (pp) | H2D / preemptions Δ | Replay / in-flight SM Δ (pp) |
|---|---:|---:|---:|---:|---:|
| Gemma vs v2.3.8 Att13 | +29.41 s (+1.02%) | +8.00 s | −23.87 / +24.28 / +0.41 | +1,381,189 / +1 | −1.17 / −1.99 |
| Gemma vs MORI 11 | −93.26 s (−3.10%) | −68.43 s | −17.09 / +22.32 / +5.23 | +1,645,238 / +7 | −11.40 / −11.17 |
| Qwen vs v2.3.8 Att05 | +297.53 s (+5.56%) | +199.17 s | −1.18 / +2.11 / +0.93 | +4,321 / 0 | −8.95 / −8.63 |
| Qwen vs MORI 11 | +333.83 s (+6.28%) | +135.22 s | +2.15 / −0.29 / +1.86 | −5,036 / 0 | −10.72 / −10.64 |

[Gemma report and full deltas:158-190](/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/GEMMA3_CELLB_V2_ATTEMPT14_REPORT.md:158) · [Qwen report and full deltas:185-267](/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/QWEN38_64X32_V2_ATTEMPT06_REPORT.md:185)

Gemma used **GPU 7** (`GPU-0e488755-d8ed-b688-81e7-8e377dc10fd5`) and Qwen used **GPU 4** (`GPU-3e893502-9769-d3ff-450d-2033b31bb63e`). Both GPUs were scheduler-available at the final recheck with `compute []`, `graphics []`, and `SM 0%`. No owned child or scheduler processes remained. The worktree was clean at `cd86298d3d08ac4420c5b06cd427160baa5ee19b`. [Final release receipt:68-73](/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/stage-b-v24-dual.final-release.log:68)

I corrected Gemma’s engine-log line indexes and reran Qwen’s audit using the historical Phase B cadence rule. Qwen’s longest in-replay guard interval was **5.428 s**. The **7.486 s** interval occurred after replay, with empty GPU PID lists at both ends. Both recomputations reproduced the metrics. [Gemma audit receipt:12-18](/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/stage-b-v24-gemma3-audit.log:12) · [Qwen audit receipt:12-19](/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/stage-b-v24-qwen38-audit.log:12)