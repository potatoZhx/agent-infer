Both CleanJoint Stage B v2.5 probes passed, and both replays completed every request. **Gemma Phase A STOP. Qwen Phase B FAIL.** The reports retain the raw measurements and baseline comparisons as descriptive results.

- **Gemma-3 Probe 17 → Attempt 15**, L20X GPU **7** (`GPU-0e488755-d8ed-b688-81e7-8e377dc10fd5`). All exact probe gates passed. Replay SM was **84.76%**, 0.236 percentage points below the 85% gate. The longest in-replay ownership sampling interval was **18.785 s**, exceeding the historical 6 s cadence limit. [Probe audit:2–14](/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-17.parity-audit.log:2) · [GEMMA3_CELLB_V2_ATTEMPT15_REPORT.md:1–7](/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/GEMMA3_CELLB_V2_ATTEMPT15_REPORT.md:1)
- **Qwen3.8 Probe 08 → Attempt 07**, L20X GPU **5** (`GPU-74686e20-1b86-e2b5-32e3-cee14db6d96c`). Probe parity passed **5/5**. The replay completed all **2,151 responses**, but the guard recorded a foreign compute PID on **70 polls**. The runner’s ownership assertion exited with status **1** before writing `summary.json`. The independent audit recovered the metrics and matched all 11 baselines from raw artifacts. [Probe audit:2–12](/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-08.parity-audit.log:2) · [QWEN38_64X32_V2_ATTEMPT07_REPORT.md:220–224](/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/QWEN38_64X32_V2_ATTEMPT07_REPORT.md:220) · [Pairing verdict:31–32](/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/qwen38-64x32-v2-clean_joint-07.verdict.log:31)

| Replay metric | Gemma Attempt 15 | Qwen Attempt 07 |
|---|---:|---:|
| Responses / completed programs | 1,402 / 40 | 2,151 / 64 |
| Makespan | 2,842.31 s | 7,861.46 s |
| Mean JCT | 1,100.72 s | 3,263.24 s |
| HBM / external / total hit | 63.78% / 25.31% / 89.10% | 46.48% / 27.55% / 74.03% |
| H2D blocks / preemptions | 1,468,032 / 2 | 51,383 / 4 |
| TTFT P50 / P95 / P99 / max | 0.57 / 50.94 / 84.65 / 91.74 s | 23.40 / 140.36 / 208.37 / 504.87 s |
| TPOT P50 / P95 | 27.580 / 56.628 ms | 78.284 / 199.211 ms |
| NVML replay / in-flight SM | 84.76% / 87.67% | 96.63% / 99.45% |

[Gemma metrics:97–155](/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/GEMMA3_CELLB_V2_ATTEMPT15_REPORT.md:97) · [Qwen metrics:96–181](/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/QWEN38_64X32_V2_ATTEMPT07_REPORT.md:96)

| Comparison | Makespan Δ | Mean JCT Δ | HBM / ext / total Δ (pp) | H2D / preemptions Δ | Replay / in-flight SM Δ (pp) |
|---|---:|---:|---:|---:|---:|
| Gemma vs v2.4 Att14 | −69.76 s (−2.40%) | −22.70 s | +22.50 / −23.13 / −0.63 | −1,306,997 / −5 | +3.23 / +3.76 |
| Gemma vs v2.3.8 Att13 | −40.35 s (−1.40%) | −14.70 s | −1.37 / +1.15 / −0.22 | +74,192 / −4 | +2.06 / +1.76 |
| Gemma vs MORI 11 | −163.02 s (−5.42%) | −91.13 s | +5.41 / −0.81 / +4.60 | +338,241 / +2 | −8.17 / −7.41 |
| Qwen vs v2.4 Att06 | +2,212.81 s (+39.17%) | +1,022.91 s | −26.38 / +9.47 / −16.92 | +22,668 / +4 | +10.30 / +10.46 |
| Qwen vs v2.3.8 Att05 | +2,510.33 s (+46.91%) | +1,222.08 s | −27.56 / +11.57 / −15.99 | +26,989 / +4 | +1.35 / +1.82 |
| Qwen vs MORI 11 | +2,546.64 s (+47.92%) | +1,158.13 s | −24.23 / +9.18 / −15.06 | +17,632 / +4 | −0.42 / −0.19 |

[Gemma comparison and latency deltas:165–187](/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/GEMMA3_CELLB_V2_ATTEMPT15_REPORT.md:165) · [Qwen comparison and latency deltas:226–313](/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/QWEN38_64X32_V2_ATTEMPT07_REPORT.md:226)

Both v2.5 reservations released with `compute []`, `graphics []`, and `SM 0%`. The final dual check found no owned child or scheduler processes. GPU 7 was NVML-idle at that check and held a later, unrelated scheduler reservation. The worktree was clean at `fb3b998783fcede3302b3cd778d95d83f7fb3a18`. [Final release and Git verification:80–89](/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/stage-b-v25-dual.final-release.log:80)