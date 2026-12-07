# Zero-GPU diagnostic · 2026-12-03

**Stage A misses the joint-win criterion.** Compared with simulated relief, Stage A reduces makespan by 15.9% and mean slot JCT by 15.0%. TTFT P99 falls from 92.70 s to 25.05 s. The request-only factor is faster than Stage A on both outcomes. AgentX passes the 1% simulated non-regression check. The capacity sweep shows the greatest hybrid gains at tight HBM budgets. [Factor and AgentX checks](matrix_index.json#L2-L47) · [Sweep results](experiment.log#L200-L235)

## Closed-loop replay and calibration

SWE uses 32 frozen tasks, 16 FIFO client slots and 2,435 requests. Release is the later of the send predecessor's completion plus the frozen gap and the context predecessor's completion. An empty slot immediately admits the next task. The available SWE plan preserves lineage and lengths. The simulator estimates cacheable tokens from the completed predecessor and uses a 512-token allowance on trim edges. Cross-session radix sharing is outside this model. [SWE frozen plan](../joint-sched-kvc-local-20261201/stage0_audit/gpu_ab_20261202T091107Z_1422217/pair-01/swe/mori_safe_relief/replay/replay-plan.json#L33-L95) · [Release and prefix logic](sim_engine.py#L222-L301)

AgentX uses the archived client's fingerprint-matched plan and hash-block snapshots for 64 tasks, 32 slots and 2,151 requests. Execution records and send events reconcile all request IDs and token counts. The frozen plan supplies the dependency edges and source gaps. The replay matches the last completed per-actor block snapshot. The archived paired audit reports an incomplete client-to-engine join, so archived client timings are descriptive. [Archived client](../mori-figure5-l20x-20261120/concurrency-32-short64-20261123/replay_full64.py#L64-L98) · [Parser checks](sim_engine.py#L66-L110) · [Paired audit](../joint-sched-kvc-local-20261201/stage0_audit/gpu_ab_20261201T193954Z_1062117/ab_summary.md#L1-L26)

The L20X step model uses a linear prefill term, quadratic attention-pair work, a decode bandwidth term and per-step overhead. The fit uses Round 5 post-dispatch prefill and low-quantile decode observations. The closed-loop grid fits a shared step-time multiplier and two causal reference admission parameters on relief alone. The selected multiplier is 0.45, with 12 s acting-state grace and 90 s for large cold admissions under eviction pressure. The fitted decode slope gives an effective bandwidth of 6.34 TB/s in this model. PCIe uses 49 GB/s H2D and 43 GB/s D2H, compared with 49.006 and 43.227 GB/s in the archive. Directional DMA overlaps independent compute and gates reuse of pinned pages at acknowledgement. [Fit and grid](run_experiments.py#L37-L132) · [Selected parameters and residuals](calibration.json#L9961-L10067) · [Reservation and DMA](sim_engine.py#L335-L420)

| Calibration metric | Round 5 observed | Simulator | Error |
|---|---:|---:|---:|
| Pair-01 makespan, s | 2,386.432 | 2,317.722 | -2.9% |
| Three-run mean makespan, s | 2,428.118 | 2,317.722 | -4.5% |
| Mean slot JCT, s | 903.532 | 841.262 | -6.9% |
| Mean common JCT, s | 1,286.475 | 1,206.947 | -6.2% |
| TTFT P50, s | 0.257 | 0.152 | -40.7% |
| TTFT P99, s | 87.183 | 92.696 | +6.3% |
| HBM hit, % | 67.395 | 61.847 | -5.55 pp |
| DRAM hit, % | 21.171 | 20.222 | -0.95 pp |
| Prefill compute, Mtok | 9.421 | 14.775 | +56.8% |
| H2D, GB | 1,714.818 | 1,637.926 | -4.5% |
| D2H, GB | 2,659.117 | 1,437.845 | -45.9% |
| Forward steps | 251,964.000 | 309,910.000 | +23.0% |
| ac25e5fe slot start, s | 798.595 | 766.534 | -4.0% |
| cc31c2e5 finish, s | 2,354.577 | 2,041.199 | -13.3% |

The archive gives 21.171% DRAM hits after subtracting native HBM hits from cached input tokens. Pair-01's 2,428.768 s is the wrapper time. The 2,428.118 s three-run mean in the table uses frozen makespans. The largest remaining errors are prefill compute, D2H traffic and the end of the cc31c2e5 task. This limits the use of the fit for causal attribution or production speedup forecasts. [Pair summaries](../joint-sched-kvc-local-20261201/stage0_audit/gpu_ab_20261202T091107Z_1422217/ab_summary.md#L8-L29) · [Pair-01 counters](../joint-sched-kvc-local-20261201/stage0_audit/gpu_ab_20261202T091107Z_1422217/pair-01/swe/mori_safe_relief/replay/summary.json#L17-L85) · [Calibration residuals](calibration.json#L9974-L10064)

## Stage A · request order × KV policy

SWE uses the resolved Round 5 budgets of 122,192 HBM and 349,504 DRAM token equivalents. Relief and vanilla are simulated baselines. Relief uses device-prefix ordering, bounded pressure deferral and writeback before physical reuse. The two factor arms replace only request selection or only the KV and Ski-Rental policy. [Resolved capacity](../joint-sched-kvc-local-20261201/stage0_audit/gpu_ab_20261202T091107Z_1422217/pair-01/swe/mori_safe_relief/resolved-capacity.json#L1) · [Policy arm definitions](sim_engine.py#L152-L168) · [Reference and joint admission](sim_engine.py#L423-L544)

| Policy | Makespan s | Slot mean JCT s | Common mean JCT s | TTFT P99 s |
|---|---:|---:|---:|---:|
| `vanilla_vllm` | 2,480.68 | 986.54 | 1,422.34 | 40.57 |
| `mori_safe_relief` | 2,317.72 | 841.26 | 1,206.95 | 92.70 |
| `factor_req_only` | 1,622.22 | 496.84 | 672.12 | 10.27 |
| `factor_kv_only` | 2,166.56 | 806.01 | 1,155.74 | 90.25 |
| `clean_joint_a` | 1,948.50 | 715.32 | 1,012.23 | 25.05 |

Request-only leads Stage A by 326.3 s of makespan and 218.5 s of mean slot JCT. Stage A also has more prefill work (34.31 vs 12.07 Mtok) and a lower HBM hit rate (25.6% vs 49.1%). The factorial interaction is +477.4 s makespan and +253.7 s slot mean JCT, where positive values indicate worse than additive. The one-token decode sensitivity retains the request-only lead and Stage A's win over relief. [Factor contrasts](matrix_index.json#L2-L35) · [Raw and sensitivity runs](experiment.log#L193-L199) · [One-token runs](experiment.log#L237-L243)

## AgentX 64/32

Stage A makespan is 1633.71 s vs 1629.72 s for simulated relief (+0.24%). Mean slot JCT is 537.77 s vs 539.12 s (-0.25%) and TTFT P99 is 23.08 s in both arms. Makespan and mean slot JCT also pass at one-token granularity (+0.58% and +0.49%). AgentX uses the archived dense model's KV byte width and capacities with the SWE-fitted timing coefficients. Archived MORI-safe client makespan is 2194.41 s and mean slot JCT is 775.81 s. The 1% check applies within the simulator. [AgentX contrasts](matrix_index.json#L36-L47) · [One-token check](experiment.log#L242-L243) · [Archived client events](../joint-sched-kvc-local-20261201/stage0_audit/gpu_ab_20261201T193954Z_1062117/pair-01/agentx64/mori_safe/events.jsonl#L1-L6720)

## Stage B · 36-cell capacity sweep

Cells show makespan / slot mean JCT / TTFT P99 in seconds. HBM budgets are full-attention token equivalents. DRAM is held at 349,504. Full context requests that exceed 30K or 60K HBM run under a shared tiled host-spill counterfactual that reserves HBM staging and DRAM overflow, then charges streaming PCIe reads and writes. These cells are capacity stress cases. Both hybrid layouts fit every individual request at 30K in this model. [Full sweep](experiment.log#L200-L235) · [Spill reservation and charges](sim_engine.py#L285-L299) · [Forward model](sim_engine.py#L546-L587)

| Layout | HBM | Vanilla | Relief | Clean B |
|---|---:|---:|---:|---:|
| Full | 30K | 16,072 / 6,552 / 257.93 | 17,506 / 7,114 / 319.71 | 15,908 / 6,509 / 249.84 |
| Full | 60K | 5,371 / 2,007 / 127.85 | 6,588 / 2,574 / 178.64 | 4,906 / 1,763 / 121.35 |
| Full | 122K | 2,510 / 984 / 38.80 | 2,259 / 874 / 93.51 | 2,033 / 722 / 25.95 |
| Full | 250K | 2,226 / 789 / 16.64 | 1,879 / 637 / 13.80 | 1,624 / 501 / 6.12 |
| Gemma 3 SWA | 30K | 1,822 / 582 / 8.19 | 1,849 / 622 / 12.77 | 1,504 / 442 / 3.58 |
| Gemma 3 SWA | 60K | 1,524 / 444 / 2.20 | 1,586 / 482 / 12.33 | 1,481 / 425 / 1.78 |
| Gemma 3 SWA | 122K | 1,481 / 426 / 0.86 | 1,481 / 424 / 2.54 | 1,473 / 421 / 0.71 |
| Gemma 3 SWA | 250K | 1,475 / 422 / 0.77 | 1,473 / 421 / 0.74 | 1,473 / 421 / 0.73 |
| Qwen-style SSM | 30K | 1,952 / 678 / 15.37 | 2,044 / 699 / 81.27 | 1,611 / 502 / 9.24 |
| Qwen-style SSM | 60K | 1,715 / 521 / 5.10 | 1,734 / 560 / 12.60 | 1,495 / 431 / 2.41 |
| Qwen-style SSM | 122K | 1,485 / 429 / 0.90 | 1,521 / 441 / 11.98 | 1,477 / 423 / 0.66 |
| Qwen-style SSM | 250K | 1,479 / 425 / 0.90 | 1,475 / 422 / 0.73 | 1,476 / 423 / 0.68 |

At 30K, Clean B lowers makespan by 18.7% on Gemma SWA and 21.2% on Qwen-style SSM versus relief. At 250K, hybrid policies have nearly equal makespans. In the 30K SSM cell, Clean B pins 954 checkpoint restores and uses 84 earlier anchors. It still estimates 21.07 Mtok of replay across checkpoint misses. The hybrid sweep uses analytical layer geometry and anchor sizes with the L20X reference coefficients. The 3:1 recurrent layout allocates a fixed 256 KV-token equivalents per checkpoint. [Hybrid layout and recovery](clean_joint_core.py#L12-L90) · [Checkpoint counters](e3_qwen3_8_ssm_30000_clean_joint_b.json#L30-L60) · [Sweep rows](experiment.log#L200-L235)

## Prototype and verification

The pure-Python core takes currently ready work and recoverable state. Below 0.85 pressure the joint arms take the FIFO path without joint ranking or offload decisions. Under pressure the core prices contiguous suffix victims by hazard-weighted quadratic recompute or reload cost, reclaims exact DRAM peers first and selects admissions with observed progress, roofline cost and soft aging. Ski-Rental uses elapsed ACTING time and idle DMA lanes. Each ACTING epoch can issue one backup, preventing mutually redundant backups from evicting one another in a loop. The simulator holds capacity through transfer barriers. Hybrid SWA windows and recurrent checkpoints are materialized at page boundaries and restored as atomic anchors. Full output budgets are reserved at admission, yielding zero native decode preemptions by construction. [Core](clean_joint_core.py#L119-L292) · [Pressure and reservations](sim_engine.py#L466-L544) · [Backup lifecycle](sim_engine.py#L373-L420) · [Anchor materialization](sim_engine.py#L589-L614)

Every run records `future_oracle_reads == 0`. The core receives no trace nodes, future releases, future prompt lengths or future turn counts. The current replay request's declared generation budget bounds its reservation. The validation changes unseen future gaps, prompt lengths and turn counts and checks earlier admissions for equality. It also checks raw releases, capacity peaks, FIFO slot reuse, and DMA byte and lane accounting for all 50 matrix and sensitivity files. [Observation boundary](sim_engine.py#L253-L300) · [Causality tests](validate.py#L66-L90) · [Raw verification](validate.py#L94-L145) · [Validation log](validation.log#L1-L11)

The run index links raw JSON with request and task timestamps, copy events, token counters, and the full AgentBench-style metrics. CPU scheduler time covers admission and offload scheduling and is reported per event and as a share of simulated and CPU replay wall time. [Raw matrix index](matrix_index.json#L49-L105) · [Sensitivity index](quantum_sensitivity.json#L1-L32) · [Metric implementation](sim_engine.py#L686-L731)

Reproduction from this results directory

```bash
CUDA_VISIBLE_DEVICES='' taskset -c 56-95 python -B run_experiments.py --workers 12
CUDA_VISIBLE_DEVICES='' taskset -c 56-95 python -B validate.py
```

Validation ran entirely on CPUs. GPU reruns, vLLM integration and GPU validation of the hybrid layouts were outside this run. [CPU guard](run_experiments.py#L32-L34) · [Run log](experiment.log#L193-L243)
