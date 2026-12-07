# CleanJoint V8 Stage A Milestone Report (2026-12-08)

## 1. Executive Summary

**CleanJoint V8** replaces two-level logical-ledger admission (`mori_safe_relief`, `V6`, `V7`) with an **engine-internal, allocator-owned single-level unified scheduler** (`--agentinfer-strategy clean_joint --additional-config '{"agentcache":{"clean_joint":{"version":"v8"}}}'`, zero MORI dependency, zero `5 s` tick, zero `MARK_FOR_PAUSE` drain bubbles, `future_oracle_reads == 0`).

Across real L20X GPU evaluations on **SWE-bench 32/16** (`Qwen3-Coder-30B-A3B-FP8`, 122K HBM / 349K DRAM, 2,435 reqs, 32 tasks) and **AgentX 64/32** (`Qwen2.5-7B-Instruct-1M`, 1.94M HBM / 1.94M DRAM, 2,151 reqs, 64 tasks):

- **SWE-bench 32/16**:
  - **V8.7 (GPU 6)** achieved an all-time project Makespan record of **`2,348.50 s`** (`-72.94 s / -3.01%` vs `mori_safe_relief` `2,421.44 s`), `OutTPS = 192.83` (`+3.1%`), `TTFT P99 = 73.96 s` (under `80.42 s` guardrail), `TTFT Max = 100.7 s` (`7.4×` lower than `relief` `744.6 s`), `HBM = 68.18%`, `D2H = 2,113 GB` (`-20.1%`), `0` preemptions.
  - **V8.8 (2-run mean across GPU 7 & GPU 6)** achieved `MK = 2,396.83 / 2,421.97 s` (mean `2,409.40 s`), `Slot JCT = 898.34 / 904.79 s`, `Common JCT = 1,283.01 / 1,293.01 s`, **`TTFT P99 = 74.97 / 73.35 s`** (`-5.5 to -7.1 s` below `relief`), **`TTFT Max = 84.9 / 86.8 s`** (`8.6×` lower than `relief`), **`HBM` up to `68.89%`**, all-time lowest **`H2D = 1,557 GB` & `D2H = 2,033 GB` (`-23.1%` vs `relief`)**, and **`0` preemptions**.
- **AgentX 64/32 Guardrail (`<= +1%` vs `mori_safe` `2,195.72 s`)**:
  - **V8.8 (GPU 4)** achieved **`MK = 2,206.02 s` (`+0.47%`, PASS)**, **all-time record `HBM = 87.66%`**, **all-time lowest `H2D = 633.2 GB` & `D2H = 732.4 GB` (`-38.3%` vs V7.1)**, **all-time lowest `TTFT Mean = 1.18 s` (`P99 = 26.86 s`)**, **`0` preemptions**, `2,151/2,151` requests normal.
- **Code & Validation**:
  - Active branch: `origin/clean-joint/v8` (HEAD `25fbab0`, DCO `Signed-off-by:`, linearly based on V6 anchor `c14b502`).
  - Full CPU regression suite: `576/576` passing (`tests/scheduling`, `tests/agentcache/core`, `tests/agentcache/mori`, `tests/agentcache/test_mori_compat.py`), `ruff check/format` clean, zero regressions on `v6`/`mori`/`mori_safe`.

---

## 2. Full AgentBench Results

### 2.1 SWE-bench 32/16 (2,435 reqs, 32 tasks, 122K HBM / 349K DRAM, `future_oracle_reads = 0`)

| Version | Run Dir (under `stage_a_v4/`) | GPU | MK (s) | Slot JCT (s) | Common JCT (s) | OutTPS | TTFT Mean / P50 / P90 / P95 / P99 / Max (s) | HBM / DRAM / Tot (%) | Comp (M) | H2D / D2H (GB) | DecB (bs) | Preempt |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `mori_safe_relief` | baseline (GPU 3) | 3 | `2,421.44` | `892.66` | `1,285.00` | `187.02` | `— / — / 10.74 / 20.89 / 80.42 / 744.6` | `67.65 / 20.99 / 88.64` | `9.362` | `1,700 / 2,643` | `243,933 (1.85)` | `0` |
| `V6` | `c14b502` anchor | 3 | `2,407.47` | **`867.63`** | `1,230.45` | `188.10` | `— / — / 8.98 / 21.93 / 79.54 / 514.8` | `63.36 / 24.73 / 88.09` | `9.812` | `2,003 / 2,980` | `233,965 (1.93)` | `5` |
| `V6.1` | `gpu_ab_20261206T124659Z_3842105` | 3 | `2,359.71` | `882.54` | `1,225.64` | `191.91` | `5.21 / 0.31 / 7.59 / 23.43 / 101.92 / 445.9` | `64.07 / 23.93 / 88.00` | `9.890` | `1,939 / 2,928` | `237,887 (1.89)` | `1` |
| `V7` | `gpu_ab_20261206T152027Z_199992` | 7 | `2,379.11` | `875.42` | **`1,212.62`** | `190.35` | `5.75 / 0.25 / 7.78 / 20.67 / 140.60 / 294.6` | `65.89 / 22.51 / 88.40` | `9.558` | `1,823 / 2,776` | `239,911 (1.88)` | `2` |
| `V8.1` | `gpu_ab_20261207T085926Z_2345665` | 6 | `2,857.19` | `1,159.70` | `1,626.74` | `158.50` | `— / — / 17.51 / 62.40 / 85.88 / 292.0` | `31.46 / 49.44 / 80.90` | `15.738` | `4,004 / 5,287` | `196,346 (2.29)` | `0` |
| `V8.2` | `gpu_ab_20261207T101358Z_2860471` | 4 | `2,683.79` | `1,117.52` | `1,574.68` | `168.74` | `— / — / 17.26 / 54.40 / 102.57 / 284.4` | `56.55 / 29.32 / 85.87` | `11.645` | `2,375 / 3,016` | `220,138 (2.05)` | `0` |
| `V8.3` | `gpu_ab_20261207T113633Z_3428325` | 7 | `2,439.44` | `890.83` | `1,236.91` | `185.64` | `5.43 / 0.45 / 8.76 /` **`20.63`** `/ 101.96 / 289.9` | **`68.94 / 19.87 / 88.81`** | **`9.223`** | `1,609 / 2,047` | `255,732 (1.76)` | **`0`** |
| `V8.4` | `gpu_ab_20261207T123628Z_4025008` | 6 | `2,461.84` | `942.34` | `1,328.14` | `183.95` | `6.08 / 0.57 / 19.29 / 46.75 /` **`56.27 / 71.0`** | `67.17 / 20.80 / 87.97` | `9.916` | `1,685 / 2,202` | `264,983 (1.70)` | **`0`** |
| `V8.5` | `gpu_ab_20261207T134200Z_957847` | 6 | `2,945.95` | `1,272.70` | `1,757.63` | `153.72` | `9.86 / 0.80 / 32.73 / 71.39 / 115.19 / 171.9` | `54.31 / 29.10 / 83.41` | `13.671` | `2,357 / 3,278` | `246,357 (1.83)` | **`0`** |
| `V8.6` | `gpu_ab_20261207T155110Z_3271119` | 7 | `2,924.70` | `1,125.59` | `1,619.80` | `154.84` | `8.14 / 0.40 / 18.44 / 62.79 / 83.04 / 375.8` | `65.62 / 21.94 / 87.56` | `10.252` | `1,777 / 2,302` | `261,463 (1.72)` | **`0`** |
| **`V8.7`** | `gpu_ab_20261207T172519Z_3821178` | 6 | **`2,348.50`** | `913.78` | `1,286.86` | **`192.83`** | `5.70 / 0.37 / 13.90 / 38.65 / 73.96 / 100.7` | `68.18 / 19.89 / 88.07` | `9.830` | `1,611 / 2,113` | `263,714 (1.71)` | **`0`** |
| **`V8.8`** | `gpu_ab_20261207T193612Z_430836` | 7 | `2,396.83` | `898.34` | `1,283.01` | `188.94` | `5.45 /` **`0.35`** `/ 12.31 / 37.55 / 74.97 / 84.9` | `68.89 / 19.22 / 88.11` | `9.799` | **`1,557 / 2,033`** | `254,327 (1.77)` | **`0`** |
| **`V8.8 (rep)`** | `gpu_ab_20261207T212007Z_1236273` | 6 | `2,421.97` | `904.79` | `1,293.01` | `186.98` | `5.61 / 0.43 / 13.66 / 36.54 / 73.35 / 86.8` | `66.10 / 22.00 / 88.10` | `9.803` | `1,782 / 2,274` | `254,816 (1.77)` | **`0`** |
| `V8.9` | `gpu_ab_20261207T202810Z_882042` | 7 | `2,543.90` | `913.33` | `1,295.78` | `178.01` | `5.66 / 0.37 / 13.46 / 33.20 / 82.57 / 89.4` | `66.02 / 22.17 / 88.19` | `9.729` | `1,796 / 2,281` | `254,066 (1.77)` | **`0`** |

### 2.2 AgentX 64/32 Guardrail (2,151 reqs, 64 tasks, 1.94M HBM / 1.94M DRAM, `mori_safe` baseline = `2,195.72 s`)

| Version | Run Dir (under `stage_a_v4/`) | GPU | MK (s) | Δ vs `mori_safe` | Slot JCT (s) | OutTPS | TTFT Mean / P50 / P90 / P95 / P99 / Max (s) | HBM / DRAM / Tot (%) | Comp (M) | H2D / D2H (GB) | Preempt |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `V7.1` | `gpu_ab_20261206T161355Z_354910` | 6 | `2,176.28` | `-0.89%` | `768.78` | `423.79` | `1.22 / 0.24 / 1.63 / 2.85 / 33.25 / 72.0` | `86.85 / 7.97 / 94.82` | `8.239` | `773 / 1,186` | `0` |
| `V8.3` | `gpu_ab_20261207T113726Z_3432143` | 6 | `2,215.81` | `+0.91%` | `788.76` | `416.23` | `1.29 / 0.26 / 2.22 / 4.57 /` **`23.49`** `/ 72.2` | `87.52 / 7.02 / 94.54` | `8.679` | `640 / 739` | `0` |
| **`V8.8`** | `gpu_ab_20261207T212012Z_1236651` | 4 | **`2,206.02`** | **`+0.47%` (PASS)** | `783.98` | `418.07` | **`1.18`** `/ 0.25 / 1.93 / 3.41 / 26.86 / 72.6` | **`87.66`** `/ 6.95 / 94.61` | `8.570` | **`633 / 732`** | **`0`** |

---

## 3. Core Systems Findings & Real-Engine Bugs Resolved in V8

1. **EngineCore vs APIServer Post-Finish Race (V8.1 → V8.2)**: `update_from_output()` freed blocks 2–10 ms before `admission.finish()` arrived over ZMQ, causing 69% of admissions to evict just-finished KV before `acting_since` was set. Fixed via synchronous `note_native_completion()` in `update_from_output()`.
2. **O(L²) Released-Suffix Subtree Re-Walk (V8.2 → V8.3)**: `_v8_released_suffix()` re-walked descendant subtrees at every ancestor of a 6,000-page chain (`53.4 s` single-call freeze, `830 s` on AgentX64). Replaced with bottom-up DP (`released_clean`, 1,430× speedup, `0` stalls `> 0.5 s`).
3. **Waiting-Prefix Protection & HBM-Return Reclaim Deadlock (V8.3 → V8.6)**: Protecting `retention >= 3` (`WAITING` + `SHARED`) without including `reclaim_unavailable` in `hbm_return_bypass` caused returning `90–98%` HBM-hit requests to mutually deadlock (`225 s` in V8.3). Extending `hbm_return_bypass` to `reclaim_unavailable` broke the deadlock cleanly; ablation V8.5 proved non-HBM `reclaim_relief` causes `-14.6%` HBM thrashing and was removed.
4. **`tail_drain` O(1) Steady-Decode Miss-Cache Bypass (V8.6 → V8.7)**: `index.drain is None` disabled the steady-decode miss cache during active drains, running `plan_v8(5,596)` on every 7 ms decode step (`7.4 → 77.6 ms/tok`, turning a `25 s` decode into `304 s`). Including `drain: DrainWitness | None` in `_V8AdmissionMiss` eliminated the spin completely (`P99 ms/tok` dropped `76.95 → 18.41 ms`).
5. **Resident-HBM Continuation Priority vs DRAM-Return Ablation (V8.7 → V8.8 → V8.9)**: Promoting `>= 50%` HBM-resident returns above `65 s` `direct_fit` cold requests (V8.8) reduced `cached>=80%` TTFT by `-700 s` and achieved all-time record H2D/D2H (`1,557 / 2,033 GB`) and `Slot JCT = 898 s`; extending Tier-2 promotion to DRAM-only returns (V8.9) starved cold requests into `aged_bypass` (`46` vs `7`) and was cleanly reverted (`25fbab0`).

---

## 4. Key Trade-off & Recommended Next Decisions

### Why V8's SWE 32/16 `DecB` (`254K–264K`, `bs=1.71–1.77`) Still Trails V6 (`234K`, `bs=1.93`)
V8's strict zero-preemption physical page commitment (`demand + repins + hot - overlap + watermark <= free`) plus `ACTING` hot-hold delivers **zero preemptions**, **record HBM hit (`68.9%` / `87.7%`)**, and **`-20% to -38%` lower D2H traffic**, at the cost of spending `33–41%` of SWE runtime at `running = 1` (confirming your earlier intuition that forcing strict `0` preemptions can under-utilize decode batching on full attention).

### Two Concrete Paths Forward
1. **Option 1 (Recommended — Transition to Stage B: Hybrid Attention on V8's Physical Allocator)**:
   - On full-attention Qwen3-30B SWE 32/16, `mori_safe_relief` is already near the single-GPU cache roofline (`88.64%` total hit, `0` preemptions), leaving limited headroom (~3% MK).
   - **V8's allocator-owned single-level physical-page architecture** is now stable, fast (`0` stalls), zero-MORI, and proven on both SWE and AgentX64 — making it the exact foundation for **Stage B Hybrid Attention** (**Gemma 3 12B IT** Full+SWA and local **Qwen3.8-27B** Linear/SSM+Full), where heterogeneous working sets (bounded SWA windows, non-prefix-shareable recurrent SSM states vs growable Full-Attention KV) create **10–40%+ architectural wins** that two-level logical-token schedulers (`mori` / `mori_safe`) structurally cannot handle.
2. **Option 2 (One Final Stage A Push — Controlled Soft-Overcommit / Bounded-Preemption V8)**:
   - Relax V8's strict `0`-preemption horizon / `ACTING` hold when `running <= 1` (e.g., probabilistic output horizon `P75` instead of full `max_tokens`, or bounded soft overcommit allowing `1–3` controlled retracts to lift `bs` from `1.77 → 1.95+` and push SWE `MK <= 2,280 s` & `Slot JCT <= 865 s`) before starting Stage B.
