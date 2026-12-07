# SWE admission and KV residency audit

**Keep V6 as the experimental anchor.** It beat relief on makespan, both mean JCTs and request TTFT P99 in one run, by just **13.96 s of makespan and 0.89 s of TTFT P99**. V7.1 bought a much better P99 than V7 while making its last task slower. There is a real accounting defect and a real scheduling tradeoff. These runs establish neither a causal online ceiling nor a decisive all-endpoint V8 win. [Evidence keys below. Five SWE runs, `S:4-35,183-184`, `T:1-1`.]

## What actually finished

Seconds. Slot/common columns give mean and median in that order. Common JCT uses one monotonic origin for all 32 tasks. Comp is client input minus cached input, in tokens. All five SWE runs completed the same 2,435-request plan and generated 452,852 tokens. [All SWE `S:4-35,78-92,183-184`, `T:1-1`, `P:1-35`; `extract_gpu_ab.py:89-104,182-207`.]

| SWE | Makespan | Slot JCT mean / P50 | Common JCT mean / P50 | TTFT P95 / P99 | Comp |
|---|---:|---:|---:|---:|---:|
| Relief | 2421.44 | 892.66 / 744.79 | 1285.00 / 1311.12 | 20.89 / 80.42 | 9,362,082 |
| V6 | 2407.47 | 867.63 / 705.61 | 1230.45 / 1324.95 | 21.93 / 79.54 | 9,811,522 |
| V6.1 | 2359.71 | 882.54 / 708.43 | 1225.64 / 1316.59 | 23.43 / 101.92 | 9,890,130 |
| V7 | 2379.11 | 875.42 / 774.89 | 1212.62 / 1222.43 | 20.67 / 140.60 | 9,557,938 |
| V7.1 | 2450.03 | 888.03 / 794.41 | 1246.93 / 1254.07 | 43.62 / 76.61 | 10,173,202 |

**AgentX 64/32.** V7.1 took **2176.28 s** from client-process start to exit and **2174.90 s** inside the benchmark window. All 64 tasks and 2,151 requests completed. Mean slot/common JCT were **768.78/1175.27 s**, P99 **31.90 s**, with zero preemptions. Prior V6 took **2179.89/2178.67 s** on those clocks. The archived MORI-safe windows were 2194.41 and 2193.03 s. V7.1 is fastest among the completed same-fingerprint Clean Joint cells I found under this experiment tree. The 3.77 s window advantage over V6 is one observation. In a replay of V7.1's cohort decisions on AgentX there were **zero suspensions, escapes, or deadlines** and just **19.20 request·s** of total outer wait. The record gives no positive evidence for either new cohort rule. AgentX client IDs are absent from engine events; I joined program and prompt length in order for this replay (four repeated keys) and checked every snapshot's room, ready set and reasoning count. [`AX/cell.json:1-7`, `AX/events.jsonl:1-6720`, `AX/E:1-36774`, `AX/policy-after.json:1-1`; V6 AX `stage_a_v4/gpu_ab_20261206T115509Z_3749335/pair-01/agentx64/clean_joint/{cell.json:1-7,events.jsonl:1-6720}`; archived `results/joint-sched-kvc-local-20261201/stage0_audit/gpu_ab_20261201T193954Z_1062117/pair-{01,02}/agentx64/mori_safe/events.jsonl:6719-6720`.]

## Where negative room comes from

Congestion means at least one traced ready attempt. These are **snapshot counts**, sampled at admission, completion and ticks. The advertised 18–29% is the marginal low-reasoning rate. Only **3.49–4.33%** of congested snapshots satisfy both predicates. [All SWE `E` ranges in the index; minimum witnesses below.]

| SWE | Congested | Negative | Reasoning ≤1 | Both | Min room, all / reasoning ≤1 | Minimum witness, E lines |
|---|---:|---:|---:|---:|---:|---|
| Relief | 9,949 | 2,592 (26.05%) | 2,894 (29.09%) | 431 (4.33%) | −182,100 / −44,796 | 608 / 24218 |
| V6 | 22,298 | 9,272 (41.58%) | 4,061 (18.21%) | 952 (4.27%) | −127,692 / −109,762 | 2231 / 24519 |
| V6.1 | 21,757 | 8,607 (39.56%) | 3,801 (17.47%) | 759 (3.49%) | −118,320 / −107,838 | 14833 / 1702 |
| V7 | 21,428 | 7,036 (32.84%) | 4,334 (20.23%) | 789 (3.68%) | −79,696 / −79,667 | 16710 / 16740 |
| V7.1 | 21,212 | 7,435 (35.05%) | 3,742 (17.64%) | 816 (3.85%) | −86,745 / −80,521 | 2197 / 26513 |

**Every observed Clean Joint crossing from nonnegative to negative room was an already-active program's next request:** V6 **152/152**, V6.1 **129/129**, V7 **123/123**, V7.1 **120/120** across *all* snapshots. Each crossing is at `admission_before`, after the arrival handler has recharged that program and before promotion. Across all five SWE runs, **zero** same-program attempt lifetimes overlapped, using full `(program_id,generation)` identity. Parallel actors of one session are different programs. In V7, t10 idx 7 alone added **33,175** to the charge, changing room from **+9,319 to −23,856**. The native pool still had 2,999 ready pages, including 433 uncached pages. [All SWE `E`; `7/E:1474-1481`; `W/scheduling/runtime.py:223-255`, `C:128-142,179-194,203-244,287-310`.]

Clean Joint charges each active program the larger of its retained length and largest outstanding demand on return. Demand rounds prompt + output reserve + 1 up to a page. The active fast path admits the return. Completed, still-active ACTING programs stay charged until pause/release. The independent `repair_capacity` hook is empty; the host tick calls promotion, which returns on an empty ready set and otherwise needs a feasible promotion/demotion plan. This explains how a few reasoning programs can coexist with a large logical deficit. A native eviction cannot decrement this ledger. [`C:128-151,185-194,218-272,297-330,431-460`; `M/program_cache.py:17-32`, `M/scheduler.py:45-46`; `W/scheduling/runtime.py:282-309`.]

Relief ran a different implementation. Its nominal `repair_capacity` hook is also empty. Its MORI-safe tick calls real HBM/DRAM repair, evicts ACTING programs first and can pledge a reasoning program's future release. The trace contains **63** `mori_hbm_overflow` pauses and **39** deferred marks. Its displayed room is capacity + shared-prefix credit − estimated active tokens − 100 per active program. Estimates change on arrival, streaming progress and reported usage. Its **263** crossings split **136** at active arrivals, **125** at completion boundaries and **2** at ticks. The traces lack each intermediate character estimate and shared-credit update needed for a finer allocation of the latter crossings. [`stage_a_pilot/run_stage_a_pilot.sh:150-158,264-265`; `R/E:1-28970`; `B/scheduling/mori_safe/strategy.py:211-249`, `B/scheduling/mori/strategy.py:26-86,176-196,216-220,267-288`, `B/scheduling/mori/ledger.py:11-28`, `B/agentcache/mori/policy_trace.py:195-225`.]

**Physical interpretation.** The strategy receives total capacity. Atomic program operations change cache classes. HiRadix independently reclaims eligible unpinned leaves by tier, class, backing and recency. ACTING can retain the interactive class without pinning the whole prefix. A per-owner page inspection exists on demand; these snapshots persist pool totals. At negative congested snapshots, median indexed-ready HBM was **51,728 / 37,152 / 35,888 / 40,336 / 36,368** tokens in table order. Median *uncached* HBM was only **4,944 / 5,744 / 5,744 / 5,632 / 5,424**. Cached pages can need repinning or writeback. Reasoning counts programs. GPU occupancy requires a separate measurement. [`M/program_cache.py:25-69`, `M/programs.py:13-20,74-96`, `M/hiradix.py:31-33,268-285,877-893,936-951`, `M/scheduler.py:255-301`, `M/policy_trace.py:106-139,297-347`; all SWE `E`.]

## How much outer wait coexisted with the anomaly

Each cell is **negative / reasoning ≤1 / intersection**, in request·seconds. To get time in *either* condition, add the first two and subtract the third. I clipped each core-arrival → native-enqueue interval against successive monotonic snapshot intervals and held the last snapshot's state until the next. This is measured exposure on a sampled timeline. Congested inter-snapshot gaps reached **4.96 s** for relief and **0.97–1.05 s** for Clean Joint. Concurrent requests each accrue their own wait. [All SWE `E`, `Q:1-2435`, `P:14923-16714,20219-23414,33053-35168`; `M/policy_trace.py:65-81,297-347`.]

| SWE | All outer wait | All requests | Large cold¹ | replay-15 | replay-11 | replay-24 |
|---|---:|---:|---:|---:|---:|---:|
| Relief | 11512.2 | 2633/3073/312 | 973/1118/124 | 141/172/15 | 157/186/19 | 37/74/5 |
| V6 | 10653.3 | 4829/1443/379 | 1995/639/153 | 387/124/27 | 217/61/24 | 39/25/5 |
| V6.1 | 11147.0 | 5133/1302/303 | 1998/539/123 | 314/95/18 | 254/88/20 | 140/64/9 |
| V7 | 12701.9 | 4640/2346/391 | 1327/645/105 | 271/127/17 | 297/147/29 | 138/64/11 |
| V7.1 | 12195.3 | 4601/1729/380 | 1105/433/79 | 362/104/25 | 216/84/22 | 98/37/5 |

¹ **The cold definition changes the conclusion.** I can reproduce the flagged 3.3%/36–40% using prompt ≥30,000 and <50% of prompt tokens hit across HBM+DRAM. That selects **81/2,435, 40.12%** of summed TTFT in V6 and **83/2,435, 35.93%** in relief. It falls to **27.25%** in V7 and **24.21%** in V7.1. Membership depends on placement and service order. [All SWE `Q:1-2435`, `E`; first-step field semantics `M/policy_trace.py:398-421`.]

## What delayed the large cold requests

All times are summed request·seconds. Outer = core arrival → native enqueue. For V7/V7.1 I replayed the actual selector at each decision and partitioned outer time by root membership. “Eligible” includes ranking, logical fit, victim selection and dispatch overhead. Relief/V6/V6.1 have no cohort gate. Native queue = enqueue → first scheduled step. Send → core and first step → first token use the trace's wall/monotonic clock anchor and client timestamps. The two endpoint intervals include frontend processing, prefill execution and streaming overhead. [All SWE `E`, `Q:1-2435`; `M/policy_trace.py:65-81,398-421`, `C:345-460`; executable reconstruction below.]

| SWE | n | TTFT | Send → core | Outer deferred | Outer eligible | Native queue | First step → first token | DRAM hits / uncached prompt tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Relief | 83 | 4644.46 | 10.62 | 0 | 4457.58 | 28.26 | 148.01 | 90,688 / 3,082,860 |
| V6 | 81 | 4860.68 | 9.33 | 0 | 4670.72 | 24.32 | 156.31 | 103,536 / 3,126,630 |
| V6.1 | 89 | 4768.07 | 10.96 | 0 | 4570.26 | 15.63 | 171.23 | 92,608 / 3,491,329 |
| V7 | 85 | 3816.20 | 9.26 | 2618.75 | 1017.37 | 16.01 | 154.81 | 92,976 / 3,207,851 |
| V7.1 | 92 | 3292.26 | 9.88 | 1469.63 | 1622.38 | 22.25 | 168.12 | 37,200 / 3,523,145 |

With the literal cutoff **≥30,000 actually uncached tokens**, the five counts become **59/57/66/61/70** and TTFT shares **35.36/39.46/36.96/26.93/24.00%**. In the same run order: deferred **0/0/0/2607.48/1469.62**, other outer **4417.84/4625.31/4521.54/1015.54/1622.38**, native queue **20.27/16.71/10.61/9.86/17.15**, remaining TTFT **132.61/139.45/158.21/138.54/154.72**. Negative/low/both exposure is **972/1113/125**, **1967/633/151**, **1968/537/122**, **1322/640/104**, **1105/433/79**. During V7's **1322.19 negative-room cold request·s**, the ready request's full logical demand fit in raw *uncached* HBM for **0.00 s** at this precision. Reclaim and prefix matching are central to any opportunity. [All SWE `E`, `Q:1-2435`; `M/policy_trace.py:106-124,141-192`.]

**An exact exclusive H2D versus recompute time split is unidentifiable here.** The log gives first-step hit counts, copy-level CUDA timing without the request-to-page map, and per-run prefill statistics. Copying, waiting and batched prefill can overlap. In the main cohort, **74/74/81/76/89** requests respectively had zero credited DRAM hits. Treating all post-enqueue time as H2D, or all post-first-step time as recompute, would materially misstate the mechanism. [`M/policy_trace.py:398-421,453-470`; all SWE `S:46-76`, `E`.]

## Two replay-15 requests explain more than the totals

- **Idx 1, initial 51,172-token lead.** Relief estimated **11,244** with **31,261** logical room, admitted immediately, then waited **13.54 s** in native for **16.87 s TTFT**. V7 saw **51,232** demand against **1,056** room. Its **196.79 s TTFT** included **193.32 s outer**, of which **167.24 s** were cohort-deferred and **92.60 s** coincided with negative room (overlapping predicates). It finally admitted at **72,995** room and waited **0.04 s** in native. Both got **16 HBM, zero DRAM hit tokens**. The 180 s difference is upstream of prefill. [`R/E:166-171,531-531`, `R/Q:35-35`; `7/E:468-470,5673-5681`, `7/Q:353-353`.]
- **Idx 13, returning lead.** The prior lead finished **28.31 s** before client send (**28.42 s** to core arrival from its previous attempt end). V7 demoted the lead to **async** 3.12 s after completion. The explicit DRAM eviction in that transaction targeted a different program. The lead stayed logically warm through its wait. At **194.13 s into the wait** native still matched **24,576 host tokens**; at **200.54 s** it matched **8,192**. Its first step got **16 HBM + 8,192 DRAM** on a **52,777** prompt. The evidence actually dates part of the prefix loss to the queue. It cannot identify the physical victim operation for every missing page. The cold-only tail override skips warm programs even if their native backing has eroded. V7 used **259.31 s outer** (**134.17 deferred**, **125.14 eligible**), **0.07 s native queue**, **261.97 s TTFT**; promotion finally swapped two ACTING programs. V7.1 had **52,160 DRAM hits** on this request and still waited **113.72 s outer**. [`7/Q:357-357,733-733`, `7/E:5751-5790,5888-5893,6547-6549,10739-10739,10871-10871,12065-12076`; `71/E:3316-3318,6036-6043`; `C:479-496`.]

## What the two V7.1 changes actually explain

**The last task was replay-15 in both runs.** Following `send_after` backwards from its last response yields this additive wall-time accounting. Client/callback time is the closure residual. The parallel title and lead waits explain why V7's **859.23 s** summed TTFT becomes **775.49 s** after taking the interval union. Its **797.32 s** total outer wait becomes **715.53 s** on the finishing chain. [`7,71/P:20219-23414`, `Q:1-2435`, `T:1-1`, both full `E` ranges.]

| replay-15 chain, seconds | Tool intervals | Deferred outer | Eligible outer | Native queue | First step → end | Residual | Finish |
|---|---:|---:|---:|---:|---:|---:|---:|
| V7 | 1392.03 | 437.94 | 277.59 | 9.74 | 242.29 | 19.51 | 2379.10 |
| V7.1 | 1392.03 | 285.37 | 511.83 | 13.61 | 228.70 | 18.46 | 2450.00 |

The critical task spent **152.57 s less deferred** and **234.24 s more eligible but waiting**. Its formerly worst two requests improved. Idx 28 and 42 instead accumulated **224.9 and 118.9 s outer**. Across all tasks, outer wait fell **506.60 request·s**. Requests with TTFT in [65,80) s increased **12→57**, while those ≥140 s fell **27→3**. That redistribution accounts for P95 **+22.95 s** alongside P99 **−63.99 s**. Comp rose **615,264 tokens**: HBM hits increased **634,160**, DRAM hits fell **1,249,424**. t20/t10 added **155,344/140,320** uncached tokens; t15 itself used **52,464 fewer**. The longer makespan has a different locus from the extra prefill. [`7,71/Q:1-2435`, `S:15-35,78-83`; `71/E:10099-14430,19655-22393`; `7,71/T:1-1`.]

- **Deadline effect on decisions.** Reconstructed admissions/suspensions/escapes changed **277/245/67→349/317/65**. V7.1 made **63** expired admissions. Disabling expiry for just the current decision, keeping its incoming state and grace history fixed, excluded **63** roots in aggregate that actually entered. There were **11** suspend-and-readmit operations in the same decision, versus zero in V7. Yet **40 suspensions, 25 of t15**, occurred before the first deadline. Eligibility at 65 s provides no dispatch guarantee. [`71/E:731-2339`, full `7,71/E`; `C:369-429`, `W/scheduling/clean_joint/config.py:14-19`.]
- **Bucket effect on decisions.** Keeping the deadline/grace and incoming V7.1 state, replacing the bucket/turn ordering by strict newest-first changed final membership at **28 decisions**. At two (E 1673 and 5229), t04 would have stayed active. No such decision uniquely suspended t15 versus newest-first. Across actual trajectories t04's net suspensions rose **4→9**, deferred outer **19.01→297.74 s**, and finish **1137.89→1533.41 s**. t15's net suspensions rose **15→33** while its total deferred wait *fell* **505.32→338.83 s**. Counting suspensions alone gets the sign wrong. V7.1 buckets absolute monotonic first-seen time, then sorts by fewest completed turns within a bucket; alignment to the 30 s boundary is incidental. [`7,71/E`, especially `71/E:730-920,1673-1675,5229-5231`; `7,71/T:1-1`; `C:369-405`; V7 `C7:365-399`.]

**The fraction of +70.92 s MK, +22.95 s P95 or +615,264 tokens caused by each knob is unidentified.** The single-decision comparisons above hold the incoming state fixed. Changing a decision live changes later arrivals, prefix survival and slot openings. Only the original and combined arms ran. A deadline-only and a bucket-only arm, alongside repeats of the two existing arms, would identify main effects and their interaction. [`stage_a_v4/gpu_ab_20261206T{152027Z_199992,161350Z_354697}/experiment.json:1-15`; `C7:365-416`, `C:369-429`.]

## Roofline and V8 decision

The quoted **1396.31/1237.01/1141.98 s** for t15/t11/t24 are observed V7 task durations outside the union of client request lifetimes. The longest prescribed tool-dependency paths, computed as `L(node)=effective_interval+L(send_after)`, are **1392.03/1235.27/1141.53 s**. In a zero-service FIFO 16-slot replay, t24 could acquire its slot at **158.76 s**. Actual t24 slot openings were **934.35/834.25/744.61/695.35/825.42 s** across the five runs. That distinction matters as much as local cache hits. Across all 32 tasks the same zero-service relaxation gives **1392.03 s MK, 377.88 s mean slot JCT, 464.77 s mean common JCT**. These are loose lower bounds. This relaxation gives only a trivial zero TTFT bound. [`7/P:1-44185`, particularly `14923-16714,20219-23414,33053-35168`; five runs' `T:1-1`, `7/replay/replay-execution.json:37943-37949,51411-51417,84059-84065` and corresponding task durations in the other runs; `7/Q:1-2435`.]

I cannot verify **1500 s** as an invariant GPU workload. Native-forward busy unions were **2016/2016/2037/2016/2025 s**; five-second utilization samples integrated over the recorded client windows give approximately **1993/2001/2001/1979/2025 GPU·s**. Both respond to batching and cache misses. Even assuming an ideal 1500 s compute floor, the joint lower bound is at least **max(1500,1392)** because compute overlaps tool waits. Adding them or projecting a percentile from their average would give a spurious target. [All SWE `E`; `M/policy_trace.py:423-451`; `R,6,61,7,71/gpu-telemetry.jsonl:1-492,1-487,1-480,1-484,1-497` respectively.]

**The demonstrated jointly achievable SWE vector is V6's 2407.47 / 867.63 / 1230.45 / 79.54 s** (MK / mean slot / mean common / TTFT P99). The best separate coordinates are **2359.71 / 867.63 / 1212.62 / 76.61 s**, from four different policies. The evidence supports a narrow observed frontier against relief, with a 0.58% V6 MK margin and a 1.10% P99 margin. It does not establish that the frontier is close to the physical optimum, or justify a faster four-number forecast. Strict causality here allows current request metadata, including its declared output cap; the replay sets a length target. An online claim that excludes knowledge of actual output lengths needs a separate blind-reserve comparison. [Five SWE `S:4-35,84-92,183-184`, `T:1-1`; `M/program_cache.py:17-23`, `M/scheduler.py:45-46`; `W/agentbench/replay/transport.py:338-361`.]

**One V8 experiment: make the native allocator own working-set admission.** On every request, including an active return, price the marginal physical pages for the next executable chunk: matched pages needing repins, pages needed for new KV and decode progress, and unpinned victim leaves with a valid surviving host copy or reservable writeback. Count shared pages once and commit pins, destinations and admission together. Keep V6's order among feasible requests for a clean comparison. This removes the whole-program room veto and the assumption that a warm mark guarantees a recoverable prefix. It also charges the cost of actually making room for a cold lead. The traces justify testing this mechanism; they do not justify promising dominance. The decisive measurement is whether reduced critical-chain outer wait survives the resulting changes to native wait, discarded prefixes and the AgentX window. No GPU ablation ran in this read-only audit. [`M/policy_trace.py:141-192`, `M/scheduler.py:255-305`, `M/hiradix.py:246-285,936-951`; `7/E:10739-10871,12065-12076`; endpoint table above.]

## Evidence index and reproduction

Paths below are relative to `/data/zx/agent-kvc`. In this report `E` = `policy-events.jsonl` (sequence number equals file line), `P` = `replay/replay-plan.json`, `Q` = `replay/requests.jsonl`, `S` = `replay/summary.json`, `T` = `replay/task-timing.json`. Paths beginning `stage_a_` are under `results/clean-joint-20261203/`. Each SWE source join used all 2,435 unique client IDs and all 2,435 complete start/enqueue/first-step/end tuples. Percentiles are client-side. Request sums, interval unions and finishing DAG chains answer different questions. [`extract_gpu_ab.py:83-104,182-207`; event ranges below.]

| Key | Run directory below results/clean-joint-20261203 | E coverage |
|---|---|---|
| R | stage_a_pilot/gpu_ab_20261204T021208Z_2340729/pair-01/swe/mori_safe_relief | 1–28970 |
| 6 | stage_a_v4/gpu_ab_20261206T115504Z_3749156/pair-01/swe/clean_joint | 1–46153 |
| 61 | stage_a_v4/gpu_ab_20261206T124659Z_3842105/pair-01/swe/clean_joint | 1–45654 |
| 7 | stage_a_v4/gpu_ab_20261206T152027Z_199992/pair-01/swe/clean_joint | 1–45541 |
| 71 | stage_a_v4/gpu_ab_20261206T161350Z_354697/pair-01/swe/clean_joint | 1–46340 |
| AX | stage_a_v4/gpu_ab_20261206T161355Z_354910/pair-01/agentx64/clean_joint | 1–36774 |

`W` = `.worktrees/clean-joint-v7-1-20261206/agentinfer`, `M` = `W/agentcache/mori`, `C` = `W/scheduling/clean_joint/core.py`, `C7` is the same file under `.worktrees/clean-joint-v7-20261206`, `B` = `.worktrees/joint-sched-kvc-20261201/agentinfer`, `extract_gpu_ab.py` = `stage_a_v4/extract_gpu_ab.py`. The source selector is evaluated after arrival/completion bookkeeping and at tick-before. Transitions and dispatch follow the observed trace. To measure a single-decision effect, fork just the incoming selector state and change the specified rule for that invocation. The replay checks logical room, reasoning count and ready refs at **all 27,957 V7 and 28,529 V7.1 snapshots**, plus eligibility of every actual promotion. [`W/scheduling/runtime.py:223-255,303-309,324-363`, `M/admission.py:206-236,266-278,320-328`; `7,71/E`.]

<details>
<summary>Run the cohort and wait reconstruction in memory from the repository root</summary>

The following command reads the Python block from this report, executes the two production selectors in separate processes and writes nothing. Expected output columns are version, suspensions, admissions, escapes, deadlines, all deferred request·seconds, and large-cold deferred request·seconds.

```bash
report=results/clean-joint-20261203/astra_v7_1_rootcause.md
for run in '7 152027Z' '7-1 161350Z'; do
    sed -n '/^```python$/,/^```$/p' "$report" | sed '1d;$d' | python -B - $run
done
```

```python
import collections, json, sys
from pathlib import Path
from types import SimpleNamespace as NS

v, stamp = sys.argv[1:]
root = Path("results/clean-joint-20261203/stage_a_v4")
d = next(root.glob(f"gpu_ab_*T{stamp}_*/pair-01/swe/clean_joint"))
sys.path.insert(0, str(Path(f".worktrees/clean-joint-v{v}-20261206").resolve()))
from agentinfer.scheduling.clean_joint.core import build_clean_joint_strategy
from agentinfer.scheduling.domain import ProgramRef, ProgramStatus

def lines(path):
    return [json.loads(line) for line in path.open()]

e = lines(d / "policy-events.jsonl")
client = {r["request_id"]: r for r in lines(d / "replay/requests.jsonl")}
step = {x["attempt"]: x for x in e if x["event"] == "native_first_step"}
ends = iter(x["attempt"] for x in e if x["event"] == "attempt_end")
cap = json.loads((d / "resolved-capacity.json").read_text())["backends"]["vllm-local"]["cache_config"]
snap = NS(total_kv_tokens=cap["total_tokens_capacity"], total_dram_kv_tokens=cap["cpu_total_tokens_capacity"])
components = build_clean_joint_strategy()
policy, factors = components.strategy, components.initial_factors
state = factors.global_factors
pending, deferred = {}, collections.Counter()
previous = e[0]["t_ns"]
for x in e:
    typ, stamp_ns = x["event"], x["t_ns"]
    for attempt, root_id in pending.items():
        if root_id not in state.cohort_active:
            deferred[attempt] += (stamp_ns - previous) / 1e9
    previous = stamp_ns
    now = stamp_ns / 1e9
    boundary = x.get("boundary")
    if typ == "attempt_start" or boundary == "completion_before":
        a = x["attempt"] if typ == "attempt_start" else next(ends)
        f = step[a]
        ref = ProgramRef(*f["program"])
        prompt = f["prompt_tokens"]
        output = client[f["client_request_id"]]["output_tokens"]
        fields = dict(request_id=a, reported_total_tokens=prompt+output,
                      clean_joint_prefix_tokens=16*((prompt+15)//16),
                      clean_joint_demand_tokens=16*((prompt+min(output,4096)+16)//16))
        event = NS(program=ref, occurred_at_monotonic_s=now, field=fields.get, current_status=ProgramStatus.ACTING)
        if typ == "attempt_start":
            policy.on_request_arrived(factors, event)
            pending[a] = ref.program_id.split(":")[0]
        else:
            policy.on_request_finished(factors, event)
    if typ == "transition":
        ref = ProgramRef(*x["program"])
        event = NS(program=ref, occurred_at_monotonic_s=now, field=x.get)
        if x["kind"] == "resume":
            assert ref.program_id.split(":")[0] in state.cohort_active
        getattr(policy, {"resume":"on_program_resumed", "pause":"on_program_paused",
                         "release":"on_program_released"}[x["kind"]])(factors, event)
    if typ == "native_enqueue":
        del pending[x["attempt"]]
    if typ == "snapshot":
        assert state.hbm_room(snap) == x["hbm_room_tokens"]
        assert state.active_reasoning == x["active_reasoning"]
        assert set(state.ready) == {ProgramRef(*r["program"]) for r in x["ready"]}
        if boundary.endswith("_before") and state.ready:
            policy._select_cohort_ready(snap, factors, now)

large_cold = [a for a,f in step.items() if f["prompt_tokens"] >= 30000
              and 2*(f["hbm_hit_tokens"] + f["dram_hit_tokens"]) < f["prompt_tokens"]]
print(v, state.cohort_suspensions, state.cohort_admissions, state.cohort_escapes,
      getattr(state, "cohort_deadlines", 0), round(sum(deferred.values()), 2),
      round(sum(deferred[a] for a in large_cold), 2))
```

Expected output:

```text
7 245 277 67 0 9057.76 2618.75
7-1 317 349 65 63 7403.67 1469.63
```

</details>
