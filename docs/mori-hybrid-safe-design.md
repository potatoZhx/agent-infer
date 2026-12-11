# MORI Hybrid Safe v5.2.1

MORI Hybrid Safe uses the same Program admission controller, scheduler, HiRadix, and native allocation lifecycle as
Dense MORI. Hybrid resolves Full and State groups over one physical block pool per tier. Gemma 3 uses sliding-window
attention (SWA) for State. Qwen3.8 stores aligned Mamba snapshots. The Hybrid profile requires
`aging_threshold_s=None` and uses MORI Safe's guarded displacement and shortest-job-first ordering for new Programs.

## Changelog

| Version | Revision | Change |
| --- | --- | --- |
| v0.1 | `df654630` | Validated Gemma and Qwen restore parity. |
| v0.2 | `72f55a8c` | Measured the locality cost of aging and kept the threshold disabled. |
| v1.0 | `968cf303` | Documented mixed-tier physical capacity and executable prefixes. |
| v1.1 | `4e6d7dc` | Added the Hybrid accounting prototype. |
| v1.2 | `e0e9a8c` | Reduced lookup overhead and tested three replay cells. |
| v2.0 | `2bd031b` | Separated core Hybrid support from offload work. |
| v2.1 | `299368c` | Added the Hybrid core and validated attempt 05 restore parity. |
| v3.0 | `3872fe2` | Documented admission, allocation, and offload ownership. |
| v4.0 | `3872fe2` | Adopted the unified HiRadix lookup and reverted to MORI ordering. |
| v4.1 | `0f68137` | Used native asynchronous restore for exact `(node, group)` pairs. |
| v4.2 | `eb499375` | Validated single-turn sparse checkpoint behavior in attempt 07. |
| v5.0 | `994ea9d` → `f2b2318` | Unified Dense and Hybrid and validated Cell B attempt 08. |
| v5.1 | `18810513` | Calibrated the ledger and added fork + Last-2 and Full + State eviction. |
| v5.2 | `27eb462`, attempt 10 | Verified physical eviction room and pipelined local D2H writes. |
| v5.2.1 | Attempt 11 | Disabled Hybrid holder draining and restored guarded displacement and SJF. |

## Components and ownership

```text
agentinfer/
  scheduling/mori/
    config.py, factors.py, ledger.py, sections.py, strategy.py
    safe/relief.py, safe/reservations.py
  agentcache/mori/
    ipc.py
    serving/admission_api.py
    runtime/bridge.py, controller.py, program_cache.py, timer.py
    engine/
      scheduler.py, schedule_batch.py, connector.py, vllm_compat.py
      kv/hiradix.py, kv_cache_manager.py, offload.py, block_pool.py, programs.py
```

The bridge applies L3 placement before handing a request to the L2 scheduler. L2 budgets the next forward with
vLLM's native coordinator, which owns the request block tables. L1 HiRadix owns confirmed residency and
checkpoint topology. Its offload controller owns Host allocation and transfer lifetimes. The connector binds the
controller to the native transfer path. The `kv_layout is None` branch keeps the Dense arithmetic and eviction path.

```mermaid
classDiagram
    NativeScheduler <|-- MoriScheduler
    MoriScheduler <|-- MoriSchedulerBridge
    MoriSchedulerBridge *-- MoriProgramAdmissionController
    MoriProgramAdmissionController *-- MoriStrategy
    MoriStrategy ..> MoriLedger
    MoriProgramAdmissionController *-- HiRadixProgramCache
    MoriScheduler *-- MoriKVCacheManager
    MoriKVCacheManager *-- HiRadix
    HiRadix *-- TierIndex
    HiRadix *-- HybridCheckpoint
    HiRadix *-- RetainedSections
    MoriLedger ..> RetainedSections
    HiRadix *-- MoriHiCacheController
    MoriCPUOffloadConnector --> MoriHiCacheController
    HiRadixProgramCache --> HiRadix
```

## L3 capacity

Let `B` be the page size, `L` the model context cap, and `F` the number of Full groups. All formulas count
physical slots. The capacity of each tier excludes its null slot.

- **REASONING.** Set `H = max(observed_tokens, min(turn_limit, observed_tokens + max(512, B)))` and
  `P = ceil(min(L, H + 1) / B)`. Forecast Full and steady SWA or Mamba working slots and include
  `ceil(100 / B)` buffer slots. Charge native Full allocations above the forecast and the resident
  Last-2 and fork State outside the referenced native working set.
- **ACTING.** Charge GPU-resident Full and protected State across Last-2 and fork cuts. A Host-only section
  adds zero to the HBM commitment. ACTING carries zero buffer and zero decode slots.
- **Transient SWA.** For each group, sum the pending prefills' extent above the steady window, with each
  contribution capped by one prefill forward quantum and the sum capped by native inflight pages. The
  layout caps total reserve by reachable model context. First native output clears the pending prefill.
- **Sharing.** Union exact GPU slot IDs across active Programs. Running Full attachments follow native
  block tables. HiRadix indexes retained replicas by physical slot and checkpoint owner. Every logical
  Host Full or State section reserved for a warm cut contributes once, even if Programs share its prefix or
  SWA window. The logical union reserves room for eventual demotion from HBM.
- **Incremental facts.** Checkpoint acquire and release propagate along just the new or retired part of a
  Program's Full path. Replica mutations update the affected owners. Native Full facts extend with the block
  table and retire with the request. The ledger reads cached membership bitmaps. Victim prefixes use suffix
  unions of remaining members and incremental reserve changes. Candidate evaluations intersect that
  membership once per boundary.

Hybrid disables aging and holder draining. Parked admission considers WARM returners, then WAITING returners,
then new Programs ordered by incremental HBM admission blocks within the new cohort. An active returner pauses
on a physical HBM deficit. Arrival pressure relief considers idle ACTING Programs whose current think time is
at least their last reasoning duration (`ratio >= 0.5`). The 5-second tick uses the same score and moves up to
`max(1, len(candidates) // 2)` victims when there is unmet demand and enough Host commitment room. Atomic placement
in INACTIVE drops checkpoint ownership. Ordinary PAUSE preserves the cuts.

Evidence includes [the ledger](../agentinfer/scheduling/mori/ledger.py),
[controller admission and output handling](../agentinfer/agentcache/mori/runtime/controller.py), and
[pressure relief](../agentinfer/scheduling/mori/safe/relief.py).

## L2 prefill and decode

L2 reserves the eligible decodes' upcoming growth when planning a prefill and carries that reserve through
native allocation. It counts unused and reclaimable slots, and stages validated eviction when a candidate
needs more room. Unreferenced restore dependencies are excluded from victim selection and charged against
reclaimable room where applicable. A Host hit waits for room or a conflicting H2D transfer. A restore whose
missing destinations alone exceed pool capacity can use the local hit and recompute the remaining suffix.
The local computed-block lookup skips restore-plan construction.

## L1 executable checkpoints

A checkpoint stores a canonical radix tip and a sparse dependency bundle. Full must be continuous through the
tip across the combined tiers. SWA needs a continuous trailing window in every group. Mamba needs an aligned
snapshot in every Mamba group at the tip. These conditions determine executability at lookup and publication.

Each branch keeps prompt and end cuts for its latest two successful turns. The prompt replay cut is
`floor(min(confirmed, prompt_tokens - 1) / B)`. The end cut uses confirmed, hashed pages with the in-flight
tail subtracted. Equal node cuts share one pin, overlapping SWA windows share dependencies, and branches
retain their own turn history. Rotation matches confirmed prompt ancestry and also considers a previous end
when the next prompt extends it. Forks are keyed by node and track their Program owners. Acquire the new
turn before retiring the old cuts, and promote shared cuts in place. Cancellation drops pending turn roles.

Lookup walks the hash path once. A Full hole closes the corresponding tier view. For each SWA window size,
track the last depth missing any required group. A cut is executable when the trailing window follows the
last gap, including a short prefix with a complete window from the root. Mamba checks its snapshot mask at
the current node. Record the deepest GPU and mixed executable cuts, and the deepest mixed Full extent.
With a fixed model layout the scan costs O(L) for L pages, including when the request matches an older or
overlapping cut. If mixed Full extends beyond mixed executable State, capture the exact State at the shared
boundary when the forward confirms. Mamba splits at the exact aligned boundary. Gemma splits when
`computed + scheduled > boundary + sliding_window - page_size` would allow the needed State to be trimmed.

```mermaid
sequenceDiagram
    participant L3 as Program admission
    participant L2 as Scheduler and KV manager
    participant Tree as HiRadix
    participant DMA as Offload controller
    L3->>L2: Admit logical Chat and forward native request
    L2->>Tree: Match GPU and mixed executable cuts
    opt Mixed cut extends the local hit
        L2->>DMA: Pin existing Full and reserve missing destinations
        DMA->>Tree: Publish confirmed restored pairs
    end
    L2->>Tree: Confirm Full and State at shared boundary
    L2->>Tree: Stamp fork before trimming obsolete SWA
    L2->>L3: First native output settles prefill
    L2->>Tree: Acquire completed turn cuts and rotate Last-2
```

## Full + State tail eviction

Select victims from leaves toward the root. A retained tip bounds an eviction segment. Walk its exclusive Full
suffix until the preceding checkpoint, a branch, or a live or protected dependency. Include the State slots
owned exclusively by affected cuts within that segment. A duplicate replica can leave when an equivalent
ready copy remains. Protected restore sources and live request blocks remain pinned.

For GPU demotion, stage chunks of up to 2,048 requested slots with the relevant tail State. Keep DMA source
and destination refs until polling the recorded CUDA event confirms completion, then publish Host replicas
and retire the GPU sources. Decode can use available slots during the copy. Fence a pending local store if
an immediate decode cannot proceed without its slots. A failed launch keeps GPU sources and releases the
unused Host destinations after fencing the stream.

If Full victims cannot supply enough slots, reclaim idle protected State with Host copies first. Then spill
idle unbacked State using placement class and checkpoint recency. A running child's Full ancestry can stay
on GPU while its historical State becomes Host-only. Native refs and DMA pins protect active State.

A destructive Host or cold GPU eviction invalidates a cut when it loses its last required replica. Evict
exclusive tail State for invalidated cuts and preserve GPU Full peers during Host replacement. A surviving
cut or shared State dependency bounds tail cleanup. Apply invalidation once against the final tier masks.

```mermaid
stateDiagram-v2
    [*] --> Staged
    Staged --> GPUExecutable: confirmed Full and State
    GPUExecutable --> GPUAndHost: complete writeback
    GPUAndHost --> MixedExecutable: retire GPU replicas
    MixedExecutable --> GPUAndHost: complete restore
    MixedExecutable --> Invalid: lose last required replica
    GPUExecutable --> Invalid: destructive tail drop
    Invalid --> [*]: unbind cut and recycle exclusive tail
```

See [HiRadix](../agentinfer/agentcache/mori/engine/kv/hiradix.py),
[checkpoint publication](../agentinfer/agentcache/mori/engine/kv/kv_cache_manager.py), and
[offload](../agentinfer/agentcache/mori/engine/kv/offload.py).

## Cell B attempts 08 and 09

Both Gemma 3 12B IT replays completed 1,402 requests across 40 replay tasks at client concurrency 20.
Both forced Host restore probes passed. Attempt 08 used `f2b23184` and attempt 09 used `18810513`.

| Metric | Vanilla | PT | 08 | 09 |
| --- | ---: | ---: | ---: | ---: |
| Makespan, s | 3,038.60 | 3,114.32 | 3,152.83 | 3,409.21 |
| Program JCT mean, s | 527.59 | 549.27 | 542.55 | 607.99 |
| Replay JCT mean, s | 1,191.28 | 1,238.78 | 1,227.29 | 1,375.76 |
| HBM hits | 11.51% | 25.73% | 50.87% | 55.31% |
| External hits | 66.12% | 53.99% | 30.69% | 29.36% |
| Total hits | 77.63% | 79.72% | 81.56% | 84.67% |
| Recomputed prompt tokens | 23,152,754 | 20,987,778 | 19,085,490 | 15,870,114 |
| H2D blocks | 4,607,136 | 3,734,411 | 878,005 | 970,006 |
| TTFT P50 / max, s | 8.44 / 55.33 | 0.56 / 315.45 | 0.48 / 1,130.32 | 0.67 / 1,533.94 |
| TPOT P50 / P95, ms | 32.41 / 89.96 | 23.82 / 73.06 | 24.58 / 64.55 | 31.83 / 81.39 |
| Decode-in-flight 0%-SM | 0.00% | 0.07% | 1.37% | 9.82% |
| Sampled KV mean | 70.99% | 59.98% | 60.02% | 60.08% |
| Preemptions | 15 | 1 | 0 | 6 |

Attempt 09 recovered 80 of attempt 08's T2+ zero hits and lost 29 hits that attempt 08 had served.
The audit found repeated L3 Full-path scans and set unions, synchronous writeback, blocked internal State slots,
and transient Host restores that fell back to recompute. `replay-000038` determined makespan in both attempts.
Evidence `codex_attempt09_cellB_report.md:3-41` and `codex_attempt09_cellB_report.md:58-89`.

## Qwen3.8 attempt 08

The 64-task, concurrency-32 replay at `f2b23184` completed 2,151 responses with zero errors and zero
preemptions. Both forced-restore branches preserved all 16 greedy continuation tokens.

| Metric | Vanilla | PT | 04 | 08 |
| --- | ---: | ---: | ---: | ---: |
| Makespan, s | 12,535.68 | 6,845.13 | 6,306.90 | 6,614.93 |
| Replay JCT mean, s | 5,583.20 | 2,762.88 | 2,495.19 | 2,672.52 |
| HBM hits | 10.42% | 15.67% | 15.79% | 69.67% |
| Total hits | 45.76% | 79.41% | 82.43% | 80.97% |
| H2D blocks | 75,775 | 135,517 | 139,355 | 13,845 |
| Decode-in-flight 0%-SM | 1.35% | 0.99% | 0.03% | 0.03% |
| Sampled KV mean | 85.31% | 72.77% | 78.36% | 67.68% |

The 08 median TTFT was 0.47 s. The longest TTFT was 3,255.25 s on a zero-hit 92,451-token prompt.
Attempt 08 lost 181 hits served by 04. The final task, `replay-000053`, had a trace-paced gap of
156.06 s between turns 68 and 69. Evidence `codex_attempt08_qwen_report.md:26-76`,
`codex_attempt08_qwen_report.md:98-106`, and `codex_attempt08_qwen_report.md:119-169`.

## Validation gates

Run the scheduling and AgentCache CPU suite and the repository pre-commit checks. The Gemma scheduler
microbenchmark must stay below 1.0 ms median. The 200,000-node admission-controller fixture must stay below
2.0 ms median for its combined admission, displacement, pressure relief, and tick cycle. Preserve Dense
CPU coverage.

## 12. Cell B attempt 10 and v5.2.1

Attempt 10 passed cold, HBM, and Host parity. It recorded zero preemptions, 1.58% decode-in-flight 0%-SM,
and 68.28% mean KV use. Maximum TTFT fell from 1,533.94 s in 09 to 56.69 s. Its 3,330.48 s makespan exceeded
Vanilla (3,038.60 s) and PT (3,114.32 s). Evidence `codex_attempt10_cellB_report.md:3-31`.

Revision `27eb462` treated the disabled Hybrid aging threshold as immediate holder selection and bypassed the
ACTING idleness guard in pressure relief. HBM hits fell from 55.31% in 09 to 18.24%, while H2D rose from 970,006
to 3,918,108 blocks. Evidence `codex_attempt10_cellB_report.md:15-29`.

v5.2.1 restores disabled aging, capacity-based reentry, SJF for new Programs, and the ACTING ratio guard.
The design retains bitmap accounting, incremental HiRadix and native attachment tracking, Last-2 rotation,
protected sparse spill, asynchronous D2H, and prefill room and Host-hit deferral.

Run the Gemma restore probe and Cell B replay in one single-GPU reservation from a clean DCO commit.
Advance to Qwen3.8 if Cell B passes parity, records zero errors and preemptions, keeps decode-in-flight
0%-SM below 2.0%, and clearly beats both Vanilla and PT on makespan with a JCT gain.
