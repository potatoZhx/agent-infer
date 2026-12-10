# MORI Hybrid Safe v5.1

MORI Hybrid Safe uses the same Program admission controller, scheduler, HiRadix, and native allocation lifecycle as
Dense MORI. Hybrid resolves Full and State groups over one physical block pool per tier. Gemma 3 uses sliding-window
attention (SWA) for State. Qwen3.8 stores aligned Mamba snapshots. The Hybrid profile requires
`aging_threshold_s=None` and uses the existing MORI Safe Program ordering and pressure relief.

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
| v5.1 | This revision, based on `f2b2318` | Calibrated the ledger and added fork + Last-2 and Full + State eviction. |

## Components and ownership

```text
agentinfer/
  scheduling/mori/
    config.py, factors.py, ledger.py, strategy.py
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
    HiRadix *-- MoriHiCacheController
    MoriCPUOffloadConnector --> MoriHiCacheController
    HiRadixProgramCache --> HiRadix
```

## L3 capacity

Let `B` be the page size, `L` the model context cap, and `F` the number of Full groups. All formulas count
physical slots. The capacity of each tier excludes its null slot.

- **REASONING.** Set `H = min(turn_limit, observed_tokens + max(512, B))` and
  `P = ceil(min(L, H + 1) / B)`. Charge
  `F * P + sum(min(P, swa_steady_g)) + sum(min(P, mamba_active_g)) + ceil(100 / B)`.
  The footprint grows as the native scheduler observes generated tokens, including for non-streaming requests.
- **ACTING.** Use the current Full extent and count the HBM sparse union across retained turn cuts.
  The buffer is zero. Two separate Gemma windows occupy up to 640 blocks, and two separate Qwen snapshots
  occupy six. A turn can retain two distinct executable cuts. Count each real pinned section when the prompt
  and end cuts differ. Tree-owned fork cuts participate in the Host union.
- **Transient SWA.** For each SWA group `g`, take
  `min(inflight_pages, sum(max(0, seq_pages_i - swa_steady_g)))` over pending prefills.
  The layout also caps the total reserve by reachable model context. The first native output clears the
  corresponding pending prefill, and the reserve is zero after the final prefill settles.
- **Shared Full.** Compute `sum(len(attachments_p)) - len(union(attachments_p))` using verified device Full
  slot IDs. Running Programs supply native block-table attachments, and ACTING Programs supply
  retained HiRadix replicas. The `_empty_` hint has no bearing on physical evidence. Sparse pricing is
  independent of Full sharing.
- **Host.** Warm occupancy is the cardinality of the union of Full and State `(node, group)` pairs retained
  by all warm Programs. Each shared path, overlapping SWA window, and identical checkpoint counts once.
  Test warm admission and reclamation using projected unions.

For a candidate, use the first-step floor and the incremental change in reserve and verified sharing. For
multiple victims, compute the change for the entire victim set. On an arrival, MORI Safe may displace an idle
ACTING Program with idle ratio at least 0.5. Host placement uses the projected Host footprint.

Evidence includes [the ledger](../agentinfer/scheduling/mori/ledger.py),
[controller admission and output handling](../agentinfer/agentcache/mori/runtime/controller.py), and
[pressure relief](../agentinfer/scheduling/mori/safe/relief.py).

## L1 executable checkpoints

A checkpoint stores a canonical radix tip and a sparse dependency bundle. Full must be continuous through the
tip across the combined tiers. SWA needs a continuous trailing window in every group. Mamba needs an aligned
snapshot in every Mamba group at the tip. These conditions determine executability at lookup and publication.

Each branch keeps prompt and end cuts for its latest two successful turns. The prompt replay cut is
`floor(min(confirmed, prompt_tokens - 1) / B)`. The end cut uses confirmed, hashed pages with the in-flight
tail subtracted. Equal node cuts share one pin, overlapping SWA windows share dependencies, and branches
retain their own turn history. The tree indexes fork checkpoints by node and tracks their owning Program
generations. On rotation, acquire the new cuts before dropping old ones. Upgrade an old cut in place when
multiple children or owners need it. Cancellation drops pending turn roles.

Lookup walks the hash path once. A Full hole closes the corresponding tier view. For each SWA window size,
track the last depth missing any required group. A cut is executable when the trailing window follows the
last gap, including a short prefix with a complete window from the root. Mamba checks its snapshot mask at
the current node. Record the deepest GPU and mixed executable cuts, and the deepest mixed Full extent.
With a fixed model layout the scan costs O(L) for L pages, including when the request matches an older or
overlapping cut. If mixed Full extends beyond mixed executable State, schedule through the boundary and
capture the exact State when that forward confirms, before the next native SWA trim.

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

For GPU demotion, write back bounded Full chunks with the relevant tail State. Reserve Host destinations before
retiring GPU sources and protect Host copies the transfer needs. Publish Host replicas after completion,
then release GPU copies. GPU State with a Host copy moves to the front of the reclaimable sparse queue when
all dependent tips have left HBM. A failed inline writeback retains its GPU sources and releases the unused
destinations after the transfer stream is fenced.

For destructive Host or cold GPU eviction, select the whole checkpoint segment. Remove last-copy Full,
exclusive State and remaining exclusive Full replicas in that suffix. Reconcile invalidations against the
final tier masks once. An ancestor checkpoint, sibling branch, or shared State dependency bounds the loss.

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

## Cell B attempt 08

The Stage 1 run at `f2b23184` completed 1,402 requests and passed the forced Host restore parity probe.
The comparison used Gemma 3 12B IT, 40 replay tasks, client concurrency 20, and a 48 GiB GPU KV allocation.

| Metric | Vanilla | PT | Stage 1 attempt 08 |
| --- | ---: | ---: | ---: |
| Makespan, s | 3,038.60 | 3,114.32 | 3,152.83 |
| HBM hits | 11.51% | 25.73% | 50.87% |
| External hits | 66.12% | 53.99% | 30.69% |
| Total hits | 77.63% | 79.72% | 81.56% |
| Recomputed prompt tokens | 23,152,754 | 20,987,778 | 19,085,490 |
| H2D blocks | 4,607,136 | 3,734,411 | 878,005 |
| TTFT P50 / P95 / max, s | 8.44 / 22.63 / 55.33 | 0.56 / 60.01 / 315.45 | 0.48 / 42.46 / 1,130.32 |
| TPOT P50 / P95, ms | 32.41 / 89.96 | 23.82 / 73.06 | 24.58 / 64.55 |
| Replay / decode-in-flight 0%-SM | 2.46% / 0.00% | 4.62% / 0.07% | 7.51% / 1.37% |
| Native Run / Wait mean | 7.07 / 3.84 | 5.91 / 0.30 | 6.03 / 0.24 |
| Preemptions | 15 | 1 | 0 |

Mean JCT in attempt 08 was 542.55 s and mean KV usage while running was 62.09%. The earlier ledger
reserved 5,120 GPU slots whenever a Program was REASONING, including confirmed decode-only periods.
The audit counted 221 T2+ zero-hit requests totaling 13,760,515 input tokens. Four matched the nominal
preceding cut. Under the audit's observable-fork and Last-2 counterfactual, 130 requests had an eligible
cut totaling 9,369,888 tokens. Real recovery depends on State publication, retention, and restore.
See the attempt 08 artifact indexes `codex_attempt08_cellB_report.md:16-53`,
`codex_attempt08_metrics.json:532-557`, and audit `steps/3187/output.txt:9114-9179`.

## Validation gates

Run the scheduling and AgentCache CPU suite, the 4,250-page Gemma scheduler microbenchmark
(median under 1.5 ms), and repository pre-commit. Run the Gemma restore probe before the Cell B replay
from a clean commit. Advance to the Qwen probe and replay only after Cell B has parity, zero errors,
zero preemptions, and a decisive makespan win against both Vanilla and PT.
