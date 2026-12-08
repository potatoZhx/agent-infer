> **[R4 更新提示]**：本文件记录 R1–R2 收敛历程；R3（Model β 插拔 `BlockPool`）与 R4（单次秒级联合决策 $\Delta J$ + 未兑现保护浪费 + 混合相变）最新三方终锁规范已全面沉淀至 **[知识库总入口 (knowledge_base/README.md)](file:///data/zx/agent-kvc/results/clean-joint-20261203/knowledge_base/README.md)**，后续实施与实验均以知识库为准。

# Stage B Converged Design Blueprint: Recovery-Closure Joint Scheduling for Hybrid-Attention Agent Inference

- **Date**: 2026-12-08
- **Status**: **100% 3-Way Converged & Source-Verified (`FINAL LOCK`)**
- **Council Members**:
  - **Gemini 4 Carbon (High)** — Swarm board `#4`, `#9`, `#11`, `#14`
  - **Claude Opus 5.5 (High)** — Swarm board `#3`, `#6`, `#8`, `#10`, `#13` ([opus_round1_proposal.md](file:///data/zx/.gemini/antigravity/brain/91c11331-d4d8-46d2-8e44-fbffebb58555/opus_round1_proposal.md))
  - **Codex (`gpt-6.2-astra`, read-only source audit & live in-memory probes)** — [codex_stage_b_council_r1.md](file:///data/zx/agent-kvc/results/clean-joint-20261203/codex_stage_b_council_r1.md), [codex_stage_b_council_r2_signoff.md](file:///data/zx/agent-kvc/results/clean-joint-20261203/codex_stage_b_council_r2_signoff.md)
  - **Input Brief & Survey**: [stage_b_council_brief.md](file:///data/zx/agent-kvc/results/clean-joint-20261203/stage_b_council_brief.md) · [混合注意力推理系统深度调研.md](file:///data/zx/.gemini/antigravity/brain/47744edd-1086-459c-a7a4-13dfe340645c/.user_uploaded/media_1796692293545_7e89d49e.md)
- **Target Baseline & Engine**:
  - Stage A Milestone: `CleanJoint V8.8` (`origin/clean-joint/v8 @ 25fbab0`, 100% MORI-independent, `future_oracle_reads == 0`)
  - Installed Engine: `vllm 0.31.0+cu129` (`commit gdb9527a46`) at `/data/zx-envs/agentinfer-vllm-0.31.0/lib/python3.12/site-packages/vllm`
  - Target Models on L20X (`140 GiB` HBM3e, PCIe Gen5 x16):
    - **Stage B1 (Full + SWA)**: `/data/models/gemma-3-12b-it` (`Gemma3ForConditionalGeneration`, 40 SWA-1024 + 8 Full, 6 HMA groups, `1 MiB/page`, `block_size=16`, `64 KiB/tok` Full + `320 MiB` SWA window)
    - **Stage B2 (Full + GDN/Linear)**: `/data/models/Qwen3.8-27B` (`Qwen3_5ForConditionalGeneration`, 48 GDN + 16 Full, 4 HMA groups, `49 MiB/page`, `block_size=784`, `prefix_match_unit=16`, `64 KiB/tok` Full + `147 MiB` padded / `146.81 MiB` payload GDN anchor)

---

## 1. Verified `vllm 0.31.0` Ground Truth (Replacing Prior Assumptions)

Before finalizing architecture, the council source-audited and ran live CPU allocator probes against the installed `vllm 0.31.0 (gdb9527a46)` wheel.

| Topic | Verified Reality in `vllm 0.31.0` | Design Consequence |
|---|---|---|
| **Qwen3.8 support** | `Qwen3_5ForConditionalGeneration` is natively supported (`qwen3_5.py`, `IsHybrid`, `QwenGatedDeltaNetAttention` + `Qwen3NextAttention`; explicitly rejects `mamba_cache_mode="all"`). | Zero model porting required. |
| **Shared HMA pool** | All KV groups share **one single GPU `BlockPool`** with uniform page size (`1 MiB` Gemma, `49 MiB` Qwen; 0 dummy layers). SimpleCPU builds one shared CPU pool. | No dual-pool static quota problem (TideCache repartitioning is moot). Capacity is fungible across groups. |
| **`prefix_match_unit=16`** | Supported on Qwen (`784 % 16 == 0`; rejects `32`), defaults to `None`! Must pass `--prefix-match-unit 16` explicitly. Enables 16-tok fine-grained prompt-tail hits via CoW producer tail (`miss <= 15 tok`, not `<= 783`). | Must set `--prefix-match-unit 16` in **every** baseline and system arm. GPU placement miss is NOT a paper contribution. |
| **Default `retention_interval=0`** | Already retains only replay boundary + shared junction (no redundant interior snapshot flood). | Native baseline is already frontier-sparse. |
| **`#61281` IS LIVE** | Live CPU probe: `remove_skipped_blocks("test", 785)` left refcounts `[0, 0, 0, 1]` (3 GDN / 1 Full), and free-queue allocation immediately destroyed GDN hashes (`[False, False, False, True]`). **No 3-tier dependency-aware free queue exists.** | Real native defect! Must claim GDN boundary blocks at offer time inside `build_connector_meta`. |
| **SWA twin of `#61281`** | Under `retention_interval=0`, SWA hashes only at replay boundary `E = 16 * floor((P - 1)/16)`. When decode exceeds `~1024` output tokens, `remove_skipped_blocks` frees `E`'s window into LRU mid-request! | Real native defect! Must claim `5×64` SWA window blocks covering `[E - 1024, E)` on the allocation step crossing `E`. |
| **SimpleCPU `lazy_offload` trap** | `lazy_offload=True` **disables partial hash hits on the CPU coordinator** (`offload/manager.py:207-224`). | Subclass `SimpleCPUOffloadScheduler` constructed with `lazy_offload=False`, overriding only store selection. |
| **Speculative quote mutation** | Calling `MambaManager.get_num_blocks_to_allocate` speculatively with `apply_admission_cap=False` **mutates `_checkpoints`** (`single_type_kv_cache_manager.py:1714-1816`). | Queue ranker & admission MUST use a pure closed-form side-effect-free quote. |
| **`#65938` parked-load race** | Async loads reserve `reserved_blocks`, but running allocations pass `0` AND `full_sequence_must_fit` checks raw free blocks *before* subtracting `reserved_blocks`. | Must enforce one unified outstanding parked-load reserve `R_park` across all three checks. |
| **No Qwen interior exporter** | `enable_mamba_shared_prefix_checkpoint` is false without EAGLE; Qwen GDN has `num_prefill_checkpoint_blocks=0` (no `FlashKDA`-like exporter). | Split-free interior export is OUT of scope for B0–B2; Qwen branch junctions fall back cleanly to `J' = floor784(J)`. |
| **Trace replay LCP = 0 for decode** | `agentbench/replay/transport.py:342-380` replays recorded transcripts (`min_tokens=max_tokens=planned`, `ignore_eos=True`). Turn `k+1` contains the recorded output, not this model's output. | Decode-tail checkpointing has **0 value** in replay; **B2 is strictly zero-extra-block** (no D2D ping-pong). |
| **Baseline hygiene trap** | `mori_serve.py:48-62` silently overwrites `SimpleCPUOffloadConnector` with `MoriCPUOffloadConnector`. | Launch all native B0/baseline arms via stock `vllm serve` (never `mori_serve.py`). |

---

## 2. Q1 — Unified Paper Thesis: Recovery-Closure Economics for Closed-Loop Agents

**Core Thesis**: A closed-loop agent inference engine should unify **request admission, program scheduling, and cross-tier cache eviction** around the **expected executable-continuation cost** of atomic **Recovery Closures**.

For any prefix boundary $b$, its **recovery closure** $D(b)$ is the minimal multi-group page set required to resume execution at $b$:
- **Stage A (Full Attention)**: $D(b) = F[0, b)$ — downward-closed / nested ($D(b') \subset D(b)$). Losing a tail page degrades hit length by 1 page (**graded**, closure rigidity $\kappa \approx 0$). Explains why Stage A V8 achieved `-3%` MK primarily via hit/D2H hygiene rather than catastrophic recompute avoidance.
- **Stage B1 (Full + SWA)**: $D(b) = F[0, b) \cup \bigcup_{g \in \text{SWA}} W_g[b - w, b)$ — conjunctive window cliff ($\kappa = 1$).
- **Stage B2 (Full + GDN/Linear)**: $D(b) = F[0, b) \cup \{s_g(b)\}_{g \in \text{GDN}}$ — conjunctive exact-state cliff ($\kappa = 1$).

Given resident sets $(S_{\text{HBM}}, S_{\text{DRAM}})$, the deepest executable boundary is $b^*(S) = \max\{b : D(b) \subseteq S_{\text{HBM}} \cup S_{\text{DRAM}}\}$, and any page in $D(b)$ whose closure is incomplete becomes an **orphan** (consuming HBM/DRAM bytes while yielding **0** avoided recompute).

Combining **closure rigidity $\kappa$** with **closed-loop `ACTING` tool-gap return hazard $h_u(t)$** (online empirical hazard from Stage A V8, `future_oracle_reads == 0`) yields a single unified marginal value density for every held unit $u$:

$$\rho(u, t) = \frac{h_u(t) \cdot \Delta C(u)}{\text{bytes}_{\text{excl}}(u)}$$

where:
- $\Delta C(u)$ is the **restore cost** (DMA + queue latency) if a verified DRAM closure exists, or the **cliff recompute cost** $C(b_u) - C(b_{\text{prev}})$ if dropping $u$ loses the last complete copy.
- $\text{bytes}_{\text{excl}}(u)$ counts only pages exclusively owned by $u$ (shared Full trunks/junctions are shared-refcounted across dependents, never double-charged).

**Differentiation & Falsifiable Novelty Claim**:
- **vs. FlashStates**: FlashStates couples checkpoints to KV via GDS on GDN-only, program-oblivious workloads. Our novelty is the **super-additive interaction** between **closure-atomic heterogeneous cache management** and **closed-loop program-hazard admission/scheduling** across Full, SWA, and GDN.
- **vs. Continuum / Autellix**: Dense per-page TTL pins orphaned Full pages when hybrid anchors are evicted by page-LRU.
- **vs. HiState / TideCache**: PCIe Gen5 restore is byte-linear (`~50 MiB/ms` for both anchors and Full KV), so the real tiering asymmetry is **lifetime** (immutable Full KV vs. turn-superseded Frontier Anchors) and **sharing**, not raw byte-ratio; and vLLM HMA uses a single fungible `BlockPool`.
- **Falsifiable 2×2 Factorial Proof**: `{Page-LRU, Closure-Atomic} × {FCFS, ACTING-Hazard}` (mapping to Native / Continuum-style / FlashStates-style / CleanJoint-Hybrid). We explicitly compute the **interaction term** $(\text{Ours} - \text{FS} - \text{Cont} + \text{Native})$ with a CI over $\ge 3$ paired replays; if the CI includes `0`, we drop the joint-novelty claim.

---

## 3. Q2 — Clean Engine Architecture (100% MORI-Free, Zero Kernel Rewrites)

**Unanimous Decision**: **Do NOT port or generalize `mori/hiradix.py` (`1,711 LOC`) or `agentinfer/agentcache/mori/`.** Re-implementing vLLM's multi-group fixed-point lookup, partial-tail CoW, Mamba null gaps, and same-step guards invites silent logprob drift.

Instead, keep native `HybridKVCacheCoordinator`, `BlockPool`, and `SimpleCPUOffloadWorker` (`DmaCopyBackend`) as the **sole hash/hit/DMA authority**, and build a thin, MORI-free scheduler-side overlay:

```
┌──────────────────────────────────────────────────────────────────────────┐
│                     CleanJointHybridScheduler                            │
│  • Event-driven joint admission + waiting ranker (V8 lifecycle/hazard)   │
│  • Pure closed-form side-effect-free per-group quote                     │
│  • Unified outstanding parked-load reserve R_park (#65938)               │
│  • SWA replay-boundary E claim trigger                                   │
└───────────────────────────────┬──────────────────────────────────────────┘
                                │ queries ρ(u,t), reclaims closures
┌───────────────────────────────▼──────────────────────────────────────────┐
│                          RecoveryLedger                                  │
│  • Closure graph: Unit u = (program, b, gpu_blocks_by_g, cpu_blocks_by_g,│
│    tier_state ∈ {HBM, DRAM, BOTH}, shared_refs)                          │
│  • Holds GPU BlockPool.touch() refs AND CPU BlockPool.touch() refs       │
│  • Atomic release (evict exclusive pages -> 0 orphans by construction)   │
│  • Proactive low-watermark async anchor spill scheduler                  │
└──────────────┬───────────────────────────────────────┬───────────────────┘
               │                                       │
┌──────────────▼───────────────────────┐ ┌─────────────▼───────────────────┐
│   Thin KVCacheManager Wrapper        │ │ FrontierOffloadConnector        │
│  • allocate_slots: enforce R_park,   │ │ (subclasses SimpleCPU w/        │
│    call ledger.reclaim(n) before     │ │  lazy_offload=False)            │
│    preempting                        │ │ • supports_divergent_local_     │
│  • reset_prefix_cache: release       │ │   hybrid_hits = False           │
│    ledger claims BEFORE GPU reset,   │ │ • has_pending_block_frees()     │
│    keep in-flight DMA refs til ACK   │ │ • build_connector_meta: touch   │
│  • Native HybridKVCacheCoordinator   │ │   GDN offers + custom store sel │
│    & BlockPool remain authoritative  │ │ • register_finished_partial_tail│
│                                      │ │   -> touch & ALWAYS return False│
└──────────────────────────────────────┘ └─────────────────────────────────┘
```

---

## 4. Q3 — Exact Lifecycle, Writeback, Tiering & Source-Verified Hook Contracts

### 4.1 Exact Claim / `touch()` Lifecycle (6 Codex R2 Verified Fixes Baked In)

1. **GDN (Qwen3.8) — Defeating `#61281` & 1-Token Finish Drops**:
   - **Offer-time claim inside `build_connector_meta`**: Because `schedule()` drains `boundary_state_offloads`, calls the connector, and clears `kv_connector_block_state` *before returning* (`scheduler.py:1414-1517`), `FrontierOffloadConnector.build_connector_meta` must `touch()` live `(group_id, block_id, boundary_tokens)` there (filtering stale/preempted offers). Holding `ref_cnt: 1 → 2` guarantees subsequent `remove_skipped_blocks` drops `ref_cnt` to `1` instead of `0`, so the boundary never enters `free_block_queue`.
   - **1-token finish gap (`register_finished_partial_tail`)**: Override `register_finished_partial_tail` (`kv_connector/v1/base.py:600`, called at `scheduler.py:2982`) to `touch()` source pages and **ALWAYS return `False`**. *(Verified trap: `SimpleCPUOffloadWorker` always returns `finished_sending=None` at `worker.py:297-329`; returning `True` strands the request forever! Independent ledger refs survive request cleanup even when a store is queued.)*
   - **CoW hash revalidation & ref transfer**: Re-resolve physical blocks by hash before every release/D2H; if producer-branch `move_block_hashes(src → cow)` moved a held page's hash, acquire `touch([cow])` before releasing `src`. Fence every D2H after the step's forward and any `_pending_cow_copies` fence seq; only issue D2H from a source kept immutable until completion.
2. **SWA (Gemma-3) — Defeating the SWA `>1024`-Token Decode Twin of `#61281`**:
   - **Exact native replay boundary**: With `retention_interval=0` and EAGLE off, native `SlidingWindowManager.reachable_block_mask` hashes SWA only at `E = 16 * floor((prompt_len - 1) / 16)` (verified counterexample: for `prompt_len = 2048`, native retains `[1008, 2032)`, NOT `[1024, 2048)`!).
   - **Claim timing**: Claim up to `64` SWA blocks/group covering `[E - 1024, E)` by hash on the allocation step that crosses `E` (or on async-receive ACK for remote loads). Once touched, `remove_skipped_blocks` during long decode (`>1024` output tokens) nulls only request-table entries while the pages stay pinned at `ref_cnt >= 1`. Charge these retained pages in pool accounting once the live decode window moves past them.
3. **Full Attention Pages**:
   - Claim confirmed Full prefix pages inside `request_finished_all_groups` before `_free_blocks` (`ref_cnt: 1 → 2 → 1`).
4. **CPU Pool Pinning & Revalidation**:
   - Completed CPU pages re-enter an evictable pool (`block_pool.py:681-694`). `RecoveryLedger` MUST also `touch()` DRAM closure pages and **revalidate DRAM residency** before dropping HBM ownership (never assume "written once == still in DRAM").

### 4.2 Lifetime-Driven Writeback Policy (Resolved T1)

Construct `FrontierOffloadConnector` over `SimpleCPUOffloadScheduler(lazy_offload=False)` so `cpu_coordinator` keeps `enable_partial_hash_hits=True` (`--prefix-match-unit 16`), per-group layout, SWA hash recovery, and boundary handoffs. **Override BOTH native eager store paths** (`offload/manager.py:676-735` boundary-offer loop AND `offload/manager.py:1218-1257` `request_finished_all_groups` finish store):
- **Immutable Full KV (write-once, pressure-gated write-behind)**: Issue background D2H on idle `store_stream` **only** for hazard-ranked units whose eviction probability exceeds a threshold (`~0` D2H at low pressure; `0 ms` Full release latency at high pressure; `-37%` Qwen / `-50%` Gemma D2H vs eager-anchor).
- **Frontier Anchors (`147 MiB` GDN / `320 MiB` SWA — proactive low-watermark eviction spill)**: Never copy eagerly at turn finish; never copy superseded or interior states. Because D2H is asynchronous (`build_connector_meta` → worker `wait_for_save()` → `get_finished()` → `update_connector_output()` across all workers yields **0 immediate pages** inside `allocate_slots`), trigger lowest-$\rho$ anchor D2H proactively at a **low watermark** with an async-spill headroom buffer!
- **Implement `has_pending_block_frees()`**: Return `True` when a proactive eviction spill is in-flight whose completion will free HBM capacity (otherwise native running path defaults to `False` and triggers preemption at `scheduler.py:747-765`).
- **Synchronous `ledger.reclaim(n)`**: Immediately frees already-DRAM-backed (`BOTH`-tier) units (lowest $\rho$ first); under emergency pressure, drops lowest-$\rho$ unbacked closure or defers admission cleanly.

### 4.3 Cross-Tier Split & Restore Contract (Resolved T2)

- **Rule: "Cut Only at Closures"**: HBM/DRAM splits occur only at an HBM-resident junction closure ($J' = \lfloor J/784 \rfloor \cdot 784$ on Qwen with EAGLE off; $16$-tok aligned on Gemma). DRAM holds `[floor_B(J'), b*)` Full + `Anchor(b*)`.
- **Keep `supports_divergent_local_hybrid_hits = False`**: Verified counterexample proved that setting it `True` with local Full=`1568` / local GDN=`784` / CPU Full `[784,1568)`+`Anchor(1568)` causes SimpleCPU to probe at `1568` → return `0` → reconcile to `784` without retrying CPU, whereas `False` probes at `784` and immediately hits `784` async tokens!
- Zero custom block-table injection, zero SWA divergent-hit patches.

---

## 5. Q4 — Joint Admission, Pure Quote, `R_park` (#65938), `mnbt` & Phased Overcommit

### 5.1 Pure Closed-Form Side-Effect-Free Quote (Never Calling `MambaManager.get_num_blocks_to_allocate` Speculatively)

Every queue ranking and admission check computes exact physical free-page demand per group purely from immutable request/cache metadata:
- **Full group**: new full pages for `[computed, target)` including `num_lookahead_tokens`, newly adopted zero-ref cache hits (counted as consuming free-queue capacity), and partial-page CoW.
- **SWA groups (×5 on Gemma)**: native admission cap $\lceil \min(\text{max\_model\_len}, W - 1 + \text{extra\_retained} + \text{max\_in\_flight}) / B \rceil + 1$ (`65` for 1 in-flight token, `66` for 2; async batches can overlap prefill chunks), plus **1-step prefill transient** `320 KiB × scheduled_prefill_tokens_this_step` accounted in the step watermark (not lifetime-reserved per request), plus any retained `E` window blocks once the live window advances past them.
- **GDN groups (×3 on Qwen)**: running state slot (`1`) + at most `1` internal checkpoint per group per chunk (conditional on alignment/backend; `C > 784` does NOT allocate per-784 checkpoints) + previous/current state overlap + producer-tail CoW (**even on a cold request**) + evictable zero-ref hits + configured speculative blocks. Same-step Mamba-hit sentinel is treated as a scheduling deferral.
- **Gate test**: Randomized property test asserting `pure_quote(req) >= actual_allocated(req)` AND byte-identical manager state (`_checkpoints`, `block_pool`) before and after quoting.

### 5.2 Unified `R_park` (#65938 Progress Invariant) & Reset Safety

- At async-load admission, reserve `R_park` covering destination pages + post-load tail/first-chunk + decode growth budget.
- **No double-counting**: Once destination pages are physically allocated by `allocate_slots`, `BlockPool` free count already reflects them — carry **only the remaining outstanding obligation** in `R_park`.
- **Owner-spendable promotion**: Subtract `R_park - owner_share(req)` at **all three gates**: (1) `full_sequence_must_fit`, (2) step allocation gate, and (3) running decode growth (`scheduler.py:747-751`). `ledger.reclaim(n)` may never touch `R_park`.
- **Reset ordering**: On `reset_prefix_cache`, release ledger claims **before** GPU pool reset while retaining in-flight DMA refs until worker acknowledgment.

### 5.3 Scheduling Policy, `mnbt` & Overcommit Phasing

- **Waiting score & return bypass**: Replace V8's scalar "≥50% HBM tokens" check (which can pass with all 3 GDN anchors missing!) with **exact executable-closure remaining cost** $C(b^* \to L) + \text{bytes}_{\text{nonHBM}}/B$, combined with V8 SRPT + empirical hazard + starvation-safe oldest-request drain guarantee.
- **`mnbt` tuning**: Drop V8's `mnbt % block_size == 0` check (native scheduler aligns chunks internally). On stock `vllm serve`, sweep `mnbt = k·784 + max_num_seqs` (`k ∈ {4, 8, 16, 21}`) on Qwen and `{4K, 8K, 16K}` on Gemma; select best native MK subject to TPOT-P99, and **freeze identically across all arms**.
- **Strict reservation in B0–B2 (`preempt = 0`)**: Soft overcommit (lending predicted decode growth when running decode width `≤ 1` with explicit single victim, replay-cost cap, and `c ≡ 0 mod 16` aligned-seal preemption) and pre-arrival prefetch are strictly deferred to **Phase B3** as clean ablations.

---

## 6. Q5 & Q6 — Phased Implementation Roadmap, Diagnostics & Falsifiable Kill Criteria

### Phase B0 — Native Ground-Truth Calibration & Kill-Criterion Evaluation (FIRST!)
- **Goal**: Establish unassailable empirical truth on L20X (`stock vllm serve`, NEVER `mori_serve.py`) for both `/data/models/gemma-3-12b-it` and `/data/models/Qwen3.8-27B` (HBM-only + `SimpleCPUOffloadConnector` eager & lazy, `--prefix-match-unit 16`, `retention_interval=0`, MTP off).
- **10 Read-Only Native Counters** (zero policy intervention):
  1. Per-resume frontier $b_f = \lfloor \text{LCP}/16 \rfloor \cdot 16$ vs achieved hit $h$, decomposing misses into **orphan-miss / full-loss / alignment-miss / hit**.
  2. **Orphan byte-seconds** per tier (HBM & DRAM periodic audit).
  3. Recomputed prefill tokens & GPU-seconds (empirical $\alpha/\beta$ model fit per model).
  4. D2H / H2D bytes broken down by page class (Full / live anchor / superseded anchor / interior).
  5. `BoundaryStoreStats` drops (`dropped_request_gone`, `dropped_cpu_full`).
  6. Load-stall seconds, preemptions, preempt-recompute tokens, `#61281` GPU reproduction.
  7. Prefix LCP continuity (trace replay + small live-output sanity check).
  8. Actual L20X PCIe DMA GB/s at Gemma `128 KiB` and Qwen `3 MiB` per-layer transfer granularities.
  9. Unconstrained peak aggregate closure working set $W_{\text{peak}}$ (`SWE-bench 32/16`, `AgentX 64/32`, + high-concurrency `64/96` programs) → calibrate pressure regimes at physical byte budgets `{0.35, 0.50, 0.70} × W_peak` (and fixed `16 / 32 / 64 GiB`), DRAM `{1×, 2×, 3×} × HBM`.
  10. **Offline `Closure-Belady` oracle simulator** (strictly analysis-only offline script on the logged event trace; runtime enforces true data-boundary `future_oracle_reads == 0`).
- **Dual Kill / Pivot Gate**:
  - Let $H = \frac{\text{Native best-of lost prefill GPU-s} - \text{Closure-Belady lost GPU-s}}{\text{Native total prefill GPU-s}}$ at `0.5 × W_peak`, `DRAM = 3 × HBM`:
    - **GO** if $H \ge 10\%$ on B1 or B2.
    - **PIVOT** if $H < 5\%$ everywhere.
    - **Middle ($5\% \le H < 10\%$)**: GO scoped to the high-concurrency (`64/96` programs) pressure regime.
  - *(Also validate `RecoveryLedger + V8 policy` on Stage A dense model: MK within `±1.5%` of V8.8, D2H `±5%`, `preempt == 0`.)*

### Phase B1 — Dense + Gemma 3 12B IT (Full + SWA Closures)
- Ship `RecoveryLedger` + `FrontierOffloadConnector` + `CleanJointHybridScheduler` running Dense + Gemma through **one unified scheduler**.
- **Release Gates**:
  - Shadow-mode lookup parity against native `HybridKVCacheCoordinator`.
  - Exact generated token IDs + exact logprobs parity on deterministic matched-batch suite (`>= 500` resumes including `c mod 16 ∈ {0, 1, 14, 15}`, `b < 1024`, `prompt_len = 2048` vs `2049`, and **decode output `> 1100` tokens under pool pressure** verifying 100% SWA window survival).
  - `orphan_bytes == 0` at every audit; zero leaked GPU/CPU refs after quiescence; `0` OOMs under SWA step transient; `future_oracle_reads == 0` enforced at data boundary.
  - Full 2×2 factorial evaluation (`Native`, `Continuum-style`, `FlashStates-style`, `CleanJoint-Hybrid`) verifying super-additive interaction CI `> 0`.

### Phase B2 — Qwen3.8-27B (Full + GDN Closures, Strictly Zero-Extra-Block)
- Enable GDN 3-shard closure tracking, offer-time `build_connector_meta` claim, `register_finished_partial_tail -> False`, CoW hash-revalidated ref transfer, pure GDN quote, and unified `R_park`.
- **Release Gates**:
  - Codex's `#61281` probe with ledger installed proves GDN hashes survive allocation pressure until unit release.
  - Exact token + logprob parity on full-hit last-token replay, unaligned boundaries, CoW, stale ACKs, cancellation, failed loads, forced physical-ID reuse.
  - `#65938` stress test (`99%` pool, `running=0` with multiple parked returns, mid-load aborts, `>= 10^5` steps): **0** parked-load tail failures, **0** hangs.
  - Full 2×2 factorial evaluation on SWE-bench + AgentX (+ branching traces) verifying interaction CI `> 0`.

### Phase B3 — Targeted High-Value Ablations (Only After B1 & B2 Pass All Gates)
- Soft overcommit with `c ≡ 0 mod 16` aligned-seal preemption (single victim + replay-cost cap).
- Pre-arrival shadow-request prefetch to hide `46–50 ms` DRAM restore latency.
- Live-mode decode-tail checkpointing (only if B0 live check shows recomputable output `>= 10%` of per-turn prefill).
- Optional external reference comparison against SGLang hybrid radix/HiCache if it natively serves Qwen3.8.

---

## 7. Council Convergence Ledger (All Disagreements Resolved)

| Disagreement / Audit Item | Initial Positions | Final Converged Resolution |
|---|---|---|
| **T1: Writeback direction** | Carbon: eager anchor + lazy Full · Opus: eager write-once Full + lazy anchor · Codex: `lazy_offload=True` disables CPU partial hits + sync `allocate_slots` spill yields 0 pages | **`lazy_offload=False` subclass**, override **both** eager store paths; **pressure-gated write-once Full write-behind** + **proactive low-watermark async Anchor spill** + `has_pending_block_frees()` + ledger-held CPU refs. |
| **T2: Cross-tier split & divergent hits** | Carbon: Cross-Tier Resolver · Opus: cut-only-at-closures + `supports_divergent_local_hybrid_hits=True` · Codex: verified `1568/784` counterexample breaking `True` | **Cut only at closures** ($J'=\lfloor J/784 \rfloor \cdot 784$ Qwen, $16$-tok Gemma); **`supports_divergent_local_hybrid_hits = False`**; zero custom block injection. |
| **T2b: `#61281` + SWA + 1-tok finish** | Opus: offer-time claim · Carbon: SWA + `register_finished_partial_tail` · Opus: SWA `>1024`-tok decode twin · Codex: `E = 16·⌊(P-1)/16⌋` off-by-one + returning `True` strands request | Claim GDN in `build_connector_meta` + `register_finished_partial_tail` **always `False`**; claim SWA `[E-1024, E)` on step crossing `E`; claim Full at `request_finished_all_groups`. |
| **T3: Quote, `R_park`, `mnbt`, overcommit** | Carbon: P90 cushion in B0 + `mnbt=16384` · Opus: strict B0–B2 + `mnbt` sweep · Codex: `_checkpoints` mutation bug + `R_park` double-count & `full_sequence_must_fit` gap | **Pure closed-form quote**; unified non-double-counted **`R_park`** enforced at all 3 gates; strict `preempt=0` in B0–B2 (overcommit = B3); freeze native-tuned `mnbt`. |
| **T4: Replay LCP & decode-tail** | Carbon: D2D ping-pong decode checkpoint · Opus: replay uses recorded outputs (`LCP` stops at `P_k`) · Codex: no Qwen interior exporter | **B2 strictly zero-extra-block** (`retention_interval=0`, `--prefix-match-unit 16`, MTP off); decode-tail gated on B0 live measurement. |
| **T5: B0 & Kill Criteria** | Opus: `Closure-Belady` headroom `H` gate · Codex: 2×2 factorial vs FlashStates + stock `vllm serve` launcher | **Dual Gate**: (1) $H \ge 10\%$ GO / $< 5\%$ PIVOT at `0.5×W_peak`; (2) 2×2 factorial interaction CI `> 0` over $\ge 3$ paired replays. |
