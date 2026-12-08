# Stage B Multi-Model Design Council Brief: Unified Joint Scheduling for Hybrid-Attention Agent Inference

Date: 2026-12-08
Repo / Active V8 Worktree: `/data/zx/agent-kvc/.worktrees/clean-joint-v8-20261207` (branch `local/clean-joint-v8-20261207`, `origin/clean-joint/v8` @ `25fbab0`)
Installed vLLM: `vllm 0.31.0` at `/data/zx-envs/agentinfer-vllm-0.31.0/lib/python3.12/site-packages/vllm`

---

## 1. Mission & Positioning

We are building a **top-tier systems conference (SOSP / OSDI / NSDI / ASPLOS / EuroSys)** clean-slate framework for **Joint Request Scheduling & Heterogeneous KV/State Cache Management in Multi-Turn Closed-Loop Agent Inference**.
- Must be **100% MORI-independent** (no MORI `idleness`, no 5s tick, no `MoriStrategy` inheritance), **zero future oracle** (`future_oracle_reads == 0`), and **one unified framework** spanning Full-Attention (Stage A) + Hybrid Full/SWA (Stage B1) + Hybrid Full/Linear-SSM (Stage B2).
- User has approved **entering Stage B now**, and explicitly requested a **multi-model design discussion (Carbon + Opus + Codex) to convergence BEFORE implementation**.

## 2. Verified Stage A Baseline & Lessons Learned (Full Attention)

- **CleanJoint V8** implements an **engine-internal, allocator-owned single-level unified scheduler** (`agentinfer/scheduling/clean_joint/v8.py`, `agentinfer/agentcache/mori/scheduler.py`, `hiradix.py`, `kv_cache_manager.py`).
- Real L20X results on **SWE-bench 32/16** (`Qwen3-Coder-30B-A3B-FP8`, 122K HBM / 349K DRAM, 2,435 reqs):
  - `mori_safe_relief` (hard baseline): `MK = 2,421.44 s`, `Slot JCT = 892.66 s`, `Common JCT = 1,285.00 s`, `TTFT P99 = 80.42 s (Max 744.6 s)`, `HBM = 67.65%`, `D2H = 2,643 GB`, `DecB = 243,933 (bs=1.85)`, `Preempt = 0`.
  - `V8.7` (GPU 6): **`MK = 2,348.50 s (-3.01%)`**, `OutTPS = 192.83`, `TTFT P99 = 73.96 s`, `HBM = 68.18%`, `D2H = 2,113 GB (-20.1%)`, `Preempt = 0`.
  - `V8.8` (GPU 7 / GPU 6): `MK = 2,396.83 / 2,421.97 s`, `Slot JCT = 898.34 / 904.79 s`, `TTFT P99 = 74.97 / 73.35 s (Max 84.9 s)`, **`HBM = 68.89%`**, **`H2D/D2H = 1,557 / 2,033 GB (-23.1%)`**, `DecB = 254.3K (bs=1.77)`, `Preempt = 0`.
- Real L20X results on **AgentX 64/32** (`Qwen2.5-7B-Instruct-1M`, `mori_safe = 2,195.72 s`):
  - `V8.8`: **`MK = 2,206.02 s (+0.47%, PASS <=1%)`**, **`HBM = 87.66%`** (record), **`H2D/D2H = 633 / 732 GB (-38.3%)`**, **`TTFT Mean = 1.18 s, P99 = 26.86 s`**, `Preempt = 0`.
- **Key Stage A takeaway**: Strict `0`-preemption physical reservation delivers record HBM hit and `-20% to -38%` D2H bandwidth, but under-utilizes decode batching (`bs=1.77` vs `1.93`, `r=1` for `33–41%` of runtime). Furthermore, full-attention SWE is already near the single-GPU roofline (`88.6%` total hit).

## 3. Verified Local Hardware, Models & vLLM 0.31.0 Infrastructure

- **Hardware**: NVIDIA L20X GPUs (**143,771 MiB ≈ 140 GiB HBM3e** each). Single-GPU runs fit both hybrid models easily.
- **Target Model B1 — `/data/models/gemma-3-12b-it` (`23 GB` BF16, `Gemma3ForConditionalGeneration`)**:
  - 48 layers: **40 Sliding-Window Attention (`sliding_window = 1024`) + 8 Full Attention** (`sliding_window_pattern = 6`), `num_kv_heads = 8`, `head_dim = 256`, `bf16`, `max_position_embeddings = 131,072`.
  - Per-token Full KV = `8 × 2 × 8 × 256 × 2 B = 64 KiB/tok` (linear `O(L)`).
  - Per-token SWA KV = `40 × 2 × 8 × 256 × 2 B = 320 KiB/tok`, **capped at `1,024` tokens (`320 MiB` active window per request)**.
  - Under vLLM HMA: `40 / 8 = 5` divides cleanly (0 dummy layers!), yielding 6 groups (1 Full + 5 SWA) with `block_size = 16`.
  - **Core Semantic Asymmetry**: To resume at prefix length `L`, Full needs `[0..L)` (`O(L)`), whereas SWA needs ONLY the trailing `1,024` tokens `[L-1024..L)` (`64` blocks). Older SWA blocks are nullified/freed. Evicting **1 single trailing SWA block** collapses the prefix hit from `L` to `0` (or forces full recompute across all 48 layers), turning `2 GiB` of retained Full KV into dead orphans!
- **Target Model B2 — `/data/models/Qwen3.8-27B` (`52 GB` BF16, `Qwen3_5ForConditionalGeneration`)**:
  - 64 layers: **48 Linear/GDN (`conv_kernel = 4`, `16 K-heads / 48 V-heads × 128`, `mamba_ssm_dtype = float32`, `bf16 conv`) + 16 Full Attention (`4 KV-heads × 256`, `bf16`, `full_attention_interval = 4`)**, `max_position_embeddings = 262,144`.
  - Per-token Full KV = `16 × 2 × 4 × 256 × 2 B = 64 KiB/tok` (`4 KiB/layer/tok`).
  - Per-checkpoint GDN Recurrent State = `48 layers × ~3.058 MiB ≈ 146.81 MiB` (`3,207,168 B/layer`, constant `O(1)` regardless of `L`).
  - Under vLLM HMA (`unify_kv_cache_spec_page_size` on TP=1): `3,207,168 / 4,096 = 783 → block_size = 784 tokens`! (3 GDN groups of 16 layers + 1 Full group of 16 layers = 4 groups total).
  - **Core Semantic Asymmetry**: GDN state is overwritten in-place during decode and can ONLY resume from an exact stored checkpoint. Under vLLM `align` mode: (1) placement misses occur whenever turn end / shared prefix falls inside a `784`-token block; (2) dependency misses occur when a Mamba boundary block is freed on decode step 1 (vLLM #61281) or evicted before its dependent Full KV blocks (collapsing a `32K` Full-KV hit to the previous checkpoint or `0`!); (3) `max_num_batched_tokens` starvation occurs if step budget is too close to `block_size` (PrimaLabs showed 3.1× throughput jump when raising to `>=16,384`); (4) asymmetric offload cost: `146.8 MiB` single checkpoint vs `2.0 GiB` Full KV at 32K!
- **Verified `vllm 0.31.0` capabilities**:
  - Already implements `HybridKVCacheCoordinator`, `SlidingWindowManager`, `MambaManager` (`mamba_cache_mode="align"`), `SupportsHMA`, and multi-group `SimpleCPUOffloadScheduler` (tracks per-group `MambaSpec`, `SlidingWindowSpec`, `FullAttentionSpec` blocks!).
  - Current `AgentInfer` `mori/` layer (`_require_dense_kv_layout`, `MoriKVCacheManager`, `HiRadix`, `MoriScheduler`) hardcodes **1 single dense `FullAttentionSpec` group**.

## 4. Literature Context & Confirmed Open Research Gap (from Dec 2026 Survey)

- **State of the art (2025–2026)**:
  - **FlashStates (Nov 2026)**: Arbitrary State Checkpointing (ASC) + binding checkpoint `u` and dependent KV `F(u)` into atomic recovery unit evicted by GreedyDual-Size `H(u) = stamp(u) + PrefillSaved(u->f(u)) / |F(u)|`. Critical ablation: **ASC + block-LRU DEGRADES throughput by -14%** because redundant snapshots flood active waiting-tool sessions!
  - **HiState (Oct 2026)**: Exploits KV-vs-state access asymmetry (1 checkpoint read vs `L` KV blocks read) to tier snapshots to SSD with adaptive interval.
  - **FrontierReplay (Nov 2026)**: Split-free prefill + short linear input replay buffer (<=1024 tok) to materialize exact checkpoints without splitting prefill kernels.
  - **TideCache (Nov 2026)**: Virtual-memory dynamic pool repartitioning + streaming host Full-KV overlapped with bounded-state layers.
  - **RadixFlow (Oct 2026)**: State-ready traversal decoupling prefix match from state readiness to eliminate producer-consumer pipeline bubbles.
  - **Continuum / Autellix / SAGA (2025–2026)**: Program DAG scheduling + tool-gap dynamic TTL — **ONLY designed and evaluated on dense Full-Attention models!**
- **CONFIRMED OPEN RESEARCH GAP (Survey Section 四)**:
  - **Nobody has end-to-end unified closed-loop Program/Agent scheduling & tool-gap dynamic TTL WITH hybrid-attention heterogeneous state management** (multi-group atomic recovery units, discontinuous/cliff recompute-cost accounting, asymmetric state-vs-KV HBM/DRAM placement & hold costs, dual-pool/HMA admission control, and avoiding #61281/#65938/#43559 failure modes)!

## 5. Six Questions to Converge On

1. **Q1 (Unified Paper Thesis & Differentiation)**: What is the sharpest SOSP/OSDI/NSDI thesis uniting Full (Stage A), Full+SWA (Gemma 3 12B), and Full+GDN (Qwen3.8-27B) under ONE clean abstraction? How do we clearly differentiate from FlashStates, HiState, TideCache, RadixFlow, and Continuum?
2. **Q2 (Engine Architecture on `vllm 0.31.0`)**: How should we architect Stage B in `AgentInfer` on `vllm 0.31.0`? Specifically: should we generalize V8's allocator-owned single-level scheduler directly over vLLM's multi-group `HybridKVCacheCoordinator` + `SimpleCPUOffloadScheduler` (with a new clean **Heterogeneous Recovery-Unit Index** replacing/generalizing single-group `HiRadix`), and what exact vLLM 0.31.0 interfaces/patches are needed vs too risky?
3. **Q3 (Heterogeneous Recovery Units, Placement, Coordinated Eviction & Asymmetric Tiering)**:
   - Exact data structure & math for atomic recovery units across Full, SWA, and GDN/Mamba (preventing short-board bucket collapse, orphan KV, and #61281 early Mamba boundary release).
   - How to handle Qwen3.8-27B's `block_size = 784` placement misses (e.g., end-of-turn / branch checkpointing in `vllm 0.31.0` — what is feasible cleanly without kernel rewrites vs with minimal Mamba exporter hooks?).
   - Exact asymmetric HBM↔DRAM tiering policy during `ACTING` tool gaps (e.g., pinning/protecting the lightweight `146.8 MiB` GDN checkpoint or `320 MiB` trailing SWA window vs spilling/reloading Full KV, or vice versa — let's do the exact math!).
4. **Q4 (Heterogeneity-Aware Joint Admission, Queue Priority & Soft Overcommit)**:
   - How do `page_deficit`, `acting_hold_ttl`, `waiting_score`, `hbm_return_bypass`, and eviction density generalize to multi-group hybrid working sets with **discontinuous cliff recompute penalties**?
   - Should we also incorporate controlled soft-overcommit (relaxing strict 0-preemption when `running <= 1`) and `max_num_batched_tokens >= 16384`?
5. **Q5 (Evaluation Matrix, Strong Baselines & Controlled Stress Design on 140 GiB L20X)**:
   - Which workloads (SWE-bench 32/16, AgentX 64/32, high-concurrency / constrained HBM ratio, branching subagent traces), which **honest strong baselines** (native `vLLM 0.31.0` HMA + `SimpleCPUOffload`, dense-oblivious LRU/V8-naive, FlashStates-style unit-GDS without program-aware scheduling), and how to configure HBM/DRAM budgets on 140 GiB L20X?
6. **Q6 (Phased Engineering Plan & Correctness Gates)**:
   - Concrete Phase B0 → B1 → B2 milestones and non-negotiable correctness/safety gates (exact token/logprob parity, zero #65938 async-load deadlock, zero cross-group orphan leaks, zero `future_oracle_reads`).
