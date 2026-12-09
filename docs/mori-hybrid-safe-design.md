# MORI Safe 混合注意力适配：完整系统设计与实验规范（`v3.0`）

- **Version**: `v3.0`（版本管理权威账本 / Living Engineering Spec）
- **Date**: `2026-12-09`
- **Base Dense Commit**: `acf04ca7f3e060cf558c74ff23227b026c4c1593`
- **Worktree / Branch / Code HEAD**: `/data/zx/agent-kvc/.worktrees/mori-hybrid-safe` · `local/mori-hybrid-safe`
  （代码基线 `299368c50c75ca62cc95eccfbaa6333eb9eb1ca4`）
- **Target Runtime**: `vLLM 0.31.0`（`/data/zx-envs/agentinfer-vllm-0.31.0`）
- **Benchmark Suite**: AgentX (`agentbench`) — Gemma 3 12B IT Cell A/B (`40/20`) 与 Qwen3.8-27B (`64/32`)

---

## 0. 版本管理与变更账本 (Versioning Policy & Changelog)

### 0.1 版本控制规约

1. 本文档（`docs/mori-hybrid-safe-design.md`）是 MORI Safe 混合注意力适配的**唯一权威设计与演进账本**。
2. 每次架构变更、参数修正、消融验证、重要实验归因或阶段晋级，**必须**同步执行：
   - 递增文档头 `Version`（机制/Bug 修复升次版本 `v3.1`；方案重构或阶段演进升主版本 `v3.0` / `v4.0`）；
   - 在 **0.2 版本变更表** 追加只增不改历史的记录，写明提交哈希、改动范围、验证与实验证据；
   - 同步更新对应 UML 图（类图/时序图/状态机）、目录结构与实验表，确保文档与代码 100% 对齐。
3. 所有迭代必须先通过 `pre-commit run --files docs/mori-hybrid-safe-design.md` 与受保护 Dense diff 校验。

### 0.2 版本变更历史 (Append-Only Changelog)

| Version | Date | Commit / Ref | 变更摘要与关键结论 |
| --- | --- | --- | --- |
| `v0.1` | 2026-12-07 | `df654630` (P0) | 验证 Gemma 3 与 Qwen3.8 恢复 parity 与 0 抢占；暴露 SWA `5,445` 幻影税、`remote_parking_cap=1`、无界 SJF 尾延迟及 `HiRadix` 缺席问题。 |
| `v0.2` | 2026-12-08 | `72f55a8c` (P1) | 验证 `aging_threshold_s=60.0` + `20s/40s` 冷插队会导致热 HBM 命中塌方与整体退化，确立 **`aging_threshold_s=None`** 硬约束。 |
| `v1.0` | 2026-12-08 | `968cf303` (Design) | 多方架构收敛：废除 Prefill/Decode 拆分，确立双不等式物理峰值、`HybridOccupancy`、`HybridHiRadix` 与有界超车路线。 |
| `v1.1` | 2026-12-09 | `4e6d7dc` (P2 CPU) | 完成 P2 真相账本与 `HybridAdmissionQueue`，全量 CPU pytest `2,442 passed`，Astra 第 7 轮 **GO**。 |
| `v1.2` | 2026-12-09 | `e0e9a8c` (P2 GPU `04`) | 修复 Gemma `HybridHiRadix` $O(L^2)$ 自旋；Qwen3.8 `04` Makespan `6,306.90s`（胜 PT 8.5%、胜 Vanilla 49.7%）；Gemma 暴露 31% CPU 停顿与硬 pin 问题。 |
| `v2.0` | 2026-12-09 | `2bd031b` (P3 Spec) | 收敛两阶段 P3 路线：`Stage 1 P3-Core`（平坦软驱逐池 + 全局 SWA 包络）→ `Stage 2 P3-Offload`（边界写回 + 分歧单边补状态）。 |
| `v2.1` | 2026-12-09 | `299368c` / `057e36b` (`P3-Core`) | 落地 `P3-Core`（`683 passed`、Astra 第 8 轮 **GO**、`05` 探针 100% parity）；Gemma Cell B 缩短 36% 但发现稀疏尾块未软保护。 |
| `v3.0` | 2026-12-09 | Current Spec | 重写完整工程设计（全组件 UML 类图/双时序图/状态机/完整目录树）；纳入三单元 **`05` 完整 AgentBench 输出（含已完结 `qwen38-64x32-p0-05` `6,568.14s`）**，确证三模型 HBM 命中塌方根因，定义 `P3-Core Hotfix` 与 `Stage 2 P3-Offload` 收敛方案。 |

---

## 1. 系统总览、硬约束与分层端到端架构

### 1.1 设计目标与三项硬约束

1. **硬约束一（禁用硬老化）**：所有混合注意力配置锁死 **`aging_threshold_s=None`**，严禁 `drain_holder` / `age_holder`
   强踢热 HBM holder 与 `20s/40s` 冷请求倒挂插队。
2. **硬约束二（Dense 路径零修改隔离）**：受保护 Dense `acf04ca7f3e060cf558c74ff23227b026c4c1593` 核心文件必须保持
   **`git diff --exit-code == 0`**：
   - `agentinfer/agentcache/mori/engine/{scheduler.py,schedule_batch.py,connector.py,vllm_compat.py}`
   - `agentinfer/agentcache/mori/engine/kv/`（全目录）
3. **硬约束三（零抢占、零死锁与恢复 parity）**：0 容量引发运行中抢占（Zero preemptions）、0 死锁
   （含 `#65938` 远程 H2D 占坑）、Gemma 3 与 Qwen3.8 恢复 100% greedy token ID 一致。
4. **核心性能目标**：在 **Gemma 3 Cell A/B (`40/20`)** 与 **Qwen3.8 (`64/32`)**
   （以及必要的 DRAM 受限对比压力场景）上同时大幅超越 **Vanilla vLLM** 与 **Progress-TTL (PT)**
   （目标冲击 **Makespan 与 Mean JCT > 30% 优化**，并控住 TTFT 尾延迟）。

### 1.2 系统分层架构图（总图）

```mermaid
flowchart TD
    UI["HTTP / SSE 请求入口 (AdmissionMiddleware / MoriResponseObserver)"]
    RT["MORI 控制面 Runtime (MoriRuntime / ProgramRegistry / Scheduler)"]
    AD["请求与周期驱动器 (MoriProgramAdmissionController + MoriTimer)"]
    ST["调度与公平仲裁 (MoriStrategy / HybridAdmissionQueue / MoriLedger)"]
    PC["容量快照与事务 (HybridProgramCache / HybridAdmissionTransaction)"]
    ENG["混合调度引擎 (_MoriHybridSchedulerMixin / MoriHybridOffloadScheduler)"]
    POOL["物理槽与软驱逐池 (HybridMoriBlockPool / HybridOccupancy)"]
    RADIX["混合多组前缀树 (HybridHiRadix / HybridCut)"]
    CORE["vLLM 0.31.0 原生执行器 (HybridKVCacheManager + SimpleCPUOffload)"]

    UI --> RT
    RT --> ST
    UI --> AD
    ENG --> AD
    AD --> ST
    ST --> PC
    PC --> POOL
    PC --> RADIX
    ENG --> POOL
    ENG --> RADIX
    ENG --> CORE
    CORE --> POOL
```

---

## 2. 完整代码目录结构与组件职责矩阵

以下目录清单直接对齐当前工作区（`/data/zx/agent-kvc/.worktrees/mori-hybrid-safe`）与规划中的 `P3-Offload` 扩展：

```text
agentinfer/
├── agentcache/mori/
│   ├── __init__.py                        (8L)   包入口
│   ├── ipc.py                             (123L)  Event 枚举（ARRIVED / ADMITTED / FINISHED 等）
│   ├── engine/
│   │   ├── attention.py                   (89L)   FlashInfer 后端包装（MORIAttentionBackend）
│   │   ├── decision_trace.py              (64L)   环境决策轨迹采样与快照输出
│   │   ├── sampling.py                    (39L)   采样兼容助手
│   │   ├── scheduler.py                   (761L)  [Dense 受保护 acf04ca7 — 严禁修改]
│   │   ├── schedule_batch.py              (265L)  [Dense 受保护 acf04ca7 — 严禁修改]
│   │   ├── connector.py                   (422L)  [Dense 受保护 acf04ca7 — 严禁修改]
│   │   ├── vllm_compat.py                 (385L)  [Dense 受保护 acf04ca7 — 严禁修改]
│   │   ├── kv/                            [Dense 受保护 acf04ca7 — 全目录严禁修改]
│   │   │   ├── block_pool.py (247L), hiradix.py (859L), kv_cache_manager.py (491L)
│   │   │   └── offload.py (307L), prefix_hash.py (87L), programs.py (110L)
│   │   ├── hybrid.py                      (1772L) [Hybrid 核心] 混合调度器与原生 offload 编排
│   │   └── hybrid_kv/                     [Hybrid 物理池 / 预算 / 前缀树包]
│   │       ├── __init__.py                (3L)
│   │       ├── block_pool.py              (429L)  [P3-Core] 平坦物理池与 CacheClass 软驱逐队列
│   │       ├── budget.py                  (154L)  [P2/P3-Core] 物理多组包络与全局 SWA 上限计算
│   │       ├── hiradix.py                 (555L)  [P2/P3-Core] 多组副本前缀树、O(L) full_ok 与尾探针
│   │       ├── occupancy.py               (436L)  [P2] 物理反向索引与并集对账（P2 兼容模式保留）
│   │       └── offload.py                 [P3-Offload 规划新增] 选择性边界写回 + 分歧纯 State 恢复
│   ├── runtime/
│   │   ├── bridge.py                      (106L)  EngineCore/vLLM 调度器混入桥接
│   │   ├── controller.py                  (940L)  MORI 准入控制器、未出生兄弟预留与 fence 回调
│   │   ├── program_cache.py               (637L)  Program 物理配额报价、事务视图、H2D/Peer 门控
│   │   └── timer.py                       (109L)  5.0s 周期兜底推进定时器
│   └── serving/
│       ├── admission_api.py               (343L)  HTTP Middleware + SSE MoriResponseObserver
│       ├── api.py                         (150L)  API 配置组装
│       ├── profile.py                     (146L)  P0/P1/P2/P3 运行档位配置（aging_threshold_s=None）
│       └── sse_framing.py                 (64L)   SSE 流式分帧解析
├── scheduling/mori/
│   ├── builder.py (20L), factors.py (64L)         组件构造与 Program 动态因子
│   ├── config.py                          (113L)  MoriHybridKVLayout（Full/SWA/Mamba 组几何定义）
│   ├── ledger.py                          (185L)  MoriLedger 房间与多组物理账本视图
│   ├── strategy.py                        (709L)  MoriStrategy（部分放行 / hold 仲裁 / 无老化逻辑）
│   └── safe/
│       ├── fairness.py                    (120L)  HybridAdmissionQueue（K=8 / 16 热上限 / PlainWaiter）
│       ├── relief.py                      (123L)  Dense 缓压逻辑（hybrid 下禁入 age 路径）
│       └── reservations.py                (72L)   Holder / Peer 预留状态跟踪
└── tests/agentcache/mori/
    ├── test_hybrid_p0.py (2174L)                  P0 物理基础、H2D 车道、Mamba 对齐单测
    ├── test_hybrid_p2.py (1910L)                  P2 物理真相、O(L) 树、4250 块基准单测
    └── test_hybrid_p3.py (1063L)                  P3-Core CacheClass、共享稀疏去重、Fairness 全链路回归
```

---

## 3. 完整系统 UML 设计图

### 3.1 全组件 UML 类图 (Full-Component Class Diagram)

```mermaid
classDiagram
    class MoriSchedulingMiddleware {
        +on_request_arrival()
        +on_response_chunk()
    }
    class MoriResponseObserver {
        +_read_frames()
        +_read_usage()
    }
    class MoriProgramAdmissionController {
        -runtime: MoriRuntime
        -cache: HybridProgramCache
        -_attempts: dict
        -_unbound_turns: dict
        +add_request(req, native_add)
        +on_native_requests_aborting(ids)
        +on_native_requests_finished(ids)
        +on_native_step_complete()
        +on_native_plain_started(waiter)
        +tick()
    }
    class MoriStrategy {
        -fairness: HybridAdmissionQueue
        -hybrid_cache: HybridProgramCache
        +handle_admission(snap, factors, ref)
        +handle_request_completion()
        +on_request_finished(factors, ev)
        +_admit_hybrid_ready(ledger, trans)
        +_feasible_waiters(ledger, ready)
    }
    class HybridAdmissionQueue {
        +quota: int
        +waiters: dict
        +hot_hold_bypasses: int
        +holding: ProgramRef or PlainWaiter
        +enqueue(ref, now)
        +held(oldest, feasible)
        +allow_hot_bypass(holder_fits)
        +admit(ref, oldest, consumes_quota)
        +end_attempt(ref)
        +first_compute(ref)
    }
    class HybridProgramCache {
        +soft_bundles: bool
        +cheapest_parked_blocks: int
        +wake_on_any_capacity: bool
        +transaction(active) HybridAdmissionTransaction
        +can_start(request) bool
        +is_hot_return(ref, req) bool
        +plain_waiters(cap)
        +_peer_quote(hold, peer)
    }
    class HybridAdmissionTransaction {
        +need(ref) int
        +room() int
        +fits(ref) bool
        +grant(ref)
        +free_threshold(ref) int
    }
    class _MoriHybridSchedulerMixin {
        +hybrid_tree: HybridHiRadix
        +hybrid_occupancy: HybridMoriBlockPool
        +hybrid_budget: HybridKVAdmissionBudget
        +hybrid_offload: MoriHybridOffloadScheduler
        +schedule()
        +update_from_output()
        +finish_requests()
        +_guard_allocation()
        +_connector_finished()
    }
    class MoriHybridOffloadScheduler {
        +active_remote_lanes: set
        +_select_budgeted_stores()
        +_store_headroom()
        +d2h_sources()
        +resolve_load_failures()
    }
    class HybridMoriBlockPool {
        +alloc_gen: list
        +dma_pins: list
        +cow_fence: list
        +cache_class: bytearray
        +full_depth: list
        +shared_sparse_refs: int
        +d2h_runway: int
        +queue: _PriorityFreeQueue
        +publish(blocks, host)
        +protect_bundle(owner, pool, blocks)
        +observe_tables(managers)
    }
    class HybridKVAdmissionBudget {
        +max_in_flight_tokens: int
        +continuation(req, cache, claimed_sparse)
        +aggregate(conts) int
        +fits(demand, wm, res, free) bool
    }
    class HybridHiRadix {
        +pages: dict
        +observe_native(req, hbm)
        +lookup(hashes, limit) HybridCut
        +on_alias_change(slot, old)
        +_revalidate_node(node)
    }

    MoriSchedulingMiddleware --> MoriResponseObserver
    MoriSchedulingMiddleware --> MoriProgramAdmissionController
    MoriProgramAdmissionController --> MoriStrategy
    MoriProgramAdmissionController --> HybridProgramCache
    MoriStrategy --> HybridAdmissionQueue
    MoriStrategy --> HybridProgramCache
    HybridProgramCache --> HybridAdmissionTransaction
    HybridProgramCache --> _MoriHybridSchedulerMixin
    _MoriHybridSchedulerMixin --> MoriProgramAdmissionController
    _MoriHybridSchedulerMixin --> MoriHybridOffloadScheduler
    _MoriHybridSchedulerMixin --> HybridMoriBlockPool
    _MoriHybridSchedulerMixin --> HybridKVAdmissionBudget
    _MoriHybridSchedulerMixin --> HybridHiRadix
    HybridMoriBlockPool --> HybridHiRadix : on_alias_change
```

### 3.2 核心时序图 1：请求准入、事务配额校验与软驱逐闭环 (`P3-Core`)

```mermaid
sequenceDiagram
    autonumber
    participant Client as AgentX Client
    participant API as MoriAdmissionAPI
    participant Ctrl as AdmissionController
    participant Strategy as MoriStrategy / Fairness
    participant Cache as HybridProgramCache
    participant Sched as MoriHybridScheduler
    participant Pool as HybridMoriBlockPool

    Client->>API: POST /v1/chat/completions (program_id, attempt, n)
    API->>Ctrl: add_request(req, native_add)
    alt 已有 ProgramRef 且为 ACTIVE 状态
        Ctrl->>Cache: can_dispatch(req) + is_hot_return(ref, req)
        Ctrl->>Strategy: fairness.holding / allow_hot_bypass
        alt 未命中或受阻于 fairness hold
            Ctrl->>Strategy: _pause_idle_program(ref) -> 转 WARM/WAITING
        else 允许热超车或放行
            Ctrl->>Sched: native_add(req) 进入 waiting 队列
        end
    else 无标签普通请求 (PlainWaiter)
        Ctrl->>Strategy: fairness.enqueue(PlainWaiter(req_id))
        Ctrl->>Sched: native_add(req) 直接入 waiting
    end

    Note over Strategy,Cache: 准入触发 (arrival / completion / capacity_crossed)
    Strategy->>Cache: transaction(state.active) 创建单轮物理事务
    Cache->>Pool: 读 free_blocks, shared_sparse_refs, d2h_runway
    Cache->>Strategy: 返回 Continuation (稳态SWA + 全局in-flight封顶)
    Strategy->>Strategy: _admit_hybrid_ready() 校验双不等式 + 有界超车 K=8/16
    Strategy->>Ctrl: DISPATCH ADMIT -> flush_and_publish() -> native waiting

    loop vLLM Step 调度循环
        Sched->>Sched: Top-of-schedule 检查 unchunked peer wakeup / plain_waiter_eligible
        Sched->>Cache: _handle_blocked_waiting_request() -> hybrid_can_start(req)
        Sched->>Pool: allocate_slots() -> popleft_n (Tier 0 RECLAIMABLE -> Tier 1 -> Tier 2)
        Sched->>Strategy: Plain/Tagged 提交首步计算 -> first_compute() 清理 holder 锁
    end

    Sched->>Pool: _connector_finished() -> protect_bundle() (P3-Core Hotfix: 需含 SWA/Mamba 尾包)
    Sched->>Pool: _observe_fences() -> 递减 d2h_runway -> capacity_crossed() 唤醒后续等待者
```

### 3.3 核心时序图 2：异步 H2D 车道与 Stage 2 (`P3-Offload`) 分歧纯 State 恢复

```mermaid
sequenceDiagram
    autonumber
    participant Sched as MoriHybridScheduler
    participant Radix as HybridHiRadix
    participant Off as MoriHybridOffload (P3-Offload)
    participant Pool as HybridMoriBlockPool
    participant Worker as Async GPU/CPU Worker

    Sched->>Radix: lookup(block_hashes, limit)
    Radix-->>Sched: HybridCut(hbm=H, mixed=M, divergent=M>H)
    alt 场景 A: 标准 H2D 加载 (Full + State 均自 Host 恢复)
        Sched->>Sched: 检查 remote_parking_cap(4) + destination + runway + watermark
        alt 车道满或 H2D 空间暂紧
            Sched->>Sched: _defer_remote_hit() 非阻塞延后 (最多 64 步)
        else 满足三重安全线
            Sched->>Pool: 分配目标 GPU 块并加 dma_pins[bid] += 1
            Sched->>Worker: 请求进 WAITING_FOR_REMOTE_KVS, 下发 load_kv
        end
    else 场景 B (Stage 2): GPU Full 保留到 T, 仅缺 DRAM 稀疏 State/SWA
        Sched->>Off: 提交纯 State 补齐意图 (仅 3 Mamba 块 147 MiB 或 64 SWA 尾窗)
        Off->>Pool: 仅锁定稀疏目的块 dma_pins += 1 (Full 沿用 GPU)
        Off->>Worker: Async Load State -> ACK 到达后解锁并从 T 续跑
    end

    Note over Off,Worker: 驱逐写回路径 (Stage 2 选择性 write_back)
    Pool->>Off: Tier 0/1/2 候选回收通知 (ref_cnt==0)
    alt Full 块 或 (SWA boundary 尾窗 / 受保护 Mamba 3-块检查点)
        Off->>Pool: store_pins[src] += 1, cow_fence[src] += 1, d2h_runway += cost
        Off->>Worker: 异步 D2H write_back
        Worker-->>Sched: finished_sending ACK
        Sched->>Pool: publish(cpu_blocks, host=True)  retiring 旧别名, 解锁源块
    else 非 boundary 历史滑出 SWA 块 (~80% Gemma SWA)
        Off->>Pool: 直接跳过 write_back, 零带宽开销回收复用
    end
```

### 3.4 状态机图：Program 调度状态、Fairness Hold 与物理块 `CacheClass` 生命周期

```mermaid
stateDiagram-v2
    state "Program 与 Fairness 调度生命周期" as PState {
        [*] --> WAITING: 新到达且容量不足
        WAITING --> REASONING_ACTIVE: _admit_hybrid_ready() 满足双不等式
        ACTING_IDLE --> REASONING_ACTIVE: 热归来 can_dispatch() 与 allow_hot_bypass
        ACTING_IDLE --> WARM: 含未复用包且受公平/容量拦截
        ACTING_IDLE --> WAITING: 无复用包且受容量拦截
        WARM --> REASONING_ACTIVE: 唤醒放行并提交事务
        REASONING_ACTIVE --> ACTING_IDLE: on_request_finished / first_compute 清 hold
        WAITING --> HELD_WAIT: oldest bypasses>=8 或 hot_bypasses>=16
        HELD_WAIT --> REASONING_ACTIVE: 自然释放满足 free_threshold(hold)
        HELD_WAIT --> ACTING_IDLE: 中止 (REQUEST_FINISHED None / 取消)
    }

    state "物理块 CacheClass 与 Pin 安全周期" as BState {
        [*] --> PINNED_IN_USE: allocate_slots() (ref_cnt > 0)
        PINNED_IN_USE --> TIER0_RECLAIMABLE: 请求完成且未受 protect_bundle 保护
        PINNED_IN_USE --> TIER1_WARM: 请求完成且 Program=WARM
        PINNED_IN_USE --> TIER2_ACTING: 请求完成且在 ACTING 活跃包内
        TIER2_ACTING --> PINNED_IN_USE: 再次命中 (zero-copy 复用)
        TIER1_WARM --> TIER0_RECLAIMABLE: Program 被释放或降级
        TIER2_ACTING --> TIER0_RECLAIMABLE: Program 被释放
        TIER0_RECLAIMABLE --> PINNED_IN_USE: _PriorityFreeQueue.popleft_n() 分配新请求
        TIER1_WARM --> PINNED_IN_USE: Tier0 耗尽后 popleft_n() 淘汰
        TIER2_ACTING --> PINNED_IN_USE: Tier0/Tier1 耗尽后兜底淘汰 (绝不 OOM)
    }
```

---

## 4. “分—总” 核心子系统深度规范

### 4.1 模块 A & B：混合计量单位、双不等式峰值准入与平坦池 (`P3-Core`)

1. **统一物理槽计量与反例纠偏**：
   - 在 vLLM 0.31.0 共池下，单物理块仅归属单个 `kv_cache_group_id`。准入拒绝使用“token 总数”估算，统一使用
     `HybridKVAdmissionBudget`（[budget.py](file:///data/zx/agent-kvc/.worktrees/mori-hybrid-safe/agentinfer/agentcache/mori/engine/hybrid_kv/budget.py)）按各组实际所需物理块相加。
   - **SWA 全局瞬态包络（消灭 Gemma 5,445 幻影税）**：每个请求扣减稳态 `min(pages, cdiv(window+2, B)+1)`
     （Gemma `66` 块/组）；仍在 prefill 阶段（`rem_prompt > 0`）的瞬态窗口增量纳入 `extra`，全局跨所有运行请求累加的
     `extra` 严格封顶于 `cdiv(max_in_flight_tokens, B)`（1,025 块）。
   - **Qwen3.8 三重 Mamba 安全包络**：`AsyncScheduler` 在途最多同时持有前一步源状态、当前步就绪状态、下一提前调度步状态
     共 **`3` 个 Mamba 槽/组**（总 `3×3=9` 槽）。
   - **多分支共享稀疏槽去重 (`B1` 修复)**：`HybridMoriBlockPool` 用 `shared_sparse_refs` 追踪存在
     `resident_rows > 1` 的 SWA/Mamba 块；正常无共享时保持 $O(1)$ `len(own[g])`，存在共享时 `claimed_sparse`
     集合保证同一共享稀疏槽最多只抵扣一次需求。
2. **平坦物理池与双不等式准入**：
   - `HybridMoriBlockPool`（`agentinfer/agentcache/mori/engine/hybrid_kv/block_pool.py`）彻底替代旧版每块哈希冻结的
     `HybridOccupancy` 与全 `cpu_pool` 逐块拦截；使用 `block_id` 索引平坦列表维护 `alloc_gen`、`dma_pins`、
     `store_pins`、`cow_fence`、`cache_class`、`full_depth`、`d2h_runway`。
   - 任何待调度/待恢复转换均须同时通过：
     $$\text{native\_input\_quote}(r) + \text{aggregate}(\text{incumbents}) \le F_{\text{free}} - W - R_{\text{d2h}}$$
     $$\text{aggregate}(\text{incumbents} \cup \{\text{quote}(r)\}) \le F_{\text{free}} - W - R_{\text{d2h}}$$

### 4.2 模块 C：`aging_threshold_s=None` 下的有界公平推进机制

`agentinfer/scheduling/mori/safe/fairness.py`、`agentinfer/scheduling/mori/strategy.py` 与
`agentinfer/agentcache/mori/runtime/controller.py` 协同实现三项正交机制，通过 Astra 第 2–8 轮对抗性重放验证：

1. **冷超车配额 `K=8` 与热超车独立配额 `MAX_HOT_HOLD_BYPASSES=16`**：
   - 普通冷请求超越队列最老可行等待者时累加油门 `waiter.bypasses`（达到 `K=8` 即触发 `_holding = oldest`）；
   - Verified HBM hit 热归来**不消耗 `waiter.bypasses`**，仅累加独立字段 `waiter.hot_bypasses`（未成 hold 前上限
     16）与 `hot_hold_bypasses`（已成 hold 但 hold 暂时装不下时最多再放行剩余热配额至总 16 次）；
   - 一旦持有人已适配可用容量，不再允许任何热超车，保证绝对有限进展。
2. **全链路特殊/异常分支闭环**：
   - 原生批量启动记账在 [`_guard_allocation`](file:///data/zx/agent-kvc/.worktrees/mori-hybrid-safe/agentinfer/agentcache/mori/engine/hybrid.py#L1483-L1490)
     分配提交点逐请求触发，杜绝同一批内突破 `K=8` 且避免 FIFO 启动误记；
   - 未打标签原生请求通过轻量 `PlainWaiter` 接入，tagged-only 场景 `has_plain_waiters == False`；
   - 结构化输出（`WAITING_FOR_STRUCTURED_OUTPUT_GRAMMAR`）在语法未来对象未就绪或编译报错前不可持 hold，且在编译就绪转入
     `WAITING` 同一步即经过 `hybrid_can_start`；
   - 非分块模式（`enable_chunked_prefill=False`）支持单个请求适配但叠加持有人量子略超池容量（如 `78 + 6 > 78`）时放行
     `mori_hybrid_hold_peer` 串行排队，且 `schedule()` 入口做 `(holding, waiting, warm, free)` 键去重唤醒防空转；
   - 中途通过无 usage HTTP 终止（`REQUEST_FINISHED(None)`）自动调用 `fairness.end_attempt()` 释放残余 hold。

### 4.3 模块 D & E：`HybridHiRadix`、稀疏尾块软保护 Bug (`P3-Core Hotfix`) 与 Priority-0

1. **请求粒度 $O(L)$ `HybridHiRadix`**（[hiradix.py](file:///data/zx/agent-kvc/.worktrees/mori-hybrid-safe/agentinfer/agentcache/mori/engine/hybrid_kv/hiradix.py)）：
   - 保持每节点 1 页 + `boundary` 逻辑边压缩 + 按组副本集 `device_groups[g] / host_groups[g]`。
   - 缓存 `node.full_ok`（消除了 P2 Cell B 的 21.99s `step_with_batch_queue` 阻塞）、`admission_rank`
     彻底只读、移除高频逐步重扫，EngineCore 微基准达到 **`schedule()` 中位 `0.898 ms`**、
     **`update_from_output()` 中位 `0.192 ms`**。
2. **`P3-Core Hotfix`（针对 `05` 三单元 HBM 命中塌方 95%–100% 的修复设计）**：
   - **根因**：`protect_bundle(owner, pool, ...)` 调用处
     （[hybrid.py:949-951](file:///data/zx/agent-kvc/.worktrees/mori-hybrid-safe/agentinfer/agentcache/mori/engine/hybrid.py#L949-L951)）仅传入了
     `self._full_groups`，且 [block_pool.py:292-295](file:///data/zx/agent-kvc/.worktrees/mori-hybrid-safe/agentinfer/agentcache/mori/engine/hybrid_kv/block_pool.py#L292-L295)
     对所有 `is_sparse(bid)` 在非 `WARM` 时一律降级为 **`Tier 0 (CacheClass.RECLAIMABLE)`**。由于
     `_EvictionTier.pop()` 先弹出 `Tier 0.raw` 最旧块，Gemma 尾部 `64×5=320` SWA 块与 Qwen 尾部 `3` Mamba
     状态块只要有任意 1 块被冷到达复用，整条前缀在 HBM 就瞬间断裂，被迫退化为 DRAM H2D 加载。
   - **修复设计（不加回任何硬 `ref_cnt += 1` pin）**：
     - 保留 `ref_cnt == 0`，在 `_connector_finished` 完成时，根据请求最后 `groups` 提取其末端有效稀疏状态（SWA
       组取末端 `<= 64` 块、`Mamba` 组取末端已物化检查点 `<= 3` 块），通过
       `protect_bundle(..., state_candidates=...)` 将其纳入与 `ACTING` 匹配的软保护层级 **`Tier 2`
       (`CacheClass.ACTING_STATE` 或同行 FIFO)**；
     - 为防止活跃解码请求膨胀时尾包占死可用块，仍全部留在 `_PriorityFreeQueue` `Tier 2` 中：当无外部冷压时
       100% 躲开 `Tier 0` / `Tier 1` 淘汰；当内存紧缺时仍可被零抢占顺序回收（同时保持与 P3-Core Budget 中的
       SWA/Mamba 口径严格一致）。

### 4.4 模块 F：Stage 2 (`P3-Offload`) 选择性写回与分歧纯 State 恢复

1. **选择性边界异步 `write_back`（消灭 Gemma 80% 冗余 DRAM 流量）**：
   - Full KV 块在驱逐前正常异步 `write_back`；
   - SWA 组**仅写回“请求叶子及 `boundary=True` 分叉断点往前 `W=64` 块”**，直接丢弃占比 ~80% 的历史滑出中间窗口（省带宽并防小 Host DRAM 被写穿）；
   - Mamba 组仅在确认 `cow_fence` 与 last-writer 安全后异步落盘不可变对齐边界检查点（3 块/点）。
2. **分歧“GPU Full + DRAM State”单边恢复（消灭 Qwen 6.8 TiB 重载）**：
   - 当 `HybridHiRadix.lookup()` 命中长 `full_hbm` 到 $T$、但 $T$ 处 SWA 尾窗或 3 块 Mamba 状态已被逐出到 Host DRAM
     时，允许 `MoriHybridOffloadScheduler` 直接提交**仅读取缺失稀疏状态组 + 对齐恢复边界 $T$** 的传输任务
     （仅需 147 MiB vs 全段数 GB 重载）。

---

## 5. 全量 AgentBench (`AgentX`) 实验结果与分析

### 5.1 三单元端到端 AgentBench 核心指标全表

> 所有 `01 / 02 / 04 / 05` 及 Cell B Vanilla / PT 均直接取自
> `/data/zx/agent-kvc/results/mori-hybrid-safe-20261207/` 下的 `summary.json`、`events.jsonl`、`physical.tsv`
> 与 `engine.log`（`Gemma3` 每轮固定 `1,402` 请求 / `40` Program / 输入 `103.50M` token / 输出 `583.6k` token；
> `Qwen3.8` 每轮固定 `2,151` 请求 / `64` Program / 输入 `158.97M` token / 输出 `922.3k` token；全部 `0` 请求错误）。

| 负载单元 | 对照臂 (`Attempt`) | Makespan (s) | Mean / P50 / P95 JCT (s) | TTFT P50 / P95 / P99 / Max (s) | E2E Req P50 / P95 (s) | TPOT P50 / P95 (ms) | Out / In TPS (req/min) | Preempt |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Gemma3 Cell A** | Vanilla (历史) | `2,886.75` | `1,100.16` / — / — | `0.45 / 7.83 / 24.22 / 51.60` | — | — | — | — |
| (`106,674` 槽) | PT (历史) | `2,917.22` | `1,134.89` / — / — | `0.48 / 9.12 / 24.01 / 50.98` | — | — | — | — |
| | P0 (`df65463`, `01`) | **`2,864.25`** | **`1,081.08`** / `1,103.74` / `1,750.24` | **`0.40`** / `27.97 / 144.20 / 571.32` | **`10.42 / 61.81`** | **`26.8 / 71.2`** | **`203.8` / `36,135`** (`29.37`) | **`0`** |
| | P1 (`72f55a8`, `02`, aging=60) | `3,166.94` | `1,231.84` / `1,224.06` / `2,097.76` | `2.72 / 39.23 / 61.53 / 69.61` | `16.74 / 72.04` | `34.9 / 94.0` | `184.3 / 32,681` (`26.56`) | **`0`** |
| | P2 (`e0e9a8c`, `04`) | `4,621.86` | `1,922.84` / `1,865.75` / `3,215.38` | `5.56 / 149.57 / 257.81 / 437.02` | `23.80 / 181.20` | `59.3 / 141.5` | `126.3 / 22,393` (`18.20`) | **`0`** |
| | **`P3-Core` (`299368c`, `05`)** | `2,966.06` | `1,138.70` / `1,242.47` / **`1,744.47`** | `0.91` / **`7.22 / 21.93 / 50.67`** | `13.74 / 65.33` | `46.6 / 151.4` | `196.8 / 34,894` (`28.36`) | **`0`** |
| **Gemma3 Cell B** | **Vanilla (`01`)** | **`3,038.60`** | **`1,191.28` / `1,181.09` / `1,886.64`** | `8.44` / **`22.63 / 31.10 / 55.33`** | `19.31` / **`58.30`** | `32.4 / 90.0` | **`192.1 / 34,061`** (`27.68`) | `15` |
| (`49,151` 槽) | **PT (`01`)** | `3,114.32` | `1,238.78` / `1,230.54` / `2,361.85` | `0.56 / 60.01 / 305.78 / 315.45` | `9.59 / 93.15` | `23.8 / 73.1` | `187.4 / 33,233` (`27.01`) | `1` |
| | P0 (`df65463`, `01`) | `3,415.42` | `1,413.19` / `1,216.93` / `3,028.85` | **`0.37`** / `95.34 / 490.34 / 1,913.89` | **`6.20`** / `115.66` | **`15.6 / 34.4`** | `170.9 / 30,303` (`24.63`) | **`0`** |
| | P1 (`72f55a8`, `02`, aging=60) | `4,045.88` | `1,646.42` / `1,590.55` / `2,818.94` | `23.01 / 71.06 / 80.28 / 92.40` | `29.63 / 86.29` | `17.6 / 48.3` | `144.2 / 25,581` (`20.79`) | **`0`** |
| | P2 (`e0e9a8c`, `04`) | `5,949.74` | `2,587.77` / `2,036.00` / `5,448.41` | `6.66 / 458.16 / 692.98 / 752.11` | `15.97 / 459.44` | `25.3 / 69.0` | `98.1 / 17,396` (`14.14`) | **`0`** |
| | **`P3-Core` (`299368c`, `05`)** | `3,809.49` | `1,530.60` / `1,573.60` / `2,265.64` | `7.02 / 62.70 / 94.28 / 132.66` | `23.36 / 92.63` | `47.3 / 105.3` | `153.2 / 27,169` (`22.08`) | **`0`** |
| **Qwen3.8 64/32** | Vanilla (hist `vllm-03`) | `12,535.68` | `5,583.20` / — / — | `93.07 / 163.01 / 178.50 / 196.30` | — | — | — | `55` |
| (`1,483` 槽) | PT (hist `pt-04`) | `6,845.13` | `2,762.88` / — / — | `1.99 / 313.69 / 328.02 / 344.53` | — | — | — | `23` |
| | SGLang MORI (`candidate-05`) | `7,534.7` | `3,040.6` / — / — | `6.48 / — / 948.57 / —` | — | — | — | `259` |
| | P0 (`df65463`, `01`) | `7,643.98` | `3,200.50` / `2,913.72` / `6,836.73` | **`1.46` / `106.07`** / `1,454.93 / 4,912.84` | **`32.73 / 217.40`** | `83.6 / 246.8` | `120.7 / 20,797` (`16.88`) | **`0`** |
| | **P2 (`e0e9a8c`, `04`)** | **`6,306.90`** | **`2,495.19` / `2,400.86` / `4,328.66`** | `10.41 / 224.77 / 299.23` / **`343.24`** | `33.90 / 259.37` | **`69.6 / 155.8`** | **`146.2 / 25,207`** (`20.46`) | **`0`** |
| | **`P3-Core` (`299368c`, `05`)** | `6,568.14` | `2,621.85` / `2,502.17` / `4,648.79` | `10.88 / 208.11 / 326.11 / 416.51` | `38.02 / 261.08` | `80.9 / 161.0` | `140.4 / 24,204` (`19.65`) | **`0`** |

### 5.2 AgentBench 缓存命中、H2D 加载与 GPU 物理利用率归因表

| 负载单元 / 对照臂 | Client 总命中率 (`cached / in`) | HBM 本地命中 (率) | Host DRAM 外部命中 (率) | 未缓存冷计算 (M) | H2D 加载块数 | GPU SM 均值 (`0% SM` 率) | KV 均值 / 峰值 / `>85%` 率 | Running 均值 / 峰值 | Peak VRAM (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Cell A P0-01` | **82.0%** (`84.88M`) | **81.73M (79.0%)** | `3.16M (3.0%)` | `18.62M` | `214,158` | `87.0%` (`10.9%`) | `32.6% / 55.6% / 0.0%` | `6.94 / 13` | `133,279` |
| `Cell A P1-02 (aging)` | `74.8%` (`77.43M`) | `59.58M (57.6%)` | `17.85M (17.2%)` | `26.07M` | `1,187,703` | `88.0%` (`10.1%`) | `35.8% / 55.3% / 0.0%` | `7.52 / 13` | `133,277` |
| `Cell A P2-04` | `79.4%` (`82.17M`) | `77.61M (75.0%)` | `4.56M (4.4%)` | `21.33M` | `306,091` | `58.8%` (`32.8%`) | `54.4% / 75.9% / 0.0%` | `7.19 / 13` | `133,275` |
| **`Cell A P3-Core-05`** | `80.7%` (`83.52M`) | **`3.88M (3.7%)`** | **`79.64M (76.9%)`** | `19.98M` | **`5,324,699`** | `74.4%` (`20.4%`) | `46.9% / 93.2% / 2.4%` | **`9.92 / 20`** | `133,279` |
| `Cell B Vanilla-01` | `77.6%` (`80.35M`) | `11.91M (11.5%)` | `68.44M (66.1%)` | `23.15M` | `4,607,136` | **89.7%** (`8.1%`) | `73.2% / 99.4% / 54.3%` | `7.07 / 12` | `75,615` |
| `Cell B PT-01` | `79.7%` (`82.51M`) | `26.63M (25.7%)` | `55.88M (54.0%)` | `20.99M` | `3,734,411` | `88.7%` (`9.4%`) | `60.8% / 98.6% / 16.8%` | `5.91 / 13` | `75,845` |
| `Cell B P0-01` | **84.2%** (`87.12M`) | **70.02M (67.7%)** | `17.10M (16.5%)` | `16.38M` | `1,142,513` | `86.8%` (`11.0%`) | `35.0% / 63.8% / 0.0%` | `3.34 / 7` | `75,611` |
| `Cell B P1-02 (aging)` | `70.4%` (`72.89M`) | `19.88M (19.2%)` | `53.01M (51.2%)` | `30.61M` | `3,544,602` | `86.9%` (`11.3%`) | `41.4% / 63.5% / 0.0%` | `3.87 / 7` | `75,615` |
| `Cell B P2-04` | `81.6%` (`84.44M`) | `65.28M (63.1%)` | `19.16M (18.5%)` | `19.06M` | `1,278,877` | `57.9%` (`33.1%`) | `62.8% / 91.2% / 0.9%` | `2.66 / 6` | `75,615` |
| **`Cell B P3-Core-05`** | `77.4%` (`80.11M`) | **`1.72M (1.7%)`** | **`78.39M (75.7%)`** | `23.39M` | **`5,231,902`** | `73.8%` (`16.5%`) | `75.2% / 96.9% / 54.3%` | **`7.29 / 13`** | `75,609` |
| `Qwen3.8 P0-01` | `74.0%` (`117.58M`) | `24.94M (15.7%)` | `92.64M (58.3%)` | `41.39M` | `121,865` | **95.0%** (`4.6%`) | `74.5% / 96.1% / 35.0%` | `11.41 / 19` | `129,365` |
| **`Qwen3.8 P2-04`** | **82.4%** (`131.04M`) | **`25.10M (15.8%)`** | `105.94M (66.6%)` | **`27.93M`** | `139,355` | `94.8%` (`4.5%`) | `80.2% / 95.2% / 72.0%` | `10.82 / 19` | `129,365` |
| **`Qwen3.8 P3-Core-05`** | `81.1%` (`128.98M`) | **`2.40M (1.5%)`** | **`126.57M (79.6%)`** | `30.00M` | **`166,414`** | `93.2%` (`4.2%`) | `76.2% / 94.1% / 66.2%` | **`11.63 / 19`** | `129,365` |

### 5.3 核心实验诊断与“>30% 目标”差距深度解析

1. **三单元同步证实的直接缺陷（Sparse Tail-Bundle Eviction Bug）**：
   - 在完全相同的 `P3-Core (299368c)` 上，**全部三个单元的 HBM 命中率一致性暴跌**：
     - Gemma Cell A：`79.0% (81.73M) → 3.7% (3.88M)`（H2D 负载 `0.21M → 5.32M` 块）；
     - Gemma Cell B：`67.7% (70.02M) → 1.7% (1.72M)`（H2D 负载 `1.14M → 5.23M` 块）；
     - Qwen3.8 64/32：`15.8% (25.10M) → 1.5% (2.40M)`（H2D 负载 `139,355 → 166,414` 块，多搬 **1.32 TiB**，导致
       `TPOT P50` 从 `69.6ms` 升至 `80.9ms`，Makespan 较 P2 慢 `+261.24s`）。
   - 同时 `P3-Core` 正向效果也已实证：Qwen3.8 并发升至 **`11.63`**（P2 `10.82`）、Gemma Cell B 并发 **`7.29`**
     （P2 `2.66`）、`KV>85%` 占 **`54.3%`**（P2 `0.9%`），证明消除 `protect_bundle` 硬 pin 与 `5,445`
     幻影税方向正确，唯一缺口是未软保护稀疏尾块。
2. **关于 Gemma 3 Cell B 对标“>30% 优化 Vanilla & PT”的物理边界**：
   - 在 `HOST_BYTES = 111.25 GB`（`~111K` 槽）下，40 条 Gemma 会话全部放进 Host DRAM，因此即便是 Cell B Vanilla
     也享有 **`77.6%`** 总命中率（`89.7%` SM、`3,038.60s`）。而 HBM 命中高达 `81.73M` 的 Cell A P0 单卡纯计算都耗时
     `2,864.25s`。要在物理上低于 `3,038.60s` 的 30%（即 **`< 2,127s`**）**违背当前单卡计算吞吐下界**。
   - **真实收益窗口分层为**：
     - 在现有 `111 GB` DRAM Gemma Cell B 上：修复稀疏尾块软保护并合入 `P3-Offload` 节省 SWA 写回带宽后，目标冲刺
       **`2,550s–2,750s`**（超越 Vanilla & PT **10%–16%** 且 `0` 抢占）；
     - 能稳定打出 **30%–50%+** 代差的两个主战场是：**Qwen3.8 (`64/32`)**（`P2` 已超 Vanilla **49.7%**，叠加
       `P3-Offload` 147 MiB 纯 Mamba 状态补齐后继续压榨 PT `6,845.13s`）与 **Host DRAM 受限（如 32–48 GiB）的
       Gemma 3**（Vanilla/PT 因盲写回 80% 历史 SWA 打穿 DRAM，MORI 保持高命中）。

### 5.4 CPU 门禁与 GPU `05` 探针验证汇总

- **CPU 全量门禁 (`299368c`)**：`pytest tests/agentcache/mori/ tests/agentcache/core/test_mori_program_scheduling.py`
  `tests/scheduling/ -q -m cpu` 通过 **`683 passed in 101.54s`**（`schedule` 中位 `0.898 ms`，`update_from_output` 中位
  `0.192 ms`），`pre-commit run --all-files` 退出 `0`，Dense `acf04ca7` diff 退出 `0`，Astra 第 8 轮 **GO**。
- **GPU Parity 探针 (`attempt 05`)**：`probe_gemma3_restore.py 05`（GPU 6：`cold_parity=true, hbm_parity=true,`
  `restored_parity=true, loaded_blocks=398.0, external_hits=1248.0`）与 `probe_qwen38_branches.py 05`（GPU 7：两分支均
  `12,544` 共同边界 `external_restore_observed=true, identical_continuation=true`）均 100% 通过。

---

## 6. 下一步协同推进路线（普通 Codex 速度 + Codex 执行实验）

1. **协作与算力规范**：后续调用 Codex **严格使用默认普通速度（禁用 `fast`）**，所有编码、回归验证与 GPU 实验启动/盯盘
   均交由 Codex 执行；方案级改动仍须经 `Codex Sol` + `Codex Astra` + 架构评审子代理（`pro`）三方收敛，严格遵守
   `23:00–05:00 CST` 禁用 `0–3` 号卡规定。
2. **第一阶段修补（`P3-Core Hotfix`）**：修改 `hybrid.py` `_connector_finished` 与 `block_pool.py` `protect_bundle`，把
   `ACTING` Program 尾窗 SWA (`<=64×5`) 与最新 Mamba 检查点 (`<=3×3`) 纳入软保护（不恢复 `ref_cnt += 1`），拉回三单元
   HBM 命中并压平 H2D 尖峰。
3. **第二阶段演进（`Stage 2 P3-Offload`）**：落地 `hybrid_kv/offload.py`，上线 **Gemma SWA `boundary` 选择性异步写回**
   与 **Qwen3.8 GPU-Full / DRAM-State 单边状态补齐恢复**，并在 Qwen3.8 64/32、Gemma 3 Cell B（及确认后的 DRAM
   受限对比配置）完成配对基准验证。
