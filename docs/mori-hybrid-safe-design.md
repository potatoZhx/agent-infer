# MORI Safe 混合注意力适配：完整系统设计与架构审计规范（`v4.1`）

- **Version**: `v4.1`（Direct `(node, group)` Block-Level Retrieval + `v4.2` FlashStates Ablation Roadmap）
- **Date**: `2026-12-09`
- **Base Dense Commit**: `acf04ca7f3e060cf558c74ff23227b026c4c1593`
- **Worktree**: [`mori-hybrid-safe`](file:///data/zx/agent-kvc/.worktrees/mori-hybrid-safe) · `local/mori-hybrid-safe`
- **Target Runtime**: `vLLM 0.31.0`（`/data/zx-envs/agentinfer-vllm-0.31.0`）
- **Benchmark Suite**: AgentX (`agentbench`) — Gemma 3 12B IT Cell A/B (`40/20`) 与 Qwen3.8-27B (`64/32`)

---

## 0. 版本管理、演进账本与评审关切对照

### 0.1 架构评审要点核查结论摘要

1. **三层继承与 `KVCacheManager ↔ Tree ↔ OffloadController ↔ Connector` 所有权与 Dense `acf04ca7` 完全同构**：
   - 继承链同为 `vLLM Scheduler/AsyncScheduler` $\to$ 引擎层（`Mori*` vs `HybridMori*`）
     $\to$ 控制面 Bridge（`MoriSync/AsyncSchedulerBridge` vs `MoriHybridSync/AsyncSchedulerBridge`）。
   - 所有权连线同构：`KVCacheManager` 持有唯一 `Tree`；`Tree.with_controller` 构造 `HiCacheController`（管 Host 池）；
     `Connector` 跳过原生调度器并由 `bind_hiradix()` 将 `HiCacheController` 注入 `Connector.scheduler_manager`。
2. **`v4.1` 直接 `(node, group)` 常规块级取回替代 `v4.0` 合成预取**：
   - `v4.0` 使用 `mori-prefetch-*` 返回 `(None, False)` 异步预取会导致 `external_prefix_cache_hits_total == 0`
     （违反 `probe_gemma3_restore.py` 外部命中门禁）并增加合成请求生命周期开销。
   - `v4.1` 让 `HybridHiRadix.lookup_executable()` 生成按 `(node, group_id)` 定界的 `HybridRestorePlan`，
     经 `get_num_new_matched_tokens()` 返回 `(plan.target_tokens - num_computed_tokens, True)` 走标准
     `WAITING_FOR_REMOTE_KVS` 常规取回路线；既原生计数 `external_prefix_cache_hits_total`，又在
     `HybridMoriKVCacheManager` 零拷贝复用 GPU `plan.gpu_deps`，仅分配并搬运缺失 `(node, group)` Host 块。
3. **`device_full_children / host_full_children`、`HybridCheckpoint` 与 SGLang URC 异同**：
   - `device_full_children` / `host_full_children` 本质是用 $O(1)$ 整数计数替代每次向上判断叶子的 $O(\deg)$ 遍历，
     并在两层树各自独立维护 Full 前缀“无空洞”约束，从而允许 GPU 与 Host 之间发生选择性 D2H 与分歧恢复。
   - `HybridCheckpoint` 以 Program 分支叶为中心管理最小活跃稀疏槽 `sparse_deps`，配合 Acquire-before-Release
     把滑出旧尾态 0 D2H 降入 Zone 0；整体吸收 SGLang URC 单拓扑多组掩码、联合切面与 tombstone 思想。

### 0.2 版本变更历史 (Append-Only Changelog)

| Version | Date | Commit / Ref | 变更摘要与关键结论 |
| --- | --- | --- | --- |
| `v0.1` | 2026-12-07 | `df654630` (P0) | 验证 Gemma 3 与 Qwen3.8 恢复 parity 与 0 抢占；暴露 SWA `5,445` 幻影税、`remote_parking_cap=1`、无界 SJF 尾延迟及 `HiRadix` 缺席问题。 |
| `v0.2` | 2026-12-08 | `72f55a8c` (P1) | 验证 `aging_threshold_s=60.0` + `20s/40s` 冷插队会导致热 HBM 命中塌方与整体退化，确立 **`aging_threshold_s=None`** 硬约束。 |
| `v1.0` | 2026-12-08 | `968cf303` (Design) | 废除 Prefill/Decode 拆分，确立双不等式物理峰值、`HybridOccupancy`、`HybridHiRadix` 与有界超车路线。 |
| `v1.1` | 2026-12-09 | `4e6d7dc` (P2 CPU) | 完成 P2 真相账本与 `HybridAdmissionQueue`，全量 CPU pytest `2,442 passed`。 |
| `v1.2` | 2026-12-09 | `e0e9a8c` (P2 GPU `04`) | 修复 Gemma `HybridHiRadix` O(L²) 自旋；Qwen3.8 `04` Makespan `6,306.90s`（胜 PT 8.5%、胜 Vanilla 49.7%）；Gemma 暴露 31% CPU 停顿与硬 pin 问题。 |
| `v2.0` | 2026-12-09 | `2bd031b` (P3 Spec) | 收敛两阶段 P3 路线：`Stage 1 P3-Core` → `Stage 2 P3-Offload`。 |
| `v2.1` | 2026-12-09 | `299368c` (`P3-Core`) | 落地 `P3-Core`（`683 passed`，`05` 探针 100% parity）；Gemma Cell B 缩短 36%，但因未软保护稀疏尾块导致三单元 HBM 命中塌方。 |
| `v3.0` | 2026-12-09 | `mori_hybrid_safe_system_design_v3_0` | 梳理 `v2.1` 引擎与 `05` AgentBench 结果，识别出过早引入公平性、Coordinator 双重查询及 BlockPool/Occupancy 分裂。 |
| `v4.0` | 2026-12-09 | `v4.0` Pivot | 删除 `fairness.py` 与 `occupancy.py`；回归 Dense `acf04ca7` 三层继承与忠实调度；`HybridHiRadix` 升为唯一权威；优化 `schedule()` CPU 热点至 `< 1.5 ms`。 |
| **`v4.1`** | **2026-12-09** | **Current Worktree (`local/mori-hybrid-safe`)** | **废除 `mori-prefetch-*` 合成预取，落地按 `(node, group)` 常规路径直接取回**：1) `HybridMoriHiCacheController` 返回 `(plan.target_tokens - num_computed_tokens, True)` 走 `WAITING_FOR_REMOTE_KVS` 保留原生 `external_prefix_cache_hits_total`；2) `HybridMoriKVCacheManager` 协调器钩子零拷贝复用 `plan.gpu_deps` 仅分配并搬运 `plan.missing_copies`；3) `update_connector_output` 直接发布落地块并同步释放 `dma_pins(-1)`；4) 写明 `v4.2` FlashStates 原子 Checkpoint 驱逐消融路线。 |
| **`v5.0`** | **2026-12-10** | **`eb49937` 复盘 + 已定稿方案** | **已对齐确认：回归统一 Dense MORI (`acf04ca7`) 底座 + 最小 Hybrid 适配增量（Cell B `08` 先行）**：1) 取消 Dense 5 文件 `0-diff` 限制，统一 `engine/`（Dense 回归全绿兜底）；2) L3 采用**方案 L3-1**（纯逻辑物理槽账本 + Gemma SWA 稳态 `330` + 全局共享在途 prefill 瞬态包络 `5,120`）；3) 先跑 Stage 1 纯净基线（Option A + 最小尾态保护，Gemma 探针 + Cell B `attempt 08`），过关后再做 Stage 2 消融与 Qwen AgentX。 |

---

## 1. 架构对齐审计与完整目录结构 (vs Dense `acf04ca7`)

### 1.1 三层继承体系严格对照

| 层次 | Dense `acf04ca7` 实现 | Hybrid `v4.1` 实现 | 职责边界 |
| --- | --- | --- | --- |
| **L1：vLLM 原生底座** | `Scheduler` / `AsyncScheduler` | `Scheduler` / `AsyncScheduler` | 提供 `waiting` / `running` 队列、步预算与异步占位输出 |
| **L2：引擎与 KV 协同层** | `MoriScheduler` / `MoriAsyncScheduler` ([`engine/scheduler.py`](file:///data/zx/agent-kvc/.worktrees/mori-hybrid-safe/agentinfer/agentcache/mori/engine/scheduler.py)) | `_HybridMoriSchedulerMixin` + `HybridMoriScheduler` / `HybridMoriAsyncScheduler` ([`engine/hybrid_scheduler.py`](file:///data/zx/agent-kvc/.worktrees/mori-hybrid-safe/agentinfer/agentcache/mori/engine/hybrid_scheduler.py)) | 校验配置布局、注入定制 Manager/Pool、绑定唯一树、LPM 排序、物理分配防护、触发确认发布 |
| **L3：MORI 控制面准入桥** | `_MoriProgramAdmissionMixin` -> `MoriSyncSchedulerBridge` / `MoriAsyncSchedulerBridge` ([`runtime/bridge.py`](file:///data/zx/agent-kvc/.worktrees/mori-hybrid-safe/agentinfer/agentcache/mori/runtime/bridge.py)) | `_MoriHybridProgramAdmissionMixin` -> `MoriHybridSyncSchedulerBridge` / `MoriHybridAsyncSchedulerBridge` ([`runtime/bridge.py`](file:///data/zx/agent-kvc/.worktrees/mori-hybrid-safe/agentinfer/agentcache/mori/runtime/bridge.py)) | 挂接 `MoriProgramAdmissionController` 拦截 `add_request` / `finish_requests`；按需懒加载 Hybrid L2 |

### 1.2 初始化所有权与接线步序（与 Dense 100% 一致）

1. `HybridMoriCPUOffloadConnector.__init__`
   ([`hybrid_connector.py`](../agentinfer/agentcache/mori/engine/hybrid_connector.py#L23-L47))
   跳过 `SimpleCPUOffloadConnector.__init__`，令 `scheduler_manager = None`。
2. `HybridMoriScheduler.__init__`
   ([`hybrid_scheduler.py`](../agentinfer/agentcache/mori/engine/hybrid_scheduler.py#L121-L145))
   通过 `_hybrid_gpu_constructors` 实例化 GPU 端 `HybridMoriKVCacheManager` 与 `HybridMoriBlockPool`。
3. `HybridMoriKVCacheManager.bind_hiradix`
   ([`hybrid_kv/kv_cache_manager.py`](../agentinfer/agentcache/mori/engine/hybrid_kv/kv_cache_manager.py#L48-L75))
   调用 `HybridHiRadix.with_controller()`，**由 `KVCacheManager` 持有 `self.hiradix`**；`with_controller()`
   创建 Host 端 `HybridMoriBlockPool` 与 `HybridMoriHiCacheController` 并完成双向绑定
   (`tree.cache_controller` ↔ `controller._tree`)。
4. `bind_hiradix()` 将 GPU Pool 和 Host Pool 的索引均以 `authoritative=True` 绑定至 `tree.device` / `tree.host`，
   安装 `_native_capacity_check`、`_native_alloc_computed` 与 `_native_coordinator_cache_blocks`，并执行
   `connector.bind_controller(controller)` 把 `controller` 回注进 `connector.scheduler_manager`。

### 1.3 与 Dense `acf04ca7` 的 3 处有意差异与取舍

| 对比维度 | Dense `acf04ca7` | Hybrid `v4.1` | 工程理由 |
| --- | --- | --- | --- |
| **L2 `schedule()` 执行内核** | 重写为单组 `ScheduleBatch`（强限定 `len(kv_cache_groups)==1`） | 保留原生 `Scheduler.schedule()` + `HybridKVCacheCoordinator` 推进物理块表与 CoW，外围施加 LPM、峰值预算与确认发布 | 避开重构 SWA 滑窗删除与 Mamba `align` 分块对齐的高风险，杜绝类似 vLLM `#43559` 的多组不同步缺陷，保持 Dense 0-diff |
| **H2D 取回路径** | `mori_batch_loads=True` 同 step 同步批量拉取为主 + `offload.prefetch()` 兜底 | 基于 `HybridRestorePlan(node, group)` 走 vLLM 原生 `WAITING_FOR_REMOTE_KVS` 常规取回路径 | 零拷贝复用 GPU 已驻留 `gpu_deps` 并仅分配搬运 `missing_copies`，同时原生记录 `external_prefix_cache_hits_total`，无合成请求 Key 税 |
| **节点与检查点扩展** | 单组 `device`/`host` + `device_children` | 多组位掩码、`device_full_children`/`host_full_children`、`HybridCheckpoint` + Zone 0 降格 | 在不加回硬 `ref_cnt` 的前提下同时保住最新活跃状态与消除 80% 废旧 SWA 写回流量 |

### 1.4 完整工程目录结构 (`v4.1`)

```text
/data/zx/agent-kvc/.worktrees/mori-hybrid-safe/
├── agentinfer/
│   ├── scheduling/mori/
│   │   ├── config.py, ledger.py, strategy.py     # [M] 忠实 Dense 控制面; 完成即时 _displace_idle + _admit_parked
│   │   └── safe/{relief.py,reservations.py}      # [M/KEEP] 已删除 fairness.py
│   └── agentcache/mori/
│       ├── serving/profile.py                    # [M] hybrid_p0=True -> hybrid_connector
│       ├── runtime/{bridge,controller,program_cache}.py  # [M] 回归 acf04ca7 控制桥 + HybridHiRadixProgramCache
│       └── engine/
│           ├── {scheduler,schedule_batch,connector,vllm_compat}.py, kv/  # [LOCKED] 0-diff vs acf04ca7
│           ├── hybrid.py, hybrid_connector.py, hybrid_scheduler.py       # [M/NEW] 薄壳、Connector 与 L2 调度器
│           └── hybrid_kv/{block_pool,hiradix,budget,kv_cache_manager,offload}.py  # [M/NEW] 已删除 occupancy.py
├── tests/agentcache/mori/{test_hybrid_v4.py,test_hybrid_p0.py}           # [NEW/M] 已删除 test_hybrid_p{2,3}.py
└── docs/mori-hybrid-safe-design.md                                       # [M] v4.1 权威设计账本
```

---

## 2. 完整系统 UML 设计图

### 2.1 全组件 UML 类图

```mermaid
classDiagram
    direction TB

    namespace vLLMNative {
        class AsyncScheduler {
            +waiting: FCFSRequestQueue
            +running: list~Request~
            +kv_cache_manager: KVCacheManager
            +schedule() SchedulerOutput
            +update_from_output()
        }
        class KVCacheManager {
            +block_pool: BlockPool
            +coordinator: HybridKVCacheCoordinator
            +get_computed_blocks(req)
            +allocate_slots(req, n)
        }
        class SimpleCPUOffloadScheduler {
            +cpu_block_pool: BlockPool
            +get_num_new_matched_tokens()
            +prepare_store_specs()
            +update_connector_output()
        }
        class SimpleCPUOffloadConnector {
            +scheduler_manager
            +worker_handler: SimpleCPUOffloadWorker
        }
    }

    namespace EnginePlane_L2 {
        class _HybridMoriSchedulerMixin {
            +kv_layout: MoriHybridKVLayout
            +hybrid_budget: HybridKVAdmissionBudget
            +schedule() SchedulerOutput
            +update_from_output()
            -_order_waiting()
            -_waiting_fits_lifetime() bool
            -_guard_allocate_slots()
        }
        class HybridMoriAsyncScheduler {
            +tree_cache: HybridHiRadix
            +hybrid_offload: HybridMoriHiCacheController
        }
        class HybridMoriKVCacheManager {
            +hiradix: HybridHiRadix
            -_staged_publish: dict
            -_active_restore: tuple
            -_lookup_cache: dict
            +bind_hiradix()
            +lookup_cached(req) HybridLookupResult
            +get_computed_blocks(req)
            +allocate_slots(req, n)
            +confirm_hiradix(req, tokens, stamp)
        }
        class HybridMoriBlockPool {
            +alloc_gen: list~int~
            +dma_pins: list~int~
            +group_id: list~int~
            +prefix_epoch: int
            +get_new_blocks(n)
            +move_block_hashes(src, dst)
            +pin_dma(ids, delta)
        }
        class HybridHiRadix {
            +placement: MoriProgramRegistry
            +cache_controller: HybridMoriHiCacheController
            +pages: dict~bytes, HybridRadixNode~
            +device: _HybridTierIndex
            +host: _HybridTierIndex
            +active_checkpoints: dict
            +lookup_executable(req, include_blocks) HybridLookupResult
            +stamp_checkpoint(prog, hashes, cut)
            +stage_evictions(count, protected)
        }
        class _HybridTierIndex {
            +host: bool
            +unused: OrderedDict
            +reclaimable_sparse: OrderedDict
            +protected_sparse: dict
            +full_leaves: set~HybridRadixNode~
            +allocation_ids(n) list~int~
            +visit_eviction_victims()
        }
        class HybridKVAdmissionBudget {
            +layout: MoriHybridKVLayout
            +max_in_flight_tokens: int
            +continuation(req, cache) Continuation
            +combine(quotes) Continuation
            +blocks(quote) int
        }
        class HybridMoriHiCacheController {
            +_tree: HybridHiRadix
            +_gpu_block_pool: HybridMoriBlockPool
            +_pending_restore: dict
            +_active_restore_pairs: dict
            +get_num_new_matched_tokens()
            +update_state_after_alloc()
            +update_connector_output()
            +_cleanup_load_request()
            +_queue_idle_checkpoint_stores()
        }
        class HybridMoriCPUOffloadConnector {
            +scheduler_manager: HybridMoriHiCacheController
            +bind_controller(controller)
            +has_pending_block_frees() bool
            +has_pending_push_work() bool
        }
    }

    namespace BridgeAndControlPlane_L3 {
        class _MoriHybridProgramAdmissionMixin {
            +program_admission: MoriProgramAdmissionController
            +add_request(req)
            +finish_requests(ids, status)
        }
        class MoriHybridAsyncSchedulerBridge
        class MoriProgramAdmissionController {
            +runtime: MoriRuntime
            +cache: HybridHiRadixProgramCache
            +on_request_arrival()
            +on_native_requests_finished()
        }
        class MoriStrategy {
            +admit_waiter()
            +on_program_finished()
            -_displace_idle()
            -_admit_parked()
        }
        class MoriLedger {
            +kv_layout: MoriHybridKVLayout
            +hbm_room: int
            +required(ref) int
            +backfill_room(ref, room) int
        }
        class HybridHiRadixProgramCache {
            +tree: HybridHiRadix
            +layout: MoriHybridKVLayout
            +apply_program_ops(ops)
            +admission_room() int
            +admission_need(ref) int
        }
    }

    AsyncScheduler <|-- HybridMoriAsyncScheduler
    _HybridMoriSchedulerMixin <|-- HybridMoriAsyncScheduler
    HybridMoriAsyncScheduler <|-- MoriHybridAsyncSchedulerBridge
    _MoriHybridProgramAdmissionMixin <|-- MoriHybridAsyncSchedulerBridge

    KVCacheManager <|-- HybridMoriKVCacheManager
    SimpleCPUOffloadScheduler <|-- HybridMoriHiCacheController
    SimpleCPUOffloadConnector <|-- HybridMoriCPUOffloadConnector

    HybridMoriAsyncScheduler --> HybridKVAdmissionBudget : "owns"
    HybridMoriKVCacheManager *-- HybridHiRadix : "owns (self.hiradix)"
    HybridMoriKVCacheManager --> HybridMoriBlockPool : "GPU pool"
    HybridHiRadix *-- "2" _HybridTierIndex : "device & host"
    HybridHiRadix --> HybridMoriHiCacheController : "cache_controller"
    HybridHiRadix --> HybridMoriBlockPool : "GPU & Host pools"
    HybridMoriHiCacheController --> HybridHiRadix : "_tree"
    HybridMoriCPUOffloadConnector o-- HybridMoriHiCacheController : "bind_controller -> scheduler_manager"

    _MoriHybridProgramAdmissionMixin --> MoriProgramAdmissionController : "owns"
    MoriProgramAdmissionController --> MoriStrategy
    MoriStrategy --> MoriLedger
    MoriProgramAdmissionController --> HybridHiRadixProgramCache
    HybridHiRadixProgramCache --> HybridHiRadix : "reads/marks placement"
```

### 2.2 核心时序图 1：请求准入、唯一权威查找、Staging 确认发布与 Checkpoint 印章

```mermaid
sequenceDiagram
    autonumber
    participant Client
    participant Bridge as "L3 Bridge & MoriController"
    participant Strategy as "MoriStrategy & MoriLedger"
    participant Sched as "L2 HybridMoriAsyncScheduler"
    participant KVC as "HybridMoriKVCacheManager"
    participant Tree as "HybridHiRadix"
    participant Coord as "vLLM HybridKVCacheCoordinator"

    Client->>Bridge: "HTTP POST -> add_request(req)"
    Bridge->>Strategy: "MoriLedger 评估物理槽需求 (Full+Steady SWA+Mamba)"
    alt "空间足够 -> 立即准入"
        Strategy-->>Bridge: "admitted=True (BUSY)"
        Bridge->>Sched: "super().add_request(req) 放入 waiting"
    else "停放 waiting/warm"
        Strategy-->>Bridge: "admitted=False (保留在 MORI waiting/warm)"
    end

    Sched->>Sched: "schedule(): tree.epoch += 1; 重置 _step_incumbent_cache"
    Sched->>KVC: "_order_waiting(): lookup_cached(include_blocks=False)"
    KVC->>Tree: "lookup_executable(req, include_blocks=False)"
    Tree-->>KVC: "HybridLookupResult(hbm_tokens, mixed_tokens, pinned_full)"

    Sched->>KVC: "get_computed_blocks(req)"
    KVC->>Tree: "lookup_executable(req, touch=True, include_blocks=True)"
    Tree-->>KVC: "含 null_block 填充的 hbm_blocks"

    Sched->>Sched: "_guard_allocate_slots() -> _waiting_fits_lifetime()"
    Sched->>KVC: "allocate_slots(req, num_new_tokens)"
    KVC->>Tree: "_preserve_evictions(): Zone 0 不足时 stage_evictions 腾退 IDLE/BUSY"
    KVC->>Coord: "分配物理槽 + staged_cache_blocks 截获新 hash"
    Coord-->>Sched: "返回 KVCacheBlocks，提交 Worker 前向计算"

    Note over Sched,Tree: "计算完成前 block 对外不可见，杜绝未算完块/Mamba 临时槽污染前缀树"
    Sched->>KVC: "update_from_output() -> confirm_hiradix(req, confirmed, stamp=prefill_to_decode)"
    KVC->>Tree: "过滤 cached_blocks_this_step，按 (idx, group) 发布至 device"
    opt "Prefill 结束首帧或请求 FINISH"
        KVC->>Tree: "stamp_checkpoint(program, hashes, cut_tokens)"
        Tree->>Tree: "Acquire-before-Release：新尾包进 Zone 1，旧尾包瞬降 Zone 0 (0 D2H)"
    end

    Client->>Bridge: "请求结束 -> finish_requests(FINISHED_STOPPED)"
    Bridge->>Strategy: "on_program_finished(): 若 turn_ended 且 kv_layout 非空"
    Strategy->>Strategy: "立即执行 _displace_idle() + _admit_parked()"
```

### 2.3 核心时序图 2：直接 `(node, group)` 常规块级取回 (`WAITING_FOR_REMOTE_KVS`) 与选择性 D2H

```mermaid
sequenceDiagram
    autonumber
    participant Sched as "HybridMoriAsyncScheduler"
    participant KVC as "HybridMoriKVCacheManager"
    participant Tree as "HybridHiRadix"
    participant Offload as "HybridMoriHiCacheController"
    participant Pool as "GPU / Host HybridMoriBlockPool"
    participant Worker as "SimpleCPUOffloadWorker"

    Sched->>KVC: "get_computed_blocks(req) -> 返回 hbm_tokens"
    Sched->>Offload: "get_num_new_matched_tokens(req, hbm_tokens)"
    Offload->>Tree: "lookup_executable(req, mark_load=True, include_blocks=False)"
    Tree-->>Offload: "HybridRestorePlan(target_tokens, gpu_rows, gpu_deps, missing_copies)"
    Offload->>Pool: "cpu_pool.touch(cpu_srcs); 存入 _pending_restore[req_id]"
    Offload-->>Sched: "返回 (plan.target_tokens - num_computed_tokens, True) 并记录 external_hits"

    Sched->>Sched: "_guard_allocate_slots(): 联合预算校验含 deferred WAITING_FOR_REMOTE_KVS"
    Sched->>KVC: "allocate_slots(req, num_new_tokens, num_external_tokens)"
    KVC->>Pool: "Phase 1: pool.touch(plan.gpu_deps) 零拷贝锁住 GPU Full 依赖"
    KVC->>Pool: "Phase 2: pool.get_new_blocks(len(missing_copies)) + 补全 req_to_blocks & num_cached_block"
    KVC-->>Sched: "返回组合 KVCacheBlocks（req 状态转入 WAITING_FOR_REMOTE_KVS）"

    Sched->>Offload: "update_state_after_alloc(req, blocks, num_external_tokens)"
    Offload->>Pool: "touch + pin_dma(+1) CPU 源与 GPU 目的槽; 释放临时 _pending_restore pins"
    Offload->>Tree: "reserve_load([(node, g, dst, src)]) 防 Host 写回或淘汰踩踏"

    Sched->>Offload: "prepare_store_specs()：IDLE 写回按 GPU 容量和 Host 空间限流"
    Offload->>Worker: "KVConnectorMetadata（仅缺失 (node, g) H2D + IDLE 检查点异步 D2H）"

    Worker-->>Sched: "update_from_output(finished_recving, ready_stores)"
    Sched->>Offload: "update_connector_output(): 直接 insert_block_hash + tree.publish + touch_prefix"
    Offload->>Pool: "_cleanup_load_request(): 释放 _active_restore_pairs 与双方 dma_pins(-1)"
    Note over Sched,Worker: "下一步 schedule() req 沿用已装入 blocks 直接运行计算，0 重复拷贝"
```

### 2.4 状态机图：Program 生命周期与物理块两区驱逐生命周期

```mermaid
stateDiagram-v2
    direction LR
    state "MORI Program 生命周期 (忠实 acf04ca7)" as ProgSM {
        [*] --> WAITING: "到达未适配物理槽上限"
        WAITING --> BUSY_REASONING: "MoriLedger 校验通过 -> 原生 RUNNING"
        BUSY_REASONING --> ACTING_IDLE: "请求完成 (STOP) -> 标记 IDLE (ASYNC) 并触发回填"
        ACTING_IDLE --> WARM: "携带 HBM 前缀命中新回合到达"
        WARM --> BUSY_REASONING: "LPM 最高优先恢复"
        BUSY_REASONING --> INACTIVE: "正常 release，检查点保留"
        ACTING_IDLE --> INACTIVE: "正常 release，检查点保留"
        BUSY_REASONING --> INACTIVE: "强制冷却通过原子验证，释放检查点"
        ACTING_IDLE --> INACTIVE: "强制冷却通过原子验证，释放检查点"
    }

    state "GPU / Host 物理块驱逐生命周期 (_HybridTierIndex)" as PoolSM {
        [*] --> UNUSED: "无 block_hash 空闲块 (Priority -1)"
        [*] --> ZONE0_SPARSE: "无稀疏 owner 的过期 SWA/Mamba 块 (Priority 0, 0 D2H)"
        ZONE0_SPARSE --> ZONE1_SPARSE: "stamp_checkpoint 挂入 active_checkpoints"
        ZONE1_SPARSE --> ZONE0_SPARSE: "最后一个检查点 owner 因替代、失效或强制冷却释放"
        [*] --> FULL_INTERNAL: "device_full_children 或 host_full_children > 0 (树干块)"
        FULL_INTERNAL --> ZONE1_FULL_LEAF: "全部 Full 后继叶子回收归零"
        ZONE1_FULL_LEAF --> EVICTED: "Priority: INACTIVE(0) < IDLE(1) < BUSY(2) < SHARED(3)"
        ZONE1_SPARSE --> EVICTED: "与 Full 共用传输标记与 LRU 排序；按需先异步 D2H"
        ZONE0_SPARSE --> EVICTED: "零 D2H 直接覆盖回收"
        UNUSED --> EVICTED: "优先分配"
    }
```

---

## 3. 模块 A & B：vLLM 0.31.0 混合注意力容量模型与物理槽预算

- **共池物理页机制**：vLLM `HybridKVCacheCoordinator` 下各组在同一个 GPU/CPU `BlockPool` 中按最大页字节对齐分配，
  `group_id[bid]` 标记当前归属；每块等重消耗 1 个物理槽配额。
- **两套基准规格**：Gemma 3 12B IT（`B=16`，1 Full + 5 SWA-1024；稳态每组 `66` 块共 `330` 块）；
  Qwen3.8-27B（`B=784`, `align`，1 Full + 3 Mamba；在途每组 `3` 槽共 `9` 槽）。
- **`HybridKVAdmissionBudget` 与 `claimed_sparse`**：
  - Full 组按 $P - \text{held}_{\text{full}}$（运行中 $O(1)$ 取 `len(own[g])`，等待只抵扣已 pin `pinned_full[g]`）；
  - SWA 分离每组稳态 $S_{\text{steady}} = \min(P, \lceil(\text{win}+2)/B\rceil+1)$（66 块）与瞬态超额 `swa_extra`，
    全引擎聚合时对瞬态部分以 $\lceil\text{max\_in\_flight\_tokens}/B\rceil+1$ 封顶，消除 `5,445` 幻影税；
  - Mamba 按 $\min(P, \text{active\_slots}_g) - \text{held}$；
  - 步内 `claimed_sparse: set[int]` 在 SWA 仅从末尾逆向扫至首个 `null_block`（~66 次），并用
    `_step_incumbent_cache`（同时覆盖 `self.running` 与 `deferred_waiting` 中 `WAITING_FOR_REMOTE_KVS` 请求）
    避免同一步反复扫描。

---

## 4. 模块 C：唯一权威 `HybridHiRadix`、`HybridCheckpoint` 与 SGLang URC 对比

### 4.1 `device_full_children` / `host_full_children` 与 `HybridCheckpoint`

1. **为什么保留 `device_full_children` 并对称增加 `host_full_children`**：
   Dense [`RadixNode.device_children`](../agentinfer/agentcache/mori/engine/kv/hiradix.py#L52)
   就用 $O(1)$ 整数计数判断节点是否为无子树叶子（否则每次淘汰都要 $O(\deg)$ 扫描所有子节点是否仍在设备上）。
   Dense Host 侧省略计数是因为强假设“Host 严格包含 GPU 且不做选择性 D2H”；开启选择性 D2H 与 GPU/Host
   分歧后，两层拓扑不再同构，对称维护 `device_full_children` 与 `host_full_children` 即可在不扫描子树的前提下
   各自 $O(1)$ 维护 Full 前缀严格无空洞。
2. **什么是 `HybridCheckpoint`**：
   记录 Program 某活跃分支叶 `tip` 上可执行恢复所需的最小尾部稀疏槽 `sparse_deps`。`stamp_checkpoint` 严格执行
   **Acquire-before-Release**。先保护新叶尾窗，再释放被新切点超越的同枝祖先检查点。
   轮末检查点保留本轮的提示重放切点，兄弟分支互不影响。

### 4.2 CRUD 闭环

- **Create**：`staged_cache_blocks` 截获新哈希块 $\to$ `confirm_hiradix` 跳过 `cached_blocks_this_step` 按
  `(idx, group)` 发布。Prefill 转 Decode 时标记 `num_prompt_tokens - 1` 的对齐重放切点，结束时保留该切点并标记本轮末端。
- **Read**：`lookup_executable` 单趟算出 `full_hbm` 与 `full_mixed`，`_cut` 回退寻找 Full + 连续 SWA/Mamba
  切点；仅在 `mixed > hbm` 时生成 `HybridRestorePlan(target_tokens, target_pages, gpu_rows, gpu_deps, missing_copies)`。
- **Update**：Mamba CoW 先绑定目的块，再移除源块。正常 Program release 保留检查点并刷新优先级。
  强制冷却先原子验证 Program 代际，再移除检查点。
- **Delete**：两层共用优先序 **`unused (-1) -> Zone 0 reclaimable_sparse (0 D2H) -> Zone 1 (INACTIVE..SHARED)`**；
  某稀疏依赖失去两层最后一个副本时，应由反向索引释放所有依赖它的检查点。
  任一必要 Full 组失去最后一个副本时，应释放该节点及后代的检查点。
  驱逐计划耗尽 Full 子节点时，可把父节点纳入同次分配计划。内部节点可回收多余副本，仍保留可执行前缀。
  分配先扣除受保护命中占用的槽位。可回收量不足时返回 `None`，由原生调度器处理。
  稀疏优先级仅计算活跃所有者，并与 Full 共用加载、设备副本、写回和 LRU 排序。

### 4.3 与 SGLang `UnifiedRadixCache (URC)` 对比

- 相同点：单棵基数树全组前缀匹配主权、每节点多组副本、组件联合定界、SWA 剥离槽留 tombstone、按 `(node, group)` 裁剪已驻留 GPU 的前导 Full 块仅补尾部；
- 差异与原因：vLLM HMA 为单一物理共池且 MORI 需跨回合 `IDLE / BUSY` Checkpoint 保护（不同于 SGLang URC 运行态
  `lock_ref` 易造成 4.2× 膨胀）；后续扩展 3 组以上异构模型时，将 `_cut()` 替换为插件化验证器列表即可对齐。

### 4.4 `v4.2` 消融路线规划：FlashStates 原子 Checkpoint 驱逐联动

为了对比 `v4.1` 块级驱逐基线与 FlashStates 论文思想，规划后续 **`v4.2`** 消融：

- **动机**：在长程多分支下，`Full(T1..T2]` 中间段若在无 D2H 情形下被部分回收，可能使依赖更深检查点的前序失去完整语义；
  反之若仅孤立淘汰尾端稀疏 Checkpoint 而保留大量孤立中间 Full 块，也会浪费空闲槽位。
- **设计要点**：非 D2H 驱逐触发时，将相邻检查点区间 `(T1..T2]` 之间的 Full 段与对应 `HybridCheckpoint.sparse_deps`
  建立逻辑原子联动，整段同退；但当 `IDLE` 检查点需要落盘保护时，受限于 DRAM 目标端可用连续余量，仍坚持以物理块为单位执行
  `IDLE` D2H 搬运。先用 `attempt 07` 验证 `v4.1` 修正，再做严格控制变量消融。

---

## 5. 模块 D：选择性 D2H 写回与直接 `(node, group)` H2D 取回

- **对原生退化及 DRAM 缺 Full KV 的分析**：原生 vLLM (`0.31.0`) 本地交集一旦在 SWA/Mamba 尾端断层即收缩坍缩；
  若 Host DRAM 未保留 `[0..T]` Full KV 仅存 State，原生连接器无法凑齐成段外部哈希而回退全量重算。
- **`v4.1` 解决方案**：
  - `IDLE` 后台写回保留 GPU 源块，仅在无 H2D/D2H 在途且 GPU 可回收槽有余量时启动。
    每步上限受 `256`、`max(16, GPU 块数 // 32)` 及 Host 可直接回收量约束。
  - 每个 `(node, group)` 最多写回一个副本。仅被强制冷却且已 `INACTIVE` 的所有者触发冷副本判定。
    同批受害块按优先级合并申请 Host 槽位。Host 只为容量缺口驱逐，且受 GPU 受害块优先级上限约束。
    槽位不足时优先写回浅层块。溢出稀疏块可直接回收，Full 从深到浅回收，并保护仍有 GPU 或 Host 后继的路径。
    D2H 完成后仅从叶向根退役 GPU 源块。对大池的小缺口，驱逐计划使用有上限的 D2H 批量。
  - `get_num_new_matched_tokens` 直接返回 `(plan.target_tokens - num_computed_tokens, True)`，原生记入
    `external_prefix_cache_hits_total`；若关键 `(node, group)` 正在途 `_loading` 则返回 `(None, False)` 退避防重入。
  - `allocate_slots` 通过 coordinator 钩子 Phase 1 `touch(plan.gpu_deps)`（零拷贝锁已有 Full 依赖防被自家 dst 挤兑）、
    Phase 2 `get_new_blocks(len(missing_copies))` 仅分配缺失目的地并置 `num_cached_block[req_id] = plan.target_pages`。
  - `update_state_after_alloc` 绑定 `(node, g, gpu_dst, cpu_src)` 并对称递增 GPU/CPU `dma_pins(+1)` 与 `reserve_load`；
  - `update_connector_output` 直接把已完成 H2D 的 `gpu_dst` 发布进 `HybridHiRadix` 并 `touch_prefix`，随后由
    `_cleanup_load_request` 在 `super()` 之前对称解除 `dma_pins(-1)`。
  - 活跃 H2D 保持引擎推进。仅驱逐写回或已结束 H2D 的清理会标记待释放 GPU 槽位。

---

## 6. 控制面：`v4.1` 忠实 Dense MORI 调度基线

已彻底移除 `fairness.py`（`K=8` / `MAX_HOT_HOLD_BYPASSES=16`、`PlainWaiter`、`GrammarHold`、`HYBRID_HOLDER_PEER` 与
`_UnbornSibling`）；坚持 `aging_threshold_s=None` 与 Dense `acf04ca7` `MoriStrategy` 优先序，并在
[`on_program_finished`](file:///data/zx/agent-kvc/.worktrees/mori-hybrid-safe/agentinfer/scheduling/mori/strategy.py)
对 `kv_layout is not None` 立即执行 `_displace_idle` + `_admit_parked`。

活跃 `ACTING` Program 的 HBM 预算包含命中块和缓冲，与 `MoriLedger` 释放额度一致。
Host 预算计一份共享 Full 前缀及提示重放和轮末检查点的两份稀疏尾窗。

---

## 7. CPU 性能证据与 `attempt 06` 实验规划

### 7.1 已实测的 CPU 证据 (`v4.1`)

- **Dense `acf04ca7` 零改动校验**：`git diff --exit-code` 退出 **`0`**。
- **全量 CPU 测试集 (`task-2575`)**：`pytest -q -m cpu tests/scheduling/ tests/agentcache/` 通过
  **`676 passed, 19 deselected`**。
- **[`test_hybrid_v4.py`](../tests/agentcache/mori/test_hybrid_v4.py)**：
  **`8 passed`**（含 `WAITING_FOR_REMOTE_KVS` 直接分歧取回与 `schedule()` 中位数 **`< 1.5 ms`**）。

### 7.2 历史基线 (`01–05`) 与下一阶段 `v4.1 (attempt 06)` 实验矩阵

> 历史数据逐字引自 [`mori-hybrid-safe-20261207`](file:///data/zx/agent-kvc/results/mori-hybrid-safe-20261207)。

| 负载单元 | 对照臂 (`Attempt`) | Makespan (s) | Mean JCT (s) | TTFT P50 / P99 / Max (s) | HBM 命中率 | Ext Host 命中率 | H2D 加载块数 | Preempt |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Gemma3 Cell A** | Vanilla (`hist`) | `2,886.75` | `1,100.16` | `0.45 / 24.22 / 51.60` | — | — | — | — |
| (`106,674` 槽) | PT (`hist`) | `2,917.22` | `1,134.89` | `0.48 / 24.01 / 50.98` | — | — | — | — |
| | `P0 (01)` | `2,864.25` | `1,081.08` | `0.40 / 144.20 / 571.32` | `79.0%` | `3.0%` | `214,158` | `0` |
| | `P3-Core (05)` | `2,966.06` | `1,138.70` | `0.91 / 21.93 / 50.67` | `3.7%` *(Bug)* | `76.9%` | `5,324,699` | `0` |
| **Gemma3 Cell B** | Vanilla (`01`) | `3,038.60` | `1,191.28` | `8.44 / 31.10 / 55.33` | `11.5%` | `66.1%` | `4,607,136` | `15` |
| (`49,151` 槽) | PT (`01`) | `3,114.32` | `1,238.78` | `0.56 / 305.78 / 315.45` | `25.7%` | `54.0%` | `3,734,411` | `1` |
| | `P0 (01)` | `3,415.42` | `1,413.19` | `0.37 / 490.34 / 1,913.89` | `67.7%` | `16.5%` | `1,142,513` | `0` |
| | `P3-Core (05)` | `3,809.49` | `1,530.60` | `7.02 / 94.28 / 132.66` | `1.7%` *(Bug)* | `75.7%` | `5,231,902` | `0` |
| **Qwen3.8 64/32** | Vanilla (`03`) | `12,535.68` | `5,583.20` | `93.07 / 178.50 / 196.30` | — | — | — | `55` |
| (`1,483` 槽) | PT (`04`) | `6,845.13` | `2,762.88` | `1.99 / 328.02 / 344.53` | — | — | — | `23` |
| | `P2 (04)` | `6,306.90` | `2,495.19` | `10.41 / 299.23 / 343.24` | `15.8%` | `66.6%` | `139,355` | `0` |
| | `P3-Core (05)` | `6,568.14` | `2,621.85` | `10.88 / 326.11 / 416.51` | `1.5%` *(Bug)* | `79.6%` | `166,414` | `0` |
| **`v4.1 (06)` 待验** | 探针 `06` + AgentX 三单元 | *Pending* | *Pending* | *观测忠实 MORI 基线表现* | *目标恢复/超越* | *按需 State* | *剧降* | *`0`* |

---

## 8. `attempt 06/07` 实测复盘、并发吞吐核查与全链路算法对照

> 本节忠实记录 `06`（`5d25dcb`）与 `07`（`eb49937`）全链路结果，
> 核对 Cell B 真实纯 Decode 并发扩展曲线，并与 Dense `acf04ca7`、Vanilla、PT 对照归因。

### 8.1 全量历史与 `attempt 06/07` 实测对照表

（数据引自 [`codex_attempt07_report.md`](file:///data/zx/agent-kvc/results/mori-hybrid-safe-20261207/codex_attempt07_report.md)、
`terminal.metrics`、`events.jsonl`、`physical.tsv` 与 `engine.log`。）

| 场景 / 版本 | Makespan | 总命中率 (HBM + Ext) | 本地重算 Prompt | H2D 块 | `Σdec` | `TPOT P50` | 回放 `0%-SM` | `Run / Wait` | `TTFT P50 / Max` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Cell A Vanilla** | `2,886.75 s` | — | — | — | — | — | — | — | — |
| **Cell A PT** | `2,917.22 s` | — | — | — | — | — | — | — | — |
| **Cell A `06`** | `2,756.56 s` | `85.69%` (`70.2% + 15.5%`) | `14.81M` | `484,264` | `24,535 s` | `40.28 ms` | `8.03%` | — | `0.55 / 51.4 s` |
| **Cell A `07`** | `2,984.77 s` | `82.82%` (`67.8% + 15.0%`) | `17.78M` | `418,257` | `28,670 s` | `44.44 ms` | `8.35%` | `9.96 / -` | `0.50 / 51.56 s` |
| **Cell B Vanilla** | `3,038.60 s` | `77.63%` (`11.5% + 66.1%`) | `23.15M` | `4,607,136` | `20,171 s` | `32.39 ms` | `2.46%` | `7.14 / 3.88` | `8.43 / 55.3 s` |
| **Cell B PT** | `3,114.32 s` | `79.72%` (`25.7% + 54.0%`) | `20.99M` | `3,734,411` | `16,830 s` | `23.81 ms` | `4.55%` | `6.03 / 0.31` | `0.56 / 315.5 s` |
| **Cell B `01`** | `3,415.4 s` | `84.18%` (`67.7% + 16.5%`) | `16.38M` | `1,142,513` | `10,260 s` | `15.64 ms` | `3.90%` | `3.39 / 0.10` | `0.37 / 1,913.9 s` |
| **Cell B `05`** | `3,809.49 s` | `77.40%` (`1.7% + 75.7%`) | `23.39M` | `5,231,902` | `26,094 s` | `47.29 ms` | `13.04%` | `7.43 / 0.23` | `7.01 / 132.7 s` |
| **Cell B `07`** | `5,226.46 s` | `70.36%` (`18.0% + 52.3%`) | `30.68M` | `2,018,028` | `36,215 s` | `67.36 ms` | `16.26%` | `7.46 / 2.47` | `6.15 / 545.39 s` |
| **Qwen Vanilla** | `12,535.68 s` | — | — | — | — | — | — | — | — |
| **Qwen PT** | `6,845.13 s` | `79.41%` (`15.7% + 63.7%`) | `32.74M` | `135,517` | `74,126 s` | — | — | — | `1.99 / 344.5 s` |
| **Qwen `04`** | `6,306.9 s` | `82.43%` (`15.8% + 66.6%`) | `27.94M` | `139,355` | `64,582 s` | `69.62 ms` | `2.26%` | `10.96 / 0.51` | `10.41 / 343.2 s` |
| **Qwen `05`** | `6,568.14 s` | `81.13%` (`1.5% + 79.6%`) | `30.00M` | `166,414` | `72,938 s` | `80.92 ms` | `1.90%` | `11.84 / 0.54` | `10.88 / 416.5 s` |
| **Qwen `07`** | `8,489.65 s` | `69.36%` (`19.0% + 50.4%`) | `48.70M` | `65,914` | `92,911 s` | `100.01 ms` | `1.63%` | `11.85 / 3.98` | `10.47 / 1,043.55 s` |

核心异常现象：**`07` 在 Cell B 搬运的 H2D 块数只有 PT 的 54%（`202万` vs `373万`）、`05` 的 39%（`523万`），
但 `Σdec` 却比 PT 翻倍（`36,215 s` vs `16,830 s`）；同时总命中率在 Cell B/Qwen 分别跌去 9–12 个百分点。**

### 8.2 Cell B 并发与纯 Decode 吞吐核查（重要纠偏）

此前曾把全回放 `Avg generation throughput` 均值（`194.8 / 195.0 tok/s`）误读为“Gemma 3 在 `Run=6` 已达算力极限”。
按 `engine.log` 源码语义与实测日志拆分核对后，得出准确结论：

1. **指标含义纠正**：`engine.log` 打印的 `Avg generation throughput` 是 10 秒滑动窗口均值（混有 prefill 抢占、
   空闲间隙与 D2H 停顿）。在固定输出总量（`583,594` tok）的闭环压测里，全期平均自然约等于 `总输出 / makespan`
   （Vanilla `194.8`、PT `195.0`、`07` `114.6 tok/s`），**不能代表纯 Decode 峰值容量**。
2. **按并发度拆分纯 Decode（`prompt_tok/s == 0`）与混合窗实测值**：

| Cell B 版本 | `Run=1` 纯 Decode | `Run=2–3` 纯 Decode | `Run=6` 纯 Decode | `Run=7–9` 表现 | 峰值 10s 吞吐 |
| --- | ---: | ---: | ---: | --- | ---: |
| **Vanilla** | `108.0` (max `170.6`) | `Run=2: 217.4` | `322.8` (`53.8/req`) | 混合 `188–260` | **`422.6 tok/s`** |
| **PT** | `105.4` | `Run=3: 214.7` (`71.6/req`) | 混合 `210.9` | 混合 `193–254` | **`413.0 tok/s`** |
| **Hybrid `01`** | `103.7` | `Run=2: 237.0` (`118.5/req`) | 混合 `195.7` | — | `337.6 tok/s` |
| **Hybrid `07`** | `97.1` | `Run=3: 240.9` | 混合 `126.3` | **纯 Decode `92.9–169.1`（跌半）** | `352.9 tok/s` |

- **结论**：Gemma 3 12B 纯 Decode 随并发度升高呈明显正扩展（`1→108`、`2→217`、`6→322.8`、峰值 `422.6 tok/s`），
  在 `Run=6–8` **并未遇到纯 Decode 算力墙**。`07` 在同样 `7–8` 并发下即使在**纯 Decode 窗口**也跌至
  `92.9–107.2 tok/s`（`13.3–13.4 tok/s/req`），根源不是算力打满，而是 **D2H/FIFO 阻塞停顿 +
  大批量缓存失效带来的重算 prefill 干扰**。
- **`01` 为什么 `TPOT P50=15.64 ms`（`Σdec=10,260 s`）**：因过度保守准入将并发压到 `3.39`、`kv_avg=35.5%`，
  代价是 `TTFT Max=1,913.9 s`。最优平衡点是在 **保持高 HBM 命中（减少重算与 H2D）+ 消除 Decode 阻塞** 前提下，
  把稳定并发维持在甜点区（约 **5–7 并发**，避免 `01` 式饿死或 `07` 式挤爆 HBM）。

### 8.3 `v4.1 (07)` 全链路 4 大根因定位（`L3 -> L2 -> L1 -> L0`）

1. **L3 同 tick `admission_room` 零记账漏水 + L3/L2 双门互殴**
   - `_admit_parked()`（[`strategy.py`](file:///data/zx/agent-kvc/.worktrees/mori-hybrid-safe/agentinfer/scheduling/mori/strategy.py#L365-L368)）
     循环放行多个 parked Program：`_resume()` 先将其移入 `state.active` 并置状态为 `REASONING`，
     但请求要等 `tick()` 结束调用 `_flush_and_publish()` 才进入 `scheduler.requests`
     （[`controller.py`](file:///data/zx/agent-kvc/.worktrees/mori-hybrid-safe/agentinfer/agentcache/mori/runtime/controller.py#L423-L436)）。
   - 同循环下一个候选调用 `admission_room()`（[`program_cache.py`](file:///data/zx/agent-kvc/.worktrees/mori-hybrid-safe/agentinfer/agentcache/mori/runtime/program_cache.py#L168-L179)）
     时，已放行兄弟既不在 `by_program` 里，又因状态已变成 `REASONING` 导致 `idle = (status is ACTING)` 为 `False`，
     于是**记账为 `0` 块**！稳态时瞬间将 `6–10` 个请求同时倾倒进 vLLM `self.waiting`。
   - 倾倒后 L2 `_waiting_fits_lifetime`（[`hybrid_scheduler.py`](file:///data/zx/agent-kvc/.worktrees/mori-hybrid-safe/agentinfer/agentcache/mori/engine/hybrid_scheduler.py#L195-L238)）
     又按全生命周期拦住队头（Cell B 出现 17 个、Qwen 出现 56 个 `prompt=0 & wait>0` 空等窗，Qwen 尾延迟 `1,043.55 s`），
     L3 下拍见 `hbm_room < 0` 触发 `_repair_hbm` 恐慌驱逐 `ACTING` HBM 缓存，打崩 HBM 命中率（`18.03%`）。
2. **L2/L0 Decode 关键路径被阻塞式 D2H + `RUNNING break` + 单线程 FIFO 队列锁死**
   - `v4.1` 偏离 Dense MORI 的同步内联写回与自定义 `ScheduleBatch`（见 `../agentinfer/agentcache/mori/engine/`
     [`connector.py`](../agentinfer/agentcache/mori/engine/connector.py#L381-L422)、
     [`kv/offload.py`](../agentinfer/agentcache/mori/engine/kv/offload.py#L141-L155) 与
     [`schedule_batch.py`](../agentinfer/agentcache/mori/engine/schedule_batch.py#L43-L90)）。
   - Zone 0 耗尽后，Decode 跨块进 `stage_evictions(batch_floor=64/16)`
     （[`hybrid_kv/hiradix.py`](../agentinfer/agentcache/mori/engine/hybrid_kv/hiradix.py#L648-L684)）挂起异步 D2H，
     `has_pending_block_frees() == True`
     （[`hybrid_connector.py`](../agentinfer/agentcache/mori/engine/hybrid_connector.py#L60-L62)）触发 vLLM 原生
     `Scheduler.schedule()`（`scheduler.py#L757-L761`）直接 `break` 冻结所有 `RUNNING` 请求。
   - 但 `break` 后仍继续走 `WAITING` 循环（`scheduler.py#L873`）塞入高达 `3,069–4,377` 块 D2H 与 `11–22 GB` H2D；
     `DmaCopyBackend`（`copy_backend.py#L63-L130`）**只有一个工作线程与一条 FIFO `SimpleQueue`**，
     导致几十 MB 的 Decode 淘汰 D2H 排在几十 GB H2D 后死等，Cell B 出现 `346/2,526` 次在途 `0%-SM`
     （最长连停 20 秒），Qwen `0.3–0.5s` Decode 延迟尖刺暴涨 5 倍。
3. **L1 主动 D2H 熄火 + `max_priority`/`unbacked_overflow` 裸删稀疏尾块 + `force_cold=True` 毁链**
   - 新增 `_queue_idle_checkpoint_stores`
     （[`hybrid_kv/offload.py`](../agentinfer/agentcache/mori/engine/hybrid_kv/offload.py#L119-L191)）同时受限于
     “无在途 H2D、无在途 D2H、`free_reclaimable > pool//32`”，且误用 `host.free_reclaimable()`，几乎永久停摆。
   - [`hybrid_kv/hiradix.py`](../agentinfer/agentcache/mori/engine/hybrid_kv/hiradix.py#L726-L765) 加了 Host
     `max_priority` 拦截与 `unbacked_overflow` 直接裸删稀疏块，只要丢掉 **1 块** SWA/Mamba 尾块即通过
     `on_block_removed`（`#L1010-L1011`）注销整条 Checkpoint，导致 Qwen `364` 请求、Cell B `157` 请求
     从满命中变 **`0` 命中**（`partial=0`）。
   - 普通 `PAUSE(INACTIVE)` 在
     [`controller.py`](../agentinfer/agentcache/mori/runtime/controller.py#L396) 设 `force_cold=True` 提前拆除
     Checkpoint。
4. **`05` 在 Cell B 跑输 PT/Vanilla 的历史共因**：
   `05` 未把稀疏尾块纳入软保护，HBM 命中仅 `1.66%`，被迫回搬 `523万` 块、`Σdec=26.1k s`。

### 8.4 五方核心算法对照表

| 维度 | **Vanilla (vLLM 0.31)** | **PT (`progress_ttl`)** | **Dense MORI (`acf04ca`)** | **Hybrid `v4.1 (07)`** | **调研前沿 (FlashStates / HiState / SGLang URC)** |
| --- | --- | --- | --- | --- | --- |
| **L3 准入记账** | 无 | Program TTL | 纯逻辑账本 (`tokens + buf - shared`)，不探底层池 | 误改为实时探 `block_pool`，现同 tick 0 记账漏水 | 按异构真实显存需求记账（Full 线性 + 有界 State） |
| **L2 调度与防抢占** | 原生 `Scheduler` | 同 Vanilla | 独立 `ScheduleBatch`：无 `_waiting_fits_lifetime`、写回时 `existing_block_only + continue` | 走原生 `Scheduler` + `_waiting_fits_lifetime`，缺块直接 `break` 冻死 Decode | Decode 与搬运解耦，严防大 H2D/D2H 拖垮 Decode |
| **D2H 时机与通道** | Eager 异步进单线程队列 | 同 Vanilla | **纯淘汰触发**，走 **`writeback_inline`** 直连 `store_stream` 绕过单线程 FIFO | 关 Eager、新增停摆的空闲预备份；淘汰走单线程 FIFO 卡死 Decode | 小代价状态可按需分级落盘，Full 按淘汰写回 |
| **GPU / Host 驱逐** | 全局简单 LRU | 同 Vanilla | GPU 分级优先，**Host 无 `max_priority` 拦截**直接按 LRU 接盘；普通 `INACTIVE` 不设 `force_cold` | Host `max_priority` 拦截 + `unbacked_overflow` 裸删稀疏块 + `force_cold=True` | **FlashStates / `#50700`**：Full+State 协同淘汰 + 保留分叉与 Last-2 叶子，防全段归零 |

---

## 9. `v5.0`（已确认执行）：回归统一 Dense MORI 底座的 Hybrid 最小适配增量方案

> 经 Opus 与 Codex 双路源码联合审计并获用户确认（2026-12-10）：
>
> 1) **取消 Dense 5 文件 `0-diff` 限制**，参考 SGLang 在单一 MORI `engine/` 底座上用 `dense_kv` 分支统一实现
> （由全量 Dense CPU 测试确保零退化）；
> 2) **L3 采用方案 L3-1**（纯逻辑物理槽账本 + Gemma SWA 每请求稳态 `330` + 全局共享瞬态包络 `5,120`）；
> 3) **先跑 Stage 1（`v5.0` 纯净统一基线：Gemma 探针 + Cell B `attempt 08`）**，过关后再跑 Stage 2 消融与 Qwen AgentX。

### 9.1 架构原则：消除隔离双栈，统一回归单一 MORI 底座

- **整体退场清理**：
  - 引擎侧隔离叉：
    [`hybrid_scheduler.py`](../agentinfer/agentcache/mori/engine/hybrid_scheduler.py)、
    [`hybrid_connector.py`](../agentinfer/agentcache/mori/engine/hybrid_connector.py)、
    [`hybrid.py`](../agentinfer/agentcache/mori/engine/hybrid.py) 与 `engine/hybrid_kv/*`（含 `budget.py`）；
  - 控制面与桥接特殊分支：
    [`HybridHiRadixProgramCache`](../agentinfer/agentcache/mori/runtime/program_cache.py#L76-L217)
    的 `admission_room`/`admission_need`/`admission_rank`、
    [`MoriLedger`](../agentinfer/scheduling/mori/ledger.py#L30-L40)
    的 `physical_room`/`physical_need`、
    [`_MoriHybridProgramAdmissionMixin`](../agentinfer/agentcache/mori/runtime/bridge.py#L73-L106)
    以及 `controller.py` 中逐 step 回调。
- **保留核心逻辑并上移/统一至 Dense 主干**：
  - `MoriScheduler` / `ScheduleBatch` / `MoriCPUOffloadConnector` / `install_mori_inline_eviction_writeback` /
    `HiRadix` / `MoriHiCacheController` / `MoriKVCacheManager` / `MoriBlockPool` / `MoriLedger`；
  - 将有效的多组拓扑工具（`MoriHybridKVLayout`、per-group `device_groups`/`host_groups`、`(node, group)` 精准还原与
    `active_checkpoints`、`write_fence`、`alloc_gen`、`dma_pins` 等）以 `dense_kv` (`kv_layout is None`) 守卫方式整合进统一模块。

### 9.2 分层“适配增量”详单（基于 Dense MORI `acf04ca7`）

#### 1) L0 传输与内联写回（[`connector.py`](../agentinfer/agentcache/mori/engine/connector.py)、[`vllm_compat.py`](../agentinfer/agentcache/mori/engine/vllm_compat.py)）

**底层安全与带宽审计（vLLM 0.31.0 源码验证通过）**：

- `get_kv_cache_config_from_groups`（`kv_cache_utils.py:1775-1820`）下所有组共享统一物理池且从 `byte_offset=0` 对齐切分；
  `SimpleCPUOffloadWorker.register_kv_caches()`（`worker.py:110-162`）通过 `(region.device, region.data_ptr())` 对重复指针去重。
- 实测日志文件已直接印证：**Gemma 3 12B**（48 层 = 1 Full×8 + 5 SWA×8）仅注册 **8 个张量 × 128 KiB = `1 MiB/块`**；
  **Qwen3.8-27B**（64 层 = 1 Full×16 + 3 Mamba×16）仅注册 **16 个张量 × ~3.06 MiB = `49 MiB/块`**（仅 64 KiB 对齐填充约 `0.13%`）。
  **不存在 6× 或 4× 拷贝放大！** 且同一物理槽任意时刻仅归属单个 `kv_cache_group_id`，配合 `touch()` + `dma_pins`，
  原生 `_store_params` 可直接安全用于 `writeback_inline`。
- 此外，每张量块字节均远超 Triton `MIN_N/28 KiB` 阈值（Gemma `128 KiB`、Qwen `3.06 MiB`），
  Hybrid 下保持 `_triton_writeback = False` 走 `cuMemcpyBatchAsync` 即可。

**Exact L0 Delta（4 项精确修改）**：

1. **`mori_batch_loads` 按布局动态开关（`connector.py#L99-L140`）**：
   仅当 `kv_cache_config` 为单组无界 FullAttention 时允许开启 `mori_batch_loads`；
   Hybrid 固定置实例字段 `self.mori_batch_loads = False`
   （`_layer_load_params` 已被 `L168` 校验 `set(kv_caches) != set(worker.gpu_kv_caches)` 自动关闭）。
2. **修复 `MoriCPUOffloadConnector.start_load_kv` 严重隐患（`connector.py#L290-L342`）**：
   Dense 默认 `start_load_kv` 会在同步加载后在计算流上调 `compute.wait_event(done)`；
   当 Hybrid 使用 `mori_batch_loads=False`（走 `WAITING_FOR_REMOTE_KVS` 异步 H2D）时，
   必须在入口加 `if not self.mori_batch_loads: return SimpleCPUOffloadConnector.start_load_kv(...)`，
   否则会强行把异步 H2D 串行死锁在计算流上。`wait_for_save()` 同理在非内联路径退回基类异步流程。
3. **布局不变量断言与 `vllm_compat.py` 接入**：
   - 在 `register_kv_caches()` 校验所有注册张量每块字节数之和严格等于 `bytes_per_block`；
   - 替换 `vllm_compat.py#L114-L130, L374` 的 `_require_dense_kv_layout` 为统一 `_validate_kv_layout(...)`；
   - 放开 `install_mori_inline_eviction_writeback()`（`vllm_compat.py#L183-L213`），
     置 `worker_connector.early_layerwise_loads = bool(connector.mori_batch_loads)`，
     使 Hybrid `UniProcExecutor` + V2 runner 直接启用 `writeback_inline` / `writeback_retired`。
4. **Pending 队列状态检查统一（`connector.py#L207-L216`）**：
   统一代理给 `controller.has_pending_evictions()` / `has_pending_push_work()`（含在途 H2D drain 与残留 D2H 槽位）。

#### 2) L2 统一调度器（[`scheduler.py`](../agentinfer/agentcache/mori/engine/scheduler.py)、[`schedule_batch.py`](../agentinfer/agentcache/mori/engine/schedule_batch.py)、[`kv_cache_manager.py`](../agentinfer/agentcache/mori/engine/kv/kv_cache_manager.py)）

直接复用 `MoriScheduler`（Prefill/Decode 分批、LPM 重排、写回期 `existing_block_only=True` + `continue` 防冻结）
与 `ScheduleBatch.finish()`（原生已支持多组 `block_ids`、`take_boundary_state_offloads()`、`take_kv_cache_block_copies()` 等）。

**Exact L2 Delta（5 项精确修改）**：

1. **修正 `dense_kv` 判定 Bug（`scheduler.py#L77-L78, L128`）**：
   Dense 原句 `not (prefix_replay_tokens or need_mamba_block_aligned_split)` 会将 Gemma 3
   （其 `SlidingWindowSpec.prefix_replay_tokens == 0`）误判为 Dense！
   统一改为 `self.kv_layout = _validate_kv_layout(...)` 且 **`self.dense_kv = (self.kv_layout is None)`**；
   对 `not self.dense_kv` 解禁多组校验与 `step_budget % block_size != 0`（如 Qwen3.8 的 `8192 % 784 != 0`）。
2. **补回被 `dense_kv` 短路的写回准备与 Decode 驱逐保护（`scheduler.py#L426, L476`）**：
   - 移除此前跳过的两处短路。当 `not self.dense_kv` 时，`_order_waiting` 按可执行 HBM 前缀排序；
   - `_prefer_prefill`、`_can_plan_host_restore`、`_prepare_prefill` 与 `_prepare_decode` 直接按**物理槽位**维度核算
     （Full + SWA/Mamba 每步增量与保留量，兼容 `scheduled=0` 的 `WAITING_FOR_REMOTE_KVS` 异步 H2D）；
   - `dense_kv=True` 路径保持原 token 算术零变化。
3. **泛化 `ScheduleBatch.running(existing_block_only=True)`（`schedule_batch.py#L70-L75`）**：
   不仅判断 `computed % block_size`，对 Hybrid 需以无副作用方式确认所有层组（含 Mamba/SWA CoW）净新分配槽位为 `0`，
   确保 `writeback_inline` 极罕见跨步时绝不误伤或触发 Mamba 检查点副作用。
4. **`ScheduleBatch._admit` 补齐 Hybrid 原生语义（`schedule_batch.py#L113-L201`）**：
   - 在 `not owner.dense_kv` 分支补入（参照 vLLM `scheduler.py:944-1148, 1277-1288`）：对齐后的 `local` 传给
     `get_num_new_matched_tokens`；
   - 支持 Mamba 分块对齐裁剪（`_mamba_block_aligned_split`）与 SWA bounded replay 回退（`_mark_prefix_replay`）；
   - 异步 H2D 记录 `_skip_zero_block_ids` 避开清零，并在 `ScheduleBatch.running` 中对续算块同样做 Mamba 对齐裁剪。
5. **统一 `KVCacheManager` 发布/恢复钩子（`kv/kv_cache_manager.py`）**：
   - 保留 Dense 专属快路径（`_has_private_decode_slot`、`release_replaced_hiradix_blocks`、`stash_hiradix_chunk`）
     在 `dense_kv=True` 下零开销运行；
   - 对 `not self.dense_kv` 合入 per-group `confirm_hiradix`（prompt-replay 与轮末检查点印章）、`_active_restore`
     零拷贝复用已有 GPU 依赖与缺失块分配、`get_computed_blocks_for_connector` 统一真值。

#### 3) L3 纯逻辑物理槽账本（[`ledger.py`](../agentinfer/scheduling/mori/ledger.py)、[`strategy.py`](../agentinfer/scheduling/mori/strategy.py)、[`program_cache.py`](../agentinfer/agentcache/mori/runtime/program_cache.py)、[`controller.py`](../agentinfer/agentcache/mori/runtime/controller.py)）

- **回归纯逻辑账本**：
  - 删除 `admission_room` 实时探池、`physical_room` / `physical_need`、`HybridKVAdmissionBudget` 与 L2
    `_waiting_fits_lifetime` 双重门禁；
  - 修复 active Program 重入无条件放行漏洞（需按新轮次 `prompt + max_tokens` 记账，并在 `observe_backend()` 对 Hybrid
    返回物理可用槽 `(gpu_blocks - 1, cpu_blocks - 1)`）；
  - 修复 [`ledger.py#L131-L134`](../agentinfer/scheduling/mori/ledger.py#L131-L134) 将 `shared_tokens` 硬编码归零的
    Bug，仅对 `kv_layout.shared_prefix_blocks` 计入已验证共享 Full 块抵扣（永不抵扣稀疏块）。
- **两档 SWA 记账口径供最终拍板**：
  - 公共基础：`P = ceil((t + 1) / B)`（Gemma `B=16, F=1`；Qwen `B=784, F=1`），
    `buffer_blocks = max(1, ceil(100 / B))`（Gemma `7`，Qwen `1`），Mamba `active_g = 3`（Qwen 异步共 `9` 槽）。
  - **方案 L3-1（推荐，Codex 全局共享瞬态 SWA 包络）**：
    每个请求扣 SWA 稳态 `5 × 66 = 330`（Mamba `9`），再按在途未完成 prefill 全局共享一份上限 `5,120` 槽瞬态预留
    （需在 chunk/pause 返回槽位前 prompt-trim 释放旧滑窗）。
  - **方案 L3-2（Opus 单请求保守 SWA 包络）**：
    `REASONING` 期每个请求直接计 SWA 峰值 `5 × 1,089 = 5,445`，转入 `ACTING` 后坍缩为 `5 × 65 = 325`。

| 容量验证场景 | 可用槽 (GPU / CPU) | **方案 L3-1 (全局 SWA 包络)** | **方案 L3-2 (单请求峰值 SWA)** | 预期并发与热态表现 |
| --- | ---: | --- | --- | --- |
| **Gemma Cell B (`80K`)** | `49,151 / 106,092` | 单轮 `5,331`；`7×80K + 5,120 = 42,437`（余 `6,714`）；P75(`94K`) 容 `7`、P95(`109K`) 容 `6`、Max(`118K`) 容 `5` | 单轮 `10,453`（稳态 `5,333`）；无共享 `4.2–5.7`，计入公共前缀共享后约 **`5–7` 并发** | 稳住 `~5–7` 并发且 HBM 留出大片热缓存；DRAM 约容 `16–30` 暖会话 |
| **Qwen3.8 (`80K`)** | `1,483 / 2,164` | 与 L3-2 一致：单轮 `113`；`80K` 理论 `13`，实载 P50–P90(`71–111K`) 容 **`10–13` 并发**（余大量热态空间）；`131K` 容 `8` | 同左（Qwen 无 SWA 组，全靠 `3×3=9` Mamba 槽） | 比 `07`（18 并发挤爆 HBM）健康，DRAM 容 `16–31` 暖会话 |

#### 4) L1 统一 `HiRadix` 缓存与驱逐（[`hiradix.py`](../agentinfer/agentcache/mori/engine/kv/hiradix.py)、[`offload.py`](../agentinfer/agentcache/mori/engine/kv/offload.py)、[`block_pool.py`](../agentinfer/agentcache/mori/engine/kv/block_pool.py)）

- **参考 SGLang URC 统一树结构**：
  - `RadixNode` 统一为 `device_groups`/`host_groups` + `device_mask`/`host_mask` +
    `device_full_children`/`host_full_children`；
  - `_TierIndex` 统一纳管 `unused` + `reclaimable_sparse` + `protected_sparse` + `full_leaves` + `full_duplicates`
    （Dense `sparse=()` 时对应集合全空、零额外开销）。
- **必须删除的 3 项 `v4.1` 退化机制**：
  1. **删除 `_queue_idle_checkpoint_stores`**（回到纯粹、低开销的按需淘汰写回）；
  2. **删除 Host `max_priority` 拦截与 `unbacked_overflow` 裸删稀疏块**
     （恢复 Dense 规则：GPU 淘汰有效页时，Host 无条件按自身最低优先级 `INACTIVE < IDLE < BUSY < SHARED` + LRU 腾换接收）；
  3. **取消普通 `PAUSE(INACTIVE)` 的 `force_cold=True`**
     （[`controller.py#L396`](../agentinfer/agentcache/mori/runtime/controller.py#L396) 统一为 `False`，
     只降优先级，不主动销毁可用 Checkpoint）。
- **混合注意力核心保留项（注意 Gemma 3 同样依赖稀疏尾块）**：
  - 经 vLLM 源码确认 Gemma 3 `SlidingWindowSpec.prefix_replay_tokens == 0`（bounded replay 仅适用于 DSV4.1 MLA），
  - 故 Gemma 3（`320` 块 SWA）与 Qwen3.8（`3` 块 Mamba）都必须在 `protected_sparse` 保护可执行尾块不被 Zone 0 吞噬；
  - 同时把已失效 Full 叶子与 `reclaimable_sparse` 排在 `protected_sparse` 之前回收。

### 9.3 Cell B 优先分阶段验证与消融路线

经 Opus 与 Codex 一致建议，**先跑通“洁净回归 Dense 基线”以锁定因果归因，随后紧接着在同一 Cell B 环境下做多点稀疏与原子段消融**：

1. **Stage 1（`v5.0` 纯净基线 — 仅跑 Cell B）**：
   - D2H 走 **Option A（纯淘汰触发 `writeback_inline` / `writeback_retired`）** + 最小 `active_checkpoints` 尾态/prompt-replay 保护；
   - 门禁：Dense 全量回归零退化；Cell B **0 崩溃、0 抢占、HBM ≥ 40%、回放 `0%-SM` < 10%**，
     Makespan 明确跑赢 Vanilla (`3,038.6 s`) 与 PT (`3,114.3 s`)。
2. **Stage 2（`v5.0-ablation-1` — Cell B 多点稀疏 + 小粒度协同淘汰消融）**：
   - 在树与 `active_checkpoints` 保留 **分叉/公共前缀点 + 每分支最近 2 轮（Last-2）稀疏 Checkpoint**，
     将单次原子损失粒度从 80K 缩小到单轮（Cell B 实测相邻轮增量中位仅 `598` tok ≈ `38` Full 块、
     P95 `6,052` tok ≈ `379` 块；多留 1 个 Host 检查点仅多占 `320` 槽，80K 暖池拟合从 `18` 仅降为 `17`），
     并配合 Full+State 尾部协同淘汰避免留存无效僵尸 Full 块。
3. **Stage 3（`v5.0-ablation-2` — 按需对比 Option B）**：
   - 若 Stage 2 显示纯淘汰内联写回稀疏块仍有可观同步 stall 或断链损失，再测试 **Option B**
     （轮末/分叉点异步轻量预写回缺失稀疏尾块，Gemma 最坏 `320 MiB`、Qwen `147 MiB`，
     同时保持 `has_pending_block_frees()` 免疫防停顿）。
4. **Stage 4（全量扩测）**：Cell B 达标并定型后，扩展运行 **Qwen3.8 AgentX** 与 Cell A 回归验证。
