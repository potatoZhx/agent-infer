# MORI Safe 混合注意力适配架构设计规范（分—总）

- **Version**: `v2.1`
- **Date**: `2026-12-09`
- **Base Dense Commit**: `acf04ca7f3e060cf558c74ff23227b026c4c1593`
- **Worktree / Branch / HEAD at Design**: `/data/zx/agent-kvc/.worktrees/mori-hybrid-safe` · `local/mori-hybrid-safe`
  (`299368c50c75ca62cc95eccfbaa6333eb9eb1ca4`)
- **Target Runtime**: `vLLM 0.31.0` (`/data/zx-envs/agentinfer-vllm-0.31.0`)

## 版本管理与更新规约 (Versioning Policy)

1. 本文档作为 MORI Safe 混合注意力适配的**唯一权威设计与演进账本（Living Spec）**。
2. 每次策略调整、参数/不变量修正、关键消融实验结论、或 P2/P3 里程碑变更时，**必须**：
   - 递增文档头 `Version`（小迭代/消融更新升次版本号 `v1.1`、`v1.2`；架构阶段切换升主版本号 `v2.0`）；
   - 在下表追加一条**只增不改历史**的记录，注明日期、对应代码提交/分支、变更摘要与触发证据路径；
   - 同步更新受影响章节与验收状态，避免任何设计决策或实验归因遗漏。

### 版本变更记录 (Changelog)

| Version | Date | Commit / Ref | 变更摘要与关键结论 |
| --- | --- | --- | --- |
| `v0.1` | 2026-12-07 | `df654630` (P0) | 初版 P0：验证 Gemma 3（Full+SWA）与 Qwen3.8（Full+Mamba `align`）双分支恢复 100% token 一致性与三单元 0 抢占；暴露 SWA `1089×5=5445` 幻影扣费、Qwen `remote_parking_cap=1` 丢 20.53M CPU 命中、P0 1,538 次超车尾延迟、以及未接 `HiRadix` 导致 `ProgramPlacement` 空转等问题。 |
| `v0.2` | 2026-12-08 | `72f55a8c` (P1) | P1 尝试引入 `ACTING` 稳态 SWA 扣费、默认开启 `aging_threshold_s=60.0` + `20s/40s` 软老化插队、`remote_parking_cap=4` 与 64 步延迟；实测确认 `aging=60s` + 冷请求倒挂插队在 Gemma A/B 与 Qwen3.8 上均导致热 HBM 命中塌方、Makespan/P50 显著恶化，从而确立 `aging_threshold_s=None` 硬约束。 |
| `v1.0` | 2026-12-08 | `968cf303` (Design) | 完成 Codex Sol + Codex Astra + 独立架构评审三方收敛：废除 Prefill/Decode 阶段拆分，改用 vLLM 双不等式真实物理峰值 + `HybridOccupancy` 反向索引；确认 `HybridHiRadix`（单页节点 + `boundary` 压缩边 + 多组副本集）与三向遍历（P2 自顶向下 / P3 双闭包 $O(\log L)$ + SWA/Mamba 从尾到头 + Priority-0 安全证明）；确定 P2 → P3 演进与发布门禁。 |
| `v1.1` | 2026-12-09 | `4e6d7dc` (P2 CPU GO) | 完成 P2 物理真相账本与无损公平调度实现：`HybridOccupancy`（物理反向索引 + D2H/adoption 通知）、`HybridKVAdmissionBudget`（双不等式 + 多分支共享去重 + 未到达采样兄弟 `_UnbornSibling` 预留）、`HybridHiRadix`（影子观测 + 精确重验证 `_revalidate_node`）、`HybridAdmissionQueue`（`aging_threshold_s=None` + 有界超车 + `_admit_hybrid_ready` 部分放行），以及已释放代际 `TERMINATED` 晚到子请求拦截。验证：P0/P2 CPU pytest `198 passed`、全量 CPU pytest `2442 passed, 46 skipped, 48 deselected`、`pre-commit` 全通过、Dense `acf04ca7` 零 diff，Codex Astra 第 7 轮审计给出 **GO**（允许进入 GPU 探针与 AgentX 基准；同时记录 2 项 P3 前需修复的 Minor：`Pinning the only ready alternate leaves stale Full nomination` 与 `direct Core ADD reopening cancelled attempt`）。 |
| `v1.2` | 2026-12-09 | `e0e9a8c` (P2 GPU 3-Cell) | 现场抓取并修复 Gemma 3 Cell B 上的 `HybridHiRadix` $O(L^2 \cdot W \cdot G)$ CPU 自旋（`admission_rank` 改只读 + 缓存 `node.full_ok` + $O(W)$ 采纳祖先失效 + 一次性分叉 `_offspine_hit_depth`），4,250 块 `EngineCore` 热回归降至 `0.218s`、P0/P2 CPU `207 passed`、Astra 第 10 轮 **GO**。完成全部 `04` 组 GPU 验证：Qwen3.8 64/32 全面超越（Makespan `6,306.90s` 胜 PT `6,845.13s` 8.5% / 胜 Vanilla `12,535.68s` 2.0×，Mean JCT `2,495.19s` 胜 PT `2,762.88s` 9.7%，`0` 抢占，`97.3%` SM，`105.94M` 外部命中，`KV>85%` 占 `77.9%`）；Gemma Cell A/B 均 `0` 抢占 `100%` 完成，但暴露 31% `0% SM` Python 逐块开销（65 步 `schedule` `614 ms/step`、`update_from_output` `223 ms/step`、`add_request` `484 ms/req`）与 `protect_bundle` 硬 `ref_cnt += 1` 钉死（Cell B 并发 `3.37 → 2.68`、HBM 命中 `-4.74M`）+ `5,445` 幻影 SWA 预留 + `bypass_quota` 误阻。 |
| `v2.0` | 2026-12-09 | `P3-Core` 设计定稿 | 完成 Pro/Opus 架构评审 + Codex Sol + Codex Astra 三方收敛：跳过一次性 P2.5 补丁，分两阶段落地 P3。**阶段 1（`P3-Core`）**：用无硬 `ref_cnt += 1` pin 的 `HybridMoriBlockPool`（平坦 `block_id` 数组 + 增量 $O(\Delta)$ fence + `CacheClass` 软驱逐）替代 `HybridOccupancy` 双池勾子，取消 `cpu_pool` 逐块拦截；将 `HybridHiRadix` 同步更新前移至请求完成/驱逐边界；以“剩余 Prefill 超调受全局 `max_in_flight_tokens` 上限封顶 + 稳态 `66` 块/组 SWA”替代单请求 `5,445` 幻影税；修复热 `ACTING` 归来误烧 `bypass_quota` 与未调度 `held` 误锁；目标在保证 0 抢占/0 死锁下先把 Python 开销压至 `<1%`（`>=94%` SM）并全三单元超越 Vanilla 与 PT。**阶段 2（`P3-Offload`）**：叠加选择性边界 SWA/Mamba 异步 `write_back` 与 GPU-Full + DRAM-State 分歧单边恢复。 |
| `v2.1` | 2026-12-09 | `299368c` (`P3-Core` GPU `05`) | 落地 `P3-Core` 全量代码与 Fairness 闭环（`HybridMoriBlockPool` + 全局 SWA 超调包络 + `shared_sparse_refs` 单次抵扣 + 独立 `MAX_HOT_HOLD_BYPASSES=16` 热超车上限 + `PlainWaiter` 统一公平队列 + `REQUEST_FINISHED` hold 释放 + 非分块 `hold_peer_quantum` 唤醒），CPU 全量 `683 passed`（`schedule` 中位 `0.898 ms`、`update_from_output` 中位 `0.192 ms`）、Dense `acf04ca7` 零 diff、Astra 第 8 轮 **GO**、Gemma/Qwen `05` 探针 100% parity。GPU `05` 实测：Gemma Cell A/B CPU 停顿消除，Makespan 较 `04` 缩短 **36%**（Cell A `2,966.06s` / JCT `1,138.70s` / P95 `7.22s`；Cell B `3,809.49s` / JCT `1,530.60s` / 并发 `7.29` / `KV>85%` `54.3%`），`0` 抢占；Qwen3.8 `05` 在 GPU 7 运行中（`@386/2151` 并发 `15.26`、预热后 `100.0%` SM、`0` 抢占）。同步定位导致 Gemma/Qwen HBM 命中塌方 95%–100%（Cell B HBM 命中 `65.28M → 1.72M`、H2D load `5.23M` 块）的直接 Bug：`hybrid.py` `protect_bundle` 仅将 `Full` 组保护至 `ACTING_FULL`，遗漏 SWA 64×5 尾窗与 Mamba 3 块检查点导致其留在 `Tier 0.raw` 遭优先淘汰。 |

---

## 1. 目标、硬约束与实验基线证据

### 1.1 设计目标与硬约束

1. **硬约束一（绝对禁用硬老化踢热 holder）**：所有后续混合配置必须严格保持 **`aging_threshold_s=None`**。
   严禁使用 `drain_holder` / `age_holder` 周期性驱逐热 HBM Program；同时移除 P1 在
   [profile.py](file:///data/zx/agent-kvc/.worktrees/mori-hybrid-safe/agentinfer/agentcache/mori/serving/profile.py#L102)
   中注入的 `60.0` 默认值，以及
   [strategy.py](file:///data/zx/agent-kvc/.worktrees/mori-hybrid-safe/agentinfer/scheduling/mori/strategy.py#L409-L435)
   中在 `20s/40s` 把冷到达（`urgent_new`）插到所有热 `returners` 之前的局部性倒挂逻辑。
2. **硬约束二（Dense 路径零退化隔离）**：受保护的 Dense `acf04ca7` 核心引擎文件必须保持与基线
   `acf04ca7f3e060cf558c74ff23227b026c4c1593` **零 diff**：
   - `agentinfer/agentcache/mori/engine/scheduler.py`
   - `agentinfer/agentcache/mori/engine/schedule_batch.py`
   - `agentinfer/agentcache/mori/engine/connector.py`
   - `agentinfer/agentcache/mori/engine/vllm_compat.py`
   - `agentinfer/agentcache/mori/engine/kv/`（全目录）
   所有混合注意力扩展一律通过新增独立混合模块或子类实现。
3. **硬约束三（不变量与正确性底线）**：
   - **零容量引发抢占**（Zero capacity-induced running preemptions）、**零死锁**（含 `#65938` 远程 H2D 占坑死锁）；
   - **100% 精确恢复一致性**：Gemma 3 与 Qwen3.8 双分支（及 P3 纯状态恢复）探针必须实现与冷启动/原生引擎逐 token
     ID 一致（greedy parity）。
4. **性能目标（AgentX 三单元早期快速迭代）**：在 **Gemma 3 12B IT 40/20 Cell A**、**Gemma 3 12B IT 40/20 Cell B**、
   **Qwen3.8-27B 64/32** 上同时决定性超越 **Vanilla vLLM** 与 **Progress-TTL (PT)** 的 **Makespan** 与 **Mean
   Program JCT**，并将 TTFT P95/P99 尾延迟控制在合理水平。

### 1.2 实验环境配置与已观测基线汇总

- **Gemma 3 12B IT (Full + SWA, 1 Full + 5 SWA 组, `B=16`, `W=1024`, 1 MiB/slot)**：
  - **Cell A**（`gpu_util=0.92`, `106,674` 可用物理槽, AgentX 40/20）
  - **Cell B**（`--kv-cache-memory-bytes 51539607552` = 48 GiB, `49,151` 可用物理槽, AgentX 40/20）
- **Qwen3.8-27B (Full + GDN/Mamba `align` 模式, `FP32` temporal state, 1 Full + 3 Mamba 组, `B=784`, 49 MiB/slot)**：
  - **64/32**（`gpu_util=0.885`, `1,483` 可用物理槽, AgentX 64/32）
- 公共引擎参数：`enable_prefix_caching=True`、`enable_chunked_prefill=True`、`max_num_batched_tokens=8192`、
  `async_scheduling=True`（`max_in_flight_tokens = 16,384`）、Host DRAM ~`111.25 GB`
  （`HOST_BYTES = 111_247_360_000`）。

| 负载单元 | 对照臂 | Makespan | Mean JCT | TTFT P50 / P95 / P99 / Max | Preempt | 峰值 KV 占用 | Local Hits / Ext Hits / Load Blks |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **Gemma3 Cell A** | Vanilla (hist) | 2,886.75s | 1,100.16s | 0.45s / 7.83s / 24.22s / 51.60s | — | — | — |
| | PT (hist) | 2,917.22s | 1,134.89s | 0.48s / 9.12s / 24.01s / 50.98s | — | — | — |
| | Old MORI (hist) | 5,410.56s | 1,989.41s | — | — | — | — |
| | **P0 (`df65463`)** | **2,864.25s** | **1,081.08s** | **0.40s** / 27.97s / 144.20s / 571.32s | **0** | 53.96% | 81.73M / 3.16M / 214,158 |
| | **P1 (`72f55a8`, aging=60s)** | 3,166.94s | 1,231.84s | 2.72s / 39.23s / 61.53s / 69.61s | **0** | 53.51% | 59.58M / 17.85M / 1,187,703 |
| | **P2 (`e0e9a8c`, `04`)** | 4,621.86s | 1,922.84s | 5.56s / 149.57s / 257.81s / 437.02s | **0** | 75.9% (`0% SM` 30.7%) | 77.61M / 4.56M / 306,091 |
| | **`P3-Core` (`299368c`, `05`)** | 2,966.06s | 1,138.70s | 0.91s / **7.22s** / **21.93s** / **50.67s** | **0** | 93.2% (`SM` 74.4%, `0%` 20.4%) | 3.88M / 79.64M / 5,324,699 |
| **Gemma3 Cell B** | **Vanilla** | **3,038.60s** | **1,191.28s** | 8.44s / 22.63s / 31.10s / 55.33s | 15 | 99.89% | 11.91M / 68.44M / 4,607,136 |
| | **PT** | 3,114.32s | 1,238.78s | 0.56s / 60.01s / 305.78s / 315.45s | 1 | 98.38% | 26.63M / 55.88M / 3,734,411 |
| | **P0 (`df65463`)** | 3,415.42s | 1,413.19s | **0.37s** / 95.34s / 490.34s / 1,913.89s | **0** | 58.17% | 70.02M / 17.10M / 1,142,513 |
| | **P1 (`72f55a8`, aging=60s)** | 4,045.88s | 1,646.42s | 23.01s / 71.06s / 80.28s / 92.40s | **0** | 58.34% | 19.88M / 53.01M / 3,544,602 |
| | **P2 (`e0e9a8c`, `04`)** | 5,949.74s | 2,587.77s | 6.66s / 458.16s / 692.98s / 752.11s | **0** | 91.2% (`KV>85%` 1.0%, `0% SM` 31.5%) | 65.28M / 19.16M / 1,278,877 |
| | **`P3-Core` (`299368c`, `05`)** | 3,809.49s | 1,530.60s | 7.02s / 62.70s / 94.28s / 132.66s | **0** | 96.9% (`KV>85%` 54.3%, `SM` 73.8%) | 1.72M / 78.39M / 5,231,902 |
| **Qwen3.8 64/32** | Vanilla (hist `vllm-03`) | 12,535.68s (208.9m) | 5,583.20s (93.1m) | 93.07s / 163.01s / 178.50s / 196.30s | 55 | — | — / 56.18M / — |
| | PT (hist `pt-04`) | **6,845.13s** (114.1m) | **2,762.88s** (46.0m) | 1.99s / 313.69s / 328.02s / 344.53s | 23 | — | — / 101.33M / — |
| | SGLang MORI (`candidate-05`) | 7,534.7s (125.6m) | 3,040.6s (50.7m) | 6.48s / — / 948.57s / — | 259 | — | — / 112.56M / — |
| | **P0 (`df65463`)** | 7,643.98s (127.4m) | 3,200.50s (53.3m) | **1.46s** / **106.07s** / 1,454.93s / 4,912.84s | **0** | 96.16% | 24.94M / 92.64M / 121,865 |
| | **P1 (`72f55a8`, 75% 中断)** | ~9,180s @ `5018/6720` (外部 `SIGTERM` @ 17:00:02) | — | 临时群体 P50 `122.05s` / P95 `201.39s` / P99 `218.13s` / Max `228.24s` | **0** | 96.36% | 0.62M (0.5%) / 21.96M / 29,091 |
| | **P2 (`e0e9a8c`, `04`)** | **6,306.90s** (105.1m) | **2,495.19s** (41.6m) | 10.41s / 224.77s / 299.23s / **343.24s** | **0** | 95.2% (`KV>85%` 77.9%, `SM` 97.3%) | 25.10M / **105.94M** / 139,355 |
| | **`P3-Core` (`299368c`, `05` 运行中)** | `@386/2151` (`08:49`) | 进行中 | 进行中 | **0** | 均值 83.6% (`SM` 预热后 100.0%, `Run` 15.26) | 实时 log: `Prefix 0.0%`, `Ext 78.8%` |

> 精确恢复探针：`probe-gemma3-restore-{01,02}`（`cold_parity == hbm_parity == restored_parity == True`，
> 32-token greedy 一致，`398` 块恢复、`1,248` 外部命中）与 `probe-qwen38-branches-{01,02}`（双分支同时自 Host
> 恢复 12,544-token 共同边界，各 `19` 块，16-token greedy 与冷启动一致）在 P0/P1 均已通过。

### 1.3 P0 / P1 根因归因总览

1. **SWA 16.75× 幻影税（Gemma Cell B 仅用到 ~58% 显存）**：每个 `REASONING` Program 被按
   `max_admission_blocks_per_request` 扣取 `1,089 × 5 = 5,445` SWA 槽（5.32 GiB），而稳态运行每请求实际仅持
   `65 × 5 = 325` 槽（325 MiB），严重挤压并发度。
2. **Hard Aging (`60s`) + 冷请求倒挂插队 (`20s/40s`) 摧毁局部性**：P1 将热 HBM holder 踢向 CPU 并允许等待
   `>=40s` 的冷请求越过所有热 `returners`，造成 Gemma Cell A 局部命中少 `22.1M`、Cell B 少 `50.14M`、Qwen
   局部命中跌至 `0.5%`，H2D 暴涨 `3.1×–5.5×`。
3. **`remote_parking_cap=1` 与车道拒载**：P0 单车道满时返回 `(0, False)` 骗过调度器，使 Qwen3.8 上 `274`
   个请求丢弃 `20.53M` CPU 命中退化为冷算。
4. **`HiRadix` 缺席导致的缓存空转**：P0/P1 绕过了 MORI `HiRadix`，仅靠逻辑字典维护 `ProgramPlacement`
   （`BUSY/IDLE/INACTIVE`），底层 `BlockPool` 仍是盲全局 LRU，且 `SimpleCPUOffloadConnector(lazy_offload=False)`
   盲目拷贝全部历史 SWA 与未收敛状态。
5. **共享前缀零记账与无界 SJF 超车**：`shared_tokens=0` 把多分支共享树按 $N$ 倍重复扣费；P0 下小请求在三单元
   分别产生 `383 / 774 / 1,538` 次超车，造成数千秒的 Max TTFT。

---

## 2. 底层机制与外部方案核实

### 2.1 vLLM 0.31.0 Hybrid KV 物理池机制

- 同一引擎所有 `kv_cache_groups` 共享**唯一**物理 `BlockPool`
  （[kv_cache_coordinator.py](file:///data/zx-envs/agentinfer-vllm-0.31.0/lib/python3.12/site-packages/vllm/v1/core/kv_cache_coordinator.py#L96-L102)），
  通过 `unify_kv_cache_spec_page_size()` 将各组物理页对齐为相同的 `page_size_bytes`。
- 单个物理 `KVCacheBlock` 只属于**某一个 `kv_cache_group_id`**（索引键为 `(BlockHash, kv_cache_group_id)`，
  不是“一个物理块装所有层/所有状态”）。
- 上层 `HybridKVCacheCoordinator` 调度各类 `SingleTypeKVCacheManager`（`FullAttentionManager`、
  `SlidingWindowManager`、`MambaManager`）各自维护分叉/滑窗/null-padding 块表与跨组前缀交集；下层
  `BlockPool.get_new_blocks()` 仅维护一条全局双向链表 LRU，驱逐时不区分 Full KV、SWA 窗口还是 Mamba State。

### 2.2 Progress-TTL (PT) 混合注意力记账实况

- 核对
  [agentinfer/agentcache/core/scheduler.py](file:///data/zx/agent-kvc/.worktrees/mori-hybrid-safe/agentinfer/agentcache/core/scheduler.py#L148-L413)
  与
  [agentinfer/scheduling/progress_ttl/strategy.py](file:///data/zx/agent-kvc/.worktrees/mori-hybrid-safe/agentinfer/scheduling/progress_ttl/strategy.py#L1454-L1503)：
  - PT 把 `total_kv_tokens = kv_cache_config.num_blocks * block_size`（忽略 4 组/6 组共池除数，例如将 Gemma Cell B
    49,152 槽报成 `786,432` token），把真实物理 `usage()` 乘以该总值当作 `native_used_kv_tokens`，再**直接加上 1×
    逻辑上下文长度估算的 `ACTING` 与 `waiting` 需求**。
  - 这导致 PT 在准入阶段**系统性低估**冷混合请求的实际多组槽需求（漏算 5,445 SWA 入口峰与 Mamba 槽），在 Gemma Cell B
    引发 `1` 次抢占、在 Qwen3.8 引发 `23` 次抢占。

### 2.3 Marconi / FlashStates / SGLang URC 与 vLLM 0.31.0 差异

- **Marconi 与 vLLM 0.31.0**：vLLM 0.31.0 仅合入了 **Marconi-style 准入（PR `#37898`）**——在
  `get_computed_blocks()` 发现 Full 命中领先稀疏组时标记 `shared_prefix_boundary`
  （[kv_cache_manager.py](file:///data/zx-envs/agentinfer-vllm-0.31.0/lib/python3.12/site-packages/vllm/v1/core/kv_cache_manager.py#L275-L318)、
  [scheduler.py](file:///data/zx-envs/agentinfer-vllm-0.31.0/lib/python3.12/site-packages/vllm/v1/core/sched/scheduler.py#L521-L524)），
  让 prefill 在共享分叉点停顿物化 checkpoint；vLLM **并未集成** Marconi（MLSys 2025）的 FLOP-效用淘汰算法或
  FlashStates（2026.11）的 `unit_gds` 整态原子淘汰，驱逐层依然是盲 LRU。
- **SGLang `UnifiedRadixCache`（URC）**：采取**单棵逻辑前缀树 + 多组件（`FULL`/`SWA`/`MAMBA`）节点侧车 + HiCache
  跨层解锁 + `Session-Aware Eviction` + 纯辅助组件 H2D 补齐**；是我们扩展 `HiRadix` 的直接架构参照。

### 2.4 `remote_parking_cap`（vLLM `#65938` 死锁防护）

- 异步 H2D（`SimpleCPUOffloadConnector`）会先在 GPU 预分配并 pin 住目标块，令请求停在 `WAITING_FOR_REMOTE_KVS`
  态等待 DMA ACK 后再恢复计算。
- 若不限制同时处于该态的并发数，大量停靠请求会把 GPU 空闲槽占满却无法推进各自尾段预填/解码，引发池死锁
  （vLLM `#65938`）。`remote_parking_cap` 即“同时允许停靠占坑的异步 H2D 车道上限”，需同时满足
  “目标槽 + 续跑 runway + 水位”三重防线，并配合满车道非阻塞延后以避免退化为冷计算。

---

## 3. “分”——7 大模块 18 项细粒度问题拆解

### 模块 A：混合容量建模与统一计量单位

- **A1. 物理容量计量单位抽象**：抛弃 token 口径，以物理槽 `slot`（通用形式为跨组最大公约单位
  $u = \gcd(\{b_g\})$ 与权重 $w_g = b_g / u$，vLLM 统一页池下 $w_g \equiv 1$）分别建模 HBM 与 DRAM 净可用容量。
- **A2. 不同注意力组的驻留语义抽象**：将 `Full`（线性前缀持续依赖、可任意块复用）、`SWA`（有界尾窗连续块、
  滑出窗口即失效）、`Mamba`（常数级活跃/状态槽、仅在已物化对齐边界可恢复）建模为统一组契约，不写死模型特判。

### 模块 B：Program 全生命周期真实物理记账

- **B1. 废除 Prefill/Decode 阶段拆表，采用统一物理峰值不变量**：准入必须覆盖整个推理周期；按 vLLM 分配器实际
  双检查（`full_sequence_must_fit` 入口峰与 `remove_skipped_blocks` 后步进增长）核定真需求。
- **B2. `REASONING` 瞬态在途预算 vs `ACTING` 静态可命中包区分**：仅区分“仍在推进/未完结且受原生入口门限约束的
  活请求”与“已停留在 `ACTING`、仅需保留其对齐可命中包的 Program”；不按未证实的阶段切换虚减 `REASONING` 预算。
- **B3. 多分叉 / Sub-agent 树状并集与物理去重记账**：依托 `HybridOccupancy` 反向索引维护活跃 Program
  物理槽并集 $U$，让共享前缀自然只计 1 次，且精确计量新增分支边际增量 `delta_blocks`。
- **B4. 账本与原生 `BlockPool` 事件级闭环校准**：把未哈希私有页、Mamba 原地状态槽、在途 DMA 目标槽、CoW
  延迟释放全部入账，逐事件核对 `num_gpu_blocks - 1 - get_num_free_blocks()`，消除账本漂移。

### 模块 C：`aging_threshold_s=None` 下的准入排序与无损防饥饿

- **C1. 禁用硬老化踢热 holder 与倒挂插队**：删除 `60s` 默认值与 `20s/40s` 冷插队逻辑，封堵
  `drain_holder` / `idle_displacement` / `emergency_relief` 误踢热 HBM 路径。
- **C2. 有界超车与自然释放配额（Bounded Overtaking）**：允许常规情况下按可用前缀 LPM + 恢复成本排序保护热
  `returners`；一旦队头可行等待者连续被超车次数触及配额上限，节流自由 backfill
  并把自然释放出的物理槽定向让渡给该老化等待者（年龄跨重试保留，仅在发出首个正向计算量子后清零）。
- **C3. 准入部分放行与混合门控对齐**：将 `_admit_hybrid_ready` 从“全有或全无”改为按序部分准入（只要满足双不等式
  即逐个放行/恢复），对齐三层（HBM / DRAM / Cold）真实增量成本。

### 模块 D：扩展 MORI `HiRadix` 的混合多级缓存架构

- **D1. 保持 MORI `HiRadix` 单页节点 + `boundary` 压缩边 + 多组副本集**：每 `HybridRadixNode` 仍对应 1 token-page
  （`block_hash` 键），`boundary=True` 仅保留作为分叉/匹配端点逻辑边切分标记；每节点按 `group_id` 持有
  `device_groups[g]` 与 `host_groups[g]` 物理副本集。
- **D2. 前缀树 + 物理槽反向索引双视图协同**：`HybridHiRadix` 负责内容定位、可用边界判定、依赖闭包与驱逐顺序；
  `HybridOccupancy` 负责全部已分配物理槽的生命周期与所有权计费；P3 通过独立子类 `HybridMoriBlockPool` /
  `HybridMoriKVCacheManager` 正式接管双池分配与淘汰。
- **D3. 混合写策略（异步驱逐 `write_back` + 关键 State 保底）**：以非阻塞 fence 的异步 `write_back` 为核心，跳过
  Gemma 非边界历史 SWA 块；对 Mamba 不可变对齐边界状态严格遵守 CoW 与 last-writer fence 后捕获落盘，避免原地覆写
  丢状态。

### 模块 E：混合感知的保护、驱逐与垃圾清理策略

- **E1. `CacheClass` (`BUSY / IDLE / SHARED / INACTIVE`) 真实物理落地**：结束 P0/P1 物理空转，按 MORI
  语义真正保护热交互与共享祖先页。
- **E2. 三向遍历匹配与严格无空洞闭包**：Full 校验无空洞（P2 自顶向下；P3 严格叶优先淘汰保 `HBM` 与 `HBM ∪ DRAM`
  双单调前缀闭包实现 $O(\log L)$ 二分）+ SWA/Mamba 从尾到头匹配 + 叶向根驱逐。
- **E3. Priority-0 垃圾桶与整态原子淘汰安全证明**：扫描时仅提名死块，实际驱逐前在物理层面重验证零引用、
  分支子树闭合及跨层（`HBM ∪ DRAM`）无更深依存点（保留共享主干与 GPU-Full+DRAM-State 恢复机会）。

### 模块 F：异步 H2D 传输与原生调度器协同

- **F1. 有界 H2D 车道与非阻塞延后**：守住 `remote_parking_cap`、目标槽 + 续跑 runway + 水位 + sequence slot 校验、
  非阻塞延后（避免退化冷算）以及 mid-H2D cancel/fail 在 fence 处安全退槽。
- **F2. 分歧局部命中下的纯 State/SWA H2D 补齐（P3）**：支持 GPU Full 到 $T$、仅 $T$ 处 3 块 Mamba 状态
  （147 MiB）或 64/325 块 SWA 尾窗在 DRAM 时提交独立状态读回意图与独立恢复边界，消灭
  “缺 3 块状态拖垮整段 Full KV”悬崖。
- **F3. Mamba `align` 契约与调度预算解耦**：正确处理 `8192 % 784 != 0` 的非整除步长预算、`cached_blocks_this_step`
  同父步生产者等待（不阻塞后方独立请求）、以及 `needs_kv_cache_zeroing` 安全处理。

### 模块 G：全局闭环、零退化与归因可观测性

- **G1. 双重护栏**：自动化 CI 验证 Dense `acf04ca7` zero-diff、`HybridOccupancy` 与 `BlockPool` 逐事件零误差对账、
  三类 GPU 恢复探针（含纯 State）100% parity。
- **G2. 细粒度逐请求阶段归因**：按请求与按步骤记录 `router_wait`、`bypass_count`、`h2d_wait`、`deferred_steps`、
  `cold_fallbacks`、`priority0_reclaims`、`bytes_copied`、以及 Cell B 有效计算期间 `KV > 85%` 占比，确保每项优化都
  可定量归因。

---

## 4. 核心技术决策与数学不变量（三方收敛结论）

### 4.1 统一物理计量单位与真实峰值准入（不拆 Prefill/Decode）

1. **统一计量单位**：在全模型共享统一页大小的 vLLM 池上，1 个物理 `slot` 即跨组最小计量单位（一般化为
   $u = \gcd(\{b_g\}),\; w_g = b_g / u$）。
2. **双不等式物理准入合约**（映射
   [kv_cache_manager.py](file:///data/zx-envs/agentinfer-vllm-0.31.0/lib/python3.12/site-packages/vllm/v1/core/kv_cache_manager.py#L519-L575)
   真实执行顺序）：对任一待放行或待推进的转移，必须同时满足：
   $$A_{\text{ISL}} + W + R_{\text{ISL}} \le F_{\text{before\_reclaim}}$$
   $$A_{\text{step}} + W + R_{\text{step}} \le F_{\text{after\_reclaim}}$$
   其中 $A$ 为协调器针对实际命中与目标端点的增量多组槽需求，$W$ 为等待/抢占水位，$R$ 为未在占用并集 $U$
   中体现的活跃未决承诺（如在途 H2D 续跑 runway、已承诺出窗增长），$F$ 为对应时机物理可用自由块。
3. **三项源码级反例与纠偏**：
   - **反例 1（Gemma 3 不能只全局扣 1 份 5,120 块）**：在 6 条 111,984-token 冷请求测试中，即使批级在途总 token
     只有 16,384，第 6 条冷请求在进入第 69 步时仍必须通过原生 `full_sequence_must_fit` 入口检验（即时需求
     $6999 + 5\times 1089 = 12,444$ 块），而当时 `free = 6,791`，若上层只全局扣 1 次 5,120 就会做出虚假放行承诺。
     正确口径：
     - **对尚未完成入口分配或仍在推进的活跃分支**：真实校验原生入口门槛 $p + 5\min(p, 1089)$ + 活跃表实时占用；
     - **对已停留在 `ACTING`、仅保留本地可命中包的 Program**：只计其真实可命中最小包 $k + 5\min(k, 64)$（Gemma 3
       每 SWA 组需末端连续 $\lceil(1024-1)/16\rceil = 64$ 块）。
     - 注：Cell B 共 49,151 可用槽，`>85%` 利用率意味着空闲 `<= 7,372` 槽；此时新冷 111K 请求（需 12,444 槽）
       无法瞬时入场，高利用率来自已驻留高共享并发 + 热命中恢复 + 合规自然释放后稳态推进。
   - **反例 2（Qwen3.8 异步调度单请求 Mamba 包络是 3 状态，不是 2 状态）**：在 `MambaManager.allocate_new_blocks`
     内存模拟（`chunk=7840`, `AsyncScheduler` 两批在途）中，当已结算位置 `7,840` 仍在作为前一步源状态读取、
     新一步已发至 `23,520` 时，单组非空状态索引同时为 **`[9, 19, 29]` 共 3 个槽**。故 Qwen3.8 单并发孩子严格包络为
     **$p + 3\min(p, 3)$（至多 $p + 9$）**，而非 $p+6$；已驻留 `ACTING` 可命中包为 $k + 3$。
   - **反例 3（不能只数已哈希前缀树节点当 HBM 占用）**：未哈希 prefill/decode 私有页、原地推进的 Mamba
     running state、在途 DMA 目标槽与 CoW 延迟释放块均占用真实 HBM 槽，必须全部纳入全局不可复用并集 $U$。
4. **活性义务（Liveness Obligation）**：存在可执行请求时，池中必须留有至少一个可发出正向对齐计算量子的资源通道
   （含 sequence slot），尤其是停靠中的 H2D 传输绝不可消耗其自身 ACK 后推进首步计算所需的最后余量。

### 4.2 `HybridHiRadix` 节点模型、逻辑压缩边与 `HybridOccupancy` 双视图记账

1. **沿用 Dense `HiRadix` 的逻辑压缩边表达**：
   - `HybridHiRadixNode` 保留**每节点对应 1 个逻辑页（`BlockHash` 键，写入全局索引 `pages[block_hash]`）** 与
     `boundary: bool` 语义：无分叉连续页构成一条逻辑压缩边，仅在分叉插入（`publish`）或边内局部命中截断
     （`_finish_touch`）时设 `boundary=True`；匹配沿用整边更新 `accessed` 时钟，淘汰沿用叶向 `boundary`
     节点整体向上推进（`visit_eviction_edges`）。
   - **严禁**在每个 Mamba checkpoint 或每个 SWA 页上都设置 `boundary=True`，以免打碎逻辑压缩边；SWA/Mamba
     的可用边界与覆盖度作为**节点按组元数据**直接通过 `pages[block_hash]` 访问，支持“非 `boundary`
     内部节点可作为有效恢复边界”以及“结构叶子未必具备可执行状态”。
2. **节点按组多副本存储（Replica Sets）**：
   - 由于 vLLM 允许同一 `(block_hash, group_id)` 存在多个物理副本或同一物理块关联多组哈希，节点保存按 `group_id`
     索引的**物理副本集合** `device_groups[g]: dict[int, KVCacheBlock]` 与 `host_groups[g]: dict[int, KVCacheBlock]`
     （以 `block_id` 为键），替代旧版单一 `device/host` 字典；`_TierIndex` 按物理 `block_id -> (node, group_id)` 映射。
3. **`HybridOccupancy` 物理反向索引与增量并集记账**：
   - 与 `HybridHiRadix` 同模块共存的物理账本，索引键为 `(tier, pool, block_id, alloc_gen)`。
   - 物理块分配瞬间即入账（无论是否已有 hash），记录 `owner_programs: set[ProgramRef]`、`ref_cnt`、`dma_pins`、
     `protected`、`cow_pending`。
   - **复杂度**：
     - 任意所有权变化（$0 \leftrightarrow 1 \leftrightarrow 2+$ 拥有者）以 **$O(1)$** 增量维护
       `active_union_blocks`、各 Program 的 `exclusive_blocks`、`shared_blocks = held - exclusive` 与
       `reclaimable_blocks`——天然实现多分支/Sub-agent 共享前缀去重并集记账；
     - 边界摘要沿改动脉络最多 **$O(\text{depth})$** 更新；
     - 支持随时与 `num_gpu_blocks - 1 - get_num_free_blocks()` 执行逐事件零误差对账。

### 4.3 三向遍历算法、Full 严格无空洞闭包与 Priority-0 垃圾清理安全证明

| 遍历环节 | 方向与算法 | P2 与 P3 差异及复杂度 |
| --- | --- | --- |
| **1. Full 连续性校验** | 保证从 root `0` 到截断点 `max_full_len` **严格无空洞** | **P2（原生 LRU 可在中部打洞）**：必须从 `0` **自顶向下顺序扫描**至首个缺失 Full 块（混合 HBM+DRAM 报价亦须逐页验证含接缝处连续性）。**P3（`HybridHiRadix` 托管淘汰）**：执行双前缀闭包不变量（见下），对 HBM 与 `HBM ∪ DRAM` 单调谓词直接**尾部直探 + $O(\log L)$ 二分定位**。 |
| **2. SWA / Mamba 状态查找** | 从 `max_full_len - 1` **从尾到头（Right-to-Left）反向扫描** | 与原生 `SlidingWindowManager`/`MambaManager` 一致：**Gemma 3** 找最深全 5 组连续覆盖 `>=64` 块边界（缺口则重置连计数，允许 root 处短前缀），112K 热序列仅需 **~64 次探针**（对比全长 ~7,000 次提升 **~109×**）；**Qwen3.8** 找最深对齐且全 3 组 Mamba 检查点就绪边界，热续轮仅需 **1 次探针 ($O(1)$)**。 |
| **3. 缓存驱逐** | 从结构叶子 **由下而上（Bottom-Up）** 向 `boundary` 父节点推进 | 保护“最大可执行边界 + 其跨组依赖闭包”不被拆散驱逐。 |

#### ① P3 双重 Full 前缀闭包不变量（消除 HBM → DRAM 过渡断层）

在跨 HBM `[0, h)` 与 DRAM `[h, f)` 分级场景下，DRAM 若只存后半段 `[h, f)` 则本身在根部存在空洞。因此 P3
明确确立并维护两条严格闭包不变量：

1. **HBM 自身满足 Full 前缀闭包**：节点 $v$ 的 Full 组在 HBM 存在 $\implies$ $v$ 的所有祖先节点 Full 组均在 HBM
   存在（即 HBM 覆盖必为连续前缀 `[0, h)`）。
2. **`HBM ∪ DRAM` 并集满足 Full 前缀闭包**：节点 $v$ 的 Full 组在 `HBM ∪ DRAM` 存在 $\implies$ $v$ 的所有祖先节点
   Full 组均在 HBM 或 DRAM 存在（即联合覆盖必为连续前缀 `[0, f)`，且绝不出现 `HBM -> DRAM -> HBM` 倒挂：恢复或写回时
   遵循祖先先就绪、最后一个覆盖副本严格按后代优先跨越**全部分支与所有锚定在 HBM 上的 Host 后代**依次退休，源块必须
   保持到目标 ACK 完成；任何异常失效在下次查询前原子撤回受影响子树覆盖）。

#### ② Priority-0 垃圾桶（顺带驱逐无效/僵尸块）的安全证明准则

反向扫描失配时**只可“提名”候选垃圾块**；真正从 Priority-0 垃圾桶（优先级高于普通活跃叶子、且不做 D2H 写回）
回收任一物理副本前，必须同时通过以下**物理副本级证明**：

1. **状态与生成代校验**：`alloc_gen` 仍匹配、`ref_cnt == 0`，且无任何活跃请求引用、DMA pin、CoW 保留、
   `_reuse_watchers` 或策略保护。
2. **Full 副本在 `(k, max_full_len)` 区间内**：
   - 满足**全子树叶优先闭合**：所有结构子节点均为空、已标死或已先于本节点入桶淘汰（彻底保护兄弟分叉对共享主干的引用）；
   - 且**整个子树在 `HBM ∪ DRAM` 上没有任何存活混合端点**：不存在后代节点持有 Mamba 检查点（含**仅在 DRAM
     存活**的检查点，以保护分歧纯 State 补齐机会），也不存在被某个更深边界所需的连续 `>=W`（64）或根锚定 SWA 窗口。
3. **SWA / Mamba 稀疏副本**：满足以下之一才可入桶：
   - 同一 `(hash, group)` 已有另一等价就绪副本足以支撑全部现有可用边界；
   - 其 `HBM ∪ DRAM` Full 祖先前缀已断裂；
   - （SWA 页 $j$）在整个树中没有任何后代路径能在边界 `[j, j+63]` 内形成有效窗口（最大连续长度 `<W` 且起点深度
     `>0` 且无 pinned 后代）。
   **凡依赖关系无法完全证明者，一律保留在常规驱逐队列中按 `CacheClass` 与 LRU 处理**（P2 阶段仅记录与核对提名指标；
   P3 正式消费 Priority-0 桶）。

### 4.4 MORI 调度执行与混合异步写回策略

- **为何必须演进至 MORI 原生调度，又不能直接复用 Dense `MoriScheduler`**：
  - Dense `MoriScheduler._prefer_prefill` 以 token 算术（`free_blocks * page`）扣减余额、强制
    `step_budget % block_size == 0`（Qwen3.8 上 `8192 % 784 = 352 != 0` 直接抛错）、按 `len(blocks) * page`
    转换命中长度（SWA/Mamba 的 null padding 会导致错算）、且 `MoriHiCacheController.request_finished_all_groups`
    直接交空列表丢弃混合边界手递状态。
  - Dense `inline_eviction_writeback` 采用同步等待拷贝完成的策略，会把 DMA 延迟直接堵在调度线程路径上。
- **收敛方案（P3 新增 `HybridMoriScheduler` + `HybridMoriHiCacheController`）**：
  1. **调度编排**：沿用 MORI 精神（基于 `HybridHiRadix` 可用前缀的 LPM 排序 + 重复冷请求延后 + `CacheClass` 保护 +
     safe holder 预留与有界 backfill），内部全部改以物理槽 + 组边界与原生 `remove_skipped_blocks` /
     `mamba_block_aligned_split` / `cached_blocks_this_step` 契约运行。
  2. **写策略混合化**：
     - **Full KV**：驱逐前触发**非阻塞异步 `write_back`**（在 HBM 充裕时零拷贝；驱逐源块保持锁定直到 DMA fence 回收）。
     - **SWA 窗口**：写回时**仅写回“叶子及 `boundary=True` 分叉/停靠端点”往前 $W$ 块的有效尾窗**，直接跳过所有非边界
       历史 SWA 块，理论上可为 Gemma 3 节省约 **80%** 的 DRAM 空间与 D2H 带宽。
     - **Mamba 关键边界状态**：对受保留策略选中的**不可变对齐检查点**（仅 3 块/点）在确认 last-writer 与 CoW fence
       安全后予以记录与保底写回/落盘，避免运行态原地推进覆盖掉尚未持久化的轮末边界。

### 4.5 `aging_threshold_s=None` 无损防饥饿（模块 C）

1. **封堵所有变相老化通道**：确认全路径 `aging_threshold_s=None`；禁用 `age_holder` 触发 `drain_holder`；删除 `20s/40s`
   的 `urgent_new` 越过热 `returners` 插队逻辑；显式门控 `idle_displacement` 与 `emergency_relief`，确保热 HBM holder
   不因挂机时间被强拆。
2. **自然释放有界超车机制（Bounded Overtaking on Naturally Released Capacity）**：
   - 默认按可行前缀 LPM 与恢复效益放行热归来者与高效工作；
   - 为队列中最老的**单条可行等待 Program** 追踪超车计数（仅当它已具备独立可调度资格、却被其他候选跳过时累加，
     年龄跨调度重试完整保留，直至该等待者真正发出**首个正向计算量子**时才重置）；
   - 一旦超车计数达到配额上限 $K$：触发“软预留自然释放窗口”——不再启动抢占，仅节流新的自由 backfill 竞争，把活跃请求
     自然结算/退出释放出来的物理槽与 H2D 机会留给该队头等待者。

### 4.6 异步 H2D 车道与分歧纯 State 恢复（模块 F）

1. **有界 H2D 车道与非阻塞延后（P2 强化 / P3 深化）**：保留默认 4 车道与
   `destination + continuation runway + watermark + sequence slot` 联合准入校验；车道临时满或 H2D 空间暂紧时先调度
   其他可行请求并有限度延后（如 `64` 步内不轻易丢弃大额 CPU 命中退回冷算）；取消/失败严格等待至 DMA fence 完成再注销
   占位与收费。
2. **分歧纯 State / SWA 补齐（P3 核心收益）**：针对 Qwen3.8 中“Full KV 连续覆盖到 $T$ 仍在 GPU、仅 $T$ 处 `3` 块
   Mamba 状态在 DRAM”的高频悬崖场景，设计独立的 **“仅传输缺失辅助组状态 + 显式恢复边界 $T$” 传输意图**（绕开原生
   `SimpleCPUOffload` 要求外部新增 token 必须 `>0` 的限制），只需搬运 `147 MiB` 状态即可救回整段 GPU Full KV，失败时
   无缝回退至共同可用边界。

---

## 5. “总”——端到端闭环架构与 P2 → P3 实施路线

### 5.1 端到端单步调度执行闭环

```text
[1. 事件结算] 请求完成/取消、DMA ACK/失败、remove_skipped_blocks、fence 退休
       ↓
[2. 状态与账本同步] O(1) 更新 HybridOccupancy 物理槽并集 & O(depth) 更新 HybridHiRadix 可用边界/优先级
       ↓
[3. 准入与队列仲裁] 双不等式物理峰值校验 + aging=None 有界超车配额 + 部分放行 + H2D 车道评估
       ↓
[4. 调度执行与传输] 选择 LPM/holder/backfill 批次；触发计算及异步 H2D / 异步分歧补状态 / 异步 write_back
       ↓
[5. Fence 后发布] 计算完成/DMA ACK 校验 alloc_gen 后统一发布不可变 hash 与可命中边界，进入下一轮
```

### 5.2 分阶段实施、文件清单与验收门禁

#### Phase 2（P2）：物理真相账本 + `HybridHiRadix`（观测/记账权威）+ 无损防饥饿

- **原则**：保留原生 vLLM 混合调度器、原生 `HybridKVCacheCoordinator`、`BlockPool` 与 `SimpleCPUOffloadConnector`
  作为执行底座，消除全部记账水分与老化灾难，用零误判的物理真相账本跑出稳健基线。
- **拟修改/新增文件与核心类**：
  - 修改 `agentinfer/agentcache/mori/serving/profile.py`（移除 `60.0` 默认值，锁死 `aging_threshold_s=None`）
  - 修改 `agentinfer/scheduling/mori/{config.py,ledger.py,strategy.py}` + 新增/完善
    `agentinfer/scheduling/mori/safe/fairness.py`（`HybridAdmissionQueue`：删除 `20s/40s` 倒挂、实装 Bounded
    Overtaking、修复 `_admit_hybrid_ready` 部分准入、双不等式 + Qwen `p+3*min(p,3)` + Gemma ACTING
    `k+5*min(k,64)`/入口 `p+5*min(p,1089)`）
  - 新增 `agentinfer/agentcache/mori/engine/hybrid_kv/{budget.py,occupancy.py,hiradix.py}`
    （`HybridKVAdmissionBudget`、`HybridOccupancy`、影子观测态 `HybridHiRadix` 记录全树多分支与 Priority-0 提名指标）
  - 接线 `agentinfer/agentcache/mori/engine/hybrid.py`、`agentinfer/agentcache/mori/runtime/{program_cache.py,controller.py,bridge.py}`
- **P2 消融验证阶梯与放行门禁**：
  1. P0 (`aging=None`) 纯净基线复核；
  2. 影子模式 `HybridOccupancy` 与 `HybridHiRadix` 对比测试：逐事件 physical union 对账 100% 匹配
     `num_gpu_blocks - 1 - get_num_free_blocks()`；
  3. 启用双不等式物理峰值准入与多分支共享去重记账；
  4. 启用无损有界超车（Module C）。
  - **出口标准**：CPU 全量单测与 `pre-commit` 通过；Dense 路径 `git diff acf04ca7` 为空；Gemma/Qwen
    双分支精确恢复探针通过；AgentX 三单元均在 `aging_threshold_s=None` 下达到 **0 抢占 / 0 死锁 / 100% 请求完成**。

#### Phase 3（P3）：分两阶段演进（`P3-Core` 零开销托管驱逐 + 全局 SWA 包络 → `P3-Offload` 边界写回与分歧恢复）

- **Stage 1 (`P3-Core`) — 消除 31% CPU 停顿与 Gemma 并发扼杀（保留原生离线/在线加载通道）**：
  1. **零开销平坦物理池 + `CacheClass` 软驱逐（彻底废除 `protect_bundle` 的 `ref_cnt += 1` 硬钉死）**：
     新增 `agentinfer/agentcache/mori/engine/hybrid_kv/block_pool.py`（`HybridMoriBlockPool`），用 `block_id` 索引平坦数组
     （`alloc_gen`、`dma_pins`、`cow_fence`、`cache_class`、`owner_id`、`group_id`）及增量 $O(\Delta)$ fence 计数取代
     `HybridOccupancy` 冻结 `SlotKey` 哈希与 `cpu_pool` 全池 `observe_pool` 拦截；`ACTING` 空闲 Full 块保持 `ref_cnt == 0`
     留在 `free_blocks` 中仅靠 `CacheClass`（`UNOWNED/TERMINAL < WARM < ACTING_FULL`）受软保护，并发不再被闲置前缀饿死。
  2. **剩余 Prefill 超调受全局 `max_in_flight_tokens` 上限封顶 + 稳态 SWA 预算**：
     每个请求仅扣减自身稳态 SWA（`66` 块/组 = `330` 槽）加上 `rem_prompt` 决定的超调上界，且全局总 SWA 超调受单个
     `cdiv(max_in_flight_tokens, B)` 上限约束，消除解码与热回归请求上的 `5,120 * R` 幻影扣费；同时保留 Full 完整生命周期
     与 Qwen `3`-Mamba 状态安全边界（0 抢占、0 分配失败）。
  3. **请求粒度 `HybridHiRadix`、单事务准入引用与公平性修正**：
     将树更新迁移至请求调度/完成/驱逐边界；`_admit_hybrid_ready` 单轮只计算一次 `_native_quotes` 与 `admission_room`；
     热 `ACTING` HBM 命中回归不消耗 `hybrid_bypass_quota`，且不阻塞于未分发的 `held` 等待者之后；常规
     `remove_skipped_blocks` 不触发 `capacity_changed=True` 重扫描。
- **Stage 2 (`P3-Offload`) — 选择性边界写回 + GPU-Full / DRAM-State 分歧单边恢复**：
  - 仅在 `P3-Core` 于三单元（Cell A/B + Qwen3.8）均已满足 `>=94%` SM、`0` 抢占并稳定超越 Vanilla 与 PT 后合入：
  - 新增 `agentinfer/agentcache/mori/engine/hybrid_kv/offload.py`（`HybridMoriHiCacheController`）及混合调度/连接器接线
    （保持 Dense `acf04ca7` 文件零修改）：仅异步 `write_back` Full 前缀与 SWA 尾窗 / 受控 Mamba 边界，跳过非边界历史 SWA；
    并开启 GPU-Full + Host-State 分歧单边恢复。
- **最终发布标准（Release Gates）**：
  1. Dense `acf04ca7` 保护列表 `git diff --exit-code` 返回 `0`；
  2. 全量 CPU 测试与 `pre-commit run --all-files` 全部通过（含 Gemma 65 步 EngineCore 微基准：`schedule < 10 ms/step`、
     `update_from_output < 3 ms/step`）；
  3. Gemma 3、Qwen3.8 双分支、以及 Qwen3.8 纯 State 恢复三大 GPU 探针 100% token ID 一致（同时单测注入中部空洞、
     兄弟分叉、拷贝失败、晚到达 ACK 均不破不变量）；
  4. **AgentX 三单元（Gemma 3 Cell A、Gemma 3 Cell B、Qwen3.8 64/32）完整配对回放**：`0` 抢占、`100%` Program 完成，
     **Makespan 与 Mean Program JCT 均全面超越 Vanilla 与 PT**，完整披露 TTFT P50/P95/P99/Max、GPU SM 利用率与
     Cell B 负载阶段 `KV > 85%` 且发出有效计算的时间占比。

- **`v2.1` (`299368c`, 2026-12-09) 验收补充与 `P3-Core` GPU `05` 归因**：
  1. `P3-Core` 补充闭环：独立热超车上限 `MAX_HOT_HOLD_BYPASSES=16`、统一 `PlainWaiter` 公平路径、`REQUEST_FINISHED` hold
     释放与非分块 `hold_peer_quantum` 唤醒经 Astra 第 8 轮 **GO**（`683 passed`，`pre-commit` 全通过）；
  2. Gemma Cell A/B CPU 停顿消除后等价纯计算时间已收敛至 `~2,626s / ~2,938s`（贴近 Vanilla `~2,891s`），证明剩余
     `771s` 差距及 `658s–720s` 零 SM 停顿来自 `protect_bundle` 遗漏 SWA/Mamba 尾块引发的 HBM 命中塌方
     （`65.28M → 1.72M`、`5.23M` 块 H2D）；同时在 `111 GB` DRAM Gemma Cell B 上单卡算力决定物理下界接近
     `2,600s`（不可能比 `3,038.6s` 再降 `>30%` 至 `2,127s`），后续应优先修复稀疏尾块软保护并推进 `P3-Offload`
     在 Qwen3.8 及 DRAM 受限场景拉开对 Vanilla 与 PT 的决定性优势。
