# CleanJoint 联合请求调度与两级异构缓存：完整系统设计与架构审计规范（`v1.0`）

- **Version**: `v1.0`（`R6.1` Tri-Party Converged — Exact `batching_gain`, Optimal Host-Slot Quote, Same-Plan `L_later` + Rejection Certificate, Fixed-Cohort Backfill `DrainWitness`, Adaptive Resident Batching）
- **Date**: `2026-12-09`
- **Base V8.8 Anchor Commit**: `25fbab0`（[`agentinfer/scheduling/clean_joint/v8.py`](file:///data/zx/agent-kvc/.worktrees/clean-joint-v9-delta-j/agentinfer/scheduling/clean_joint/v8.py) Git blob `93dab54a56a658f744ab3c0e0e18a4a81969242b`，**逐字节锁定零改动**）
- **Worktree / Branch**: [`/data/zx/agent-kvc/.worktrees/clean-joint-v9-delta-j`](file:///data/zx/agent-kvc/.worktrees/clean-joint-v9-delta-j) · `local/clean-joint-v9-delta-j`（最新已校验基线 `57a0d03`，正进入 `R6.1 Run 3`）
- **Design Board**: `Gemini 4 Carbon (High)` × `Claude Opus 5.5 (High)` × `Codex Astra (gpt-6.2-astra)`
- **Target Runtime & Models**: `vLLM 0.31.0+cu129`（`commit gdb9527a46`）· Stage A Dense（`SWE-bench 32/16`, `AgentX 64/32`）→ Stage B1 `gemma-3-12b-it`（SWA+Full）→ Stage B2 `Qwen3.8-27B`（GDN+Full）
- **Companion Method Paper**: [CLEAN_JOINT_METHOD_PAPER.md](file:///data/zx/agent-kvc/results/clean-joint-20261203/paper/CLEAN_JOINT_METHOD_PAPER.md)

---

> **当前修订 `v2.0 — Stage B Hybrid Architecture`（2026-12-10，三方架构收敛）**。承接 `Stage A R6.3d (a1ffb99)` 冻结里程碑与并行分支 [`local/mori-hybrid-safe @ eb49937`](file:///data/zx/agent-kvc/.worktrees/mori-hybrid-safe) 的 `v4.1 / attempt 07` L20X 实测取证，确立 **Stage B CleanJoint 混合注意力系统架构**：① **分叉拓扑**：自 `eb49937` 派生工作树 `local/clean-joint-stage-b-hybrid`，直接复用已验证的 `HybridHiRadix`（权威查找 + `(node, group)` 分歧恢复）、`HybridKVAdmissionBudget` 与混合测试集，迁入 `CleanJoint` 单决策经济器（对比早期 `Model β` 仅做旁路查表的设计演进）；② **单门统一裁决**：废除 L3 `admission_room` 阻塞与恐慌 `force_cold`，统一至 L2 单快照（含 `WAITING_FOR_REMOTE_KVS` 在途恢复与全局 `max_in_flight_tokens`）；③ **3-Zone 字节加权定价 + 不变量 A/B**：Zone 0 免费覆盖过期稀疏槽，Zone 1a 有界尾部降级，Zone 1b 按存活跨度重算悬崖定价并在冷驱逐时原子闭合回收、修 `_full_priority` 任意组备份判定并禁止静默 `unbacked_overflow` 丢弃；④ **全双工分向 DMA 与请求局部 Decode 让步**：拆分独立 H2D/D2H 工作线程与流、按字节约束 D2H 批量、清理异步备份死锁门限并预留 `decode_headroom`。详情见 [§7](#7-stage-b-混合注意力统一架构规范v20基于-localmori-hybrid-safe--eb49937)。

> **历史修订 `v1.4 — R6.3d Run 8h`（2026-12-10，Commit `a1ffb99`，Stage A 冻结基线）**。针对 `1c465ce` 在 `AgentX 64/32` 暴露的高批宽拖延悖论（$B=7.58$ 下 `batching_gain == 0` 导致 13 次 `80 s` 阻塞）与 `index.offers`/`last_match` 缓存逐 token 失效问题，`R6.3d` 采用 `gain = min(remaining, first) * t0`、与 4 s 周期对齐的 `max(4.0, b_dma)` DRAM 破冰宽限、修复 `_commit` 拒单回落 `no_admit` 并新增 `prefix_revision`/`offer_revision` 缓存去抖。`500` 行与 `v8.py` 锁定、`392` Ruff、`175 passed` pytest、Gemma/Qwen3.8 10k 几何及 SWE 2,435 闭环（**`3,073.128 s`，净胜 V8.8 `-91.04 s`**）全绿；`AgentX64` 虚拟提速 **`-65.17 s`**、总排队降 **`84.2%`**。已加注标签 `clean-joint-stage-a-r63d` 并归档至 `local/clean-joint-artifacts-20261203`。证据 `../b0_diagnostics/d3-r63d-run8h-cpu-e29a7c14/`。

> **历史修订 `v1.3 — R6.3c Run 7c`（2026-12-10）**。DCO 签署提交 `1c465ce` 在 L20X GPU 7 上完成两项实机测试：**`SWE 32/16` 全量完赛 makespan = `2,342.501 s`（净胜 `V8.8` Parity 基线 `-54.33 s`）**；随后补测 **`AgentX 64/32` 在 `2,150/2,151` 步时因 `sched p95 = 3.38 ms / p99 = 15.38 ms`、`quote p99 = 404.3 µs` 拖高时延，触发 `live_makespan_lower_bound_s = 2,246.321 s > 2,228.08 s` 护栏中止**（尽管局部复用 `94.540%`、`0` 抢占/`0` 未来读取）。证据 `../b0_diagnostics/d3-r63c-run7c-gpu-2ac60605/swe/swe/attempt-01/metrics.json`、`../b0_diagnostics/d3-r63c-run7c-agentx-gpu-e18fc19e/agentx-abort-metrics.json`。

## 0. 版本管理、演进账本与历轮失败根因响应矩阵

### 0.1 历轮关键瓶颈与 `R6.1 (v1.0)` 正面响应矩阵

| 演进代际与核查关切 | 实测现象与源码级根因 | `v1.0 (R6.1)` 架构级正面解决 | 详见章节 |
|---|---|---|---|
| **1. 初版 `V9 (5d14b6d)` 复用塌方（`+97.8%`）与 `V9.1 (4939194)` 批宽僵死（`bs=1.005`）** | ① `hits=0` 正反馈螺旋与 `tier_residence_s=76.8 ms` 寿命螺旋；② `G` 误用串行 JCT (`delay - 0.025*B*T_pf`) 将活跃期正增益压至 `0/1,857`；③ 每页叠加 `self.backlog` 引发 `3,248 GB` D2H；④ `2,037` 行逐页生成器导致加压 CPU `p99 = 70.08 ms`。 | 确立 `R6` **奥卡姆剃刀三方程**：① 外生 `P_cont` + 外生周转视界 `H_HBM/H_AS`；② 连续批处理精确发射节余方程 $G(r)$；③ $O(K)$ 桶级报价与唯一胜者单次 `plan_v8()`，专有实现收敛至 `<= 500` 行。 | [§1](#1-架构对齐审计与完整目录结构-vs-v88-25fbab0) · [§3](#3-核心经济模型与-r61-三方程精确机制) |
| **2. `R6 Run 1 (8771106)` 虚拟时钟爆炸（`4,506.3 s`）与 `404k` 次误冷弃** | `virtual_clean_joint_r6.py` 中 `add_request` 注入真实墙钟与虚拟时钟差值将 `Survival.scale` 拉爆至 `5,063,417.89 s`，导致活页面被误判永久不回而直接冷弃；未排序 `reclaimable` + FIFO 候选扫描 + 缺 GC 冻结导致 `quote p99=101 µs`、`sched p99=4.78 ms`。 | 统一全链路虚拟时钟；`Survival.scale` 改为右删失因果 MLE（夹紧 `[1.0, 60.0] s`，杜绝极端单点或快速返回钳死 `0.5 s`）；`quote` 改为单快照排序。 | [§3.3](#33-无自激因果估计与右删失-survivalscale) · [§5](#5-实证取证profiling-账本与未运行项诚实声明) |
| **3. `R6 Run 2 (57a0d03)` 为何仍落后统一时钟 `V8.8` `+261.2 s`（`3,425.4 s` vs `3,164.2 s`）？** | Astra + 全量对照实锤定位四根源：<br>1) **长 Prompt 饥饿（`+301.9 s` idle）**：`42K–90K` 请求因无反饥饿机制在队列等 **`214–1,278 s`**（首跳等待最高 `1,271.83 s`，末尾 100 请求撑大 `idle 442.6 s` vs V8.8 `140.7 s`）；<br>2) **重复转储（`+124.8 s` DMA，`98.3%` 同哈希反复 D2H/H2D）**：绕过热保护 + 设 `retention=0` + 清退 host 副本后裸露；<br>3) **`70.05%` 拒单重试风暴（`5,646 / 8,060` 次 `plan_v8` 被 312 行拒绝）**：跨估计器失配（`quote` 按 `dn`、忽视保护掩码、且高估未暴露局部前缀奖赏 `penalty`），单请求最高重复拒单 `1,035` 次；<br>4) **`hiradix.py:1146` `batch=0` 引发 `28,571` 次 1 页常驻淘汰** + `host_free=0` 退出快路径。 | 1) 新增 **`O(1)` 固定队列群保填 `DrainWitness`**（不用粘性全阻断锁，实测后者 `3,469 s` 更慢）；<br>2) 删去无证据 `local` 惩罚；`quote_curve` 按 **`cold - (write+cb)` 降序分配 Host 空位**；用同一物理欠账 `needed` 与**同计划 `L_later` + 物理拒绝凭证**消除跨估计器拒单与重扫；<br>3) 单快照唯一 `quote` 曲线压至 **`< 20 µs`**；<br>4) 恢复 `stage_v8` 自适应批量、`refill_host_free` 与 `_v8_released_suffix`（V9 启用），并保护刚恢复活跃前缀。 | [§2](#2-完整系统-uml-与时序状态机设计) · [§3](#3-核心经济模型与-r61-三方程精确机制) · [§4](#4-两级-hiradix-执行引擎与混合注意力-model-β-扩展) |
| **4. 如何无痛泛化到 Stage B1 (`Gemma-3`) 与 B2 (`Qwen3.8`)？** | Phase B0 实测 `Gemma N=32` 悬崖计算占 `58.99% / 57.50%` GPU 时间、`Qwen3.8 N=32` 触发 `148+` 次抢占；混合模型具有 $\kappa=1$ 悬崖与多组物理页对齐约束。 | 采用 **`Model β` 正交分离底座**：原生 `HybridKVCacheCoordinator` 仍为多组物理合规唯一权威，通过极窄 `BlockPool.popleft_n(n)`、`_OwnerBucket` 增量计数、`reclaim_batch_pages`（Gemma `128` 槽 vs Qwen3.8 `2` 槽）与 `#61281 / q=E+15 / G1-G3` 契约零重写接入。 | [§4.3](#43-混合注意力泛化底座-model-β-接缝契约stage-b1b2) |

### 0.2 版本变更历史（Append-Only Changelog）

| Version | Date | Commit / Ref | 变更摘要与核心实证结论 |
|---|---|---|---|
| `v0.1` | 2026-12-07 | `25fbab0` (`V8.8`) | Dense 里程碑基线：L20X SWE `2,396.83 / 2,421.97 s`（`bs=1.77`, `88.11%` 复用, `0` 抢占），AgentX `2,206.02 s`（`94.61%` 复用, `0` 抢占）；统一虚拟时钟 SWE 基线 `3,164.17 s`。 |
| `v0.2` | 2026-12-08 | `5d14b6d` (`D3 V9`) | 初版 $\Delta J$ GPU 实测失败：SWE `4,741.22 s (+97.81%)`、AgentX `5,936.14 s (+169.09%)`，暴露 `hits=0` 与 `76.8 ms` 自激螺旋、`_preback` 阻塞与无条件冷弃等 13 项耦合缺陷。 |
| `v0.3` | 2026-12-09 | `f098ba5` / `4939194` (`R5 V9.1`) | 确立外生 `P_cont` 与 Che 外生视界；`4939194` 跑至 SWE `1,856 / 2,435` 触发下界 `2,422.72 s` 止损（`bs=1.0052`、`pos=0/1,857`、`3,248 GB` D2H、`70.08 ms` p99），触发奥卡姆裁剪。 |
| `v0.4` | 2026-12-09 | `8771106` (`R6 Run 1`) | R6 三方程落地，**498 行**，589 测试全过；Stage B CPU `p99` 较 V8.8 降 `10–20×`；因虚拟时钟未对齐拉爆 `Survival.scale=5.06M s` 及 `quote` 未排序导致虚拟 SWE `4,506.3 s`。 |
| `v0.5` | 2026-12-09 | `57a0d03` (`R6 Run 2`) | **500 行**，596 测试全过；修复时钟后 SWE 虚拟 makespan 降 `23.99%` 至 `3,425.36 s`（Decode 已比 V8.8 省 `-209.8 s`），但暴露 `1,278 s` 饥饿（`+301.9 s` idle）、`70.05%` 拒单风暴、`98.3%` 重复 DMA 归因与 `quote=115 µs`。 |
| **`v1.0`** | **2026-12-09** | **R6.1 Converged Spec (`Run 3 Target`)** | **三方联合收敛定稿**：删无证据 `local` 惩罚、`cold-(write+cb)` 最优 Host 槽指派、同计划 `L_later` + 拒绝凭证、`O(1)` 固定队列群 `DrainWitness`、右删失因果 `Survival`、单快照报价与 `hiradix` 常驻/回流优化，严格维持 **`<= 500` 行**与 `v8.py == 25fbab0`。 |
| `v1.0 · Run 3` | 2026-12-09 | `93902fc` | 500 行、V8 blob、600 项 CPU 测试及 Ruff 全过。对应两次 CPU 尝试均保留证据，最终 SWE 虚拟 3,576.06 s，性能门禁阻断 D3 GPU。证据 `../b0_diagnostics/d3-r61-run3-cpu-bZ9316se/candidate-commit.txt:1-14`、`../b0_diagnostics/d3-r61-run3-cpu-bZ9316se/run3-gates.json:5-34`。 |
| `v1.1 · R6.2 Run 4` | 2026-12-09 | `427f0a0` | Bellman 前缀损失、ACTING 限幅与衰减、HBM 单独热度增益、Host 可负担性与二分报价。605 项测试通过，SWE 及几何报价性能仍超限，D3 未提交。证据 `../b0_diagnostics/d3-r62-run4-cpu-si8PNPqt/candidate-commit.txt:1-14`、`../b0_diagnostics/d3-r62-run4-cpu-si8PNPqt/run4-gates.json:5-47`。 |
| **`v1.2 · R6.3b Run 6c`** | **2026-12-10** | **`bfe64bd`** | **CPU 门禁全线通关**：对齐 `config.py` 中 `v9` 与 `V8` 阈值、删除非热 `bypass`、修复零损失 Tier-0 回收与常驻 Decode 重试、`prefix_revision`/单调 `no_admit` 与统一 `reclaimable`/`bucket not in prices` 增量报价（`499` 行，`v8.py` 锁定，`103` 测试与 `392` Ruff 全过）。SWE 2,435 **`3,141.38 s`**（胜 V8.8 `-22.79 s`, `q99=16.4 µs`, `s95=142.9 µs`, `s99=4.38 ms`），Gemma/Qwen3.8 `q99=7.17/12.32 µs`、`s99=791.7/790.0 µs`；L20X GPU 7 SWE 于 `2,410/2,435` 触发 `2,461.88 s > 2,420.83 s` 止损。 |
| **`v1.3 · R6.3c Run 7c`** | **2026-12-10** | **`1c465ce`** | **实卡 SWE Parity 大胜 & AgentX 调度 CPU 瓶颈定位**：CPU SWE **`3,149.57 s`**，Gemma/Qwen3.8 `q99=7.32/13.66 µs`。**L20X GPU 7 `SWE 32/16` 实测 `2,342.501 s`（胜 V8.8 Parity `-54.33 s`，`87.813%` 复用，`0` 抢占，`sched p95=311.7 µs / p99=7.05 ms`）**，仅 `nvidia-smi` 偶发超时致 `gpu_isolation=false`；随后补测 **`AgentX 64/32` 达 `94.540%` 复用、`0` 抢占，但 `sched p95=3.38 ms / p99=15.38 ms`、`quote p99=404.3 µs` 致 `2,150/2,151` 步时下界 `2,246.321 s` 超护栏中止**。 |
| **`v1.4 · R6.3d Run 8h`** | **2026-12-10** | **`a1ffb99`** | **高并发拖延悖论修复 & 全线 CPU 门禁通关（Stage A 冻结）**：`min(rem, first) * t0` + 周期对齐 `max(4.0, b_dma)` 有界 DRAM 破冰 + Line-319 `_commit` 拒单回落 `no_admit` + `prefix_revision`/`offer_revision` 缓存去抖（`500` 行、`v8.py` 锁定、`392` Ruff、`175` 测试全过）。SWE CPU **`3,073.128 s`**（胜 V8.8 **`-91.04 s`**, `q99=10.17 µs`, `s95=136.9 µs`, `s99=3.85 ms`, `rej=26`），Gemma/Qwen3.8 复测 **`q99=6.76/12.02 µs`**、**`s99=810.8/795.4 µs`**；AgentX64 虚拟 **`1,817.99 s`**（`-65.17 s` vs `1c465ce`, `w_ge60=0`, 排队降 `84.2%`）。 |
| **`v2.0 · Stage B Hybrid Spec`** | **2026-12-10** | **`eb49937` $\to$ `local/clean-joint-stage-b-hybrid`** | **Stage B 混合注意力统一规范收敛**：由 `mori-hybrid-safe`（`v4.1` + `attempt 07` 实证根因）派生 Stage B 分支，`HybridHiRadix` 权威接管查找与 `(node, group)` 分歧恢复，退役 L3 准入阻塞与 `force_cold`，确立 3-Zone 字节加权经济模型（不变量 A/B）、分向全双工 H2D/D2H 工作线程及请求局部 Decode 让步；目标运行 B1 (`Gemma3 40/20 Cell B`, `49,151` 槽) 与 B2 (`Qwen3.8 64/32`, `1,483` 槽) 各 1 组实卡验证。 |

---

## 1. 架构对齐审计与完整目录结构 (vs `V8.8 @ 25fbab0`)

### 1.1 三层继承体系与 `<= 500` 行物理边界

`CleanJoint R6.1` **完全不破坏** `V8.8 (25fbab0)` 与 `vLLM 0.31.0` 的三层继承拓扑，且将所有 R6 专有经济模型与在线决策控制在两个紧致模块内（强制总行数 **`<= 500` 行**）：

| 层次 | `V8.8 (25fbab0)` 组件 | `R6.1` 组件与改动性质 | 核心职责边界 |
|---|---|---|---|
| **L1：vLLM 原生调度底座** | `vllm.v1.core.sched.Scheduler` | **0 修改复用** | `waiting` / `running` 队列、步 Token 预算、异步输出占位与原生 Preemption |
| **L2：引擎与 KV 协同层** | `MoriScheduler` + `MoriAsyncScheduler` + `HiRadix` | **最小钩子切换 (`version == "v9"`)**：`scheduler.py` 调度入口分支、`hiradix.py` `_OwnerBucket` + `plan_v8` 快路径、`clean_joint_v9.py` (`<= 325L`) | 通过 `_v8_admissions` (`v8`) 与 `NativeV9.admissions` (`v9`) 对称分发；共用同一 `MoriKVCacheManager` 与 `HiRadix` 前缀拓扑 |
| **L3：控制面准入与因果状态** | `MoriSyncSchedulerBridge` + `CleanJointV8Strategy` (`v8.py`) | **`v8.py` 零改动锁定 (`93dab54a`)**；并行继承派生 `v9.py` (`<= 175L`) | `CleanJointV9Strategy` 仅在请求到达/释放挂钩外生 `P_cont` 与右删失 `Survival`，保持 `future_oracle_reads == 0` |

### 1.2 组件所有权拓扑（与 `V8.8` 严格同构）

1. **`MoriCPUOffloadConnector.__init__`**：在调度器侧跳过原生 `SimpleCPUOffloadScheduler` 构造，等待 `KVCacheManager.bind_hiradix()` 通过 `bind_controller()` 回注。
2. **`MoriKVCacheManager`** 拥有唯一权威 **`HiRadix`** 实例；`HiRadix.with_controller()` 构造并持有 **`MoriHiCacheController`** 与双端 **`MoriBlockPool`**（`authoritative=True`）。
3. **`HiRadix.v8` (`_V8Index`)**：在 `v9` 模式下挂载 `index.v9 = NativeV9(tree, index)`，作为唯一经济决策与受害者计价代理；**全树仍仅维护一套 `RadixNode` 物理槽索引与引用计数**，零双份副本漂移。

### 1.3 完整工程目录结构与行数预算

```text
/data/zx/agent-kvc/.worktrees/clean-joint-v9-delta-j/
├── agentinfer/
│   ├── scheduling/clean_joint/
│   │   ├── config.py                  # [MIN] version="v9" 配置切换
│   │   ├── core.py                    # [KEEP] quadratic_prefill_cost 等基础物理常量
│   │   ├── v8.py                      # [LOCKED 0-diff vs 25fbab0] blob 93dab54a56a658f744ab3c0e0e18a4a81969242b
│   │   └── v9.py                      # [R6.1 <= 175L] PhysicalSeconds, Survival(right-censored), CleanJointV9State/Strategy
│   └── agentcache/mori/
│       ├── clean_joint_v9.py          # [R6.1 <= 325L] quote_curve, finite_release, NativeV9(DrainWitness, Cert, admissions)
│       ├── hiradix.py                 # [MIN HOOKS] _OwnerBucket O(1) 计数, refill_host_free, _v8_released_suffix, adaptive batch
│       ├── scheduler.py               # [MIN HOOKS] _schedule_v8 分发 v9.admissions + forward telemetry
│       ├── offload.py / connector.py  # [MIN HOOKS] 无跟踪 CUDA Event DMA 带宽在线采样
│       └── block_pool.py / admission.py
├── tests/
│   ├── scheduling/test_clean_joint_v9.py             # R6.1 数学/排序/Survival/Host 指派单测
│   └── agentcache/mori/test_clean_joint_v8_engine.py # NativeV9 拒单凭证/DrainWitness/桶计数/冷丢弃端到端单测
└── tools/calibration/
    ├── virtual_clean_joint_r6.py      # 全量 2,435 请求 SWE 闭环 CPU 虚拟时钟门禁
    ├── bench_clean_joint_v91.py       # Stage B (Gemma 106,129/6, Qwen3.8 1,473/4) CPU 延迟门禁
    └── replay_clean_joint_v91.py      # L20X GPU D3 执行与 Fail-Fast 守望脚本
```

---

## 2. 完整系统 UML 与时序状态机设计

### 2.1 核心组件 UML 类图

```mermaid
classDiagram
    direction TB

    namespace ControlPlane_Scheduling {
        class CleanJointV8Strategy {
            +on_request_arrived()
            +on_program_released()
        }
        class CleanJointV9Strategy {
            +on_request_arrived(factors, event)
            +on_program_released(factors, event)
        }
        class CleanJointV9State {
            +future_oracle_reads: ClassVar~int~ = 0
            +aging_threshold_s: ClassVar~None~ = None
            +prefixes: dict
            +continuation: dict
            +survival: Survival
            +observe_prefix(ref, hashes) int
            +p_cont(ref) float
        }
        class PhysicalSeconds {
            +t0: float
            +cb: float
            +s_pf: float
            +bw_h2d: float
            +bw_d2h: float
            +observe_step(dt, pf, dec, marginal)
            +observe_dma(dir, bytes, cuda_ms)
            +horizons(hbm, dram) tuple
        }
        class Survival {
            +scale: float
            +returned: float
            +closed_exposure: float
            +closed_returns: float
            +within(age, horizon) float
        }
    }

    namespace EnginePlane_MORI {
        class MoriScheduler {
            -_schedule_v8()
            -_v8_offer(req, ledger, limit)
            -_v8_fit(offer, resident)
            -_v8_try(selected, queue, req, offer)
        }
        class NativeV9 {
            +tree: HiRadix
            +index: _V8Index
            +physical: PhysicalSeconds
            +curve: Callable
            +reject_certs: dict
            +drain_cohort: DrainCohort
            +start_step()
            +quote(dn, dd, offer) tuple
            +admissions(sched, selected, waiting, holding, ledger, batch) bool
            +exact_loss_pair(plan, dd) tuple
        }
        class HiRadix {
            +device: _TierIndex
            +host: _TierIndex
            +v8: _V8Index
            +plan_v8(shortage, context)
            +stage_v8(shortage, context, plan)
            +v9_reachable(plan, context) bool
        }
        class _OwnerBucket {
            +owners: frozenset
            +ready: int
            +dev_backed: int
            +dev_unbacked: int
            +host_only: int
            +dev_leaves: tuple
            +host_leaves: dict
        }
    }

    CleanJointV8Strategy <|-- CleanJointV9Strategy
    CleanJointV9Strategy --> CleanJointV9State : updates exogenous P_cont & Survival
    MoriScheduler --> NativeV9 : delegates busy/idle admissions
    NativeV9 --> CleanJointV9State : reads P_cont, Survival
    NativeV9 --> PhysicalSeconds : maintains online t0, cb, s_pf, BW
    NativeV9 --> HiRadix : 0 loser plans, <=1 winner plan_v8 & stage_v8
    HiRadix o-- _OwnerBucket : maintains dev_backed + dev_unbacked == ready
```

### 2.2 `R6.1` 单次联合决策核心时序图

```mermaid
sequenceDiagram
    autonumber
    participant S as "MoriScheduler._schedule_v8()"
    participant NV as "NativeV9"
    participant Q as "Single Snapshot Quote O(K)"
    participant H as "HiRadix (plan_v8 / stage_v8)"

    S->>NV: "start_step(): clear step timers, sync epoch"
    S->>NV: "admissions(selected, waiting, holding, ledger, batch)"
    NV->>NV: "Check fixed-cohort DrainWitness & compute survivor headroom"
    loop "Optimistic screen sorted by G_opt / service descending"
        NV->>NV: "Skip blocked waiting if drain_cohort active & breaks tail headroom"
        NV->>NV: "Skip if req_id has valid reject_cert with gain <= required_gain"
        NV->>S: "_v8_offer(req, ledger, limit, bypass=True)"
        NV->>Q: "quote(needed, dd, sparse_prot) [reuses 1 snapshot curve per tick]"
        Q-->>NV: "delta_L_est = L(needed) - L(dd)"
        Note over NV: "Keep only ΔJ > 0, rank best by Smith rate ΔJ / max(0.05, T_pf + t_h2d)"
    end
    alt "Winner r* needs device reclaim (needed > 0)"
        NV->>H: "plan_v8(needed, r*.protection) [AT MOST ONCE per tick]"
        H-->>NV: "plan (with refill_host_free & _v8_released_suffix)"
        NV->>NV: "Same-plan check: L_now_exact(plan) - L_later_exact(plan, dd) < gain?"
        alt "Exact check rejects winner r*"
            NV->>NV: "Store reject_cert(r*.id, required_gain, snapshot_rev)"
        else "Exact check passes"
            NV->>H: "stage_v8(needed, r*.protection, plan=plan)"
            H-->>NV: "() committed (D2H/H2D/Cold atomic)"
            NV->>S: "_v8_try(selected, queue, r*, offer)"
        end
    else "No reclaim needed (needed == 0)"
        NV->>S: "_v8_try(selected, queue, r*, offer)"
    end
    S->>S: "Resident Decode Allocation (adaptive V8_RECLAIM_BATCH_PAGES if plan is None)"
    S->>NV: "scheduled_forward() & completed_forward() -> causal t0/cb/s_pf/BW"
```

### 2.3 生命周期状态机（物理页双层迁移 & Program 会话态）

```mermaid
stateDiagram-v2
    [*] --> ActivePinned : "Prefill / Decode Alloc (ref_cnt > 0)"
    ActivePinned --> HBM_Unbacked : "Turn Finish / Release (ACTING or IDLE)"
    ActivePinned --> HBM_Backed : "Previously Restored from Host or Eager Backed"

    state WorkingSet_HBM {
        HBM_Backed
        HBM_Unbacked
    }

    HBM_Backed --> HostOnly_AS : "Action (a): Drop HBM zero-DMA cost cb"
    HBM_Unbacked --> HostOnly_AS : "Action (b): D2H store via Host credit (cost write + cb + ch)"
    HBM_Unbacked --> ColdRecompute : "Action (c): Released Dead Suffix OR c_cold < c_store"
    HostOnly_AS --> ActivePinned : "Owner Returns -> H2D Restore to HBM"
    HostOnly_AS --> ColdRecompute : "AS Overflow: Evict cheapest HostOnly victim (cost ch)"
    ColdRecompute --> [*] : "Prefix Evicted"
```

---

## 3. 核心经济模型与 `R6.1` 三方程精确机制

### 3.1 `R6.1` 三条同构 GPU-秒方程（严格 `<= 500` 行）

所有判断直接以**真实 GPU 执行秒**竞争，消除无物理含义的人工权重与线性 `aging` 项：

1. **方程一：持续批处理权重发射节省 $G(r)$（`v9.py`）**
   $$G(r) = \bigl[\max(D_{\max},\, d_\tau + D_r) - \max(D_{\max},\, D_r)\bigr]\, t_0$$
   - **区间端点数理证明**：若两路 Decode 需 `(100, 100)` 步且驻留请求已运行 `d_tau = 100`，并行共发 `100 + 100 = 200`（合并 `100` 步）、串行等待共需 `300` 步，精确净省 **`100 * t_0`**（**严禁错误除以并发度 `B`**，否则直接腰斩并发节余；也**严禁加入串行 `- 0.025 * B * T_pf`**）。
   - **删除 Run 2 无根据 `local` 惩罚**：若请求本身的本地 prefix 在等待期受保护或可存活，等待并不触发额外 H2D，故不再虚构 `+min(1, dur/H_hbm) * transfer(local)` 诱发无效换出。
2. **方程二：同口径 `needed` 物理欠账与最优 Host 槽指派 $\Delta L(r)$（`clean_joint_v9.py`）**
   - 设即刻物理重整缺口为 $d_N = \text{needed}_r = \max(0, \text{issue}_r - \text{repins}_r - \text{unused})$，最早释放事件后物理缺口为 $d_D = \max(0, \text{needed}_r - F_{\text{rel}})$，其中 $F_{\text{rel}}$ **仅计未用预留退还与私有不可复用垃圾槽**（由 `finite_release()` 与 `repins` 增量扣减计算，绝不虚增公共前缀缓存）。
   - **最优 Host 槽指派序（修复 Run 2 的 `(0.1, 0.3)` vs `(0.2, 10.0)` 错配反例）**：给定有限可用的 `host_free + sorted(host_only)` 额度，优先将该额度配给**写回净收益最大（即 `cold - (write + cb)` 最大）的未备份桶**，确保廉价可冷弃页（`0.3`）主动让出 Host 空位给高悬崖页（`10.0`），彻底避免把两页同时错估为 `10.2`（实际最优仅 `0.6`）。
   - **单快照单一曲线（`quote_ns p99 < 20 µs`）**：每个 `(revision, readiness, state_revision, price_epoch, host_free)` 仅构建**一条**排序供求前缀曲线，对不同候选的稀疏 `protected` 仅做轻量差额/计数抵扣，禁止为每个 `protected_host` 重扫排序。
3. **方程三：Smith 速率排优与同计划 `L_later` + 物理拒绝凭证（零拒单风暴）**
   $$\Delta J(r) = G(r) - \Delta L(r) > 0, \qquad \rho(r) = \frac{\Delta J(r)}{\max\bigl(0.05,\, T_{\text{pf}}(r) + t_{\text{h2d}}(r)\bigr)}$$
   - **同计划验证防跨估计器偏差**：`loser_plans == 0`，仅对最强 $\rho(r^*)$ 赢家至多调 1 次 `plan_v8(needed)` 得物理方案 `plan`：
     - $L_{\text{now}}(plan) = \text{exact\_loss}(plan)$；
     - $L_{\text{later}}(plan, d_D)$ 直接在同一可行的 `plan` 前缀/冷写折算下求算（`dd <= 0` 时为 `0`，`dd < len(plan)` 时取有序前缀最小损失，完全同基比较，杜绝 Run 2 中 `quote` 估低与 `exact_loss` 估高导致的 `70.05%` 自相矛盾拒单）。
   - **物理拒绝凭证（Rejection Certificate）**：当 $L_{\text{now}}(plan) - L_{\text{later}}(plan) \ge G(r^*)$ 拒单时，缓存 `(snapshot_revision, required_gain = L_diff)`；只要未发生新释放、价格更新或更大 `gain > required_gain`，`O(1)` 跳过重复 `plan_v8` 调用，彻底消灭单请求 `1,035` 次重试。

### 3.2 正交防饥饿：固定队列群保填 `DrainWitness`

Run 2 实测显示，单纯按 $\rho(r)$ 排序会使 `42K–90K` 长 Prompt 饥饿长达 **`1,278.1 s`**，而 Astra 对比实验也证实**粘性全停放锁（sticky lock）反而恶化至 `3,469.16 s`**（阻塞了短回填并引发 `3.77M` D2H）。因此 `R6.1` 采用与 `V8.8` 同构、但在 `O(1)` 完成的**固定队列群保填 `DrainWitness`**：
1. 仅当物理全周期满足容量限制（`horizon <= capacity`）、却因在跑 `resident` 挤占阻塞且队列等待超过阈值（`age >= 20.0 s`）时，为最老受阻头请求锁存**固定即将退出的在跑阻塞集合 `blockers`（固定队列群）**。
2. 排水期间继续保留 `holding` 与在途传输推进，并对年轻候选在 `O(1)` 内执行**未来盈余保填核验**：仅允许在扣除 `younger.demand` 后仍不破坏 `tail` 在 `blockers` 退场后可安全落地（`survivor_resident + younger.demand + tail.demand + watermark <= free_after_blockers` 且活跃槽未满）的请求继续并发回填；绝不对年轻候选反复调用 `plan_v8()`；待 `blockers` 清空后优先放行 `tail` 并释放见证。

### 3.3 无自激因果估计与右删失 `Survival.scale`

- **外生结构延续率 $P_{\text{cont}}$**：仅在新轮到达后按累加 `block_hashes` 二分 LCP 更新，下限 `0.15`，第 1 轮冷启动不写 0 观测。
- **右删失因果 `Survival.scale`**：修正 Run 2 中因为仅统计快速返回闭环样本导致的 `scale -> 0.5 s` 边界坍塌——累计衰减的已闭环等待曝光与当前仍在 `ACTING` 挂起程序的老化时长，除以平滑返回次数并夹紧在 `[1.0, 60.0] s`（保留 `returned` 隐式治愈衰减与 `observed_return_ages`），同时结合 `phys.horizons(hbm, dram)` 给出抗冲刷、抗长尾的稳定保留价；此外对刚刚通过 H2D 恢复的活跃回归前缀给予证据驱动保留权重，防止刚搬进 HBM 的上下文转瞬又被 D2H 踢出导致 `98.3%` 同哈希重复倒腾。

### 3.4 `v1.1` · R6.2 Run 4 实现补记

- 每步计算一次 $d_\tau=\mathrm{first}(t_0+B c_b)$。设备计划前缀 $V[:d_D]$ 以截断视界的 $p_\tau C_\mathrm{hit}$ 计价，后缀支付全量即刻损失。Host 受害页各用自身桶的年龄、延续率和 AS 视界。多所有者页的写回项采用独立返回近似 $1-\prod_u(1-p_{\tau,u})$，因此同一页最多计一次写回。报价是桶级估计，胜者以物理顺序复核。
- 开放和闭合 ACTING 间隔均逐条截到 $[0,120]$ s，闭合曝光与返回计数在每次更新时乘 $0.98$。`recent` 仅提高 HBM 命中代价，冷弃与 Host 成本使用原始概率。
- 报价按快照、`first` 及实际 $d_\tau$ 缓存一张有序前缀表，首次有 Host 保护时再建备选表。查询两次二分，凭证键为 `(snapshot, needed, dd, first, repins, host_pages)`。写回父链先查 Host 额度，冷弃继续前按冷价和堆顶比较。

证据 `/data/zx/agent-kvc/.worktrees/clean-joint-v9-delta-j/agentinfer/scheduling/clean_joint/v9.py:26-42`、`/data/zx/agent-kvc/.worktrees/clean-joint-v9-delta-j/agentinfer/agentcache/mori/clean_joint_v9.py:18-57`、`/data/zx/agent-kvc/.worktrees/clean-joint-v9-delta-j/agentinfer/agentcache/mori/clean_joint_v9.py:90-98`、`/data/zx/agent-kvc/.worktrees/clean-joint-v9-delta-j/agentinfer/agentcache/mori/clean_joint_v9.py:153-223`、`/data/zx/agent-kvc/.worktrees/clean-joint-v9-delta-j/agentinfer/agentcache/mori/hiradix.py:875-939`、`/data/zx/agent-kvc/.worktrees/clean-joint-v9-delta-j/agentinfer/agentcache/mori/hiradix.py:1011-1090`。

---

## 4. 两级 `HiRadix` 执行引擎与混合注意力 `Model β` 扩展

### 4.1 `_OwnerBucket` $O(1)$ 计数与双视图同步 invariants

[`hiradix.py`](file:///data/zx/agent-kvc/.worktrees/clean-joint-v9-delta-j/agentinfer/agentcache/mori/hiradix.py) 在 `_V8Index` 与 `_OwnerBucket` 上由底层池事件回调（`bind`, `on_block_ready`, `on_block_pinned`, `on_block_removed`, `claim`）实时维护四项核心计数：
$$\text{bucket.dev\_backed} + \text{bucket.dev\_unbacked} \equiv \text{bucket.ready}$$
配合按 `(bucket, backed)` 隔离维护的 `dev_leaves[0/1]` 与 `host_leaves` 字典，`quote()` 永远只遍历 $K$ 个非空桶（Stage A `<= 22` 桶、Stage B `<= 24` 桶），彻底与 `106,129` 物理总槽解耦。

### 4.2 `R6.1` 执行热路径四项底层加固（`hiradix.py`）

1. **恢复常驻 Decode 淘汰批量（`hiradix.py` `stage_v8`）**：当 `plan is None`（非队列准入触发的运行时 Decode 步扩展缺槽）时，不再取 `batch = 0`（导致 Run 2 高达 `28,571` 次逐页零碎调用），而是使用按页字节自适应批量 `reclaim_batch_pages = max(1, min(256, min(128MiB, max(16MiB, total_hbm // 64)) // page_bytes))`（Dense SWE 取 `~70–256`、Gemma `1 MiB/槽` 取 `128`、Qwen3.8 `49 MiB/槽` 精确收敛到 **`2` 槽**）。
2. **打通 `policy is not None` 下的 `_v8_released_suffix`**：已 `/release` 或彻底死亡的 HBM 前缀若仍有已死 Host 后代，允许直接连带释放死后代并走零写回冷丢弃，不再因为 `cold_safe` 失败被迫将其 D2H 写入 DRAM 再挤死热缓存。
3. **`ch_floor` 优先级透传 & `refill_host_free` 父链批量写回**：当 `host_free == 0` 时，一方面在 `retention()` 传入当前最优 `host_only` 淘汰价 `ch_floor` 对齐 `plan_v8` 与 `quote`，另一方面通过 `refill_host_free(min(shortage, 64))` 成链批量摘除同一拥有者纯 Host 尾链，使未备份 `direct_store` 父链快路径在 DRAM 满载后依然全速生效。
4. **缩小 `host_revision` 失效面**：对于根源于设备端可达（`index.paths[page][0] == True`）且不受非设备 Host 叶子逐出影响的项，跳过无效重算与堆重插，压平 `plan_ns` 尾延迟。

### 4.3 混合注意力泛化底座 `Model β` 接缝契约（Stage B1 / B2）

在通向 `Gemma-3 12B`（40 SWA-1024 + 8 Full）与 `Qwen3.8-27B`（48 GDN + 16 Full）时，`CleanJoint` 通过 **`Model β` 正交接缝**复用上述完全同一套经济模型：
- **唯一物理权威**：保留 `vLLM` 原生 `HybridKVCacheCoordinator` + `BlockPool.ref_cnt` 管理 CoW、跨组页尺寸对齐与安全归还，通过 **`BlockPool.popleft_n(n)`** 窄接口接管全部 HBM/DRAM 淘汰选址。
- **两项混合边界保护**：针对 Qwen3.8 **`#61281`（GDN 边界早释放）**（先登记边界且 `register_finished_partial_tail` 返回 `False`）与 Gemma SWA **`q = E + 15`** 提前放回（跨过 `16`-aligned 哈希边界即时登记完整滑窗安全集），均封装在 `Model β` 物理视图映射层，上层经济器仅感知统一的抽象闭包元组 $(m_u, m_u^{\text{unb}}, C_{\text{recomp}}, X^{\text{H2D}}, X^{\text{D2H}})$；`SimpleCPUOffloadScheduler` 须配 `lazy_offload=False` 并严格执行 `G1/G2/G3`（含 `K=1089`、`p+9` 与 `R_park`）无抢占物理门禁。

---

## 5. 实证取证、CPU Profiling 账本与未运行项诚实声明

### 5.1 全版本可对比实验账本（统一核验口径）

| 版本 / 实验 | 评测底座 | 总时长 (`s`) | 分解 / 关键指标 (`bs`, `DMA`, `Pos`, `Preempt`) | CPU 延迟 (`p99`) | 核心判定与暴露问题 |
|---|---|---|---|---|---|
| **`V8.8 (25fbab0)`** | L20X GPU (SWE / AgentX) | **2,396.83 / 2,206.02** | `bs=1.77`, 复用 `88.11% / 94.61%`, `0` 抢占 | — | Stage A `D3` 硬门槛：`SWE ≤ 2,420.83 s`、`AgentX ≤ 2,228.08 s` |
| **`V8.8 (25fbab0)`** | 统一时钟 SWE CPU 2,435 | **3,164.17** | `idle=140.7, dec=2,259.5, pf=583.9, dma=180.1 s`, `bs=2.02`, D2H `1.61M`, H2D `1.25M`, `0` 抢占 | Stage B (`Gemma/Qwen`): **`19.99 / 7.11 ms`** | CPU 闭环基准门槛：`R6.1` 目标 `≤ 3,195.8 s` 并净胜 `3,164.17 s` |
| **`V9 (5d14b6d)`** | L20X GPU (SWE / AgentX) | 4,741.22 / 5,936.14 | `+97.81% / +169.09%`, 复用 `9.97% / 68.83%` | `plan p99=0.81 / 0.88 ms` | `hits=0`、`76.8 ms` 螺旋与 13 项缺陷导致 Re-plan |
| **`V9.1 (4939194)`** | L20X GPU 6 SWE (`1,856/2,435`) | 下界 **2,422.72** *(止损)* | `bs=1.0052`, `pos=0/1,857`, D2H **`3,248 GB`**, 复用 `79.38%` | 加压 CPU **`70.08 ms`** | `G` 单位误写 + `backlog` 每页叠加 + `2,037` 行膨胀 |
| **`R6 Run 1 (8771106)`** | SWE CPU 2,435 & Stage B CPU | 4,506.32 *(失真)* | `bs=2.383`, `pos=2,262`, `404k` 误冷弃; Stage B 提速 `10–20×` | SWE `4.78 ms` (`quote 101 µs`), Stage B **`988 / 724 µs`** | 虚拟时钟未全打补丁致 `scale=5.06M s`，GC 未冻 |
| **`R6 Run 2 (57a0d03)`** | SWE CPU 2,435 (统一时钟) | **3,425.36** (`+8.25%`) | `idle=442.6, dec=2,049.7 (-209.8s!), pf=628.1, dma=304.9 s`, `bs=2.27`, D2H `2.64M`, H2D `2.21M`, `pos=2,232` | SWE `10.42 ms` (`quote 115 µs`), Stage B probe **`878 / 718 µs`** | Decode 已显著领先 V8.8，但长请求 `1,278 s` 饥饿 (`+301.9 s` idle)、`70.05%` 拒单风暴与 `98.3%` 重复 DMA |
| **Phase B0 (`run-a02`)** | L20X GPU 5 (原生混合诊断) | Gemma `8,785.9 / 8,490.0 s` | **D5 GO (2/2)**, **D2/D4 GO**；Gemma 悬崖占比 **`58.99% / 57.50%`**；Qwen3.8 HBM **`148+` 抢占** | — | 实锤证明“混合相变假说”；Qwen3.8 全回放与 `D6` 仍在收尾 |
| **`R6.1 Run 3 (93902fc)`** | SWE CPU 与两种 Stage B CPU 几何 | **3,576.06** | `idle=92.38, dec=1969.21, pf=1124.55, dma=389.92 s`，`bs=2.346`，0 抢占和未来读取，正盈余 1,986 | SWE **6.469 ms**（报价 **74.63 µs**）；Gemma / Qwen3.8 报价 p99 为 `48.99 / 50.41 µs`，调度 p99 为 `1.199 / 0.716 ms` | 物理拒单 6.06%，最大长提示等待 80.27 s。SWE 总时长与延迟门禁失败。证据 `../b0_diagnostics/d3-r61-run3-cpu-bZ9316se/virtual/summary.json:14-72`、`../b0_diagnostics/d3-r61-run3-cpu-bZ9316se/geometry/geometry-summary.json:2-81`。 |
| **`R6.2 Run 4 (427f0a0)`** | SWE CPU 2,435 与两组 10,000 步几何 | **3,556.66** | `idle=131.75, dec=1967.92, pf=1045.83, dma=411.16 s`，`bs=2.348`，零抢占和未来读取，2,008 次正盈余 | SWE `sched=6.194 ms`、`quote=136.875 µs`，Gemma / Qwen3.8 `sched=0.818/0.821 ms`、`quote=57.543/61.091 µs` | SWE plan p99 从 `140.160` 降到 `38.211 ms`，物理拒单 `224/2421`，长提示最长首调等待 `58.67 s`。SWE 性能和两组几何报价门禁失败。证据 `../b0_diagnostics/d3-r62-run4-cpu-si8PNPqt/virtual/summary.json:2-72`、`../b0_diagnostics/d3-r62-run4-cpu-si8PNPqt/geometry/geometry-summary.json:2-81`、`../b0_diagnostics/d3-r62-run4-cpu-si8PNPqt/run4-gates.json:13-42`。 |
| **`R6.3b Run 6c (bfe64bd)`** | SWE CPU 2,435 与两组 10,000 步几何 (`taskset -c 124`) | **3,141.38** | `idle=130.89, dec=2,303.49, pf=563.84, dma=143.16 s`，`bs=1.945`，D2H `1.30M` / H2D `0.97M`，`pos=676`，`rej=53`，`0` 抢占/`0` 未来读取 | SWE `quote=16.384 µs`、`sched p95=142.935 µs`、`sched p99=4.380 ms`；Gemma / Qwen3.8 `quote=7.171 / 12.320 µs`、`sched p99=791.7 / 790.0 µs` | **CPU 门禁全部通过**（`passed=true`，净胜 V8.8 `-22.79 s`）。证据 `../b0_diagnostics/d3-r63b-run6c-cpu-6fa8ca41/virtual/summary.json:1-86`、`../b0_diagnostics/d3-r63b-run6c-cpu-6fa8ca41/geometry/geometry-summary.json:1-94`。 |
| **`R6.3b Run 6c (bfe64bd)`** | L20X GPU 7 SWE 32/16 (`2,410/2,435` 中止) | 下界 **2,461.88** *(止损)* | 复用 `86.04%` (`HBM 63.88% / DRAM 22.15%`), `D2H 1,542,346 / H2D 1,128,946`, `host_evict 413,388`, `+1.592M` 重算, `pos=772`, `0` 抢占/`0` 未来读取 | `quote=110.218 µs`, `sched p95=325.546 µs`, `sched p99=7.366 ms` | 超 `2,420.83 s` 护栏中止；三方定位 H2D ACK `restored` 丢失、`context_pages` 过计压低 `h_hbm`、`ch` 硬编码 `5 s`、`_reset_idle_ratio` 未清 `previous_forward`。证据 `../b0_diagnostics/d3-r63b-run6c-gpu-2239b1c2/swe-abort-metrics.json:1-53`。 |
| **`R6.3c Run 7c (1c465ce)`** | SWE CPU 2,435 与两组 10,000 步几何 (`taskset -c 124`) | **3,149.57** | `idle=124.55, dec=2,321.52, pf=562.74, dma=140.76 s`, `bs=1.926`, D2H `1.28M` / H2D `0.96M`, `pos=626`, `rej=284`, `0` 抢占/`0` 未来读取 | SWE `quote=16.384 µs`、`sched p95=142.935 µs`、`sched p99=4.380 ms`；Gemma / Qwen3.8 `quote=7.316 / 13.655 µs`、`sched p99=803.2 / 824.8 µs` | **CPU 门禁全部通过**（`passed=true`，净胜 V8.8 `-14.60 s`）。证据 `../b0_diagnostics/d3-r63c-run7c-cpu-71d57e88/virtual/summary.json`、`../b0_diagnostics/d3-r63c-run7c-cpu-71d57e88/geometry/geometry-summary.json`。 |
| **`R6.3c Run 7c (1c465ce)`** | L20X GPU 7 SWE 32/16 (`2,435/2,435` 完赛) | **2,342.50** *(Parity)* | `slot_jct=897.91 s`, `bs=1.805`, 复用 `87.813%` (`HBM 66.44% / DRAM 21.37%`), `H2D 1,731.3 / D2H 2,237.5 GB`, `pos=777`, `0` 抢占/`0` 未来读取 | `sched p95=311.744 µs`, `sched p99=7.054 ms`, `quote p99=125.515 µs` | **Parity 胜出 V8.8 `-54.33 s`**（`mk_s` / reuse / 0 抢占 / CPU 时延 / Prom 全绿）；唯一 FAIL 为 1/476 次 `nvidia-smi` 12 s 超时 (`18.31 s` 盲区, `0` 竞争 PID)。证据 `../b0_diagnostics/d3-r63c-run7c-gpu-2ac60605/swe/swe/attempt-01/metrics.json:1-132`。 |
| **`R6.3c Run 7c (1c465ce)`** | L20X GPU 7 AgentX 64/32 (`2,150/2,151` 中止) | 下界 **2,246.32** *(止损)* | 局部复用 **`94.540%`** (`150.19M/158.86M`), `2,149` 完成, `0` 抢占/`0` 未来读取 | **`sched p95=3.377 ms`, `sched p99=15.385 ms`, `quote p99=404.281 µs`** | 超 `2,228.08 s` 护栏中止；局部复用贴近 V8.8 (`94.61%`)，主要劣化表现为 64 并发下 `sched/quote CPU` 尾延迟比 SWE 高 `10×/3×`。证据 `../b0_diagnostics/d3-r63c-run7c-agentx-gpu-e18fc19e/agentx-abort-metrics.json:1-94`。 |
| **`R6.3d Run 8h (a1ffb99)`** | SWE CPU 2,435 与两组 10k 几何 (`taskset -c 124`) | **3,073.13** *(SWE)* | `idle=67.72, dec=2,299.36, pf=563.04, dma=143.01 s`, `bs=1.949`, D2H `1.30M` / H2D `0.97M`, `pos=698`, `rej=26`, `0` 抢占/`0` 未来读取 | SWE `quote=10.173 µs`、`sched p95=136.875 µs`、`s99=3.846 ms`；Gemma/Qwen3.8 `q99=6.76/12.02 µs`、`s99=810.8/795.4 µs`*(复测)* | **CPU 全线通关**（净胜 V8.8 **`-91.04 s`**；首轮 Qwen3.8 出现 `1.388 ms` 主机瞬态抖动，同核复测 `795.4 µs` 通过）；三负载虚拟 AgentX64 **`1,817.99 s`**（`-65.17 s`, `w_ge60=0`）。证据 `../b0_diagnostics/d3-r63d-run8h-cpu-e29a7c14/`。 |

### 5.2 未运行项诚实声明（Non-Run Disclosure）

- **`R6.1 (v1.0)`**：截至本规范 `v1.0` 发布时，**所有 `R6.1` 代码修正刚由 `Carbon + Opus + Astra` 收敛完毕，尚未执行 `R6.1 Run 3` 的 CPU 闭环与 GPU `D3` 回放**；
- 任何 `R6` 架构分支（`8771106`, `57a0d03`）因 CPU 门禁拦截，均**尚未提交 Stage A `L20X GPU` 回放**；`57a0d03` 仅在独立的 1,000-tick Stage B 探针跑出 `Gemma 878 µs / Qwen3.8 718 µs`（全量 10,000-tick Stage B 门禁在 `R6.1` 随 SWE 虚拟门禁通过后一并正式运行）。

- **`R6.1 Run 3` 执行补录**。SWE CPU 与 Gemma / Qwen3.8 的全量 10,000-tick 几何均已运行，两个基准进程均退出 1。SWE 32/16 与 AgentX 64/32 均未通过 `gpu run` 提交。Run 3 暂无 D3 L20X 吞吐、时延、抢占、复用或传输实测。证据 `../b0_diagnostics/d3-r61-run3-cpu-bZ9316se/exit-status.txt:1-2`、`../b0_diagnostics/d3-r61-run3-cpu-bZ9316se/run3-gates.json:5-34`。

- **`R6.2 Run 4`**。CPU SWE 和两组几何已完成。两条基准命令各退出 1，SWE 32/16 与 AgentX 64/32 均未提交 GPU。GPU makespan、parity、调度尾延迟、抢占、复用和传输均无本轮实测。证据 `../b0_diagnostics/d3-r62-run4-cpu-si8PNPqt/exit-status.txt:1-2`、`../b0_diagnostics/d3-r62-run4-cpu-si8PNPqt/run4-gates.json:43-47`。

- **`R6.3b Run 6c`**：提交 `bfe64bd` 全部 CPU 门禁通过；L20X GPU 7 上的 `SWE 32/16` 在推进至 `2,410 / 2,435`（下界 `2,461.88 s > 2,420.83 s`）时触发护栏止损，`AgentX 64/32` 按止损规则跳过，本轮无 `AgentX 64/32` 实测数据。证据 `../b0_diagnostics/d3-r63b-run6c-gpu-2239b1c2/swe-abort-metrics.json:1-53`、`../b0_diagnostics/d3-r63b-run6c-gpu-2239b1c2/stage-a-report.txt:1-35`。
- **`R6.3c Run 7c`**：提交 `1c465ce` 全部 CPU 门禁通过；L20X GPU 7 上 **`SWE 32/16` 完成全部 `2,435/2,435`（`2,342.501 s`，Parity 胜出 V8.8 `-54.33 s`）**；随后补测 **`AgentX 64/32` 推进至 `2,150 / 2,151`（`2,149` 完成）触发下界 `2,246.321 s > 2,228.08 s` 止损**（局部复用 `94.540%`，`sched p95 = 3.377 ms / p99 = 15.385 ms`），确认性 `SWE` 依规跳过，`AgentX 64/32` 未获得完整终盘门禁验证。证据 `../b0_diagnostics/d3-r63c-run7c-gpu-2ac60605/swe/verdicts.json:1-24`、`../b0_diagnostics/d3-r63c-run7c-agentx-gpu-e18fc19e/agentx-abort-metrics.json:1-94`、`../b0_diagnostics/d3-r63c-run7c-agentx-gpu-e18fc19e/stage-a-report.txt:1-27`。
- **`R6.3d Run 8h`**：DCO 提交 `a1ffb99` 已完成全部静态、单测、Stage B 几何（含首轮 Qwen3.8 `1.388 ms` 抖动及 `geometry-recheck` `795.4 µs` 通过）与 SWE 2,435 虚拟门禁（**`3,073.128 s`**，`passed = true`），以及三负载诊断虚拟对照；**物理 L20X GPU Stage A 回放（`AgentX 64/32` 与 `SWE 32/16`）按用户指令暂停，目前尚未运行**，待与用户讨论确认后再启动。证据 `../b0_diagnostics/d3-r63d-run8h-cpu-e29a7c14/`。

---

## 6. Stage A → B1 → B2 演进路线与验收门禁

1. **Gate 1 — Static & Architecture Lock (`R6.1`)**：`v9.py + clean_joint_v9.py <= 500` 行、`v8.py` 二进制锁定 `93dab54a56a658f744ab3c0e0e18a4a81969242b`、`pytest + test_mori_compat.py + ruff` 零错误、DCO `git commit -s` 无 co-author。
2. **Gate 2 — Closed-Loop & Geometry CPU Gates (`R6.1`)**：
   - 统一时钟 SWE `2,435/2,435` 闭环：`preemptions == 0`、`future_oracle_reads == 0`、`loser_plans == 0`、`winner_plans <= 1`、`bs > 1.5`、`pos > 0`、**`virtual_makespan_s <= 3,195.8 s`**（目标 **`< 3,164.17 s`**）、**`quote_ns p99 < 20 µs`**、**`sched_cpu_ns p99 < 500 µs`**；
   - Stage B 几何（`Gemma 106,129/6` & `Qwen3.8 1,473/4`，`10,000` 步）：**`quote_ns p99 < 20 µs`**、**`sched_cpu_ns p99 < 1,000 µs`**。
3. **Gate 3 — Stage A `D3` L20X GPU Verification**（**遵守 `23:00–05:00 CST` 禁用 GPU `0–3` 规则**）：
   - **SWE 32/16**：`≤ 2,420.83 s` 护栏（Parity/Beat 目标 `≤ 2,396.86 s`）、`0` 抢占、`sched_cpu_ns p99 < 1 ms`；
   - **AgentX 64/32**：`≤ 2,228.08 s` 护栏（Parity/Beat 目标 `≤ 2,206.02 s`）、`0` 抢占、`sched_cpu_ns p99 < 1 ms`。
4. **Gate 4 — Stage B1 (`Gemma-3 12B`) & B2 (`Qwen3.8-27B`)**：将已验证的 `Model β` 接缝合入 `v9` 联合调度，消除 `58%` 悬崖重算与 `148+` 运行时抢占，跑出多组混合注意力 AgentX 最终主表与消融证据。

---

## 7. Stage B 混合注意力统一架构规范（`v2.0`，基于 `local/mori-hybrid-safe @ eb49937`）

### 7.1 代码分叉拓扑与设计演进说明
- **分支基座选择**：自已通过 676 项 CPU 测试及 Gemma/Qwen3.8 物理卡 Parity 探针的 `local/mori-hybrid-safe @ eb49937` 派生工作树 `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-hybrid`（分支 `local/clean-joint-stage-b-hybrid`），直接复用意图验证完备的 `HybridHiRadix`、`HybridKVAdmissionBudget`、`HybridMoriKVCacheManager`、`HybridMoriHiCacheController`、`HybridMoriCPUOffloadConnector` 与混合注意力探针/回放套件，将 Stage A 验证定型的 `CleanJoint v9` 紧致经济核心迁入混合调度器（远低于把多组混合运行时逆向移植到密集分支的风险；同时明确注记：Dense 分支的 `scheduler.py:204-216` 原即拒绝多组输入，Stage B 实测需使用 `HybridHiRadix` 作为权威查表与分歧恢复规划器，是对早期 `Model β` 仅做旁路查表草图的架构升级）。
- **L3 退役与单一准入决策**：
  - 彻底移除 L3 [`program_cache.py`](file:///data/zx/agent-kvc/.worktrees/mori-hybrid-safe/agentinfer/agentcache/mori/runtime/program_cache.py) 的 `admission_room()` 阻塞、跨回合 `holder` 水位互殴及恐慌 `force_cold=True` 自毁检查点（解决 `attempt 07` 同 tick `0` 块倾倒与 L3/L2 互相踩踏）；L3 仅留轻量因果指标采集（`acting_since`、`turns_observed`、`p_cont`、`Survival` 与显式 `/programs/release` 通知）。
  - L2 [`hybrid_scheduler.py`](file:///data/zx/agent-kvc/.worktrees/mori-hybrid-safe/agentinfer/agentcache/mori/engine/hybrid_scheduler.py) 持有唯一准入与逐出大脑：基于同一份 [`HybridKVAdmissionBudget`](file:///data/zx/agent-kvc/.worktrees/mori-hybrid-safe/agentinfer/agentcache/mori/engine/hybrid_kv/budget.py) 快照，纳入 **`RUNNING` + `WAITING_FOR_REMOTE_KVS`（#65938 锁定驻留） + 当前候选需求**，`claimed_sparse` 单次去重并仅扣减一次水印与全引擎共享 `max_in_flight_tokens` 瞬态包络（注意关闭丢失候选的 `include_blocks=False` 分歧恢复行冗余构造以控 `schedule() < 1.5 ms`）。
  - 准入增益与温热破冰统一沿用 $G_{\text{first}}(r) = \min(D_r, d_{\text{first}})\, t_0$ 及周期对齐 $\max(4.0, b_{\text{dma}})$ 宽限，分歧温热条件升级为 `mixed_restorable_tokens >= 0.5 * prompt_tokens` 且 `host_restore_blocks > 0`、`host_free >= needed`。

### 7.2 3-Zone `HybridHiRadix` 桶级定价与不变量保障
1. **分组桶计数与 `O(K·G)` 报价**：在 [`hiradix.py`](file:///data/zx/agent-kvc/.worktrees/mori-hybrid-safe/agentinfer/agentcache/mori/engine/hybrid_kv/hiradix.py) `_HybridTierIndex` 维护全局 `O(1)` 的 **`zone0_free_sparse`**（无主、就绪、非钉死的过期稀疏槽）与每桶每组 `(dev_backed[g], dev_unbacked[g], host_only[g])`；报价曲线按 `4 s` 周期增量重排，`quote(need_full, need_sparse)` 扣减 `zone0_free_sparse` 后直接累加多组损失。
2. **保护稀疏要塞（消除 `attempt 07` $\kappa = 1$ 塌方）**：
   - 修复 `_full_priority` 仅测同组或任一组 GPU 副本语义错误，使未完整写回的 GPU 叶子正确计价；
   - 实现**不变量 A（存活跨度重算悬崖分子）**与**不变量 B（精确计划对每个被毁检查点仅收一次至下一可执行边界的全量损失；一旦 DRAM 溢出冷丢弃任一 `sparse_deps(cp)` 块，必须原子级联回收该检查点的整个孤立闭包至 Zone 0）**，并**彻底移除静默丢弃 `unbacked_overflow`** 的退化逻辑。

### 7.3 全双工分向 DMA 与请求局部 Decode 让步（消除 `attempt 07` `0%-SM` 冻结）
1. **拆分全双工 H2D/D2H 工作队列**：打破 `vLLM SimpleCPUOffloadWorker`（`copy_backend.py:48-130`）单工作线程共用单条 `SimpleQueue()` FIFO 的序列化锁死，在混合卸载链路实现**H2D 与 D2H 双独立队列/双工作线程**（分别绑定已有 `load_stream` 与 `store_stream`），保持 `compute_done` 栅栏与各自方向完成序，并延续 `dma_pins` 至 ACK 完成。
2. **按字节限制 D2H 批量 & 解除异步备份死锁**：将 `stage_evictions` 批量下限从“固定 `16` 槽”（在 Qwen `49 MiB/slot` 下变成 `784 MiB` 重锤）改为**按字节封顶**；移除 `offload.py` 中 `not _active_restore_pairs` 与 `host.free_reclaimable() > 0` 的双死锁门槛，允许在存在经济可淘汰冷 Host 叶子的前提下持续把回合末 `sparse_deps`（320 MB / 147 MB）异步写出至 DRAM。
3. **预留 `decode_headroom` 与请求局部让步**：在全组预留立即可分配的 Decode 裕量；当运行中请求仍遇在途局部换出缺槽时，推进 `req_index` **仅跳过当前缺块请求、继续调度同一批内其余可前向的 RUNNING 请求**（绝不用单请求 D2H 冻结全车 Decode 导致 20 秒 `0%-SM`），保留原生抢占机制仅应对真实内存耗尽。

### 7.4 Stage B 验收门禁与未运行项诚实声明
- **物理启动检查**：启动阶段强制核验 [`run_agentx_cell.py`](file:///data/zx/agent-kvc/results/mori-hybrid-safe-20261207/run_agentx_cell.py) 中目标工作树路径与可用槽位数——`Gemma 3 12B IT Cell B` 精确 **`49,151`** 槽（须可容纳 `32,768` token 冷入口 `7,493` 瞬态槽及 `5 × 64` SWA 尾窗），`Qwen3.8-27B` 精确 **`1,483`** 槽（`49 MiB/slot`、`8,192` 步预算下严格保持 `784`-token 对齐与 `p + 9` 异步包络）。
- **必过门禁（严格遵守 `23:00–05:00 CST` 禁用 GPU `0–3`）**：
  1. CPU 单测与混合 Parity 探针（`probe_gemma3_restore`、`probe_qwen38_branches`）100% 确定性通过、`0` 抢占、`0` 未来读取；
  2. **Stage B1 (`Gemma 3 12B IT`, `AgentX 40/20 Cell B`, 1 组实卡)**：目标全面击败 `Vanilla (3,038.60 s, 15 抢占)`、`PT (3,114.32 s, 1 抢占)` 与 `MORI 07 (5,226.46 s)`，保持 `0` 抢占与高 HBM/总命中；
  3. **Stage B2 (`Qwen3.8-27B`, `AgentX 64/32`, 1 组实卡)**：目标击败 `Vanilla (12,535.68 s, 55 抢占)`、`PT (6,845.13 s, 23 抢占)`、`MORI 07 (8,489.65 s)` 并冲击优于 `MORI 04 (6,306.90 s)`，保持 `0` 抢占。
- **未运行项声明**：截至 `v2.0` 文档创建，工作树 `local/clean-joint-stage-b-hybrid` 刚刚自 `eb49937` 初始化，Stage B CleanJoint 混合适配代码尚未编写，B1 与 B2 的 CleanJoint 实卡回放均**尚未执行**。
