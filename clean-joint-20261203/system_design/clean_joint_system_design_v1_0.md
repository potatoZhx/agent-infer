# CleanJoint 联合请求调度与两级异构缓存：完整系统设计与架构审计规范（`v3.6`）

- **Version**: `v3.6`（Stage B 实测至 v3.6，保留 v3.5 / `9f88328`，追加回退 `fa39f03`）
- **Date**: `2026-12-19`
- **Stage B Worktree / Branch**: `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2` · `local/clean-joint-stage-b-v2`
- **Original Version**: `v1.0`（`R6.1` Tri-Party Converged — Exact `batching_gain`, Optimal Host-Slot Quote, Same-Plan `L_later` + Rejection Certificate, Fixed-Cohort Backfill `DrainWitness`, Adaptive Resident Batching）
- **Original Date**: `2026-12-09`
- **Base V8.8 Anchor Commit**: `25fbab0`（[`agentinfer/scheduling/clean_joint/v8.py`](file:///data/zx/agent-kvc/.worktrees/clean-joint-v9-delta-j/agentinfer/scheduling/clean_joint/v8.py) Git blob `93dab54a56a658f744ab3c0e0e18a4a81969242b`，**逐字节锁定零改动**）
- **Original Worktree / Branch**: [`/data/zx/agent-kvc/.worktrees/clean-joint-v9-delta-j`](file:///data/zx/agent-kvc/.worktrees/clean-joint-v9-delta-j) · `local/clean-joint-v9-delta-j`（当时已校验基线 `57a0d03`，正进入 `R6.1 Run 3`）
- **Design Board**: `Gemini 4 Carbon (High)` × `Claude Opus 5.5 (High)` × `Codex Astra (gpt-6.2-astra)`
- **Target Runtime & Models**: `vLLM 0.31.0+cu129`（`commit gdb9527a46`）· Stage A Dense（`SWE-bench 32/16`, `AgentX 64/32`）→ Stage B1 `gemma-3-12b-it`（SWA+Full）→ Stage B2 `Qwen3.8-27B`（GDN+Full）
- **Companion Method Paper**: [CLEAN_JOINT_METHOD_PAPER.md](../paper/CLEAN_JOINT_METHOD_PAPER.md)

---

> **最新修订 `v3.6`（2026-12-19）**。第 12 节核对 Stage B v3.0 至 v3.6 四轮双模型 L20X 实测、六臂门槛、物理槽、引擎开销与回退证据。保留 v3.5 作为研究基线。下一项待验证机制是引擎内的活跃程序工作集上限。第 1–11 节沿用历史版本原文及当时的实验状态。

> **历史修订 `v3.3 — Stage B Phase 2 联合调度迭代（v2.4–v2.13）与最优轮次 v2.13 (5589521) 系统定型`（2026-12-13）**。在 `v2.3.8 (f6a3949)` 树权威缓存管理底座之上，完成 `v2.4 (cd86298)` $\to$ `v2.13 (5589521)` 共十轮独立迭代与 L20X 双模型实证对照：**`v2.13 (5589521)` 以总通过门栏 `6/8`、全周期最快 Makespan（Gemma `2,661.81 s` 胜 `MORI 11` `-343.52 s`，Qwen `5,170.45 s` 胜 `MORI 11` `-144.37 s`）与最高归一化综合得分获选当前最优轮次**（详尽演进台账、不变量列表、CPU/GPU 复现命令及未决 2 项微观 Gap 见新增 [第 11 节](#11-stage-b-phase-2-联合调度迭代v24v213-系统演进与最优配置归档v33代码-v24v213)）。

> **历史修订 `v3.1 — Stage B v2.2 双模型实测对齐 & Dense/Hybrid 驱逐断裂审计`（2026-12-11，工作树 `local/clean-joint-stage-b-v2 @ 90889ba`）**。记录 Stage B 独立分支 `v2.0 (ef0cdec)` $\to$ `v2.1c (eae9b05)` $\to$ `v2.2 (90889ba)` 的完整工程实装、双模型 L20X 回放结果与 `MORI 11 (e13f421)` 深度对位审计：① `Gemma-3 Cell B`：`v2.1c (eae9b05)` 以 `2,939.05 s`（均值 JCT `1,162.92 s`，`50.86%` HBM / `82.96%` Total）全面胜出 `Vanilla / PT / MORI 11`；`v2.2 (90889ba)` 叠入的调度与热上限补丁造成 `Att06` 严重回退（在途 `5,622.7 s` 仅 `1,187/1,402`，HBM `16.48%`、SM `33.61%`）。② `Qwen3.8 64×32`：`v2.2 (90889ba)` 压低 makespan 至 `6,103.79 s`（`26.81%` HBM / `83.85%` Total），胜 Vanilla/PT/`MORI 04/05/08`，但落后同期 `MORI 11 (5,314.82 s, 70.72% HBM / 89.09% Total)` 达 `788.97 s`。源码审计锁定四大架构断层（核心为 Hybrid 退回 `MoriBlockPool` 盲目 FIFO/LRU、缺孤儿级联清理与 Mamba Last-2/补写，外加 `v2.2` 调度热补丁致 Gemma 回退）。**当前决定**：暂停调度修改，优先按第 9.4 节孤立重构 Hybrid 缓存管理底座以与 Stage A 重新统一。

> **历史修订 `v2.0 — Stage B Hybrid Architecture`（2026-12-10，三方架构收敛）**。承接 `Stage A R6.3d (a1ffb99)` 冻结里程碑与并行分支 [`local/mori-hybrid-safe @ eb49937`](file:///data/zx/agent-kvc/.worktrees/mori-hybrid-safe) 的 `v4.1 / attempt 07` L20X 实测取证，确立 **Stage B CleanJoint 混合注意力系统架构**：① **分叉拓扑**：自 `eb49937` 派生工作树 `local/clean-joint-stage-b-hybrid`，直接复用已验证的 `HybridHiRadix`（权威查找 + `(node, group)` 分歧恢复）、`HybridKVAdmissionBudget` 与混合测试集，迁入 `CleanJoint` 单决策经济器（对比早期 `Model β` 仅做旁路查表的设计演进）；② **单门统一裁决**：废除 L3 `admission_room` 阻塞与恐慌 `force_cold`，统一至 L2 单快照（含 `WAITING_FOR_REMOTE_KVS` 在途恢复与全局 `max_in_flight_tokens`）；③ **3-Zone 字节加权定价 + 不变量 A/B**：Zone 0 免费覆盖过期稀疏槽，Zone 1a 有界尾部降级，Zone 1b 按存活跨度重算悬崖定价并在冷驱逐时原子闭合回收、修 `_full_priority` 任意组备份判定并禁止静默 `unbacked_overflow` 丢弃；④ **全双工分向 DMA 与请求局部 Decode 让步**：拆分独立 H2D/D2H 工作线程与流、按字节约束 D2H 批量、清理异步备份死锁门限并预留 `decode_headroom`。详情见 [§7](#7-stage-b-混合注意力统一架构规范v20基于-localmori-hybrid-safe--eb49937)。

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
| `v2.0 (v3.0 Pivot)` | 2026-12-10 | `ef0cdec` (`stage-b-v2`) | 放弃 `eb49937` 派生栈（Cell B Att01 `~5,160 s` / Att02 `~4,650 s` HBM↔DRAM 乒乓），从 `a1ffb99` 独立重写 `HybridRadix` 路径压缩树 + `ScheduleBatch` + 票据化 DMA；Probe `02` 通过，Gemma-3 Cell B Att01 完赛 **`3,947.57 s`**（`0` 抢占，`59.70%` total / `9.71%` HBM）。 |
| `v2.1 → v2.1b` | 2026-12-11 | `50c02f0` / `7b960e1` / `31e18bb` | 每块 SWA 位掩码与精确 6-shift `probe()`、双里程碑 (`prompt`+`finish`) `W+M` (`96`-blk) SWA 卸载、优先级局部热保护 + `waiter_hot` 缓存 + 窗口边界确认（`786` 测试通过，60K decode `171.31 µs` / post-bump ranking `2,059.34 µs`）；Gemma-3 Att03 降至 **`3,389.97 s`**（`81.23%` 命中）。 |
| **`v2.1c`** | **2026-12-11** | **`eae9b05`** | **Hybrid 常驻 OOM 抢占 + 批量过期 SWA 租约清理**：`790` 测试通过；Probe `07` (`398` 块恢复) 全过；**Gemma-3 Cell B Att05 跑出 `2,939.05 s`**（Mean JCT `1,162.92 s`，`50.86%` HBM / `82.96%` Total，SM `91.19%`，`1` 抢占），击败 Vanilla (`3,038.60 s`)、PT (`3,114.32 s`) 与同期 `MORI 11 (3,005.33 s / JCT 1,191.85 s)`。 |
| `v2.1d` | 2026-12-11 | `72fc311` | 修复 Mamba `retention=0` 下 `_confirm_hybrid` 对对齐末块哈希发布；Qwen3.8 Probe `01` 通过，Att01 (`9,566.39 s`) 因 GPU 0 外进程抢卡无效并暴露 32 并发 DRAM 震荡。 |
| **`v2.2 / v3.1 Audit`** | **2026-12-11** | **`90889ba`** | 加入 `acting_hot` `gpu_cap//2` 截断、2-tier `active_set_slots` 门控、4-tier 排队、`DrainWitness`、`_mamba_cliff`、H2D `Deferred` 限流与分块 GPU 写回释放。Qwen3.8 Probe `02` 通过、Att02 提升至 **`6,103.79 s`**（`83.85%` 总命中，`0` 抢占），但落后 `MORI 11 (5,314.82 s / 70.72% HBM)`；同时在 `Gemma-3 Att06` 引发严重回退（`1,187/1,402` 在途 `5,622.7 s`, `16.48%` HBM, `33.61%` SM）。确立 **§9 隔离重构规范**。 |
| **`v3.2 · Phase 1 Converged`** | **2026-12-12** | **`v2.3.0 (623e581)` $\to$ `v2.3.8 (f6a3949)`** | **树权威混合缓存 Phase 1 全线收官（零调度改动）**：恢复 `HybridTierIndex` 权威分配、5 级防反转优先序与独占式 Host `P3a(GPU-pinned MRU) < P3b(unpinned hottest-first) < P4(Host-only)`、多组 SWA 尾批处理与 `quote_only=True`、主动写回 `max_priority=3` 防自毁守卫、`forget_program(..., drop_unowned=False)` 与 Mamba `retry_backups` 去重。CPU `2,427 passed`（Gate 9a–9g 全过）；**Gemma-3 Cell B (`v2.3.5 Att12`) 达 `2,814.46 s` (`90.01%` 命中)** 创全组纪录；**Qwen3.8 AgentX (`v2.3.8 Att05`) 达 `5,351.12 s` (`90.02%` 命中 / JCT `2,041.16 s`)** 全场最高命中率与最低平均 JCT。 |
| `v3.3 · Phase 2` | 2026-12-13 | `5589521` | 第 11 节归档 v2.4–v2.13，v2.13 通过 6/8 项性能门槛。 |
| **`v3.6 · Stage B 实卡收尾`** | **2026-12-19** | `12e746d` → `9f0c38f` → `9f88328` → `006c116` → `fa39f03` | 第 12 节记录四轮实测与追加回退。按两模型平均 JCT 选用 v3.5，保留 v3.6 的回退证据。 |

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


---

## 8. Stage B `v3.0` 洁净统一架构（自 Stage A `a1ffb99` 独立重写 + SGLang 路径压缩树）

### 8.1 `eb49937` 路线终止复盘（Attempt 01 与 Attempt 02 实证）
- **Attempt 01（`61eb36b`）**：在 GPU 1 运行至 1 小时默认截断（`910 / 1,402` 请求、`16 / 40` Programs，`0` 抢占，`0` 错配，推算完赛 `~5,160 s`）。实测暴露纯 Decode 下 Python 调度器每步清空 `_lookup_cache` 导致 **SM 饿死在 `23–34%`、`TPOT P50 = 89.43 ms`**，且 `backed` HBM 定价衰减为 `$0` 导致 **`HBM hit = 4.47%`**、**`Ext hit = 69.76%`**。证据：[GEMMA3_CELLB_ATTEMPT01_REPORT.md](file:///data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/GEMMA3_CELLB_ATTEMPT01_REPORT.md)。
- **Attempt 02（`9bb6a21`）**：修复 `_lookup_cache` 周期键、`no_admit` 与 `G / B` 后在 GPU 5 放开 2 小时限制实测至 **`1,030 / 1,402` 请求 / `18 / 40` Programs（`~66 min` 时手动安全止损）**：虽然总命中率跃升至 **`85.5%`**（高于 PT `79.72%` 与 Vanilla `77.63%`），但结构发生严重 **HBM↔DRAM 乒乓震荡**——`HBM hit` 反而跌至 **`3.5%`**、`Ext (DRAM) hit` 高达 **`82.0%`**、`Running = 9–10`（`KV = 88–96.9%`、`2` 次抢占）、10 秒内 H2D 峰值达 `22,337` 块，推算完赛仍高达 `~4,650 s`。证据：`../stage_b_hybrid/gemma3-40x20-cellB-clean_joint-02/` 检查点与 `engine.log`。
- **架构决策**：终止依赖 `local/mori-hybrid-safe @ eb49937` 平行混合栈，从 **Stage A 冻结基座 `local/clean-joint-v9-delta-j @ a1ffb99` 派生独立分支 `local/clean-joint-stage-b-v2`**（工作树 `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2`），完全不引入外部 MORI 混合代码，原装继承 Stage A 已验证的 `ScheduleBatch`（无全局 Decode 冻结）、票据化异步/内联写回及 `NativeV9` 经济核。

### 8.2 Opus + Astra 收敛规范（三项核心重设计）
1. **SGLang 风格路径压缩统一混合基数树（`CompressedHybridNode`）**：
   - 将单块单节点（118K Gemma prompt 需 `7,364` 个链式对象）升级为边压缩节点：存变长哈希单元切片 `keys: tuple[bytes, ...]`、按首哈希分叉的子节点映射、各 Full 组块数组 `full_device[g] / full_host[g]`，以及仅挂接在可执行末端/分叉偏移的 `sparse_checkpoints[offset]`；**Dense 严格收敛为 `len(sparse_groups) == 0` 特例**。
   - 查询零拆分（$O(\text{forks}) \approx 2\text{–}10$ 节点，$\text{lookup} < 10\,\mu\text{s}$）、仅在插入分叉点拆分一次、删除时一元边合并、叶子按切片尾端 $O(1)$ 裁剪；显式区分两个令牌端点——$L$（纯 HBM 可执行深度）与 $T$（Mixed 还原后可执行深度），严禁将物理槽数或跨层切片长度混同为可执行 token 深度。
   - 混合边界契约：Gemma-3（`Full + 5 SWA`，`16`-aligned 端点的 `320` 槽尾窗，`null_block` 补齐逻辑位置，$q = E+15$ 提前退休防护）与 Qwen3.8（`Full + 3 Mamba`，`784`-aligned 端点，`p + 9` 异步峰值包络、`#61281` `register_finished_partial_tail() -> False`）全部绑定原生 `HybridKVCacheCoordinator` + `BlockPool`。
2. **统一 `ScheduleBatch` + 按字节限额双工 DMA / 票据化 `flush_inline_writeback()`**：
   - 保持 Dense 原有同步 `writeback_inline()` 测试契约，混合多组场景校验唯一 CUDA 区域去重与 CPU pinned 行对齐（以精确物理区域和计 `slot_bytes`，不重复累加别名层大小），使用独立的 H2D/D2H 双队列双流，并以全调度步共享 **`128–256 MiB` 字节总限额**（Gemma 默认 `128` 槽/步，Qwen `2–5` 槽/步）分步交错写出 `sparse_deps` 优先检查点，仅在全依赖落盘后原子发布 Host 检查点；运行中仅延迟依赖未完成传输的单请求，`RUNNING` 其余请求零冻结。
3. **防 HBM↔DRAM 乒乓工作集三守卫 + 三区不变量（`v9.py + clean_joint_v9.py <= 500` 行）**：
   - **工作集滞留上限**：`protect_hot = True` 全程参与报价与选址，且 $\tau_{\text{hold}} \le 0.5\, H_{\text{HBM}}$，保证在 Cell B 留出活跃工作集而不饿死 `B = 1`；
   - **单次折现定价与边际收益**：$c_{\text{backed}}(u) = P_{\text{hit}}(a_u; H_{\text{HBM}}) \cdot t_{\text{h2d}}(\text{bytes}_u)$（释放/死亡页为 $0$），$G(r) = \min(D_r, d_{\text{first}}) \cdot t_0 / B$；
   - **三守卫防乒乓破冰**：① 仅当不侵占 `hot`（$S_{\text{WS}}(r) \ge 0$）时允许 DRAM 破冰；② 单步单发（Single-Flight，每步最多破冰 `1` 个请求即重算 $S_{\text{WS}}$）；③ 须满足 `host_free >= needed`、`T >= 0.5 * prompt` 且等待超过 $\max(0.5\, H_{\text{HBM}}, b_{\text{dma}})$，破冰授信上界锁为 $b_{\text{dma}} + \epsilon$。

### 8.3 未运行项声明（截至 `v3.0` 架构立项）
- `local/clean-joint-stage-b-v2` 工作树刚自 `a1ffb99` 初始化，`CompressedHybridNode` 与统一适配代码正在实现，Dense/Gemma/Qwen 三道 CPU 发布门禁（Gate 1–3）与实卡验证（Gate 4）**均尚未运行**。

---

## 9. Stage B `v2.0–v2.2` 实装台账、Dense/Hybrid 驱逐断裂审计与隔离重构规范（`v3.1`）

### 9.1 当前独立分支物理边界与组件实装索引（`local/clean-joint-stage-b-v2 @ 90889ba`）

截至 `90889ba92fa79d1a3e673801bc7e560a8419aa91`，独立工作树 `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2` 保持 `v8.py` 锁定不变（Git blob `93dab54a56a658f744ab3c0e0e18a4a81969242b`），`v9.py` (`150` 行) + `clean_joint_v9.py` (`350` 行) 严格等于 **`500` 行**，Dense 路径完全保留 Stage A 逻辑；Hybrid 路径由以下核心模块承载：

| 模块文件 | 当前核心职责与关键符号 | 是否与 Stage A 统一 | 审计结论 |
|---|---|---|---|
| `agentinfer/agentcache/mori/hiradix.py` | `CompressedHybridNode` 路径压缩基数树；`_probe_swa` / `probe`；`HybridCheckpoint`；`acting_hot_slots()` (`L1088-1118`)；`active_set_slots()` (`L1068-1086`)；`eviction_quote_plan()` / `_mamba_cliff()` / `_swa_cliff()` (`L1211-1338`)；`remove()` (`L1422-1431`) | **仅拓扑/报价在树层**；`active_set_slots` / `gpu_cap // 2` / `_hot_skipped` 缓存失效逻辑在 `90889ba` 新引入；`remove()` 缺孤儿级联清理 | **待补齐（见 9.3/9.4）** |
| `agentinfer/agentcache/mori/block_pool.py` | Dense 路径设 `authoritative=True` 使用 `index.allocation_ids()`；Hybrid 路径 `index is None`（`L115-134`），`get_new_blocks()` **退回原始 `free_block_queue` FIFO 扫描**，仅跳过 `self.hybrid_protected` 集合 | **严重断裂**：Dense 由 `HiRadix` 排序淘汰，Hybrid 退回盲目 FIFO | **核心断点 #1** |
| `agentinfer/agentcache/mori/offload.py` | `HybridWriteback` / `SWAWriteback`；`hybrid_inflight_loads()` (`L151-156`)；`queue_hybrid_checkpoint()` (`L158-210`)；`_ack_hybrid_writeback()` (`L260-273`，每 chunk 立即释放 GPU 源块） | 分向票据化 DMA 与异常回滚健全 | 写回时机需配合 Last-2 与 `turn_end` |
| `agentinfer/agentcache/mori/kv_cache_manager.py` | `hybrid_offer()` (`L242-284`)；`_allocate_hybrid_restore()` (`L286-369`)；`_confirm_swa()` (`L418-498`)；`_confirm_hybrid()` Mamba 分支 (`L499-560`)；`swa_detached_blocks()` (`L385-396`) | 事务式 `(node, group)` 恢复与 SWA `W+M` 卸载健全 | `_confirm_hybrid` 缺 `turn_end` 对齐、DRAM 丢失补写与 Last-2 清理 |
| `agentinfer/agentcache/mori/scheduler.py` | `_schedule_hybrid()` (`L1507-1541`)；`_hybrid_residents()` (`L1455-1505`)；`_hybrid_prefills()` (`L1543-1884`)；`_hybrid_waiting_key()` (`L1895-1913`)；`prefer_backed_hbm_eviction = True` (`L291`) | `_hybrid_prefills` 在 `90889ba` 新增了 2-tier `active_cap`、4-tier 排队、`allow_hot=tier<=2` 击穿、H2D `loads` 限流；`prefer_backed_hbm_eviction` 未接通 Hybrid | **`90889ba` 混改致 Gemma 劣化** |

### 9.2 已验证测试、Probe 与 L20X 双模型实卡台账（`90889ba` + `MORI 11` 对位）

1. **CPU 单测与微基准历史收据**：
   - `31e18bb` (`v2.1b`)：`786 passed`；60K waiter 基准 decode 调度中位 **`171.31 µs`**、post-bump ranking **`2,059.34 µs`**、拒单步 `0` 次原生查表。
   - `eae9b05` (`v2.1c`)：`790 passed, 5 deselected`、Ruff / LOC (`500`) / `v8.py` blob (`93dab54a56a658f744ab3c0e0e18a4a81969242b`) 全过。
2. **确定性恢复 Probe 全线通过**：
   - **Gemma-3 Probe `07` (`eae9b05`, GPU 4) & Probe `08` (`90889ba`, GPU 2)**：`5/5` 门禁通过，`cold_parity = true / hbm_parity = true / restored_parity = true`，`loaded_blocks = 398`，`external_hits = 1,248`（`32/32` token 确定性一致）。证据 [probe-v2-gemma3-08.probe-gate.log](file:///data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-08.probe-gate.log)。
   - **Qwen3.8 Probe `01` (`72fc311`, GPU 0) & Probe `02` (`90889ba`, GPU 2)**：双分支 `5/5` 门禁通过，`usable_gpu_slots = 1,483`，共享边界 `12,544` tokens 全部 `external_prefix_cache_hits_total` 命中、`19` H2D 块/分支，`16/16` 续推一致且冷输出可区分。证据 [probe-v2-qwen38-02.gates.log](file:///data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-02.gates.log)。
3. **L20X 全量回放对照摘要**（详见方法论文 §7.2 表 7.1 & 表 7.2）：
   - **Gemma-3 Cell B (`49,151` 槽)**：`v2.1c Att05` = **`2,939.05 s`** (`50.86%` HBM / `82.96%` Total / Mean JCT `1,162.92 s` / `1,647,026` H2D / SM `91.19%`) 击败 `Vanilla (3,038.60 s)`、`PT (3,114.32 s)` 与 `MORI 11 (3,005.33 s / JCT 1,191.85 s / 58.38% HBM)`；**`v2.2 Att06 (90889ba)` 在途采样 `1,187/1,402` 已耗时 `5,622.7 s` (`HBM 16.48% / Ext 62.90% / H2D 3,346,774 / TPOT P50 111.40 ms / SM 33.61%`, 末段 `28.41%`)**（注：`Att06` 尚在后台 `task-5650` 运行，非终态统计）。
   - **Qwen3.8 AgentX 64×32 (`1,483` 槽)**：`v2.2 Att02 (90889ba)` = **`6,103.79 s`** (`26.81%` HBM / `83.85%` Total / `51,425` H2D / TTFT P50/Max `4.47 / 598.53 s` / TPOT P50 `55.46 ms` / `0` 抢占)，大幅优于 `Att01 (9,566.39 s)` 与 `Vanilla/PT/MORI 04/05/08`，但显著慢于同期 **`MORI 11 (e13f421)` = `5,314.82 s`** (`70.72%` HBM / `89.09%` Total / `33,751` H2D / TTFT P50/Max `0.52 / 2,647.26 s` / TPOT P50 `41.40 ms` / `0` 抢占)。

### 9.3 四项源码级断裂与回退精确定位

1. **盲目 FIFO 淘汰 + 无孤儿级联回收（`block_pool.py:113-134`, `hiradix.py:1422-1431`, `scheduler.py:291`）**：
   - `MoriKVCacheManager.bind_hiradix()` 对 Hybrid 设置了 `gpu.hybrid_index = ...`，但保留 `gpu._tier_index = None`，于是 `MoriBlockPool.get_new_blocks()` 沿原 `free_block_queue` 顺序挑选未被 `hybrid_protected` 覆盖的任意空闲块；`scheduler.py:291` 的 `prefer_backed_hbm_eviction` 也未介入 `get_new_blocks()`。
   - `HybridRadix.remove()` 在删除某个 Full 块后仅更新当前 `CompressedHybridNode` 并调用 `_trim()` 从叶子向上裁空，却**不回收该洞之后仍驻留的下游 Full 块与失去完整前缀支撑的 `HybridCheckpoint`**，造成 1 块缺失废掉整条 95 块前缀、同时遗留大量僵尸槽占据 DRAM/HBM。
   - 配对 `events.jsonl` 显示 `MORI 11` 比 `Att02` 多命中的 `+10.76M` tokens 中，**`151` 条为“CleanJoint `0` 命中 vs `MORI 11` 命中”**（`+10.70M`），其中 `150` 条均为同程序后续轮 `Prog T2+`（`134` 条正常递增轮次），仅 `1` 条来自跨程序分叉。
2. **Mamba 检查点生命周期缺口（`kv_cache_manager.py:505-560`）**：
   - `_confirm_hybrid()` 仅在 `endpoint == prompt_endpoint and not restored` 队列写回，缺少完成态 `turn_end` 对齐块写回与 DRAM 副本被淘汰后的补写；且 `hiradix.py` 缺乏 Last-2 分支轮转清理，长期累积旧轮 Mamba 状态。
3. **`v2.2 (90889ba)` 调度补丁与无保护缓存底座的双向反噬（`hiradix.py:1049,1068-1086,1104`, `scheduler.py:1564-1565,1828`）**：
   - **触发 Gemma-3 `Att06` 算力塌方**：`acting_hot_slots()` 被硬截断在 `gpu_cap // 2`，且 `pin_changed()` (`hiradix.py:1049`) 只要曾经触发过 `_hot_skipped` 就**每次 block 释放/锁定都清空 `_hot_cache`**；配合 `scheduler.py:1578-1581` `cold_room()` 内对全部在途/驻留程序调用 `active_set_slots()`（遍历约 `160K` 块去重哈希集合），把 Gemma-3 Cell B 拖垮至 `33.61%` SM 与 `111.4 ms` TPOT。
   - **引发两模型的 HBM↔DRAM 乒乓**：`scheduler.py:1828` 对 `tier <= 2` 设 `allow_hot=True` 允许 DRAM-hit 击穿热保护，而 `eviction_quote_plan()` 只按单程 `hit * transfer` 估价（漏算入侵者 H2D + 被逐者返程），使 Gemma HBM 命中从 `50.86%` 暴跌至 `16.48%`（H2D 翻倍超 `3.35M` 块），Qwen3.8 HBM 命中被压在 `26.81%`（vs `MORI 11` 的 `70.72%`）。

### 9.4 阶段隔离重构规范（先缓存、后调度——仅供评审定夺，代码未动）

| 阶段 | 代码作用域 | 严格准入原则 | 验证标准 |
|---|---|---|---|
| **Phase 1：仅补齐 Hybrid 缓存管理底座（调度冻结）** | 调度层回退并锁定在已验证击败基线的 `eae9b05`（或统一 Stage A 基座，**禁止修改调度排序/限流/热配额**）；仅改动 `hiradix.py` / `block_pool.py` / `kv_cache_manager.py`：① 在 Hybrid `BlockPool.get_new_blocks()` 接入与 Stage A 同构的**权威代价/叶到根/已备份优先淘汰序**（同程序 Full+专属 State 闭合让位）；② 在 `HybridRadix.remove()` 增加**洞后不可达 Full 与失效检查点级联回收**；③ 对 Mamba 增加**分支 Last-2 检查点轮转**、`turn_end` 对齐块异步备份及 DRAM 丢失补写 | **零调度改动**（严格控制单变量）；CPU 单步淘汰保持 `O(K)` / `<= 200 µs`；Gemma/Qwen Probe `5/5` 通过 | 在不变调度下重跑 `Gemma-3 Cell B`（验证修复 `90889ba` 回退且刷新 `< 2,939 s`）与 `Qwen3.8 64×32`（单独量化“修好缓存管理”能从 `26.8% -> ?%` HBM 命中、追回多少个 `T2+` 断档） |
| **Phase 2：隔离评估联合工作集调度** | 基于 Phase 1 干净实测结果，再与用户及 Opus + Astra 共同评审调度层是否需引入 `W_hbm / W_dram` 显式工作集容量治理、修正往返搬运定价，以及 `aging` 尾延迟控制 vs `MORI 11` 无老化高吞吐之间的目标权重取舍 | Phase 1 未验证收敛前**绝不提前合入 Phase 2** | 确认在 `Gemma-3` 与 `Qwen3.8` 上 **同时超越** `CleanJoint v2.1c`、`Vanilla`、`PT` 与 `MORI 11`（Makespan + 命中率全面领先且不出现 `1,141 s / 2,647 s` 极端尾延迟） |

---

## 10. Stage B Phase 1 树权威缓存管理实装、独占式 Host 淘汰规范与双模型 L20X 收敛台账（`v3.2`，代码 `v2.3.0–v2.3.8`）

本节依照 §9.4 确立的**阶段隔离原则**完整记录 Phase 1（`local/clean-joint-stage-b-v2` 分支，基线 `eae9b05` 上方演进至 **`f6a3949`**）的系统实装与验证台账。全过程**零修改** Stage A 冻结核 `agentinfer/scheduling/clean_joint/v8.py`（Git blob `93dab54a56a658f744ab3c0e0e18a4a81969242b`）、`v9.py`（`150` 行）与 `agentinfer/agentcache/mori/clean_joint_v9.py`（`350` 行，合计严格 `500` 行）。

### 10.1 提交阶梯与核心工程机制

| 版本 | Commit SHA | 核心变更与修复的底层故障 |
|---|---|---|
| `v2.3` | `623e5819` | 恢复 `HybridTierIndex` 树权威驱逐；引入 `HybridRadix` `closure()` 闭合级联、`_unowned` Mamba 孤儿 Full 清理与 `prompt_tips`。 |
| `v2.3.1–v2.3.3` | `ef4d4dc5` / `8eab26f0` / `9c72be04` | 多级队列报价、预报价（pre-offer）与 `intact==0` 短路。实卡揭露 `Gemma-3` `Att09 (5,252.37 s)` 与 `Att10 (6,970.51 s, 43.39% SM)` 的每步 CPU/锁失效瓶颈。 |
| `v2.3.4` | `ee113fca` | 引入 `frontier_expand_epoch` + `valuation_revision` + `room`（消除 `pin_epoch` 全量重排风暴）；`_orphan_worklist` `swept_cut` 剪枝去重；`_dead_tips` 与 `_tip_prob` 缓存；SWA `queue_swa_writeback` `retained` Host 锁。`Att11` 将 Gemma-3 从 `6,970.51 s` 压回 `3,044.56 s`（`89.50%` 命中）。 |
| `v2.3.5` | `58f3a326` | 实现跨 6 组 SWA 同深度尾批处理 `_batch_backed_tail`（修复多组 SWA `other_depth == hi + 1` 导致 0% 批处理的问题）与零分配 `quote_only=True`。`3,500`-victim 规划 `338 ms -> 6.009 ms`（`quote_only` `1.858 ms`），10 并发等待 Decode 步长 `965 ms -> 5.85–6.70 ms`。**Gemma-3 Cell B `Att12` 跑出 `2,814.46 s`（`90.01%` 命中）打破所有历史基线。** |
| `v2.3.6` | `85026fe6` | 修复 Qwen3.8 `Probe 03` `0` 外部命中 Bug：`forget_program(program)` 改传 `_sync_memberships(program, drop_unowned=False)`，防止 `/programs/release` 即刻销毁分叉检查点与在途 D2H。`Probe 04` `5/5` 通过；`Att03` 完赛 `8,914.35 s` (`66.33%` 命中)，精确定位 `Host P3/P4` 包容性死锁。 |
| `v2.3.7` | `21e26082` | 重构 Host (`tier = 1`) 独占式 `P3a < P3b < P4` 优先序、`_batch_run`/`_batch_backed_tail` 中途 GPU pin 跳变 $O(1)$ `peer_ready` 边界与逐槽校验、主动写回 `max_priority=3` 防自毁守卫、`retry_backups` 最深单发去重及禁用 mid-decode 重试（暴露 `P1` 误反转导致 `Probe 05` Branch 2 失败）。 |
| **`v2.3.8`** | **`f6a3949f`** | 修复 `_placement_priority` 与 `_rank_backed` 的 `P1` 死亡子序为 `int(backed == self.tier)`（保留 `v2.3.4/v2.3.6` 的死亡 `Host-only < HBM-backed` 顺序并保持独占 `P3a < P3b < P4` 完整不变）。`Probe 06 (5/5)` 与 **`Qwen3.8 Att05` (`5,351.12 s`, `90.02%` 命中, `2,041.16 s` Mean JCT)** 全面通关。 |

### 10.2 权威驱逐 5 级优先序与 6 元组排序契约（`hiradix.py`）

全栈采用统一的 6 元组堆排序键 **`(priority, sub, price_key, acc_key, -depth, bid)`**（`candidate[1]` 始终保存非负物理 `price` 供代价累加）：

| 优先级 `priority` | `HBM (tier = 0)` 语义 | `Host DRAM (tier = 1)` 语义 | 排序键 `(sub, price_key, acc_key)` | 物理不变量说明 |
|---|---|---|---|---|
| **`0`** | `unowned_full` / `redundant` / `expired_swa(live=False)` | 同左 | `(0, 0.0, edge.accessed)` | 零有效损失垃圾优先 |
| **`1`** | `dead` 程序：`sub=0` `Host-backed` < `sub=1` `HBM-only` | `dead` 程序：`sub=0` `Host-only` < `sub=1` `HBM-backed` | `(int(backed == tier), 0.0, edge.accessed)` | `Host-only < HBM-backed` 防止先在 Host 误杀刚恢复 `warm` 退订的共有前缀后紧接着被 GPU 溢出双杀（Gate 9f / Probe 06） |
| **`2`** | `live` 已滑出窗口的 `expired_swa` | 同左 | `(0, 0.0, edge.accessed)` | SWA 边界外历史页零悬崖代价 |
| **`3`** (`a`/`b`) | `live Host-backed`：`sub=0`，按 $P_{\text{ret}}(H_{\text{HBM}})\cdot c_{\text{H2D}}$ 升序 | **`P3a (GPU-pinned, sub=0)`**：`-edge.accessed`（MRU 先删）；**`P3b (GPU-unpinned, sub=1)`**：`-price/len(ids), -edge.accessed`（HBM 最热者先删 Host 备份） | Tier 0: `(0, price/len, edge.accessed)`<br>Tier 1 `P3a`: `(0, 0.0, -edge.accessed)`<br>Tier 1 `P3b`: `(1, -price/len, -edge.accessed)` | **独占式多级核心不变式**：`P3a` 零独本损失且零削减 `pre_plan` 未锁备份池；`P3b` 让最冷未锁 HBM 块保留 Host 备胎，`HBM ∪ Host` 在 Qwen3.8 保持 `3,648` 块去重空间（`107%` 峰值工作集） |
| **`4`** | `live HBM-only`（全链路/SWA/Mamba 悬崖） | **`live Host-only`**（全系统独本，含 Mamba 70 块专属树干闭合） | `(0, price/len, edge.accessed)` | 真实重算损毁最后防线；`queue_hybrid_checkpoint` / `queue_swa_writeback` 强制 **`max_priority=3`**，绝不为制造冗余备份而误杀 `P4` |
| **`5`** | 非叶节点内部块 / `watched` 块 | 同左 | 仅当 `max_priority >= 5` 允许进入 | `_batch_run` 与 `_batch_backed_tail` 在 `tier=1, P3` 通过 GPU `ready_masks` 实现 $O(1)$ pin/unpin 切分界，保持与 `BruteHybridEvictionSearch` 100% 字节级一致 |

### 10.3 CPU、Probe 与双模型 L20X GPU 收据台账

1. **CPU 验证与微基准收据（`v2.3.8 @ f6a3949f`）**：
   - 聚焦与全量套件：`tests/agentcache/mori/test_clean_joint_stage_b_v2.py` **`114 passed`**（含 `Gate 9a` Gemma/Qwen 随机预言机、`Gate 9b` 防反转、`Gate 9e` 批处理延迟、`Gate 9f` Mamba 释放保持 Host 恢复、`Gate 9g` `P3a/P3b` 随机预言机 + Host 独占写回 + `retry_backups` 去重 + 双分叉 Host 溢出回归）；全量 `pytest tests/` **`2,427 passed, 45 skipped, 32 deselected`**（零失败；receipts 存于 `results/clean-joint-stage-b-v2.3.8/pytest-{stage-b,full-summary}.txt`）。
   - `Gate 9e` 耗时（`v2.3.7 / v2.3.8` 同级别，见 `results/clean-joint-stage-b-v2.3.7/pytest-stage-b.txt` 与 `verification.txt`）：HBM `3,500`-victim plan **`6.009 ms`**（限制 `< 9 ms`），quote-only **`1.858 ms`**（`< 2 ms`），Host `3,500`-victim **`5.430–5.575 ms`**（`< 12 ms`），10 等待者 Decode 步 **`5.85–6.71 ms`**（`< 7 ms`）。Ruff check/format、`git diff --check`、V8/V9 锁定检查全过。
2. **双分叉 Host 确定性恢复 Probe 台账**：
   - **Gemma-3 Probe 13 (`ee113fc`) & Probe 14 (`58f3a32`, GPU 7)**：`5/5` 过关，cold / hbm / restored 均 `32/32` token 严格一致，external restore `1,248` tokens / `398` H2D 块，清理后 GPU `compute [], graphics []`。
   - **Qwen3.8 Probe 04 (`85026fe`, GPU 3) & Probe 06 (`f6a3949`, GPU 3)**：`5/5` 过关，`1,483` 可用 GPU 槽位，双分支各完整外部恢复 **`12,544` tokens / `19` H2D 块**，`16/16` 续推逐 token 与冷输出严格一致（注：Probe 03 与 `v2.3.7` Probe 05 失败产物均完整原地留档）。
3. **L20X 真实长程回放台账与 Non-Run 声明**：
   - **Gemma-3 12B IT Cell B (`v2.3.5 Att12`, GPU 7)**：`1,402 / 1,402` 请求、`40 / 40` 程序、`49,151` GPU 槽、**`2,814.46 s`** makespan、Mean JCT **`1,090.47 s`**、**`64.00% HBM / 26.01% Ext / 90.01% Total`**、`1,386,538` H2D、`5` 抢占、`85.78%` 活跃 SM（全文含 58s 尾空窗 `83.91%`）、`0` 错误/外来 PID；全面超越 `Att05 (2,939.05 s)`、`MORI 11 (3,005.33 s)`、`Vanilla (3,038.60 s)`、`PT (3,114.32 s)`。报告：`GEMMA3_CELLB_V2_ATTEMPT12_REPORT.md`。
   - **Qwen3.8-27B AgentX 64/32 (`v2.3.8 Att05`, GPU 3)**：`2,151 / 2,151` 请求、`64 / 64` 程序、`1,483` GPU 槽、**`5,351.12 s`** makespan、Mean JCT **`2,041.16 s`（全场第 1）**、**`74.04% HBM / 15.98% Ext / 90.02% Total`（全场第 1）**、`24,394` H2D（比 MORI 11 少 `27.7%`）、`0` 抢占、TTFT P50/P95/P99/Max `0.87 / 154.09 / 535.83 / 1,640.30 s`、TPOT P50/P95 `42.176 / 103.815 ms`、Mean SM `95.28%`、`0` 错误/外来 PID；相比 `Att03 (8,914.35 s, 66.33%)` 降时 `-39.97%`、相比 `Att02 (6,103.79 s, 83.85%)` 降时 `-12.33%`，并在命中率、JCT、TPOT、H2D 与 P99/Max 尾 TTFT 全面优于 `MORI 11 (5,314.82 s)`（Makespan 微差 `+36.31 s / +0.68%` 归因于 Phase 2 待解的满序列全额准入排队保守性，Waiting mean `11.70 vs 0.44`）。报告：`QWEN38_64X32_V2_ATTEMPT05_REPORT.md`。
   - **Non-Run 声明**：Gemma-3 Cell B 在 `v2.3.5 (58f3a32)` 已完赛定稿，未在 `v2.3.8 (f6a3949)` 重复消费 1 张 L20X 重跑（仅由 CPU `Gate 9a/9b/9e/9g` 回归覆盖 `v2.3.6–v2.3.8`）；Phase 2 调度调整尚未编码或上卡，待用户评审后决定。

---

## 11. Stage B Phase 2 联合调度迭代、`v2.4–v2.13` 系统演进与最优配置归档（`v3.3`，代码 `v2.4–v2.13`）

本节在完整保留第 1–10 节历史演进的基础上，按**追加式版本管理（Append-Only Versioning）**记录 Stage B Phase 2 在独立分支 `local/clean-joint-stage-b-v2`（[`/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2`](file:///data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2)）自 `v2.3.8 (f6a3949)` 到 `v2.13 (5589521)` 的系统代码演进、源码模块修改边界、可审计双模型 L20X 实证账本与复现命令。全程继续保持 Stage A 冻结核 `agentinfer/scheduling/clean_joint/v8.py`（Git blob `93dab54a56a658f744ab3c0e0e18a4a81969242b`）、`v9.py` 与 `clean_joint_v9.py` 零改动。

### 11.1 `v2.4–v2.13` 提交阶梯、核心机制变化与全量实测账本

| 版本 | Commit SHA | 主要修改模块 | 核心机制演进说明 | Gemma-3 Cell B（`Att` / `MK` / `SM` / `HBM` / `Pre` / 门槛） | Qwen3.8 64/32（`Att` / `MK` / `JCT` / `TotHit` / `SM` / 门槛） | 系统裁决与工程教训 |
|---|---|---|---|---|---|---|
| `v2.3.8` *(基线)* | `f6a3949` | `hiradix.py` | Phase 1 树权威独占缓存定版 | `Att13`: `2,882.66 s` / `82.70%` / `65.16%` / `6` (`1/4`) | `Att05`: `5,351.12 s` / `2,041.16 s` / `90.02%` / `95.28%` (`2/4`) | Phase 1 收官，确认全序列占坑限制 Qwen 并发 |
| **`v2.4`** | `cd86298` | `core.py`, `scheduler.py`, `offload.py`, `hiradix.py` | 9 箱对数 `EmpiricalHazard`；两级 `hard_acting_hot_slots`；`_hybrid_output_q90`；4 层排队序；`age / n_act` 等待信用与 `_host_writeback_plan` | `Att14`: `2,912.07 s` / `81.53%` / `41.28%` / `7` (**`0/4`**) | `Att06`: `5,648.65 s` / `2,240.32 s` / **`90.95%`** / `86.33%` (**`1/4`**) | 对数风箱与 `Q90` 首推 Qwen 总命中 `90.95%`；但 `n_act` 过度稀释信用 + 队步失效拖低 SM |
| **`v2.5`** | `fb3b998` | `hiradix.py`, `scheduler.py` | 新增 SWA `transient_swa` 与 `skipped_hbm < 2`；`wait_credit` 去 `dma` 上界改 `age/running_n`；Tier-3 首加 `2*h_hbm` FIFO 老化；`_batch_unbacked_zero_tail` | `Att15`: `2,842.31 s` / `84.76%` / `63.78%` / `2` (**`1/4`**) | `Att07`: `7,861.46 s` / `3,263.24 s` / `74.03%` / `96.63%`, `4` 抢 (**外来PID FAIL**, `0/4`) | 证明无封顶 `age/running_n` 会使冷启强拆活 `P4` Mamba 导致灾难塌方 |
| **`v2.6`** | `85b951b` | `hiradix.py`, `kv_cache_manager.py`, `offload.py`, `scheduler.py` | `max_priority=4` 护栏；恢复 `min(dma, age/running_n)` 封顶；`(demand, credit)` 剪枝与 `min_deficit - 1`；`_host_p3_fail_state`；Tier-3 `min(swap_wait, 0.5*h_as)` | `Att16`: `2,840.08 s` / `83.19%` / **`66.25%`** / `3` (**`1/4`**) | `Att08`: **`5,077.84 s` Host 分配断言崩溃**（前 `86.82%` / `82.91%` SM, **CRASH `0/4`**) | 恢复有界封顶稳住 Gemma HBM；写回/分配交界断言缺陷致 Qwen 崩溃 |
| **`v2.7`** | `31de082` | `block_pool.py`, `hiradix.py`, `kv_cache_manager.py`, `offload.py`, `scheduler.py` | 修复 Host 先 `plan_eviction` 再 `begin_writeback` 与释放回滚；`_swa_leases` 批量化；引入 `n_prog` 与 `0.25*h_as` 老化；`wake_at >= 2.0 s` | `Att17`: `2,851.87 s` / `86.05%` / `65.76%` / **`0`** (**`2/4`**) | `Att09`: `6,343.38 s` / `2,590.93 s` / `82.83%` / **`97.35%`** (**`1/4`**) | 崩溃清零；`0.25*h_as` + `n_prog` 让 `turn-0` 过早插队砸坏多轮缓存 |
| **`v2.8`** | `ddce432` | `block_pool.py`, `hiradix.py`, `offload.py`, `scheduler.py` | 移除 Tier-3 老化与 `n_prog`；`wake_at = 1.0 s`；`_batch_unbacked_live_tail`；**从 `hard_acting_hot` 移除 Host-backed `P3`** | `Att18`: `2,850.90 s` / `83.70%` / **`32.40%`** / `4` (**`0/4`**) | `Att10`: **`5,176.10 s`** / **`1,992.79 s`** / **`91.26%`** / `94.08%` (**`3/4`**) | Qwen 首次 `5,176 s` (`3/4` 过门)；Gemma 证实突发思考期 Host-backed `P3` 绝不可去保护 |
| **`v2.9`** | `11558df` | `hiradix.py`, `kv_cache_manager.py`, `offload.py`, `scheduler.py` | 恢复 burst Host-backed `P3` 硬保护；**误引入 `drain_ready`（报价拒单触发 `DrainWitness`）**；加回 `swap_wait_s` 老化；`_swa_publish_entries` | `Att19`: **`33.02 s` `IndexError` 崩溃** (**CRASH `0/4`**) | `Att11`: `5,823.69 s` / `2,271.45 s` / `88.90%` / `92.10%` (**`0/4`**) | 否决 `drain_ready` 误伤并发与 `P4`；修复发布前须 `insert()` 获取路径 |
| **`v2.10`** | `6ae1f6a` | `hiradix.py`, `kv_cache_manager.py`, `scheduler.py` | 废除 `drain_ready` 与 Tier-3 老化；修复 `_swa_publish_entries` 并预取 `span_arrays`；新增 `cold_quote_rejects >= 2` | `Att21`: **`2,732.65 s`** / `88.76%` / `64.47%` / `1` (**`3/4`**) | `Att13`: `5,213.15 s` / **`1,987.81 s`** / `91.24%` / `93.09%` (`In-flt 98.66%`, **`2/4`**) | **`5/8` 双胜 MORI 11**；Gemma 仍受 CPU 调度卡顿牵制，Qwen `rejects>=2` 堵死短冷回填 |
| **`v2.11`** | `ba57a87` | `block_pool.py`, `hiradix.py`, `kv_cache_manager.py`, `scheduler.py` | 合入 **4 项 Gemma CPU 无损并行加速**；`wake_at = 1.0 s`；`cold_quote_rejects >= 3`；**加回 Tier-3 `60 s` 老化** | `Att22`: **`2,707.63 s`** / `89.36%` (`In-flt 93.59%`) / **`65.92%`** / `2` (**`3/4`**) | `Att14`: `5,362.14 s` / `2,089.43 s` / **`91.38%`** / **`95.44%`** (**`2/4`**) | 4 项 CPU 优化使 Gemma 前 3/4 达 `92.5–94.5%`；但 `60 s` 老化拖垮 Qwen 步长与工期 |
| **`v2.12`** | `aff1311` | `scheduler.py` | Tier-3 老化提至 `120 s`；新增 **`3/4` 几何需求递减冷回填（上限 `6`）**；`wake_at` 退回 `2.0 s` | `Att23`: **`2,699.39 s`** / `89.58%` / `64.19%` / `1` (**`3/4`**) | `Att15`: *(12/13 释放竞态未评分)* `5,647.89 s` / `2,186.28 s` / `89.91%` / `93.71%` (**`0/4`**) | `120 s` 老化仍破坏 Qwen 多轮（`+26` `t>0` 冷 miss）；`wake_at=2.0` 压低 Gemma Q1–Q3 SM |
| **`v2.13` (最优)** | **`5589521`** | `scheduler.py` *(纯 3 处策略回正)* | **彻底回退所有 Tier-3 老化**；**保留 `3/4` 几何冷回填（上限 `6`）与精确单调 `rejected_quotes`**；**恢复 backed `P3` `wake_at = 1.0 s`**；保留 `v2.11` 全套 CPU 优化 | **`Att24`**: **`2,661.81 s`** / **`90.54%`** / **`64.55%`** / `3` (**`3/4`, 11/11 PASS**) | **`Att16`**: **`5,170.45 s`** / `2,038.37 s` / **`90.84%`** / **`96.36%`** (`0` 抢, **`3/4`, 13/13 PASS**) | **现阶段唯一 `6/8` 最优收敛（归一化 Makespan `1.8585`），全面击败 MORI 11**；待讨论剩余 2 项 Gap |

### 11.2 最优轮次 `v2.13` 核心系统设计与已否决路径归档

1. **决策核与不变量列表（`scheduler.py`, `core.py`, `hiradix.py`, `offload.py`）**：
   - **因果估值层（`core.py`）**：`EmpiricalHazard` 维护 `decay=0.90` 的 9 区间对数时间分箱（`[0, 1, 2, 4, 8, 16, 32, 64, 128, +∞)`），支持开区间在线老化暴露累加与全域先验平滑。
   - **保护边界层（`hiradix.py` `hard_acting_hot_slots`）**：处于 `in_burst` 突发工具期（`age <= min(median_gap, 0.5 * h_hbm)`）的活跃持有者全体 GPU 槽位（含 Host 备份）受硬保护；超期仅保 `unbacked` 独本，已备份进入 `P3` 与等待队列公平竞价。
   - **准入排队与冷回填层（`scheduler.py`）**：
     - `_hybrid_output_reserve` 用最近 `128` 完成请求的 `Q90`（含 `[max(256, 2*page_size), _MAX_NEW_TOKENS]` 安全边界）估算残余槽需求；
     - `_hybrid_waiting_key` 四层严守 `(not drain_head, tier, 0, ...)`：`holds_kv (0) > HBM-hit (1) > Host-warm (2) > Cold (-turns, num_prompt_tokens, arrival_time) (3)`；
     - 在 `_hybrid_prefills` 对需要驱逐（`needed > 0`）的候选以 `credit = gain + min(dma, age/running_n) * I[slack>=0 and host_free>=needed]` 对标 `plan_eviction(..., quote_only=True, max_priority=4)`；
     - 冷请求报价剪枝：精确单调 `(demand >= d0 and credit <= c0 and e0 <= excluded)` + 几何递减回填（`cold_quote_rejects >= 3` 后仅放行 `demand <= 3/4 * min_rejected` 且上限 `6`）；
     - 分层 `wake_at`：`1.0 s`（backed `P3` 达标窗口） / `2.0 s`（`host_blocked`） / `4.0 s`（硬悬崖）。
   - **CPU 热路径无损优化（`v2.11` 保留于 `v2.13`）**：`_HybridSimpleRun` 连续同价页批合并 + 懒展开 `.bundles`、`discard_detached_hashes_batch`、`pin_changed_batch` 内联 `classify` 与 `publish_swa` $O(1)$ 守卫、移除 `_allocate_hybrid_restore` 冗余 `_valid_mixed_tables`。

2. **已正式否决（Rejected）的路线记录**：
   - ✘ **Tier-3 `turn-0` FIFO 老化插队（`v2.5 / v2.7 / v2.9 / v2.11 / v2.12` 多次负例实证）**：均导致多轮活跃程序被冷启抢占工作集、引擎步数膨胀 `+18k–22k` 与更差 Makespan；
   - ✘ **报价拒单时 arm `DrainWitness`（`v2.9`）**：锁死并行批宽与强杀 `P4`；
   - ✘ **突发期去掉 Host-backed `P3` 硬保护（`v2.8`）**：直接引起 Gemma `3.34M` H2D 风暴与 `32.40%` HBM 崩塌；
   - ✘ **凸性报价剪枝 `credit * d0 <= c0 * demand`**：经 Opus/Astra 给出 `30`-block Mamba 阶跃闭合反例证伪（会合法放行却被错误剪枝），保留绝对单调 `credit <= c0`。

### 11.3 可复现验证命令、证据清单与非全胜说明

1. **CPU 静态检查与全量回归（`v2.13 @ 5589521`）**：
   ```bash
   cd /data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2
   /tmp/omni-ce-dev-tools/bin/ruff check agentinfer/agentcache/mori/scheduler.py tests/agentcache/mori/test_clean_joint_stage_b_v2.py
   /tmp/omni-ce-dev-tools/bin/ruff format --check agentinfer/agentcache/mori/scheduler.py tests/agentcache/mori/test_clean_joint_stage_b_v2.py
   PYTHONPATH=/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2:/tmp/clean-joint-v234-test-deps.qpGVpg:/tmp/clean-joint-v234-extra-deps.t2rKno \
     /data/zx-envs/agentinfer-vllm-0.31.0/bin/pytest -q tests/agentcache/mori/test_clean_joint_stage_b_v2.py
   # -> 122 passed in 76.55s
   TMPDIR=/dev/shm/p213 PYTHONPATH=/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2:/tmp/clean-joint-v234-test-deps.qpGVpg:/tmp/clean-joint-v234-extra-deps.t2rKno \
     /data/zx-envs/agentinfer-vllm-0.31.0/bin/pytest -m cpu --basetemp=/dev/shm/p213/b -q \
     2>&1 | tee /data/zx/agent-kvc/results/clean-joint-stage-b-v2.13/pytest-full-summary.txt
   # -> 2,435 passed, 45 skipped, 32 deselected, 0 failed in 435.00s
   ```
   *(全套 `v2.4–v2.13` 汇总日志存放于 `results/clean-joint-stage-b-v2.{4..13}/pytest-full-summary.txt`，并在 `clean-joint-artifacts-20261203` 分支备份。)*

2. **L20X 双模型实卡阻断式验证命令（由 Codex 执行并验证，严格单卡隔离）**：
   ```bash
   # Gemma-3 12B IT Cell B (GPU 4)
   /usr/bin/gpu run -G 4 -t 20m -n CleanJoint-v2.13-gemma3-probe -w 60s -- \
     /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe_gemma3_v2.py 25
   /usr/bin/gpu run -G 4 -t 2h -n CleanJoint-v2.13-gemma3-replay -w 60s -- \
     /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/run_stage_b_v2.py gemma3-40x20-cellB clean_joint 24

   # Qwen3.8-27B AgentX 64/32 (GPU 7)
   /usr/bin/gpu run -G 7 -t 30m -n CleanJoint-v2.13-qwen38-probe -w 60s -- \
     /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe_qwen38_v2.py 16
   /usr/bin/gpu run -G 7 -t 3h -n CleanJoint-v2.13-qwen38-replay -w 60s -- \
     /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/run_stage_b_v2.py qwen38-64x32 clean_joint 16
   ```

3. **最终验证证据路径**：
   - 联合摘要：[v213_dual_codex_summary.md](file:///data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/v213_dual_codex_summary.md)（及镜像 `results/clean-joint-stage-b-v2.13/v213_dual_codex_summary.md`）
   - 分模型完整审计报告：[GEMMA3_CELLB_V2_ATTEMPT24_REPORT.md](file:///data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/GEMMA3_CELLB_V2_ATTEMPT24_REPORT.md) · [QWEN38_64X32_V2_ATTEMPT16_REPORT.md](file:///data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/QWEN38_64X32_V2_ATTEMPT16_REPORT.md)
   - 非全胜与限制说明：`v2.13` 未实现 `8/8`（Gemma `Preemptions = 3 > 2`，Qwen `Mean JCT = 2,038.37 s > 2,000 s`）；同时 Prometheus 导出未包含 `Completed D2H blocks` 与直接写入/空闲细分时序（采用独立 NVML 采样与零 SM Proxy 口径替代）。已按用户要求于本轮收敛暂停，暂不实施 `v2.14` 改动。

---

## 12. Stage B v3.0 → v3.6 真实 L20X 验证、工程演进与活跃程序并发约束（2026-12-19）

### 12.1 版本链、选择依据与适用边界

**保留 v3.5（`9f88328`）作为 v3 研究基线**。按下文六臂配对结果，它在两个模型上的 Mean JCT 均最低，Gemma 工期最短。Qwen 比 v2.13 多用 101.065 s。v3.5 通过 3/8 项历史性能门槛，v3.0 为 4/8，v2.13 为 6/8。选择依据是本组双模型平均完成时间与无抢占表现。若计入方法论文附录 G.2 的其他历史试验，[v2.10](../stage_b_hybrid/v210_dual_codex_summary.md) 的 Qwen Mean JCT 曾达到 1,987.81 s。

本文档版本 v3.6 覆盖到第四次 GPU 回放。第 8 节旧标题中的 v3.0 是早期设计名称。本节 v3.0 特指下表的实测提交。以下每行的父提交为上一行，MORI 11 是独立对照 `e13f4214f41daaee251a311144a4682798f439de`。

| 轮次 | 完整 Git revision | 回放及处置 |
|---|---|---|
| v2.13 | `5589521c314ac59f2bc755ad89ebfdb6571f4139` | Gemma Att24、Qwen Att16，冻结校验基准 |
| v3.0 | `12e746dd817fcc81995d616194c6869cf1873d74` | 双模型 Att01，已合入 v3.1–v3.3 的 CPU 开发工作 |
| v3.4 | `9f0c38f28b5f5d6c3e95d0d0bfaed70680249b2e` | Att02，校准恢复、冷队首和快返回 |
| v3.5 | `9f88328f9165e2fbdcc3691c1e18de770018780e` | Att03，往返价格、备份保护、Host 优先 |
| v3.6 | `006c116d79d56791cd387c9dcece60a81cb03f71` | Att04，紧急冷补偿与轮询扣减 |
| revert-to-v3.5 | `fa39f03b7c1e1b95557479f4611817a7306c2fa0` | 追加逆向补丁，Git 树与 v3.5 完全一致，无新增实卡观测 |

工作树 `/data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2`，本地分支 `local/clean-joint-stage-b-v2`。回退保留四次实验提交。报告中的“未推送”记录各轮当时状态。版本核对使用各轮 `verified.log:1-9`、[最终对照 JSON](../stage_b_hybrid/v36_dual_tools/comparison.json) 的 `revision` 与 §12.7 的 Git 命令。

### 12.2 从程序准入到同一步的批处理与缓存决策

v2.13 沿用 `MoriProgramAdmissionController` 和 `MoriTimer`。程序层处理逻辑请求、激活与周期事件，原生调度器另行处理实际可运行批。工具间隔从短突发切成长尾后，过强的热保护可能继续占用 HBM。v3 的 `CleanJointV3AsyncSchedulerBridge` 把 ADD、恢复、完成与 RELEASE 交给引擎线程的 `ProgramLifecycle`，`uses_periodic_timer=False`。等待兴趣从到达保留到真正执行或取消。这样下一次组批可以直接看到带着工具结果返回的请求，不必等外层周期。禁用外部定时器由执行路径核对，引擎内部仍有刷新和重试时点。

| 决策 | v3.5 实装与边界 | `9f88328` 源码，相对 `agentinfer/agentcache/mori/` |
|---|---|---|
| 更新价格 | `JointV3` 只读已发生的事件。快分量和分段指数尾分别估算工具回归，等待 tip 取 1，工具期至多 0.99。分组 KM 用盲估 Q99 与条件最早完成时间，不读取请求的 `max_tokens` | `bridge.py:117-166`、`program_lifecycle.py:59-78,139-210,226-252`、`joint_v3.py:24-231,502-506` |
| 确认容量 | `MoriKVCacheManager` 从分组峰值减去已附着量，计入 SWA 暂态、Mamba 轮转、在途请求与适用水位。按额外需求升序模拟完成。`MoriBlockPool` 的引用钩子只在最后一个引用释放时归还共享槽 | `kv_cache_manager.py:54-161,402-424,471-496`、`block_pool.py:272-274,375-377,417-419`、`scheduler.py:1496-1568,2009-2051` |
| 组批 | `MoriScheduler` 先保障 Decode。Tier-0/1 先试要恢复或剩余 ≤ 2,048 token 的请求，再试分块续算、余下 Tier-0/1、160 s 紧急冷队首、Tier-2 Host、80 s 常规老化冷队首、其余 Tier-3。最老冷队首一次最多 1,024 token | `scheduler.py:1570-1619,1664-1686,1838-1953` |
| 防止无谓排空 | 紧急队首试过分块且安全检查失败、独自可在水位线上完成、运行数 > 2 且无现行排空时才启动 Banker 排空。价格拒绝不触发。暂停后续 Tier-2/3，保留驻留者与热前缀推进 | `scheduler.py:1736-1749,1880-1896` |
| 经济核价与提交 | `HybridRadix` 对 Full、SWA 和 Mamba 计算原子依赖闭包。HBM P3/P4 同序比较每槽损失，`_QuoteCursor` 仅在版本、排除集合与价格一致时复用。需要竞争时先检查 `gain() > quote.price`，再核 `HybridOffer` 和实际计划 | `hiradix.py:2532-2597,3332-3382,3731-3843,3911-3940`、`scheduler.py:1750-1828`、`kv_cache_manager.py:498-515` |
| 异步搬运 | `MoriCPUOffloadConnector` 提供槽大小和双向计时，`MoriHiCacheController` 在提交写回前核查 Host 缺口，在恢复确认时反馈实际成本 | `connector.py:104-119,158-214,620-647`、`offload.py:152-189,669-676,729-757` |

Lazy Banker 对当前盲估峰值给出存在安全完成顺序的证书。设 $B$ 为驻留请求数，$|\mathrm{multi\_ref}|$ 为共享引用条目数，检查复杂度为 $O(B\log B+|\mathrm{multi\_ref}|)$。流式输出可能抬高峰值，因此 Decode 扩容重新检查。生产搜索的 P4 下界精化预算默认为 16，实际计划要复核，候选选择可能近似。公式和运行示例见[方法论文 §3–6、附录 H](../paper/CLEAN_JOINT_METHOD_PAPER.md)。

### 12.3 回放矩阵与性能门槛

六臂按相同 trace、cohort 与 plan 配对，各模型各版本一次完整回放。历史基线使用其他日期或物理卡。比较用于描述观察到的差异，多项改动一起上线，无法单独归因。数值按[六臂报告](../stage_b_hybrid/V3_6_DUAL_GPU_REPORT.md)第 36–114 行展示到三位小数，计数精确至整数。[原始精度 CSV](../stage_b_hybrid/v36_dual_tools/comparison.csv)含各臂来源和差值，门槛用未舍入值。✓ 表示通过，× 表示未过。参考臂按同一门槛回算。

JCT 从程序获得回放位置计到完成。Makespan 包含整个回放窗口。Replay SM 取窗口内 NVML 均值，In-flight SM 只取有请求在途的采样。HBM / Host 命中率共用前缀查询 token 分母，Total 按未舍入值合计。冷响应命中 token 数为零，共同冷集取六臂交集。TTFT 包含等待、搬运及首 token 计算，高分位用 exclusive。TPOT 取首 token 后平均耗时，p95 用 inclusive。低 KV 且积压表示 KV 使用率 < 70% 且至少 5 个请求等待的引擎样本占比。旧臂 D2H 缺测用 “—” 表示。Prefill 累计时间可与其他工作重叠。

#### Gemma-3 12B IT · Cell B 40/20

40 个程序，20 个并发位置，1,402 条成功响应。六臂共同冷集含 150 条。四项依次为 SM ≥ 90%、HBM ≥ 64%、抢占 ≤ 2、Makespan < 2,750 s。证据 `v36_dual_tools/comparison.csv:2-44`。

| 指标 | MORI 11 | v2.13 | v3.0 | v3.4 | **v3.5** | v3.6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mean JCT (s) | 1,191.849 | 1,036.088 | 1,025.507 | 1,014.039 | 1,004.663 | 1,024.107 |
| Makespan (s) | 3,005.329 | 2,661.810 | 2,657.715 | 2,638.789 | 2,630.663 | 2,646.990 |
| Replay SM (%) | 92.933 | 90.537 | 90.250 | 88.214 | 89.617 | 89.875 |
| In-flight SM (%) | 95.077 | 92.123 | 92.622 | 91.660 | 92.990 | 93.255 |
| HBM hit (%) | 58.377 | 64.551 | 60.002 | 44.073 | 58.435 | 56.872 |
| Host hit (%) | 26.123 | 25.065 | 30.211 | 46.032 | 31.800 | 32.959 |
| Total hit (%) | 84.500 | 89.616 | 90.213 | 90.105 | 90.234 | 89.831 |
| 抢占 (次) | 0 | 3 | 0 | 0 | 0 | 0 |
| H2D (槽) | 1,129,791 | 1,399,985 | 1,348,189 | 2,464,784 | 1,573,850 | 1,740,937 |
| D2H (槽) | — | — | 1,196,975 | 1,207,450 | 1,194,850 | 1,137,087 |
| 前缀查询 (token) | 103,498,962 | 103,498,962 | 103,498,962 | 103,498,962 | 103,498,962 | 103,498,962 |
| HBM 命中 (token) | 60,419,536 | 66,809,136 | 62,101,472 | 45,615,344 | 60,479,200 | 58,861,456 |
| Host 命中 (token) | 27,036,912 | 25,942,288 | 31,267,888 | 47,642,352 | 32,912,448 | 34,112,640 |
| Prefill 计算 (token) | 16,042,514 | 10,747,538 | 10,129,602 | 10,241,266 | 10,107,314 | 10,524,866 |
| Prefill 累计 (s) | 889.788 | 841.216 | 740.649 | 730.917 | 715.512 | 738.718 |
| 引擎步数 | 130,675 | 111,417 | 116,293 | 110,107 | 115,398 | 113,703 |
| 冷响应 (条) | 257 | 203 | 195 | 198 | 196 | 201 |
| 冷 TTFT p99 (s) | 989.810 | 107.379 | 396.463 | 211.513 | 266.347 | 174.049 |
| 冷 TTFT max (s) | 1,141.461 | 174.747 | 427.823 | 236.917 | 367.009 | 184.403 |
| 共同冷集 TTFT p99 (s) | 1,032.430 | 135.921 | 411.163 | 223.830 | 314.084 | 179.140 |
| 全体 TTFT p50 (s) | 0.429 | 0.449 | 0.895 | 1.554 | 0.816 | 0.953 |
| 全体 TTFT p95 (s) | 38.080 | 57.293 | 20.172 | 22.700 | 24.410 | 23.114 |
| 全体 TTFT p99 (s) | 343.972 | 88.601 | 183.970 | 106.049 | 144.459 | 162.825 |
| 全体 TTFT max (s) | 1,141.461 | 174.747 | 427.823 | 236.917 | 367.009 | 184.403 |
| TPOT p50 (ms) | 22.551 | 25.086 | 25.257 | 26.120 | 24.434 | 25.144 |
| TPOT p95 (ms) | 64.174 | 51.134 | 60.962 | 61.992 | 59.629 | 58.603 |
| 低 KV 且积压 (%) | 0.337 | 10.227 | 9.470 | 5.447 | 10.769 | 9.231 |
| SM 样本数 | 1,496 | 1,278 | 1,329 | 1,319 | 1,315 | 1,322 |
| SM 为 1–89% 的样本数 | 150 | 228 | 184 | 172 | 169 | 173 |
| 最长采样间隔 (s) | 12.123 | 17.451 | 2.105 | 2.064 | 2.066 | 2.074 |
| 门槛（按上文顺序） | ✓×✓× (2/4) | ✓✓×✓ (3/4) | ✓×✓✓ (3/4) | ××✓✓ (2/4) | ××✓✓ (2/4) | ××✓✓ (2/4) |

#### Qwen3.8-27B · AgentX 64/32

64 个程序，32 个并发位置，2,151 条成功响应。六臂共同冷集含 208 条。四项依次为 SM ≥ 95%、Total ≥ 90%、Mean JCT < 2,000 s、Makespan < 5,200 s。零抢占另属完整性要求。证据 `v36_dual_tools/comparison.csv:45-90`。

| 指标 | MORI 11 | v2.13 | v3.0 | v3.4 | **v3.5** | v3.6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Mean JCT (s) | 2,105.104 | 2,038.367 | 2,058.865 | 2,116.327 | 2,006.165 | 2,279.632 |
| Makespan (s) | 5,314.816 | 5,170.447 | 5,228.837 | 5,535.416 | 5,271.512 | 5,790.445 |
| Replay SM (%) | 97.043 | 96.363 | 94.688 | 93.498 | 92.947 | 92.891 |
| In-flight SM (%) | 99.636 | 98.517 | 99.069 | 97.024 | 98.621 | 95.771 |
| HBM hit (%) | 70.716 | 75.226 | 67.347 | 63.263 | 63.901 | 63.100 |
| Host hit (%) | 18.373 | 15.616 | 24.470 | 26.314 | 27.407 | 25.229 |
| Total hit (%) | 89.088 | 90.842 | 91.817 | 89.577 | 91.308 | 88.329 |
| 抢占 (次) | 0 | 0 | 0 | 0 | 0 | 0 |
| H2D (槽) | 33,751 | 23,729 | 34,637 | 40,674 | 38,056 | 40,338 |
| D2H (槽) | — | — | 43,729 | 75,436 | 43,352 | 84,609 |
| 前缀查询 (token) | 158,974,815 | 158,974,815 | 158,974,815 | 158,974,815 | 158,974,815 | 158,974,815 |
| HBM 命中 (token) | 112,420,112 | 119,589,792 | 107,065,392 | 100,572,304 | 101,586,800 | 100,313,584 |
| Host 命中 (token) | 29,207,920 | 24,825,360 | 38,900,512 | 41,832,672 | 43,570,016 | 40,107,872 |
| Prefill 计算 (token) | 17,346,783 | 14,559,663 | 13,008,911 | 16,569,839 | 13,817,999 | 18,553,359 |
| Prefill 累计 (s) | 2,432.730 | 2,206.054 | 2,131.394 | 2,588.094 | 2,215.753 | 2,913.911 |
| 引擎步数 | 115,223 | 129,730 | 140,340 | 126,757 | 129,514 | 125,147 |
| 冷响应 (条) | 292 | 266 | 232 | 271 | 241 | 294 |
| 其中非首轮冷响应 (条) | 228 | 202 | 168 | 207 | 177 | 230 |
| 冷 TTFT p99 (s) | 2,134.565 | 1,572.895 | 1,944.987 | 860.138 | 1,120.751 | 374.877 |
| 冷 TTFT max (s) | 2,647.261 | 2,239.295 | 2,053.893 | 901.108 | 1,159.960 | 417.145 |
| 共同冷集 TTFT p99 (s) | 1,885.433 | 2,121.185 | 1,581.428 | 816.428 | 1,142.702 | 374.723 |
| 全体 TTFT p50 (s) | 0.523 | 0.877 | 1.234 | 1.723 | 1.287 | 2.299 |
| 全体 TTFT p95 (s) | 95.622 | 172.007 | 85.739 | 167.002 | 88.044 | 214.385 |
| 全体 TTFT p99 (s) | 869.832 | 561.377 | 925.806 | 538.319 | 796.115 | 352.716 |
| 全体 TTFT max (s) | 2,647.261 | 2,239.295 | 2,053.893 | 901.108 | 1,159.960 | 810.643 |
| TPOT p50 (ms) | 41.401 | 37.436 | 34.406 | 45.114 | 37.739 | 46.932 |
| TPOT p95 (ms) | 124.805 | 120.886 | 82.217 | 128.073 | 99.745 | 138.789 |
| 低 KV 且积压 (%) | 1.344 | 41.879 | 71.795 | 28.386 | 59.881 | 33.392 |
| SM 样本数 | 2,648 | 2,510 | 2,608 | 2,760 | 2,630 | 2,890 |
| SM 为 1–89% 的样本数 | 13 | 108 | 57 | 162 | 85 | 252 |
| 最长采样间隔 (s) | 16.480 | 17.344 | 12.350 | 15.447 | 10.484 | 9.879 |
| 门槛（按上文顺序） | ✓××× (1/4) | ✓✓×✓ (3/4) | ×✓×× (1/4) | ×××× (0/4) | ×✓×× (1/4) | ×××× (0/4) |

### 12.4 完整性、物理几何与调度计时

每轮实卡完整性 Gemma 11/11、Qwen 13/13，每轮 3,553 条请求全部完成。各轮探针检查 Gemma 36/36、Qwen 50/50，冷、HBM、Host 恢复 token ID 一致。Gemma 每路径 32 个 ID，强制恢复命中 1,248 个 token、搬回 398 槽。Qwen 每分支 16 个 ID、命中 12,544 个 token、搬回 19 槽，两分支共 38 槽，另做 HBM 重复诊断。八次 v3 回放中崩溃、抢占、安全违规、未来读取均为 0。v3.5 的两模型另各过 15/15 项 v3 检查。探针门槛与回放性能分别验收。

| L20X 回放 | token/槽 | tensor 数 | 字节/槽 | MiB/槽 | HBM 可用槽 | Host 槽 |
|---|---:|---:|---:|---:|---:|---:|
| Gemma-3 12B IT | 16 | 8 | 1,048,576 | 1 | 49,151 | 106,093 |
| Qwen3.8-27B | 784 | 16 | 51,380,224 | 49 | 1,483 | 2,165 |

Qwen 每槽为 **16 × 784 × 4 × 256 × 2 × 2 = 51,380,224 B = 49 MiB**。六个因子依次为张量数、每槽 token 数、KV 头数、头维度、K/V 两份和每元素字节数。旧 CPU 模拟模板沿用 48 MiB。所有实卡成本均按实际 49 MiB 核算。表中容量取完整回放，Gemma 强制恢复探针另用较小的 Host 池。

| v3.5 终态 | H2D (GB/s) | D2H (GB/s) | `q_pcie_1` (µs/槽) | `q_restore` | P3 往返系数 (µs/槽) |
|---|---:|---:|---:|---:|---:|
| Gemma | 44.063430 | 36.201854 | 4.203585 | 0.445739 | 102.777 |
| Qwen | 50.108356 | 47.378379 | 426.772995 | 0.460231 | 4,699.458 |

双向 CUDA event 提供实际搬运耗时。终态系数由 `(raw_h2d + raw_d2h + q_pcie_1)/(1 - q_restore)` 求得，尚未乘返回概率或计首次降级。终态估计不代表全程均价。证据 [物理槽收据与计算](../stage_b_hybrid/v36_dual_tools/physical-costs.csv) 第 1–11 行、[v3.5 报告](../stage_b_hybrid/V3_5_DUAL_GPU_REPORT.md) 第 110–136 行和 `V3_6_DUAL_GPU_REPORT.md:223-238`。

**引擎 CPU 热路径**。下表来自实卡回放的终态 `policy`，最近至多 100,000 个观测按最近秩统计。排队缩水是从到达至准入前两层总可执行前缀缩短的请求计数，P4 近似为 `p4_lb_approximations`。v3.4 Banker p99 约 4.9–9.3 µs，v3.5 是 9.177 / 1.303 µs。单项分位数不能相加或推断总 CPU 时间。见 `v36_dual_tools/comparison.json:87-106,218-237,349-368,476-495,758-777,891-910,1024-1043,1154-1173`。

| 轮次 · 模型 | 调度 p50 (ms) | p95 (ms) | p99 (ms) | Banker 样本 | Banker p99 (µs) | 排队缩水 | P4 近似 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v3.0 · Gemma | 0.319338 | 3.581021 | 29.796465 | 78,971 | 36.127 | 2 | 0 |
| v3.0 · Qwen | 0.379287 | 8.119789 | 15.561027 | 100,000 | 1.128 | 33 | 946 |
| v3.4 · Gemma | 0.348482 | 3.600316 | 37.780707 | 48,173 | 9.257 | 0 | 0 |
| v3.4 · Qwen | 0.361891 | 7.681776 | 13.462471 | 100,000 | 4.856 | 92 | 45 |
| v3.5 · Gemma | 0.317056 | 3.394965 | 26.304998 | 53,102 | 9.177 | 1 | 0 |
| v3.5 · Qwen | 0.420183 | 7.319288 | 13.054685 | 100,000 | 1.303 | 38 | 2,218 |
| v3.6 · Gemma | 0.337656 | 4.020124 | 30.875845 | 54,370 | 9.125 | 2 | 0 |
| v3.6 · Qwen | 0.380262 | 7.962006 | 12.915903 | 100,000 | 5.477 | 110 | 3,424 |

### 12.5 四轮工程复盘

#### v3.0 · `12e746d` · Att01

首个提交包括 v3.1 的增量共享引用与条件 KM，v3.2 的可续算报价和按槽平滑，v3.3 的线性 Prefill、分级 Host 预算和两模型首次降级收费。三者无独立 GPU 臂。CPU v3.3 曾用 8 s HBM 先验，实际提交为 20 s。见 `12e746d` 下 `joint_v3.py:326-336,381-384` 与 `/data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/cpu_verification_report.md:160-172`。

原始单槽 H2D 耗时记作 $x$，D2H 记作 $y$，额外恢复秒数记作 $e$，恢复比例记作 $q$。此轮 P3 系数 $(x+e)/(1-q)$ 只含单向搬运。额外样本扣掉轮询和纯拷贝后上限为 $5x$。两模型工期都低于 MORI 11，但 Gemma HBM 仍低于 64%，Qwen 冷 TTFT p99 达 1,944.987 s。v3.0 终态没有带宽导出，不能由额外时间倒推出完整 P3 价格。证据 `V3_0_DUAL_GPU_REPORT.md:3-24,153-184`、`V3_6_DUAL_GPU_REPORT.md:229-238`。

#### v3.4 · `9f0c38f` · Att02

为减少异步等待重复收费，收到有效 CUDA 样本后置 $e=0$。80 s 老化冷队首提前到 Host 之前，等待补偿上限由缺口的半份原始 H2D 提至一份，160 s 后可有条件排空。快权重限制到 $[0.65,0.95]$，快均值限制到 $[1.25,6]$ 秒。冷 TTFT p99 比 v3.0 降低 46.65% / 55.78%。Gemma 有 16,486,128 个 HBM 命中 token 流失，Host 收回 16,374,464 个，H2D 仍增加 82.82%。Qwen 仅收回部分前缀，多算 3,560,928 个 token。终态低价与搬运增加相符，不能据此还原每个驱逐决定。证据 `V3_4_DUAL_GPU_REPORT.md:3-26,112-116,188-194`。

#### v3.5 · `9f88328` · Att03

按 §12.4 的双向成本定价。单步恢复扣轮询窗口，跨至少两步或步数未知时扣轮询窗口与两个 Decode 步时间的较大者。$0\le e\le x$。成熟组按槽汇总，旧余额按 120 s 时间常数衰减，同一时刻同一兑现结果的拆组不变。首次从完全本地降级为依赖 Host 时，对工具期程序额外按当前返回概率乘 `delta_first` 收一次。该项取纯 Decode 时间与平滑恢复槽数的原始 H2D 时间中较大者，封顶 0.5 s。

Host 将排队备份升至 P4，普通 `max_priority=3` 写回不能剥夺这份备份。未固定的非等待 P3 先按返回概率升序，再按访问时间升序，预算收费为零。可能丢掉 Host 独本时，只按两层视界的概率差计算新增备份价值，扣除恢复和写回成本。Tier-2 先于 80 s 冷队首，160 s 保留紧急检查，快权重下限放宽至 0.20。

Gemma H2D 比 v3.4 减少 890,934 槽。Qwen 排队缩水从 92 降至 38，D2H 从 75,436 降至 43,352 槽，少算 2,751,840 个 token。冷 TTFT p99 分别增加 54.834 / 260.613 s。证据 `V3_5_DUAL_GPU_REPORT.md:11-32,110-136,247-251`、`joint_v3.py:301-342,465-500`。

#### v3.6 · `006c116` · Att04

若缺口为 $d$ 槽，紧急队首等待额度上限提高到 $d(x+y+e)/(1-q)+1.5\delta_{\rm first}$，仍受等待时长除以至少为 1 的批宽限制。所有恢复只扣轮询窗口和原始 H2D。Qwen 的终态 $q$ 触及 0.25 下限，P3 系数从 4,699.458 降至 3,816.333 µs。冷 TTFT p99 缩短 745.874 s，平均 JCT 反而增加 273.467 s，工期增加 518.934 s。Gemma 也多用 16.327 s。两项变动一起撤销，原提交、脚本与回放记录保留。证据 `V3_6_DUAL_GPU_REPORT.md:26-34,223-257,375-379`。

### 12.6 架构发现与 v4 待验证假设

**可完成的驻留批仍可能留下过大的跨轮工作集**。现有 `max_num_active_reqs` 限制同一时刻的请求，Banker 检查这些请求能否安全完成。工具期程序已离开计算批，却保留下一轮可能需要的 KV 与状态。v2.13 的硬热保护、Host 空间条件和取消 Tier-3 老化共同限制冷启动。v3 改用按请求计价和冷队首老化，尚无引擎内部的显式活跃程序工作集上限（Active-Program Working-Set Cap）。不能把 v2.13 的间接保护等同于已经实现的精确并集配额。参见 `5589521` 的 `scheduler.py:1645-1659,1706-1726,1750-1775,1907-1924` 和 `9f88328` 的 `scheduler.py:1633-1644,1694-1704,1750-1768`。

Qwen 的 v3.4 → v3.5 → v3.6 老化冷准入为 83 → 58 → 140，非首轮冷响应为 207 → 177 → 230，D2H 为 75,436 → 43,352 → 84,609 槽。老化计数覆盖所有至少 80 s 的队首，不能分辨单独的 160 s 头或 Turn-0。v3.5 → v3.6 有 64 条请求从命中变全冷，11 条从全冷变命中，两轮都命中的请求也出现前缀净损失。待算 token 变化为 $4,664,800-743,232+813,792=4,735,360$。这支持“冷准入过多可能超出 HBM ∪ Host 的有效容量，导致写回和前缀损失”的解释。Gemma 主要是层间转移，不能用同一强度归因。证据 `v36_dual_tools/comparison.csv:45-90`、`V3_6_DUAL_GPU_REPORT.md:116-129,240-257`。

**下一步只改变 Turn-0 并发控制**。以 v3.5 为参照，在新程序首轮准入前核算运行、排队、在途和工具期程序的可执行前缀并集。逻辑身份去重后另核两层物理占用，预留已有程序增长空间。记录首轮推迟、Host 独本置换、重算和最后两程序的完成差，防止过度保守。v3.5 的 HBM 命中比 v2.13 低 6.116 / 11.324 pp。Qwen 最后一个程序 `replay-000056` 在 5,271.512 s 完成，距倒数第二个 196.368 s。v3.6 虽将它的最长冷 TTFT 从 640.536 降到 321.527 s，程序却晚获得位置 448.326 s，尾部移到 `replay-000053`。没有从 TTFT 直接推断准入等待。v4 尚未实施或验证。证据 `V3_6_DUAL_GPU_REPORT.md:165-174,208-221`。

### 12.7 归档索引与复核命令

本地证据根目录为 `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/`，归档分支 `clean-joint/artifacts-20261203` 的对应目录为 `clean-joint-20261203/stage_b_hybrid/`。下表报告含原始提交命令及日志索引。三个入口为 [Gemma 探针](../stage_b_hybrid/probe_gemma3_v3.py)、[Qwen 探针](../stage_b_hybrid/probe_qwen38_v3.py)、[回放脚本](../stage_b_hybrid/run_stage_b_v3.py)。本次收尾只做 CPU 测试和已有数据复核，没有重新提交 GPU 作业。

| 轮次 | 报告与原命令行区间 | 比较与派生数据 | 完整性与释放 |
|---|---|---|---|
| 01 | [V3_0_DUAL_GPU_REPORT.md](../stage_b_hybrid/V3_0_DUAL_GPU_REPORT.md) 223–287 | [CSV](../stage_b_hybrid/v30_dual_tools/comparison.csv) | [audit.log](../stage_b_hybrid/v30_dual_tools/audit.log) · [verified.log](../stage_b_hybrid/v30_dual_tools/verified.log) |
| 02 | [V3_4_DUAL_GPU_REPORT.md](../stage_b_hybrid/V3_4_DUAL_GPU_REPORT.md) 196–254 | [CSV](../stage_b_hybrid/v34_dual_tools/comparison.csv) · [JSON](../stage_b_hybrid/v34_dual_tools/comparison.json) | [audit.log](../stage_b_hybrid/v34_dual_tools/audit.log) · [verified.log](../stage_b_hybrid/v34_dual_tools/verified.log) |
| 03 | [V3_5_DUAL_GPU_REPORT.md](../stage_b_hybrid/V3_5_DUAL_GPU_REPORT.md) 253–300 | [CSV](../stage_b_hybrid/v35_dual_tools/comparison.csv) · [JSON](../stage_b_hybrid/v35_dual_tools/comparison.json) · [间隔](../stage_b_hybrid/v35_dual_tools/comparison-gaps.csv) · [物理成本](../stage_b_hybrid/v35_dual_tools/physical-costs.csv) | [audit.log](../stage_b_hybrid/v35_dual_tools/audit.log) · [verified.log](../stage_b_hybrid/v35_dual_tools/verified.log) |
| 04 | [V3_6_DUAL_GPU_REPORT.md](../stage_b_hybrid/V3_6_DUAL_GPU_REPORT.md) 381–449 | [CSV](../stage_b_hybrid/v36_dual_tools/comparison.csv) · [JSON](../stage_b_hybrid/v36_dual_tools/comparison.json) · [间隔](../stage_b_hybrid/v36_dual_tools/comparison-gaps.csv) · [物理成本](../stage_b_hybrid/v36_dual_tools/physical-costs.csv) | [audit.log](../stage_b_hybrid/v36_dual_tools/audit.log) · [verified.log](../stage_b_hybrid/v36_dual_tools/verified.log) |

**本机原始记录**。编号 01、02、03、04 对应上表。以 03 为例，原始目录为 `gemma3-40x20-cellB-v3-clean_joint-03/` 和 `qwen38-64x32-v3-clean_joint-03/`，其中 `events.jsonl` 记录请求与作业时间，`terminal.metrics` 记录命中和计算计数，`physical.tsv` 记录 NVML，`engine.log` 记录队列和引擎，`v3-terminal-policy.json` 记录策略。探针结论在根目录 `probe-v3-gemma3-03.final-gate.log:1-9`、`probe-v3-qwen38-03.final-gate.log:1-10`。其余轮次只替换两位编号。跨轮尾部核对见 `v36_dual_tools/comparison-tails.csv:242-243,306-307` 和 `v36_dual_tools/comparison-stragglers.csv:1265-1265,1593-1593`。这些原始记录留在本机，轻量归档的 CSV 及 JSON 含来源路径。

**代码、冻结文件和 CPU 测试**。回退树为 `5d9cf80b787e8370a8b86a2a1107755974340d00`。收尾在 vLLM 0.31.0 环境下通过 241/241 项聚焦测试，14 条 PyTorch 弃用警告。未运行全仓套件。原实测提交的 CPU 证据在 `/data/zx/agent-kvc/results/clean-joint-stage-b-v3.0/v3.5_cpu_check/checks.log:14-30,40-61`。下列命令在保留的回退工作树运行。

```bash
set -euo pipefail
cd /data/zx/agent-kvc/.worktrees/clean-joint-stage-b-v2
git log -n 6 --format='%h %s %b'
git diff --exit-code 9f88328f9165e2fbdcc3691c1e18de770018780e HEAD
test "$(git rev-parse HEAD^{tree})" = "$(git rev-parse 9f88328^{tree})"
for f in agentinfer/scheduling/clean_joint/{v8,v9,config}.py agentinfer/agentcache/mori/{clean_joint_v9,admission}.py
do
  sha=$(git show "5589521:$f" | sha256sum | cut -d' ' -f1)
  test "$sha" = "$(git show "HEAD:$f" | sha256sum | cut -d' ' -f1)"
  printf '%s  %s\n' "$sha" "$f" | sha256sum --check
done
export PATH="/data/zx-envs/agentinfer-vllm-0.31.0/bin:$PATH"
export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
pytest tests/agentcache/mori/test_clean_joint_stage_b_v2.py tests/agentcache/mori/test_clean_joint_stage_b_v3.py
```

**只读数据复核**。下列命令核对六臂 CSV 与 JSON、按未舍入值复算门槛、读取原始策略与探针结果，并按实际槽大小核算终态 P3 系数。原报告中的生成脚本会写文件，复核已有回放无需调用它们。

```bash
set -euo pipefail
cd /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid
for d in v3{0,4,5,6}_dual_tools
do
  grep 'integrity [0-9]' "$d/audit.log"
  cat "$d/verified.log"
done
python3 -B - <<'PY'
import csv, json, math, re
from pathlib import Path
d = Path("v36_dual_tools")
data = json.loads((d / "comparison.json").read_text())
rows = list(csv.DictReader((d / "comparison.csv").open()))
assert len(rows) == 89
for r in rows:
    for arm, m in data[r["cell"]].items():
        value = m[r["metric"]]
        assert (value is None and not r[arm]) or float(r[arm]) == value
for cell, arms in data.items():
    gemma = cell.startswith("gemma")
    assert len(arms) == 6
    for arm, m in arms.items():
        assert m["queries"] == m["hbm"] + m["external"] + m["prefill_tokens"]
        assert m["requests"] == (1402 if gemma else 2151)
        assert m["crash_count"] == 0
        gates = ([m["replay_sm"] >= 90, m["hbm_pct"] >= 64,
                  m["preemptions"] <= 2, m["makespan"] < 2750] if gemma else
                 [m["replay_sm"] >= 95, m["total_pct"] >= 90,
                  m["jct"] < 2000, m["makespan"] < 5200])
        print(cell, arm, sum(gates), gates)
        if not arm.startswith("v3."):
            continue
        run = Path(m["path"])
        p = json.loads((run / "v3-terminal-policy.json").read_text())
        assert p["future_oracle_reads"] == p["safety_violations"] == m["preemptions"] == 0
        assert p["banker_ns"] == m["policy"]["banker_ns"]
        assert p["completed_d2h_blocks"] == m["d2h"]
        probe = "gemma3" if gemma else "qwen38"
        log = Path(f"probe-v3-{probe}-{run.name[-2:]}.final-gate.log").read_text()
        checks = json.loads(re.search(r"^checks=(.*?})", log, re.M)[1])
        assert len(checks) == (36 if gemma else 50) and all(checks.values())
for r in csv.DictReader((d / "physical-costs.csv").open()):
    if not r["run"].endswith(("-03", "-04")) or r["run"].startswith("probe"):
        continue
    p = json.loads((Path(r["run"]) / "v3-terminal-policy.json").read_text())
    s = int(r["slot_bytes"])
    assert s == (1048576 if r["run"].startswith("gemma") else 51380224)
    x, y = s / p["bw_h2d"], s / p["bw_d2h"]
    assert 0 <= p["q_pcie_1"] <= x
    assert math.isclose((x+y+p["q_pcie_1"])/(1-p["q_restore"]), float(r["p3_s"]))
PY
```
