# 面向多轮闭环智能体推理的联合请求调度与两级异构 KV/状态缓存管理：方法论与设计文档

> **文档性质（Living Paper Draft）**：本文为独立、自包含的方法论与系统设计稿（版本 **`v2.4 — CleanJoint Stage B v2.13 Converged`**，代码修订 **`5589521`**，2026-12-13；配套完整版本化系统设计与架构审计文档见 [clean_joint_system_design_v1_0.md](file:///data/zx/agent-kvc/results/clean-joint-20261203/system_design/clean_joint_system_design_v1_0.md)），按**顶会论文体例**撰写，使熟悉通用大模型推理系统（PagedAttention、前缀缓存、连续批处理、CPU Offloading）但未跟进我们内部分支演进的审稿人与读者也能从第一性原理读懂核心问题、数学模型、算法机制与实证权衡。正文第 1–6 节介绍 Stage A 统一理论与全注意力基准；**正文第 7–8 节聚焦 Stage B 最优轮次 `v2.13 (5589521)` 的统一混合注意力（Hybrid Attention）联合调度与缓存管理方法、双模型 NVIDIA L20X 实证结果及开放讨论问题**；所有在线估计公式、数据结构、历史里程碑与 **`v2.0–v2.13` 全量方法迭代/消融账本均收入附录 A–G**。

---

> **最新里程碑 `v2.4 — CleanJoint Stage B Phase 2 v2.13 最优收敛`（2026-12-13，DCO Commit `5589521`，分支 `origin/clean-joint/stage-b-v2`）**。在冻结 Stage A 核心内核（`v8.py` / `v9.py` 零改动）与 Phase 1 树权威双层独占缓存底座（`v2.3.8 @ f6a3949`）之上，我们完成了 `v2.4 (cd86298)` $\to$ `v2.13 (5589521)` 共 10 轮联合调度迭代与双模型真机消融。按确定性最优轮次判据，**`v2.13 (5589521)`** 为当前全局最优轮次（通过总数 **`6/8` 项验收门槛**、双模型 Makespan 同胜 `MORI 11`、归一化 Makespan 之和 **`1.8585`** 全场最低）：① **`Gemma-3 12B IT (40 SWA + 8 Full, AgentX 40/20 Cell B)`**：`Att24` 全量完赛 Makespan **`2,661.81 s`**（较 `MORI 11` `3,005.33 s` 快 **`-343.52 s / -11.43%`**，较 Phase 1 `v2.3.8 Att13` 快 **`-220.85 s`**），Mean JCT **`1,036.09 s`**，HBM 命中 **`64.55%`** / 总命中 **`89.62%`**，Replay-window NVML SM **`90.54%`**（In-flight **`92.12%`**），通过 `11/11` 完整性核验与 **`3/4`** 性能门槛（仅抢占 **`3 > 2`** 差 1 次未达标）；② **`Qwen3.8-27B (48 GDN/Mamba + 16 Full, AgentX 64/32)`**：`Att16` 全量完赛 Makespan **`5,170.45 s`**（较 `MORI 11` `5,314.82 s` 快 **`-144.37 s / -2.72%`**，较 Phase 1 `v2.3.8 Att05` 快 **`-180.67 s`**），总命中率 **`90.84%`**（HBM **`75.23%`** / Ext **`15.62%`**），Replay-window NVML SM **`96.36%`**（In-flight **`98.52%`**），`0` 抢占/`0` 崩溃，通过 `13/13` 完整性核验与 **`3/4`** 性能门槛（Mean JCT **`2,038.37 s > 2,000 s`** 差 `38.37 s` 未达标）。**本轮收敛后已暂停 `v2.14` 编码与新卡跑测，进入联合机制深度复盘（见 §8.2）。**

> **历史里程碑 `v2.3 · Stage B Phase 1 树权威独占缓存收敛`（2026-12-12，`v2.3.5 @ 58f3a32` / `v2.3.8 @ f6a3949`）**。彻底脱离 `MORI` 混合底座，补齐路径压缩 `HybridRadix`、`HybridTierIndex` 独占式 5 级驱逐序、Mamba `drop_unowned=False` 惰性清理与 SWA 批处理：`Gemma-3 Cell B Att12` 首次压至 `2,814.46 s`（`90.01%` 总命中），`Qwen3.8 Att05` 命中率由包容陷阱 `66.33%` 跃升至 `90.02%`（`5,351.12 s`）。详见 §7.2 与附录 G。

> **历史里程碑 `v2.2 · Stage B 早期底座与混改复盘`（2026-12-11，`v2.1c @ eae9b05` / `v2.2 @ 90889ba`）**。`v2.1c` 在宽容量 Gemma-3 取得 `2,939.05 s`，但物理池意外退回盲目 FIFO/LRU + 局部调度补丁混改导致 Gemma `v2.2 Att06` 严重回退（在途 `5,622.7 s+`, SM `33.61%`）且 Qwen 落后 `MORI 11` `+788.97 s`。详见附录 G。

> **历史修订 `v1.0 — Stage B Hybrid Unified`（2026-12-10，三方终审定稿）**。基于 `Stage A R6.3d (a1ffb99)` 冻结基线与跨课题实卡取证（[mori_hybrid_safe_system_design_v4_0.md](file:///data/zx/.gemini/antigravity/brain/eaca4705-1cfb-440a-8a3f-c2ce12c0d4cc/mori_hybrid_safe_system_design_v4_0.md) `v4.1` & `attempt 07`），将本文升级为覆盖**全注意力与混合注意力（Dense + SWA + GDN/Mamba）统一理论与系统架构**：① 确立 **$\mathcal{G} = \mathcal{G}_{\text{full}} \cup \mathcal{G}_{\text{sparse}}$ 统一前缀模型**（Dense 即 $|\mathcal{G}_{\text{sparse}}| = 0$ 特例）与 **$\kappa=1$ 孤立全注意力塌方实证定理**；② 建立 **3-Zone 字节加权经济定价 $\Delta L_{\text{hybrid}}$**（Zone 0 零写回过期稀疏槽、Zone 1a 有界 HBM→DRAM 尾部降级配合 `(node, group)` 分歧恢复、Zone 1b 存活跨度悬崖分子不变量 A + 原子闭合回收不变量 B）；③ 明确 Stage B 收敛采用 **`HybridHiRadix` + `HybridKVAdmissionBudget` 单决策统一控制**与**全双工分向 DMA（独立 H2D/D2H 队列 + 请求局部 Decode 让步）**，彻底消灭 L3/L2 双门互殴与全批 Decode 冻结，推进 **Stage B1 (`gemma-3-12b-it Cell B`, 49,151 槽)** 与 **Stage B2 (`Qwen3.8-27B`, 1,483 槽)** 各一组真实 AgentX GPU 验证。**Stage B CleanJoint 实卡尚未运行（详见第 5 节及附录 E）。**

> **历史里程碑 `v0.9 — R6.3d Run 8h`（2026-12-10，DCO Commit `a1ffb99`，Stage A 冻结基线）**。针对 `R6.3c (1c465ce)` 在 `AgentX 64/32` 实卡暴露出的高并发零增益拖延悖论（$B=7.58$ 下 `batching_gain == 0`）与 `limit` 抖动导致的高 CPU 尾延迟，`R6.3d (a1ffb99)` 将持续批处理增益统一简化为一阶临界重叠加成 $G_{\text{first}}(r) = \min(D_r, d_{\text{first}})\, t_0$，配合与 `4.0 s` 价格周期对齐的有界 DRAM 破冰宽限 $\max(4.0, b_{\text{dma}})$、`_commit` 拒单回落 `no_admit` 退避及 `prefix_revision`/`offer_revision` 缓存去抖。`500` 行、`v8.py` 锁定、`392` Ruff、`175 passed` pytest、Gemma/Qwen3.8 10k-tick 几何与 SWE 2,435 闭环（**`3,073.13 s`，净胜 V8.8 `-91.04 s`**，`q99 = 10.17 µs`）全部通过；三负载虚拟对照下 `AgentX64` 提速 **`-65.2 s`**、消除全部 `60 s+` 卡死（`14 -> 0`）、排队总耗时降 **`84.2%`**。详见附录 E & 附录 F。

> **历史里程碑 `v0.8 — R6.3c Run 7c`（2026-12-10）**。DCO 候选 `1c465ce` 在 Stage A L20X GPU 7 上呈现分化结果：**`SWE 32/16` 全量完赛总耗时 `2,342.501 s`，净胜 `V8.8 (25fbab0)` Parity 基线 `-54.33 s`**（仅因 1/476 次 `nvidia-smi` 轮询超时致 `gpu_isolation = false`）；但随后独立执行的 **`AgentX 64/32` 在 `2,150 / 2,151` 步时因调度 CPU 尾延迟激增（`sched p95 = 3.38 ms`, `p99 = 15.38 ms`, `quote p99 = 404.3 µs`）使实时下界达 `2,246.321 s > 2,228.08 s` 而中止**（尽管复用率已达 `94.540%`、`0` 抢占/`0` 未来读取），详见附录 E。证据 `../b0_diagnostics/d3-r63c-run7c-gpu-2ac60605/swe/swe/attempt-01/metrics.json`、`../b0_diagnostics/d3-r63c-run7c-agentx-gpu-e18fc19e/agentx-abort-metrics.json`。

## 摘要

多轮闭环智能体（如代码修复 Agent、多步工具调用 Agent）正在取代传统“一问一答”对话成为大模型推理的核心负载。这类负载把推理引擎嵌入“**思考（LLM 生成）— 执行（外部工具/沙箱等待）— 再思考**”的长周期闭环中：同一会话会在数秒至十数分钟后带着几乎完整的历史上下文反复回归。面对这一特征，传统的**“请求调度器与多级 KV 缓存淘汰器相互解耦”**架构，以及**静态固定保活期（如 60 秒 TTL）**，在根本上失效——既没有把“推迟就绪请求的排队代价”与“淘汰缓存引发的重算/搬运代价”放到同一目标尺度下权衡，也忽视了一个关键事实：**只要为了保住某份缓存而占用了显存（乃至推迟了就绪请求），若该会话最终没有在保活期到期前返回、准入计算并实际命中前缀，这部分保护代价就 100% 是纯浪费。**

进一步地，当我们从标准全注意力（Full Attention）模型迁移到新兴**混合注意力架构**（例如 `Gemma-3` 的“局部滑窗 + 少量全注意力”或 `Qwen3.8` 的“线性状态空间 GDN + 全注意力”）时，物理存储结构发生**“相变”**：单会话稳态显存占用骤降 `3.7–5.2×`、单卡可并发工作集激增，但与此同时，前缀复用从“线性按页退化”变成**全有或全无的 $\kappa = 1$ 重算悬崖**（仅丢失一小段线性状态即可导致整段高成本上下文被迫从头重算，重算时间与 DMA 搬运时间比高达 `69–310×`）。

本文提出 **CleanJoint（当前收敛版 `R6.1 / Occam's Razor`）**：
1. **三方程极简联合决策（`<= 500` 行核心代码）**：在每个调度时刻，仅凭**三条同一“GPU 秒”量纲的一阶方程**同时决定准入候选 $r$ 与 `WS (HBM) / AS (HBM+DRAM) / Cold` 逐出边界：利用连续批处理下 Decode 共享权重发射节余精确建模增益 $G(r)$，与精确减去已释空闲容量并去重消费 Host 副本的增量损失 $\Delta L(r)$ 直接相减（$\Delta J(r) = G(r) - \Delta L(r) > 0$），再按 Smith 法则收益速率 $\Delta J / \max(0.05,\, T_{\text{pf}} + t_{\text{h2d}})$ 排序选优。
2. **未兑现保护浪费形式化与无自激因果估计**：严格定义四类“未兑现保护字节-秒”并证明守恒恒等式，结合**外生结构前缀延续率 $P_{\text{cont}}$**、基于**外生周转率与双标量线性步长模型 $t_{\text{step}}(w) = t_0 + w c_b$** 的轻量生存估价（彻底删除 R5 中过度拟合的多步数值积分、释放日历与逐页动作枚举），在零未来泄露（`future_oracle_reads == 0`）约束下消除正反馈雪崩螺旋。
3. **非侵入式异构执行底座 `Model β` 与 $O(K)$ 桶估价**：保留引擎原生多组分配器作为唯一物理权威，以 $O(1)$ 维护的 `_OwnerBucket` 计数执行微秒级（`< 20 µs`）报价，且**每轮至多对唯一胜者调用 1 次原生 `plan_v8()` 并通过 `stage_v8(plan=plan)` 原子落盘**，从根源消除多候选重扫描造成的 `70 ms` CPU 卡顿。

---

## 1. 背景与动机（写给非大模型推理领域读者的导读）

### 1.1 三分钟看懂大模型推理的算与存

如果把一次大语言模型（LLM）推理比作“带着长篇案卷做写作”：

1. **两个计算阶段（Prefill vs. Decode）**：
   - **Prefill（预填充，阅读案卷）**：模型一口气读入全部输入提示词（Prompt，常达几万甚至十几万个 token）。这一步计算密度极高，且对于标准注意力模型，计算开销随上下文长度呈**线性 + 二次方增长**（记为 $C_{\text{prefill}}(N) \propto \alpha_1 N + \alpha_2 N^2$）。
   - **Decode（解码，逐字续写）**：模型每次只生成 1 个新 token，耗时主要受限于把模型权重和历史状态从高带宽显存（HBM）搬入计算核心，属于典型的**内存带宽受限**阶段。将多个正在 Decode 的请求打包成同一批次（增大 **Decode Batch Width**），几乎不增加单步时间，就能线性提升系统吞吐（Tokens/s）。
2. **什么是 KV Cache（键值缓存）**：
   - 在读完前 $P$ 个历史 token 后，注意力机制每一层都会产出一组中间特征张量（Key 和 Value 矩阵）。只要后续对话的前缀与这 $P$ 个 token **完全一致**，引擎就无需重新算它们，而是直接复用缓存下来的 KV 状态——这就是 **Prefix Caching（前缀缓存）**。
3. **两级物理存储隐喻（“办公桌” vs. “文件柜”）**：
   - **HBM（GPU 高带宽显存，Working Set / 工作集 `WS`）**：容量紧俏（例如单卡 L20X 共 140 GiB，扣除模型权重后仅余 70–104 GiB，甚至多机切分或长上下文下更加捉襟见肘），但是 **GPU 算力核唯一能直接读取做计算的地方**。
   - **DRAM（CPU 主机内存）**：容量充沛（常见 1–2 TiB，是 HBM 的十几倍），可通过 PCIe DMA 与 HBM 双向拷贝（单卡双向实测约 `16–52 GB/s`）。但留在 DRAM 中的状态**不能直接参与计算**，必须在请求恢复运行时搬回 HBM（称为 **H2D 恢复**）；反过来把暂不用的状态从 HBM 卸到 DRAM 称为 **D2H 写回**。
   - **Cold（丢弃重算）**：如果连 DRAM 里也没有合法副本，请求回归时就必须付出高昂的 GPU Prefill 计算时间（`秒`级乃至`数十秒`）重新计算一遍——这比从 DRAM 搬回（通常只有几十`毫秒`）慢一到两个数量级。

### 1.2 为什么“多轮闭环智能体”打破了传统推理假设

传统聊天服务主要面对“发一条、等一秒、看下一条”的开放式到达流，而以 **SWE-bench 代码修复**、**AgentX 深度研究** 为代表的闭环智能体由几十个并发的持久程序（Program）驱动，每个程序按如下循环推进：

$$\text{GPU 推理生成工具调用} \xrightarrow{\text{进入 } \texttt{ACTING} \text{ 挂起}} \text{外部工具/编译/检索（数毫秒至十余分钟）} \xrightarrow{\text{带更长历史回归}} \text{下一轮 GPU 推理}$$

对我们实机日志的审计暴露出传统推理系统（如纯 LRU 或 MORI 静态配额）无法处理的三大现实困境：

1. **重尾的工具等待间隔**：在一组真实 SWE 2,435 次请求的回放中，`2,239` 次回归间隔中位值极短，但有 **`162` 次（`7.2%`）超过 `60 s`**，最长的单次工具等待达到 **`828.54 s`**；而在另一份 Agent 轨迹（`vllm-03`）中最大回归间隔达到 **`2,095.82 s`**。这意味着**任何固定的硬超时（如 60 秒强淘汰或静态 6 秒热保护）要么提前误杀昂贵的长思考回归，要么为其实早已结束的会话白白锁死资源**。
2. **显式释放 vs. 静默终止（“僵尸状态”问题）**：当 Agent 任务完成时，若客户端发送显式 `/release` 通知，缓存可在约 `17.6 ms` 内零代价回收；但在标准无状态 HTTP API 部署下（我们的 Masked-Release 对照实验），客户端往往“静默掉线”不再发送任何信号——如果引擎不懂得识别这些“永久不返回”的僵尸会话，就会把整张 DRAM 乃至 HBM 变成死缓存坟场。
3. **两级边界的真实角色错配**：许多工程实现把 HBM 当作唯一需要精打细算的地方、把 DRAM 当成无成本垃圾桶，或反过来强行按固定容量墙拆分请求准入与缓存回收。事实上：
   - **`WS = HBM`** 决定**算力利用率与谁能立刻跑在卡上**；
   - **`AS = HBM + DRAM`** 才是决定**会不会坠入“重算悬崖”的真正活跃集**——只要一份 KV 合法留在 `AS` 的任意一层，损失仅是毫秒级 DMA 搬运；只有当它被彻底踢出 `AS`，才会酿成秒级重算灾害。

```mermaid
flowchart LR
    Wait["Ready Wait Queue<br/>(New or Returning Agent Turn)"] -->|"Single Atomic Joint Decision<br/>ΔJ = G - ΔL - ΔW_crowd > 0"| Admit["GPU Active Compute<br/>(HBM Execution)"]
    Admit -->|"Finish Turn:<br/>ACTING Tool Gap"| WS["WS: HBM Working Set<br/>(Immediate Reuse / Zero Copy)"]
    WS -->|"Action (a): Drop HBM if Backed<br/>Action (b): D2H Writeback if Worth It"| AS["AS Residual: Host DRAM<br/>(Cheap ms-scale H2D Restore)"]
    AS -->|"Owner Returns:<br/>H2D Restore to HBM"| Wait
    WS -->|"Action (c): Cold Evict<br/>(Released / Zombie / Worthless)"| Cold["Cold Recompute<br/>(Multi-Second Prefill Cliff)"]
    AS -->|"AS Full: Evict DRAM Victim"| Cold
    WS -->|"Direct Re-Hit Before Eviction"| Admit
```

### 1.3 三个不可分割的权衡 & “解耦调度”的必然失败

我们想做的是**真正用一次联合决策同时确定“请求准入 + 分块大小 + 多级缓存放置”**，其背后是三个紧耦合的经济学矛盾：

1. **权衡 I（当下算力机会成本 vs. 未来重算与搬运代价）**：
   为了让一个快回来的挂起会话保住显存而不推迟它、从而**拒掉一个眼前已经就绪的新请求**，会让当前的 GPU 算力空转（或错失更大的 Decode 批宽），拉高在途队列的关键路径延迟；反过来盲目接纳冷请求，又会踢掉即将回归的老会话的缓存，引发几秒钟的无效重算，整体反而更慢。这两者**必须在同一个“目标秒数”量纲下直接加减比较**。
2. **权衡 II（任何最终没有兑现命中的保护，都是 100% 纯浪费）**：
   这是整个问题的核心约束：即便你花了高昂代价（占用了 HBM/DRAM 空间、甚至推迟了就绪请求）去保护一份缓存，只要它的拥有者**最终没有在保护期内返回、成功准入 GPU 计算并实际匹配上这份前缀**，那么此前付出的一切保护资源（物理字节 $\times$ 保护秒数）全部都是净亏损。我们将其正式量化为 **`unredeemed_protection_byte_seconds`（未兑现保护字节-秒）**。
3. **权衡 III（为什么“先调度请求、再让缓存层各自为战”一定会失败）**：
   如果缓存层不知道调度层“准备准入谁、接下来批里有多少即将完工的请求”，它就只能按局部 LRU 或固定阈值盲目保护；反之如果调度层不看被驱逐对象的具体物理闭包代价（到底是要冷重算 `10 s`，还是 DRAM 里已有副本仅花 `20 ms`），它就不知道这一步准入究竟是净赚还是净亏。历史上我们曾试过的软投票式多目标（JointKV V5/V6）因为没有统一量纲，而完全拆分的 `V8.8` 虽然靠硬编码 `acting_hold_ttl` 压住了 Stage A，却在架构变化时必须重新手工调参，且在 SWE 负载上有 `33–41%` 时间处于 `running = 1` 的低批宽状态。

### 1.4 混合注意力带来的“物理相变”

如果说全注意力模型（Dense Full Attention）还允许“丢了尾巴只重算尾巴”（线性渐进退化），那么在 `Gemma-3 12B IT`（40 层 SWA-1024 局部滑窗 + 8 层 Full 全局注意力）与 `Qwen3.8-27B`（48 层 GDN 线性递归状态 + 16 层 Full 注意力）上，存储结构发生了三个惊人的变化（表 1 数据均由我们在 `vllm 0.31.0` 上实测校验）：

| 模型 | 注意力结构与物理组数 | `32K` tokens 冷入口 / 稳态 / 停泊占用 (`MiB`) | `48 GiB` HBM 可并发数 | 刚度 $\kappa$ & 重算/搬运比 $\Gamma = C/X$ |
|---|---|---|---|---|
| **Llama-3.3-70B**（Dense） | 80L Full（`320 KiB/tok`） | `10,045 / 10,045 / 10,045` | `4` | $\kappa \approx 0$（可局部前缀切除） |
| **Gemma-3 12B IT**（Hybrid B1） | 40 SWA-1024 + 8 Full（`6` 组，`1 MiB/槽`） | **`7,454`**（冷入口脉冲）/ `2,334` / `2,329` | **`21`**（受冷入口峰值限制） | **$\kappa = 1$**，$\Gamma \approx 69\text{–}138\times$ |
| **Qwen3.8-27B**（Hybrid B2） | 48 GDN + 16 Full（`4` 组，`49 MiB/槽`） | `2,156` / **`2,450`**（`p+9` 异步多槽）/ `2,156` | **`20`** | **$\kappa = 1$**，$\Gamma \approx 150\text{–}310\times$ |

用一句话向非专业读者解释什么叫 **$\kappa = 1$ 的悬崖（Cliff）**：
- 全注意力模型像一盘**磁带**，你把最后 1 米剪掉，前面 99 米依然能直接放；
- 线性状态模型（GDN）则像一页**运行到第 32,000 词时的 CPU 寄存器快照**（每块高达 `49 MiB`，多组并发时稳态只有 `44–50` 块），它必须和整条上下文严格绑定——哪怕只丢失这一个小小的循环状态块，引擎就无法推进后面的注意力计算，整个 `2 GiB` 的历史缓存可能瞬间变成无法续用的“孤儿”，被迫从第 0 个 token 重算整篇案卷！
- 我们正在 NVIDIA L20X 上推进的 **Phase B0 原生诊断**已经首次直接捕获到这一相变：在 `Gemma-3 12B` (`N=32`) 原生全 HBM 与 Eager 卸载回放中，因为缓存失配/孤儿导致的**悬崖重算时间占了全部正向推理 GPU-s 的 `58.99%`（HBM）和 `57.50%`（Eager）**；而在 `Qwen3.8-27B` (`N=32` 全 HBM) 上，截至第 `1,711 / 2,151` 个请求时原生引擎已被迫触发高达 **`148` 次运行时抢占**！

---

## 2. 问题形式化与核心经济模型

### 2.1 系统与因果边界约束

- **工作负载与单元**：系统服务若干闭环程序 $p \in \mathcal{P}$。第 $m$ 轮生成结束后，程序拥有物理前缀截止至页深度 $D_m$ 的可达状态，并以**闭合驱逐单元（Closure Unit）** $u$ 为最小经济单位被索引。一个闭合单元 $u$ 封装了一组一旦动用就必须一同退役的物理槽（例如 Dense 树的叶子连续后缀，或 Hybrid 模型中包含“某检查点之后的无分支 SWA 窗口/不可拆分 GDN 状态 + 依赖后缀”的原子前缀段），其占用可复用的精确物理槽数（按物理 ID 去重并集）记为 $m_u$，其中尚未在 DRAM 留下合法备份的槽数记为 $m_u^{\text{unb}}$。
- **双层资源约束**：任意时刻，HBM 物理槽总池容量为 $C_{\text{HBM}}$，DRAM 容量为 $C_{\text{DRAM}}$。设当下可免淘汰直接分配的空闲页数为 `unused`，当前运行批次 $B_t$ 的已有/预留占用为 $R_t$。
- **严格在线因果（`future_oracle_reads == 0`）**：调度器**严禁**偷窥回放计划、工具外部剩余耗时或任何 `program_id` 命名暗示；仅能使用请求到达、完成、显式 `/release` 通知、物理缓存命中、页内哈希和运行时硬件耗时计数等在线观测信号。

### 2.2 “未兑现保护浪费”的精确定义与守恒律

设在 $t_0$ 时刻，决策器因保护程序 $p$ 在分层 `tier ∈ {hbm, dram}` 上深度为 $D_{\text{prot}}$ 的前缀状态（记其块哈希序列为 $H_{\text{prot}}[0..D_{\text{prot}})$）而拒绝将其腾出。令随驱逐单调递减的当前物理幸存深度为 $d_{\text{surv}}(t) \le D_{\text{prot}}$。

对于该前缀上的任意第 $i$ 个受保护块（字节大小为 $B_{\text{slot}}$），称其在保护期 $[t_0, t_{\text{adm}}]$ 内**真实兑现（Redeemed）**，当且仅当以下三个事件全部成立：

$$\mathcal{E}_{\text{redeem}}(i) \equiv \{\text{Owner 返回到达 } t_{\text{arr}} \text{ 且在块被淘汰前进入 GPU 计算 } t_{\text{adm}}\} \;\cap\; \{i < \text{LCP}_{\text{blk}}(H_{\text{prot}}, H_{\text{next}})\} \;\cap\; \{\text{物理块在 } \texttt{tier} \text{ 上确实被该次计算消费}\}$$

反之，所有未命中 $\mathcal{E}_{\text{redeem}}(i)$ 的受保护字节 $\times$ 停留时间一律计为**未兑现保护浪费**，严格划分为四个互斥且穷尽的物理根因（以单调区间记账保证逐块精确性，彻底杜绝“末尾 1 个输出块变动导致前面 499 个已命中块全部背锅”的统计假象）：

1. **过期未回（`expired_before_return`）**：保护状态在 $p$ 下一轮返回到达之前就被逐出，但 $p$ 后来确实又回来了。
2. **排队缩水（`shrunk_while_queued`）**：$p$ 已按时带着匹配的前缀返回，但因排队等上卡期间没有写保护，在其真正进入计算前该段缓存被他人挤掉。
3. **前缀分叉未复用（`diverged_lcp`）**：$p$ 返回并上卡时前缀仍在，但因工具调用改写了上下文结构导致结构最长公共前缀 $\text{LCP}_{\text{blk}} < d_{\text{surv}}$，多保住的那部分尾块未能复用。
4. **永久不回 / 终止（`never_returned_or_terminal`）**：程序显式 `/release` 结束、触发 `terminal`，或直到评测结束仍未返回（含无通知静默掉线）。

由此满足**精确守恒恒等式**：

$$\text{Total Protected Byte}\cdot\text{s} \equiv \text{Redeemed} + W_{\text{expired}} + W_{\text{shrunk}} + W_{\text{diverged}} + W_{\text{terminal}}$$

### 2.3 三种物理动作与两层经济边界的自动涌现

对一个可回收闭包 $u$，无论它在 **Decode 步扩容** 还是 **Wait 准入腾挪** 中被评估，都只对应三类互斥的物理迁移（外加零成本回收已确定死亡/被 `/release` 释放的垃圾页）：

- **动作 (a)：已有合法 DRAM 副本，仅卸出 HBM（`WS -> AS`，$m_u^{\text{unb}} = 0$）**：
  损失仅为未来在 HBM 保留视界 $H_{\text{HBM}}$ 内回归时需要 H2D 搬回的时间期望：
  $$L_u^{(a)}(a_u;\, H_{\text{HBM}}) = P_{\text{cont}}(u)\, P_{\text{ret}}(a_u;\, H_{\text{HBM}}) \cdot e_u \bigl(X_u^{\text{H2D}} + Q_{\text{pcie}}^{\text{H2D}}\bigr)$$
  其中 $P_{\text{cont}}(u)$ 为下轮结构延续概率，$P_{\text{ret}}(a_u; H)$ 为挂起已历时 $a_u$ 的持有者在接下来 $H$ 秒内回归的概率，$X_u^{\text{H2D}} = m_u B_{\text{slot}} / \text{BW}_{\text{H2D}}$ 为物理 DMA 恢复时间，$e_u \in (0, 1]$ 为不可完全异步隐藏的暴露系数。
- **动作 (b)：无 DRAM 副本，写回 DRAM 后再腾出 HBM（`WS -> AS` via D2H）**：
  写回本身会立刻产生 D2H 开销 $e_{\text{D2H}} X_u^{\text{D2H}}$；若此时 DRAM 已无空闲空间（`host_free == 0`），还必须额外从 DRAM 选出最小代价受害者集合 $V_{\text{DRAM}}(u)$ 彻底踢出活跃集。特别注意（**避免重复记账的增量原则**）：对已经在 DRAM 中的受害者 $v$ 而言，即使留着它，将来回归也已经要付一次 H2D 搬回费，因此**把它从 DRAM 踢到 Cold 的纯增量损失**是“重算悬崖减去本就要付的 H2D 恢复时间”：
  $$L_v^{\text{AS}\to\text{Cold}}(a_v;\, H_{\text{AS}}) = P_{\text{cont}}(v)\, P_{\text{ret}}(a_v;\, H_{\text{AS}}) \cdot \max\!\Bigl(0,\; (1+\eta)\, C_{\text{recomp}}(v) - e_v \bigl(X_v^{\text{H2D}} + Q_{\text{pcie}}^{\text{H2D}}\bigr)\Bigr)$$
  于是动作 (b) 的总预期损失为：
  $$L_u^{(b)}(a_u;\, H_{\text{HBM}}) = \underbrace{e_{\text{D2H}}\, X_u^{\text{D2H}}}_{\text{写回当前开销}} + L_u^{(a)}(a_u;\, H_{\text{HBM}}) + \sum_{v \in V_{\text{DRAM}}(u)} L_v^{\text{AS}\to\text{Cold}}(a_v;\, H_{\text{AS}})$$
- **动作 (c)：无 DRAM 副本，直接冷丢弃（`WS -> Cold`，零 D2H）**：
  前提是整个物理前缀保持可达（绝不把正在写回 DRAM 的子孙页变成“孤儿”）。其代价是在整个活跃集保留视界 $H_{\text{AS}}$ 内的冷重算期望：
  $$L_u^{(c)}(a_u;\, H_{\text{AS}}) = P_{\text{cont}}(u)\, P_{\text{ret}}(a_u;\, H_{\text{AS}}) \cdot (1+\eta)\, C_{\text{recomp}}(u)$$

**物理支配原则**：对任意未备份闭包 $u$，始终选择**动作 (b) 与 (c) 之间的较小者** $L_u^* = \min(L_u^{(b)}, L_u^{(c)})$：
- **当 DRAM 还有余量或 DRAM 里只有老僵尸时**，在 L20X 上 $L_u^{(b)} \sim 0.005\text{–}0.08\text{ s}$，而重算损失 $L_u^{(c)} \sim 3\text{–}25\text{ s}$，算法**自动压倒性地选择写回 DRAM 保底（50×–500× 优势）**；
- **当该会话已结束成为死前缀 / 老僵尸（$P_{\text{ret}} \to 0$）时**，动作 (c) 代价为 `0`，自动击败仍有正 D2H 代价 `0.005–0.08 s` 的写回，**主动免除无效 D2H 浪费**；
- **当活跃集 `HBM + DRAM` 全面溢出且 DRAM 装满更高价值的热上下文时**，$L_v^{\text{AS}\to\text{Cold}}$ 使写回成本瞬间高于被逼出的代价，公式自动收紧冷请求准入以死守高价值活跃集。

---

## 3. 三方程联合调度算法（`R6: Occam's Razor CleanJoint`）

在经历了 `V9` 初版（`5d14b6d`）与 `V9.1`（`4939194`）在 L20X 上的实机崩溃后（详见第 6.1 节实证复盘），我们借助“奥卡姆剃刀”彻底删去了 `2,037` 行复杂模型中的全部二阶噪声（跨步长 `Simpson` 拥堵积分、`2^|fresh|` 子集枚举、多事件 `release_calendar` 与每页 `backlog` 重复叠加），将整个联合决策收敛到**三条物理量纲严格同构（纯 GPU 秒）的一阶方程**与**一次原生计划落盘**。

### 3.1 决策目标：三个一阶 GPU-秒方程与 Smith 速率排序

在每个调度步时刻 $t$（当前运行批最大剩余 Decode 步数为 $D_{\max}$，预期最早释放事件距今时长为 $d_\tau$，该释放后可新增真正空闲槽位为 $F_{\text{rel}}$——**仅统计随完工释放的独占步预留与垃圾页，绝不重复计入可复用的活跃前缀块**），对每个就绪候选 $r$ 只需计算：

1. **方程一：连续批处理下的精确 GPU-秒并发增益 $G(r)$**
   $$G(r) = \bigl[\max(D_{\max},\, d_\tau + D_r) - \max(D_{\max},\, D_r)\bigr]\, t_0$$
   - **为什么不用旧式单机排队模型**：在持续批处理 GPU 上，“立刻跑 $r$”还是“推迟 $d_\tau$ 再跑 $r$”，$r$ 自身的 Prefill 算力和每步每请求 KV 读开销完全相同并**精确消去**。唯一真正的系统吞吐净赚，是 **$r$ 进入运行批后与现有批成员重合并省下的全局权重读取发射次数** $\Delta N_{\text{steps}} \cdot t_0$（**必须保持精确步骤数，绝不除以并发度 $B$**）。
   - **精准区间边界与严禁无证据局部奖赏**：由 $\max(D_{\max}, d_\tau + D_r) - \max(D_{\max}, D_r)$ 自动封顶为实际覆盖重叠增量（例如 `[30, 100]` 下若 $D_r = 30, d_\tau = 30$ 则 $G \equiv 0$；`[100, 100]` 下则为 $100 \cdot t_0$）。彻底移除 `V9.1` 的 `- 0.025 * B * T_pf(r)`，并删除 `R6` 早期在 `local` 未受暴露时虚构的 `+min(1, dur/H_hbm) * transfer(local)` 奖赏（仅在可证明暴露时才计迁移差）。

2. **方程二：同口径 `needed` 物理损失与最优 Host 槽指派 $\Delta L(r)$（单快照 $O(K)$ 报价）**
   对处于 `ACTING` 挂起状态的 $K$ 个非空拥有者桶，在保留视界与物理支配律下，每个桶单位槽损失满足严格有序关系：
   - **已备份槽（`WS -> AS`，动作 a）**：$c_{\text{backed}}(u) = q_H(u) \cdot \min(t_{\text{h2d}},\, t_{\text{recomp}})$，**强制 $c_{\text{backed}} \le c_{\text{unbacked}}$**；
   - **未备份槽与最优 Host 槽指派**：$c_{\text{unbacked}}(u) = \min\bigl(t_{\text{d2h}} + c_{\text{backed}}(u) + c_{\text{host\_evict}},\;\; c_{\text{cold}}(u)\bigr)$，且有限可用的 `host_free + sorted(host_only)` 信用按 **`cold - (write + cb)` 降序指派**（避免把低悬崖块占死 Host 槽从而错失高悬崖保护——如反例 `(0.1, 0.3)` 与 `(0.2, 10)` 仅耗 `0.6` 而非 `10.2`）。
   - **同口径欠账与单快照共享**：以同一物理重整欠账 $d_N = \text{needed}_r$（同时保留全周期容量安全筛检防抢占）及推迟后欠账 $d_D = \max(0, \text{needed}_r - F_{\text{rel}})$ 计算 $\Delta L(r) = L_{\text{quote}}(d_N) - L_{\text{quote}}(d_D)$；每个快照仅建**一条**排序供应曲线（`quote_ns p99 < 20 µs`），并由同一条物理计划 $V$ 计算 $L_{\text{now}}(V) - L_{\text{later}}(V, d_D)$ 与缓存**物理拒绝凭证**，从根源消除跨估计器拒单与重扫风暴。

3. **方程三：纯正无权重净盈余、Smith 法则速率排序与固定队列群 `DrainWitness`**
   $$\Delta J(r) = G(r) - \Delta L(r) > 0, \qquad \rho(r) = \frac{\Delta J(r)}{\max\bigl(0.05,\; T_{\text{pf}}(r) + t_{\text{h2d}}(r)\bigr)}$$
   - **正交固定队列群保填 `DrainWitness`（零 `plan_v8` 扫描解决长请求饥饿）**：针对满足全周期容量可容纳但因在跑占满而等待超时的长 Prompt（如 `42K–90K` 请求），锁存固定在跑阻塞群 `blockers` 并在 $O(1)$ 内继续放行不破坏其退场后可用空间的年轻回填请求（避免粘性全锁死），既消除长达 `1,278 s` 饥饿与末尾 `idle` 膨胀，又保全短请求并发收益。

### 3.2 零冗余两阶段执行协议与空闲工作守恒

- **无 `plan_v8()` 空转扫描**：在竞争估价阶段**绝不对落选候选调用 `hiradix.plan_v8()`**。直到选出 $\rho(r^*)$ 最高的唯一合法赢家 $r^*$ 后，在整轮决策末尾**至多调用 1 次 `plan_v8()`**；
- **同修订二次核验并单次提交**：若需要腾出空间，核验原生精确计划在当前修订版本下仍满足 $\Delta J_{\text{exact}} > 0$，随即直接调用 **`stage_v8(shortage, context, plan=plan)`** 原地落盘，禁止任何二次重扫。此外确保原生 `_retention` 回调完整传递 `backed is not None` 并提供显式 `WS -> Cold` 丢弃分支。
- **工作守恒空闲准则**：只要 GPU 完全空转（`|B_t| = 0` 且无阻塞传输），直接按 $\rho(r)$ 择优放行首个硬件可拟合请求，确保吞吐零死锁。

### 3.3 给非专业读者的端到端数值算例（R6 同尺度校核）

沿用第 1.4 节测得的 `Qwen3.8-27B`（Stage B2）L20X 参数：`1` 槽 `49 MiB`，DMA 带宽 `52 GB/s`（单槽搬运耗时 $t_{\text{h2d}} \approx t_{\text{d2h}} \approx 0.94\text{ ms}$），权重读取固定步长 `t_0 = 6.5 ms`。

**场景**：GPU 批内最长还剩 $D_{\max} = 100$ 步 decode，预计 $d_\tau = 40$ 步（`~0.35 s`）后批内某请求完工释出大量槽位；此时就绪队头有一新请求 $r$（申请 `need = 50` 槽，`D_r = 100` 步，`T_pf = 1.2 s`），当前空闲余 `38` 槽、净缺口 `12` 槽（恰好对应 `host_free > 12` 条件下 1 个已挂起 `a_u = 1.0 s` 的 `Qwen3.8` 尾桶：$q_H = 0.50, t_{\text{recomp}} = 0.67\text{ s/槽}$）。
- **步骤 1（计算并发发射增益 $G$）**：
  $\max(100, 40 + 100) - \max(100, 100) = 40$ 步 $\implies G(r) = 40 \times 6.5\text{ ms} = \mathbf{+0.260\text{ s}}$。
- **步骤 2（$O(K)$ 桶报价计算损失 $\Delta L$）**：
  由于 `host_free > 12`，动作 (b) D2H 写回远低于冷重算（`0.67 s/槽`）：单槽费用 `c_unbacked = 0.94 ms + 0.50 * 0.94 ms = 1.41 ms/槽`，总失血 `12 * 1.41 ms ≈ 0.017 s`；而等到 $d_\tau$ 后净缺口降为 0，故 $\Delta L(r) = \mathbf{0.017\text{ s}}$。
- **步骤 3（单方程判决）**：
  $$\Delta J(r) = 0.260\text{ s} - 0.017\text{ s} = \mathbf{+0.243\text{ s}} > 0 \quad (\rho = 0.243 / 1.20 = 0.203)$$
  ——**立刻并发准入 $r$ 吃满批宽，并把这 12 槽通过唯一 1 次 `plan_v8()` 优雅卸入 DRAM**。
- **反例自动拦截（若 `host_free == 0` 且 DRAM 满是高价值热块，动作 b 被阻断而只能走动作 c 冷重算）**：此时单槽代价跃升至 `~0.40 s/槽`，`12` 槽失血 $\Delta L \approx \mathbf{4.80\text{ s}} \gg G = 0.260\text{ s} \implies \Delta J = \mathbf{-4.54\text{ s}} < 0$，**同一个方程立刻叫停冷请求、保护活跃集不崩**。

### 3.4 `v0.6` · R6.2 Run 4 的 Bellman 延迟损失

对当前缺口的同一可行计划 $V$，以 $d_D$ 为最早释放后仍需回收的页数，并将其限制到计划长度。每个调度步的等待模型为 $d_\tau=\mathrm{first}(t_0+B c_b)$，其中 $B$ 是当前运行请求数。由 $p_H-p_{\tau,H}=P_{\mathrm{ret}}(a;\min(d_\tau,H))\equiv p_\tau$，得到

$$\Delta L(V,d_D,d_\tau)=\sum_{v\in V[d_D:]} L_{\mathrm{now}}(v)+\sum_{v\in V[:d_D]}p_\tau(v,d_\tau)C_{\mathrm{hit}}(v).$$

已备份页在 HBM 视界乘 $P_{\mathrm{cont}}\min(t_{\mathrm{h2d}},t_{\mathrm{recomp}})$，冷弃页在 AS 视界乘 $P_{\mathrm{cont}}t_{\mathrm{recomp}}$。写回页在 HBM 视界计入写回与后续命中的代价，被替换的 Host 页各自在 AS 视界用自身年龄和延续概率加计 $\max(0,t_{\mathrm{recomp}}-t_{\mathrm{h2d}})$。每项限制在即刻损失以内。即使 $d_D=d_N$，有近期回流风险的前缀仍产生正损失。批处理收益继续按 §3.1 的发射步数差计入。

证据 `/data/zx/agent-kvc/.worktrees/clean-joint-v9-delta-j/agentinfer/agentcache/mori/clean_joint_v9.py:153-223`、`/data/zx/agent-kvc/.worktrees/clean-joint-v9-delta-j/agentinfer/agentcache/mori/clean_joint_v9.py:233-238`、`/data/zx/agent-kvc/.worktrees/clean-joint-v9-delta-j/agentinfer/scheduling/clean_joint/v9.py:18-19`。

---

## 4. 无自激因果估计（我们在 `V9` 实测崩溃中学到的核心教训）

最初的 `CleanJoint V9 (commit 5d14b6d)` 在 SWE 32/16 上出现了 makespan 翻倍（`2,396.86 s -> 4,741.22 s`, **`+97.81%`**）和复用率暴跌（`88.11% -> 9.97%`）的崩盘。除了若干工程实现缺陷（见第 6 节与附录 E），它在算法估计层上亲自踩出了两个必须从数学上根除的**“自激正反馈死亡螺旋”**，促成我们确立 `V9.1` 的两条外生估计铁律：

1. **铁律一：用“外生结构延续率 $P_{\text{cont}}$”替代“内生实测命中率”**
   - **旧坑**：`V9` 用上一轮请求实际获得的缓存命中比例来估计该会话下一轮的价值。于是当第 1 轮冷启动天然只有 `0%` 物理命中时，系统顺手写下了 `hits = 0.0` $\implies$ 该会话第 1 轮上下文要价永远为 `0.0 s` $\implies$ 立刻被踢掉 $\implies$ 第 2 轮到来继续全冷 miss `0.0` $\implies$ **永久零价吸收态**。
   - **正解（$P_{\text{cont}}$）**：在第 $m \ge 1$ 轮完成时只存它的历史哈希序列；第 1 轮到来**严禁写 0 观测**；当第 $m+1$ 轮真正到达时，通过 $O(\log D)$ 二分查找计算“下一轮 Prompt 与上一轮上下文纯结构上的最长公共块占比”$y_{p, m+1} \in [0, 1]$，并用全局滚动先验做层级经验贝叶斯平滑（下限 $\ge 0.15$）。该数值由输入 Token 序列决定，**与历史上究竟有没有被逐出缓存完全正交（数学导数为 0）**。

2. **铁律二：用“外生容量周转 Che 特征时间 $H_{\text{tier}}$”替代“内生实测驱逐寿命”**
   - **旧坑**：`V9` 仅统计“真正被踢出 HBM 的页面活了多久”作为估值视界 `tier_residence_s`。当策略开始过早驱逐时，`tier_residence_s` 在 SWE 上跌到仅 **`0.0768 s`**；下一次估算“在这 `76.8 ms` 内回归概率”瞬间趋近 0，**驱逐越猛 $\to$ 表面寿命越短 $\to$ 要价越低 $\to$ 驱逐更猛**，彻底坍塌。即便改用“物理内存分配速率”作为分母也不行——因为驱逐引来的重算和重新分配会让分母暴涨，照样正反馈恶化。
   - **正解（外生容量周转率）**：仅在活跃忙时窗内统计两个**纯工作负载驱动、不受任何缓存政策影响的流量**——已完成上下文块入队速率 $\hat{\Lambda}_{\text{ctx}}$ 与结构新增逻辑页速率 $\hat{\Lambda}_{\text{new}}^{\text{exog}}$，分别反解 Che 容量方程 $\int_0^{H_{\text{HBM}}} S_{\text{exit}}(a)\,da = C_{\text{HBM}}^{\text{eff}} / \hat{\Lambda}_{\text{ctx}}$ 与 $H_{\text{AS}} = (C_{\text{HBM}}+C_{\text{DRAM}}) / \hat{\Lambda}_{\text{new}}^{\text{exog}}$。这形成了天然的**李雅普诺夫负反馈稳定器**：一旦误驱逐增加重算耗时，忙时分母拉长 $\implies$ $\hat{\Lambda}$ 反而下降 $\implies$ $H$ 自动升长、保护价格自动抬头！与此同时，因为任何有限 $H_{\text{tier}}$ 下均有 $P_{\text{ret}}(a; H_{\text{tier}}) = O(H_{\text{tier}} / a) \to 0$，无需任何硬设超时阈值就能自动淘汰长期僵尸。

3. **极简双标量步长模型 + 因果在线校准**：
   - 将原先 20 步 Che 二分积分反解、Lomax 尾外推与多层时间表全部精简为外生周转闭式近似 + **双标量线性 Decode 步长模型 $t_{\text{step}}(w) = t_0 + w\, c_b$**：用连续可归因忙步实时校准全批权重加载基线 $t_0$ 与单并发增量开销 $c_b$（R6 增益公式只使用精准校准的 $t_0$ 与 Prefill/DMA 秒数）；同时保留 Masked-Release 下的隐式僵尸质量抑制（不再出现治愈率为 `0` 的误保）。
   - 用可归因连续忙步的在线 EWMA 校准算力曲线倍率 $s_{\text{pf}}$（修正之前写死的 `0.134 s @ 32K` 与真实 L20X `~1.0–4.5 s` 相差 **8×–30× 的量纲灾难**）以及无追踪回调下的真实 PCIe DMA 带宽 `1000.0 * bytes / cuda_ms`。

---

## 5. 向混合注意力推理的泛化（`Model β` 执行底座）

为使第 2–4 节的联合调度逻辑原封不动地运行在 **Dense（Stage A）**、**Full + SWA（`Gemma-3`）** 与 **Full + GDN（`Qwen3.8`）** 三种迥异架构上，我们比较了三条底座路线后锁定 **`Model β`（详情与源码级接缝验证见附录 D）**：

- **为什么拒绝直接替换原生查表树（`Model γ`）**：混合注意力在 `vLLM` 内包含跨多组物理页尺寸的固定点对齐（`prefix_match_unit=16`）、运行时 Copy-on-Write 状态页迁移以及复杂的同步哨兵逻辑，自研全套替换树极易静默引入精度的微妙漂移。
- **为什么拒绝仅靠 `touch()` 硬钉保留页（`Model α`）**：把未用页挪出引擎自由队列，会欺骗 `BlockPool` 容量水位判断、误杀运行中请求并打碎 cascade attention 共享断言。
- **为什么选择 `Model β`（职责正交分离）**：保留原生 `HybridKVCacheCoordinator` 与 `BlockPool.ref_cnt` 作为物理合规性（CoW、查找、多组联动、安全归还）的唯一权威；我们的前缀树与 `HybridOccupancy` 仅以双视图镜像其可复用逻辑结构，并通过极窄的 **`free_block_queue.popleft_n(n)` 选址钩子**接管 100% 的 HBM/DRAM 驱逐次序与写回决策。对上层的联合调度器而言，不论背后是 1 组 Dense、6 组 Gemma SWA，还是 4 组每槽 `49 MiB` 的 Qwen3.8 GDN，看到的都只是同一套通用抽象：$(m_u, m_u^{\text{unb}}, C_{\text{recomp}}(u), X_u^{\text{H2D}}, X_u^{\text{D2H}})$。

### 5.1 统一多组前缀理论、3-Zone 字节加权经济模型与 Stage B 实证收敛（`v1.0`）

在并行推进的混合注意力探索基线（[`local/mori-hybrid-safe @ eb49937`](file:///data/zx/agent-kvc/.worktrees/mori-hybrid-safe)，`v4.1`）与真实 L20X 全回放（`attempt 01–07`）中，我们通过实测发现上述原生查找假设需要一项关键升级：**原生 `vLLM 0.31.0` 连接器与混合前缀交集无法识别“GPU 留存 `Full KV` + DRAM 仅存稀疏尾部状态”的分歧缓存形态（一旦尾部缺失整段坍缩至 `0`）**。因此，Stage B 正式版保持 `HybridKVCacheCoordinator` 掌管序列内局部块表、Mamba CoW 与物理槽生命周期，同时由唯一权威 **`HybridHiRadix`** 接管前缀查找并生成 `(node, group)` 分歧恢复计划 `HybridRestorePlan`（`5` 块 SWA / `3` 块 Mamba 单独 H2D + GPU 原有 `Full KV` 零拷贝锁定复用）。由此，第 2–4 节的数学模型自然泛化为如下统一形式（**Stage A Dense 严格对应 $|\mathcal{G}_{\text{sparse}}| = 0$ 的退化特例**）：

1. **统一多组前缀与 $\kappa = 1$ 孤立 Full 塌方定理**：
   令注意力组划分为 $\mathcal{G} = \mathcal{G}_{\text{full}} \cup \mathcal{G}_{\text{sparse}}$（其中 $\mathcal{G}_{\text{sparse}}$ 包含滑窗 SWA 与线性递推 GDN/Mamba）。任意活跃检查点（`HybridCheckpoint(tip, sparse_deps)`）对应的有效可执行前缀深度受短板定律约束：
   $$T_{\text{eff}} = \min_{g \in \mathcal{G}} T_g^{\text{alive}}$$
   **实证定理（$\kappa = 1$ 孤立 Full 塌方，`attempt 07` 实卡取证）**：在混合注意力中，丢失检查点末端仅 `1` 个不可替代稀疏状态块（例如 `Qwen3.8` 的 `3` 块 Mamba 状态 = `147 MB` 或 `Gemma-3` 的 `320` 块 SWA 尾窗 = `320 MB`），将导致其前面长达数千块的已缓存 `Full KV`（`5–25 GB`）瞬间失去可执行接续点——`attempt 07` 中因 `unbacked_overflow` 裸删活跃稀疏尾块，直接引发 **`Qwen3.8` `364` 条请求与 `Gemma Cell B` `157` 条请求由满命中跌成 `0%` 命中**，总命中率双双掉失 `10–12` 个百分点。

2. **三区字节加权异构经济定价（$\Delta L_{\text{hybrid}}$，直接以物理 GPU 秒计价）**：
   保留相同的 `needed` 物理缺口比较，仅按分组物理块身份与字节足迹计算驱逐损失：
   - **Zone 0（无主过期稀疏块：`sparse_owners == ∅` 且已退还、非固定）**：滑出滑窗的历史 SWA 或被新回合替代的旧 Mamba 对齐点不再参与未来计算，驱逐代价严格为 **`cost = 0.0`**（零 D2H、零重算，优先覆盖回收）。
   - **Zone 1a（活跃 `HybridCheckpoint` 稀疏尾块，HBM $\to$ DRAM 降级）**：写出至 DRAM 后凭借 `(node, group)` 分歧恢复仍可零拷贝衔接 GPU `Full KV`，单位槽驱逐代价仅计尾部恢复期望：
     $$c_{\text{demote}}^{\text{sparse}} = w_{\text{write}}(g) + p_{\text{hbm}}\, \ell_{\text{h2d}}(g)$$
     （当 DRAM 已存有同组副本时免除 `write`；同时按单槽字节成本缩放保持尺度，自动避免 `attempt 05` 将核心稀疏尾块全数逐出 HBM 引起 `5.23M` H2D 风暴的问题）。
   - **Zone 1b（活跃稀疏尾块 DRAM / 冷驱逐与两条强制不变量）**：
     - **不变量 A（存活跨度分子，防僵尸稀疏钉死）**：仅按该检查点相对于前序存活检查点 $T_{\text{prev}}(cp)$ 当前**仍存活在树中**的独占 `Full` 跨度重算悬崖定价：
       $$\Delta C_{\text{cliff}}(cp) = C_{\text{recomp}}\!\bigl(\text{Full}[0..T_{\text{alive}}(cp)]\bigr) - C_{\text{recomp}}\!\bigl(\text{Full}[0..T_{\text{prev}}(cp)]\bigr)$$
       摊销冷丢弃单价 $c_{\text{cold}}^{\text{sparse}}(cp) = p_{\text{as}}\, \Delta C_{\text{cliff}}(cp) / |\text{sparse\_deps}(cp)| \gg c_{\text{cold}}^{\text{full\_leaf}}$，使经济器天然优先驱逐普通冷 Full 叶子而保住稀疏要塞；若上游 Full 已被淘汰（$T_{\text{alive}} \le T_{\text{prev}}$），悬崖归零（自动退回 Zone 0，绝不钉死僵尸尾块）。
     - **不变量 B（原子闭合回收，杜绝静默碎片丢失）**：最终精确计划验证对每个将丢失的检查点只计一次跨至下一可执行边界的完整重算损失；一旦 DRAM 溢出被迫冷弃任意 1 块 `sparse_deps(cp)`，必须**原子级联回收该检查点的整段闭合（`sparse_deps(cp)` + 其背后已成孤儿的 `Full(T_prev..T]`）**，并用闭合收益密度排序，彻底废除静默丢弃 `unbacked_overflow`。

3. **单决策统一控制 vs 双门互殴（`attempt 07` L3/L2 拆解教训） & 分歧温热回归**：
   `attempt 07` 实测证明“上层 L3 `admission_room` 与底层 L2 `_waiting_fits_lifetime` 双重关口各自记账”会在同 tick 漏记账造成队列倾倒，并在容量告警时触发 L3 恐慌性 `force_cold=True` 自毁检查点。Stage B 彻底退役 L3 准入阻塞与 `force_cold`（L3 仅上报因果到达/释放事件），由 L2 沿 `HybridKVAdmissionBudget`（同快照统筹 `RUNNING + WAITING_FOR_REMOTE_KVS + incoming`、`claimed_sparse` 去重与全局 `max_in_flight_tokens` 瞬态包络）统一执行与 Stage A 同构的 $G_{\text{first}}(r) = \min(D_r, d_{\text{first}})\, t_0$ 准入裁决。针对 `(node, group)` 分歧恢复，将有界 DRAM 破冰宽限 $\max(4.0, b_{\text{dma}})$ 的温热回归判据由单端判定推广为联合可执行前缀：
   $$\text{mixed\_restorable\_tokens}(r) \ge 0.5 \cdot \text{prompt\_tokens}(r) \quad \text{且} \quad \text{host\_restore\_blocks}(r) > 0, \ \text{host\_free} \ge \text{needed}$$
   此时 `needed` 与 `b_dma` 仅计真正缺失的稀疏/增量槽位（如 `3–320` 槽，`3–20 ms`），即可保住 `5–25 GB` GPU 全注意力前缀避免整段重算。

4. **全双工无冻结异步卸载（消除 `0%-SM` Decode 停顿）**：
   针对 `attempt 07` 暴露的 `copy_backend.py` 单工作线程/单 FIFO 队列导致 `16–64` 块（Qwen 高达 `784 MiB`）D2H 被 `10–20 GB` H2D 堵死、进而通过 `has_pending_block_frees()` 硬 `break` 原生 `RUNNING` 循环引起 `20 s` 全局 `0%-SM`（Cell B 解码总耗时翻倍至 `36,215 s`）的问题，Stage B 执行三项全双工解耦：① 拆分 **独立 H2D 与 D2H 两条工作队列与 CUDA 流**；② **按字节设置 D2H 批量上限**并解除 `host.free_reclaimable() == 0` / `_active_restore_pairs` 对回合结束稀疏尾块异步备份的死锁拦截；③ 在所有组保留 `decode_headroom`，当个别运行中请求恰遇局部换出未完时**仅请求级让步（推进后续可 Decode 请求）而非打断全批 RUNNING**，原生抢占仅保留给真正物理耗尽兜底。

5. **Stage B 验证范围与既定 L20X 基线对照（各 1 组核心真实 GPU 实验）**：
   - **B1 · `gemma-3-12b-it`（SWA+Full，`AgentX 40/20 Cell B`，`49,151` 可用槽）**：直接对标同硬件已测基线 Vanilla **`3,038.60 s`**（`15` 抢占）、PT **`3,114.32 s`**（`1` 抢占）与 `MORI 07` **`5,226.46 s`**。
   - **B2 · `Qwen3.8-27B`（GDN/Mamba+Full，`AgentX 64/32`，`1,483` 可用槽 / `49 MiB/slot`）**：直接对标同硬件已测基线 Vanilla **`12,535.68 s`**（`55` 抢占）、PT **`6,845.13 s`**（`23` 抢占）、`MORI 04` **`6,306.90 s`** 与 `MORI 07` **`8,489.65 s`**。

---

## 6. 当前实证进展与待讨论的开放设计问题（供评审定夺）

截至本文档定稿时，必须严格区分**“已完成实测”**与**“仅过 CPU 验证、尚未跑完实卡回放”**的状态：

### 6.1 真实实验账本（不掺水的阶段性结论）

| 实验轨道 | 当前真实状态 | 核心实测数据 | 关键含义与局限 |
|---|---|---|---|
| **Stage A 基线 (`V8.8`)** | **已完成 L20X 全回放** | SWE `2,396.86 s` (`88.11%` 复用，`bs=1.77`，0 抢占)；AgentX `2,206.02 s` (`94.61%` 复用，0 抢占) | Stage A 硬门槛：**`V9.1` 须 `<= 2,420.83 s` (SWE) / `<= 2,228.08 s` (AgentX)** 且目标超越 V8.8 |
| **Stage A `D3 (V9 @ 5d14b6d)`** | **已完成并触发 Re-plan 失败** | SWE **`4,741.22 s (+97.81%)`** (`9.97%` 复用)；AgentX **`5,936.14 s (+169.09%)`** (`68.83%` 复用，中位 chunk `528`) | 证明初版实现中无条件冷丢弃（`38,974`/`63,638` 次）、`hits=0` 螺旋、`_preback` 卡顿（`11,083` 次）等 13 项耦合缺陷导致崩盘 |
| **Stage A `D3 (V9.1 @ f098ba5 & 4939194)`** | **已完成实机失败取证并按 Re-plan 触发奥卡姆裁剪 (`R6`)** | `f098ba5` 在 SWE 请求 `52` 因跨候选共享 `_idle_quote` 游标锁死 180 s；`4939194` 修复空闲死锁后干净跑至 **`1,856 / 2,435`** 请求（`0` 抢占，`future_oracle_reads=0`），在 **`live_makespan_lower_bound_s = 2,422.72 s` (`> 2,420.83 s` 护栏)** 自动止损：`pos = 0 / 1,857`、`bs = 1.0052`、`HBM/DRAM/Total = 37.05 / 42.33 / 79.38%`、`D2H = 3,248 GB`、`pressured_sched_cpu_ns p99 = 70.08 ms`（`budget_stops = 94.6%`） | **实锤暴露三项结构缺陷**：① `G(r)` 误用串行 JCT (`delay - B * T_pf`) 把批宽压死在 `1.005`；② `clean_joint_v9.py:531` 将全量 `self.backlog` 加给每一个受害页放大 `1000×` 并颠倒 backed 支配序导致 `3,248 GB` 乒乓写回；③ `2,037` 行逐页枚举与全树打分把加压耗时打穿至 `70 ms` |
| **Stage A `R6 (Occam's Razor) @ 8771106`** | **全量 CPU 已完成，延迟门禁失败，D3 未提交** | SWE **2,435 / 2,435**，`bs=2.383045`，正盈余加压准入 **2,262**，0 抢占，0 未来读取。SWE / Gemma / Qwen3.8 调度 p99 为 **4,776.426 / 988.018 / 723.753 µs**，报价 p99 为 **101.070 / 37.317 / 35.065 µs** | 三组均超过 `500 / 20 µs` 双门限。证据 `../b0_diagnostics/d3-r6-cpu-aE2k9li1/r6-gates.json:16-99` |
| **Stage A `R6 Run 2 @ 57a0d03`** | **SWE 虚拟回放完成（统一时钟对照 `V8.8 = 3,164.17 s`），三项门禁失败** | **2,435 / 2,435** 完成，0 抢占、0 未来读取，`bs=2.268578`（Decode 较 V8.8 已省 **`-209.8 s`**），2,232 次正盈余加压准入。虚拟 makespan **3,425.36 s** (`idle 442.6` vs `V8.8 140.7 s`; D2H `2.64M` / H2D `2.21M`)，报价 p99 **115.098 µs**，调度 CPU p99 **10.42 ms** (`8,060` 次 `winner` 计划，`5,646` 次拒单 + `28,571` 次常驻淘汰)。Stage B 探针 `878 / 718 µs`（快于 V8.8 `10–22×`） | **三方联合实证归因**：① `42K–90K` 饥饿最高 `1,278 s` 贡献 `+301.9 s` 尾部 idle；② `98.3%` 同哈希重复 DMA；③ 跨估计器 `dn vs needed` 造成 `70.05%` 拒单重试风暴；④ `hiradix.py:1146` `batch=0` 引发 `28,571` 次常驻碎回收。证据 `../b0_diagnostics/d3-r6-run2-cpu-tc1Bo7Q3/run2-gates.json` |
| **Stage A `R6.1 Converged`（当前收敛版）** | **三方终审定稿，即将运行 CPU 门禁 (`Run 3`) 与 GPU `D3`** | 保持 `<= 500` 行：精准 $G$（去无证据 local 惩罚）、`cold-(write+cb)` 最优 Host 指派、同计划 `L_later` + 拒绝凭证、`O(1)` 固定群保填 `DrainWitness`、右删失因果 `Survival`、单快照报价与自适应常驻批量 | 截至 `v0.5` 定稿尚无 `R6.1` CPU/GPU 实测数据；须在 `≤ 3,195.8 s`（目标胜 `3,164.17 s`）、`quote < 20 µs`、`SWE sched < 500 µs` 全过后再提交 GPU `D3` |
| **Phase B0 原生混合诊断 (`run-a02` on GPU 5)** | **部分已完成，Qwen3.8 HBM N=32 在跑中（1,715/2,151）** | **D5 确定性恢复 GO (2/2)**；Gemma `128 KiB` DMA `16.37/16.94 GB/s` vs Qwen3.8 `3 MiB` DMA `52.14/51.68 GB/s`；Gemma N=32 HBM (`8,785.9s`, `58.99%` 悬崖 GPU 占比) & Eager (`8,490.0s`, `-3.37%`, **`57.50%` 悬崖占比**) -> **`D2=GO, D4=GO (+41.94T B·s)`**；Qwen3.8 N=32 HBM 已达 `148+` 抢占 | **实锤验证“混合注意力相变假说”**：悬崖确实吃掉半数以上 GPU 时间，且原生静态 Eager 写回远远不够（`128 KiB` DMA 仅提速 `3.37%`），亟需闭环联合决策 |
| **Stage A `R6.1 Run 3 @ 93902fc`** | **CPU 回放完成，性能门禁失败，D3 未提交** | SWE **2,435 / 2,435**，0 抢占、0 未来读取，`bs=2.346`，虚拟 makespan **3,576.06 s**，SWE 报价 / 调度 p99 **74.63 µs / 6.469 ms**；Gemma / Qwen3.8 报价 p99 为 `48.99 / 50.41 µs`，调度 p99 为 `1.199 / 0.716 ms` | 物理拒单 `140/2309`（6.06%），至少 42K token 的请求最长首调等待 **80.27 s**。CPU 门禁要求决定两格 GPU 均未提交。证据 `../b0_diagnostics/d3-r61-run3-cpu-bZ9316se/virtual/summary.json:2-72`、`../b0_diagnostics/d3-r61-run3-cpu-bZ9316se/geometry/geometry-summary.json:2-81`、`../b0_diagnostics/d3-r61-run3-cpu-bZ9316se/run3-gates.json:23-34`。 |
| **Stage A `R6.2 Run 4 · 427f0a0`** | **CPU 回放完整，性能门禁失败，D3 未提交** | SWE **2,435 / 2,435**、0 抢占、0 未来读取、`bs=2.348`。虚拟时长 **3,556.66 s**，报价和调度 p99 为 **136.875 µs / 6.194 ms**。Gemma / Qwen3.8 调度 p99 **0.818 / 0.821 ms** 均达标，报价 p99 **57.543 / 61.091 µs** 均超限。 | 相较 Run 3，prefill 减少 **78.72 s**，DMA 增加 **21.24 s**，总时长减少 **19.41 s**。证据 `../b0_diagnostics/d3-r62-run4-cpu-si8PNPqt/virtual/summary.json:2-72`、`../b0_diagnostics/d3-r62-run4-cpu-si8PNPqt/geometry/geometry-summary.json:2-81`、`../b0_diagnostics/d3-r62-run4-cpu-si8PNPqt/run4-gates.json:5-47`。 |
| **Stage A `R6.3b Run 6c · bfe64bd`** | **CPU 门禁全过；L20X GPU 7 SWE 中止** | CPU SWE **`3,141.38 s`**（胜 V8.8 `-22.79 s`，`q99=16.384 µs`），Gemma/Qwen3.8 `q99=7.17/12.32 µs`；L20X SWE 跑至 **`2,410 / 2,435`** 触发下界 **`2,461.88 s > 2,420.83 s`** 止损（复用 `86.04%`，`0` 抢占，`+1.592M` 重算）；AgentX 按规则跳过。 | 实卡暴露 3 项工程缺陷：`schedule_batch` 提前移除 `state.queued` 致 H2D 恢复归属丢失、`context_pages` 过计压低 `h_hbm` 而 `ch` 硬编码 `5 s`、`_reset_idle_ratio` 未清 `previous_forward`。 |
| **Stage A `R6.3c Run 7c · 1c465ce`** | **CPU 门禁全过；L20X SWE Parity 大胜；L20X AgentX 中止** | **L20X SWE `2,435/2,435` 完赛 `2,342.501 s`**（胜 V8.8 Parity **`-54.33 s`**，`87.813%` 复用，`0` 抢占，`sched p95/p99 = 311.7 µs / 7.05 ms`，仅 1/476 次 `nvidia-smi` 超时致隔离项未过）；补测 **L20X AgentX 推进至 `2,150 / 2,151` 步（`2,149` 完成）时下界达 `2,246.321 s > 2,228.08 s` 触发止损**（复用 **`94.540%`**、`0` 抢占，但 `sched p95/p99 = 3.38 ms / 15.38 ms`、`quote p99 = 404.3 µs`）。 | SWE 实机突破证明三方程有效；AgentX 实机暴露高并发下 `batching_gain == 0` 拖延悖论与 `limit` 逐 token 抖动重扫开销。证据 `../b0_diagnostics/d3-r63c-run7c-gpu-2ac60605/`、`../b0_diagnostics/d3-r63c-run7c-agentx-gpu-e18fc19e/`。 |
| **Stage A `R6.3d Run 8h · a1ffb99`（冻结基座）** | **CPU 门禁全过；三负载虚拟验证完成；实卡尚未运行** | CPU SWE **`3,073.128 s`**（胜 V8.8 **`-91.04 s`**，`q99 = 10.173 µs`，`s95 = 136.875 µs`，`s99 = 3.846 ms`，`rej = 26`，`0` 抢占）；Gemma/Qwen3.8 复测 **`q99 = 6.76 / 12.02 µs`**、**`s99 = 810.8 / 795.4 µs`**；三负载虚拟对照下 `AgentX64` 提速 **`-65.17 s`**（`1,883.16 -> 1,817.99 s`）、`>= 60 s` 卡死 **`14 -> 0`**、排队总量降 `84.2%`。 | 以 $G_{\text{first}} = \min(D_r, d_{\text{first}})\, t_0$、$\max(4.0, b_{\text{dma}})$ 破冰与 `prefix/offer` 去抖解决高批宽拖延；`a1ffb99` 已作为 Stage A 冻结基线。证据 `../b0_diagnostics/d3-r63d-run8h-cpu-e29a7c14/`。 |
| **Stage B 探索基线与 `v1.1` 架构转向** | **并行栈 `eb49937` 两次 L20X Gemma Cell B 实测；`clean-joint-stage-b-v2` 新分支尚未运行** | Gemma-3 Cell B Attempt 01 (`61eb36b`)：`910/1,402`，`HBM=4.47% / Ext=69.76%`，SM `23–34%`、`TPOT P50=89.43 ms`；Attempt 02 (`9bb6a21`)：`1,030/1,402` 止损，`Total=85.5%` 但 `HBM=3.5% / Ext=82.0%`，推算完赛 `~4,650 s`。 | 实证揭示全量路径查找失效与无限 DRAM 破冰乒乓，确立从 `a1ffb99` 独立重写 `local/clean-joint-stage-b-v2`（压缩基数树 + 3 守卫破冰 + 双工 DMA）；新分支代码与实测均**尚未运行**。 |

### 6.2 从 `R6 Run 2 (57a0d03)` 归因到 `R6.1` 三方终锁收敛

针对 `57a0d03` 在统一虚拟时钟 SWE 2,435 请求回放中暴露出的 **`+261.2 s`（`3,425.36 s` vs `V8.8 3,164.17 s`）** 与 **`70.05%` `plan_v8` 拒单风暴**，三方评审委员会（`Carbon + Opus + Astra`）经逐行代码与对照回放取证收敛了 **`R6.1`** 五项决定性修正：

1. **单位严格同基与去虚假奖赏**：数学与对照验证确认 $G(r) = [\max(D_{\max}, d_\tau+D_r) - \max(D_{\max}, D_r)] t_0$（不除以 $B$），删除无证据的 `local` 惩罚；并使即时报价、延迟对照（同一可行计划前缀 `L_later(plan, dd)`）与 `plan_v8` 共享同一物理欠账 `needed` 与物理拒绝凭证。
2. **按 `cold - (write + cb)` 降序最优分配稀缺 Host 槽**：消除小代价冷弃页错占稀缺 DRAM 导致的 `10.2 vs 0.6` 高估，并用单一快照排序曲线替代多 `protected_host` 重算，将 `quote p99` 压至 `< 20 µs`。
3. **以 `O(1)` 固定队列群保填 `DrainWitness` 取代放任饥饿或粘性全锁**：既终结 `42K–90K` 请求 `1,278 s` 饥饿引起的 `+301.9 s` 尾部空闲，又通过后继盈余保填避免粘性锁导致的 `3,469 s` 回退。
4. **右删失因果 `Survival` 与活跃回流防抖**：终结 `survival_scale = 0.5 s` 下限钳死，对近期刚恢复且高续用前缀给予合理保留代价，打破 `98.3%` 同哈希重复 D2H/H2D 循环。
5. **常驻批量与死后缀直接冷弃**：恢复 `hiradix.py` `stage_v8(plan=None)` 的 `reclaim_batch_pages` 自适应批量、在 V9 启用 `_v8_released_suffix` 并通过 `refill_host_free` 与窄化失效掩码消除 `28,571` 次常驻微淘汰与长尾扫描（系统工程细节完整入档 [clean_joint_system_design_v1_0.md](file:///data/zx/agent-kvc/results/clean-joint-20261203/system_design/clean_joint_system_design_v1_0.md)）。

---

## 7. Stage B 统一混合注意力联合调度与独占缓存方法（最优轮次 `CleanJoint v2.13`）

本节专为熟悉现代大模型推理（PagedAttention、前缀复用、连续批处理与 CPU Offloading）、但尚未追踪我们 `v2.0–v2.13` 分支演进的系统审稿人撰写，直接呈现**当前全局最优轮次 `CleanJoint Stage B v2.13`（Git Commit `5589521`）**的完整方法论：为什么我们确立 `v2.13` 为现阶段最优设计（§7.1），支撑双层异构混合前缀缓存的“树权威独占底座”（§7.2），以及以对数风箱预测和准入/退避闭环为核心的联合调度方法（§7.3）。所有中间迭代版本（`v2.0–v2.12`）的演进脉络、对照消融与已否决路线均系统收录于**附录 G**。

### 7.1 最优轮次选择准则与跨 Stage A / Stage B 统一架构原则

从 `v2.4` 到 `v2.13` 经过 10 轮真实 NVIDIA L20X 双模型（`Gemma-3 12B IT` 与 `Qwen3.8-27B`）全轨迹回放筛选，我们依据如下三条可量化、可审计的确定性准则确立 **`v2.13 (5589521)`** 为 Stage B 当前最优轮次：

1. **双模型验收门槛（Win Bars）通过总数最高**：`Gemma-3 Cell B` 四项核心指标（Makespan $< 2,750\text{ s}$、Replay-window NVML SM $\ge 90.0\%$、HBM 命中 $\ge 64.0\%$、抢占 $\le 2$）与 `Qwen3.8 AgentX 64/32` 四项核心指标（Makespan $< 5,200\text{ s}$、Replay SM $\ge 95.0\%$、总命中 $\ge 90.0\%$、Mean JCT $< 2,000\text{ s}$，且强约束 `0` 抢占）合计 **8 项验收门槛**中，**`v2.13` 唯一通过 `6/8` 项**（Gemma `3/4` + Qwen `3/4`，对比次优 `v2.10` / `v2.11` 均最高 `5/8`）；
2. **双模型同步超越强基线 `MORI 11`**：在保持全部完整性检查（Gemma `11/11 PASS`、Qwen `13/13 PASS`、`0` 崩溃、`0` 外来 PID）下，`v2.13` 同时在两个模型上优于同期最优外部基线 `MORI 11`（Gemma `2,661.81 s` vs `3,005.33 s`；Qwen `5,170.45 s` vs `5,314.82 s`）；
3. **双模型归一化 Makespan 之和最小**：以 `MORI 11` 为基准归一，
   $$\text{NormSum}(\text{v2.13}) = \frac{2661.81}{3005.33} + \frac{5170.45}{5314.82} = 0.8857 + 0.9728 = \mathbf{1.8585}$$
   为 `v2.3–v2.13` 全部有效版本中的全局最低值，且完整保留 `v2.11` 引入的 4 项无损 CPU 调度路径加速。

在架构哲学上，CleanJoint 在 **Stage A（Dense 全注意力）** 与 **Stage B（Hybrid 混合注意力：SWA+Full 与 Mamba/GDN+Full）** 之间坚持严格的**“上层经济同构、中层树权同构、底层物理适配”**：

```mermaid
flowchart TB
    subgraph Unified["跨 Stage A / Stage B 完全统一的经济控制与权威缓存主干 (v2.13)"]
        S["因果联合准入调度 (GPU-s 统一标度)<br/>EmpiricalHazard 对数风箱预测 + 动态 Q90 预留<br/>四层准入序 + 有界信用 + 精确单调剪枝与几何冷回填"]
        E["树权威双层独占淘汰 (HybridTierIndex + closure)<br/>1. 过期 SWA/无主 Mamba 免费清理<br/>2. Leaf-to-Root 闭合淘汰 + Exclusive Host P3a/P3b<br/>3. in_burst 突发期硬件保护边界 + 写回 P<=3 护栏"]
        S <-->|"共享保护集合、精准报价与分段 wake_at 反馈"| E
    end

    Unified --> D["Stage A: Dense 模型<br/>任意尾部块可连续截断恢复"]
    Unified --> B1["Stage B1: Gemma-3 (40 SWA + 8 Full)<br/>路径压缩前缀树 + 每块 SWA 位掩码<br/>保留末尾 W 块滑窗 + 过期 SWA 零代价清理"]
    Unified --> B2["Stage B2: Qwen3.8 (48 GDN/Mamba + 16 Full)<br/>路径压缩前缀树 + Mamba 状态检查点<br/>保护/轮转 Last-2 状态 + forget(drop_unowned=False)"]
```

### 7.2 树权威双层独占混合缓存底座（`v2.13` 定型物理机制）

1. **路径压缩 `HybridRadix` 与增量物理槽索引（`HybridTierIndex`）**：
   借鉴 SGLang `UnifiedRadix` 的边压缩思想，将长达十余万 token 的对话前缀压缩为仅在分支处切分的混合基数树节点，既把查前缀复杂度降至 $O(\text{分支深度})$，又直接在树索引上为每一个物理槽挂载**可演进的独占代价序**，由底层 `MoriBlockPool` 严格按树规划顺序（`plan_eviction`）逐出与回收，彻底杜绝原生物理链表的盲目 FIFO 咬洞破坏。
2. **极窄容量相变下的“严格独占式多级缓存（Exclusive Multi-Tier Cache）”**：
   在单槽高达 `784` token（含 float32 线性状态）的 `Qwen3.8` 上，GPU 仅有 **`1,483` 槽**而 Host 仅 **`2,165` 槽**，但 32 并发成熟工作集需 **`3,100–3,401` 槽**。若沿用“HBM 命中同时死守 Host 副本”的**包含式（Inclusive）策略**，多级合并可用容量将崩塌至约 `63.7%`（实证 `Att03` 总命中仅 `66.33%`、`8,914.35 s`）。`v2.13` 继承并定型了由 **`HBM ∪ Host`（`1,483 + 2,165 = 3,648` 槽 $= 107\%$ 峰值工作集）** 构成严格独占存储的**双向 5 级驱逐序**：
   - **HBM（`tier = 0`）**：`P0`（Mamba 无主尾/已退订过期 SWA）$\to$ `P1`（dead 程序，`Host-backed` 先出）$\to$ `P2`（活跃程序已滑出窗口的过期 SWA）$\to$ `P3`（活跃且已有 Host 副本，按 $P_{\text{ret}}(H_{\text{HBM}})\cdot c_{\text{H2D}}$ 升序淘汰最冷）$\to$ `P4`（活跃且仅存 HBM 的独本，按 $P_{\text{ret}}(H_{\text{AS}})\cdot \max(0, \text{cliff})$ 升序淘汰）。
   - **Host DRAM（`tier = 1`）**：`P0–P1`（保持 `Host-only` 先于 `HBM-backed` 以防分叉双毁）$\to$ `P2`（过期 SWA）$\to$ **`P3a`（GPU-pinned 且在 Host 有冗余镜像，按 `-accessed` 最新最热先撤备份、绝不挤占可腾挪 `pre_plan` 池）** $\to$ **`P3b`（GPU unpinned 且在 Host 有镜像，按 HBM 留存价降序先撤最热备份、把有限 Host 留给最冷即将退出的程序）** $\to$ **`P4`（活跃 Host-only 唯一副本）**。所有后台主动写回一律强制 `max_priority = 3`，禁止一条正常请求的备份踩碎另一条活跃程序的 `P4` 独本。
3. **混合注意力专属闭环不变量与 `v2.11` 无损 CPU 批处理**：
   - **SWA（Gemma-3）**：单深度并发 1 组 Full + 5 组 SWA 时采用**同价尾批合并 `_HybridSimpleRun`** 懒展开物理块列表、批量化 `_swa_leases`、`discard_detached_hashes_batch`、`pin_changed_batch` 内联分类与 `publish_swa` 指针去抖，并移除 `_allocate_hybrid_restore` 中的冗余混合表构建；过期旧 SWA 块直接归类 `P0/P2` 原地零拷贝回收。
   - **Mamba/GDN（Qwen3.8）**：程序释放 `/programs/release` 使用 `forget_program(..., drop_unowned=False)` 将待定检查点温和沉降至 `P1` 惰性清理，避免切断同期分叉引用的公共状态链；仅在请求完成边界 `finish_hybrid` 触发去重 `retry_backups()`（单次仅排最深 `storing` 检查点），彻底消除 mid-decode D2H 乒乓。

### 7.3 Phase 2 因果联合调度算法（`v2.13` 核心机制与工程不变量）

在锁定权威树缓存的条件下，`CleanJoint v2.13` 的核心调度器在 **`scheduler.py`、`core.py`、`hiradix.py`** 协同完成四项轻量化、尺度一致且可反演验证的控制决策：

#### 1. 对数尺度经验风险模型 `EmpiricalHazard`（替代粗粒度比例假设）
为刻画智能体在外部工具等待期间（`Thinking -> Acting`）的重返概率而不被长短差异巨大的工具调用误导，`v2.13` 使用基于真实驻留时长的 **9 区间对数分箱生存分析器 `EmpiricalHazard`**（遗忘因子 `decay = 0.90`）：
$$\mathcal{B} = \big\{[0,1),\,[1,2),\,[2,4),\,[4,8),\,[8,16),\,[16,32),\,[32,64),\,[64,128),\,[128,+\infty)\big\} \text{（单位：s）}$$
对于任一在途外部动作已经等待时长为 `age`、预估残余宽限窗口为 $\Delta$ 的程序，模型先结合全区间指数衰减平滑先验与**当前尚未返回（open-interval）的实时在线暴露计数**修正各箱事件率 $h_k$，从而得出它在窗口 $[a, a+\Delta]$ 内返回的条件存活损失与驻留概率 $P_{\text{ret}}(a, a+\Delta)$；HBM 窗口 `h_hbm` 与主动集窗口 `h_as`（取中位间隔、受 `0.5 * h_hbm` / 全系统节奏动态调制）共享同一套无量纲概率标度。

#### 2. 突发思考期 `in_burst` 硬保护边界（`hard_acting_hot_slots`）
在高频工具调用期间（如 Gemma-3 大量 `< 1 s` 的短回环思考），如果只保未备份块、允许刚进入外部等待 0.3 秒且在 Host 也有备份的块被轻易当 `P3` 踢掉，系统会立刻爆发百万级 H2D 反复换入换出风暴（已由 `v2.8 Att18` 实证：Gemma HBM 暴跌至 `32.40%`、H2D 狂飙至 `3,339,528` 块）。因此 `v2.13` 严格定义突发窗口判据：
$$\text{in\_burst}(p) \iff \text{age}(p) \le \min\big(\text{median\_gap}(p),\, 0.5 \cdot h_{\text{hbm}}\big)$$
当活跃持有者处于 `in_burst` 状态时，其**在 GPU 上的全部槽位（同时涵盖 unbacked 独本与 Host-backed `P3` 镜像）全部列入 `hard_acting_hot_slots` 硬保护集**，拒绝被新准入的驱逐规划踩踏；一旦思考时间超出该短突发阈值（超期程序进入长尾猜测区），保护自动收缩为仅保其 `unbacked` 独本，已备份的 `P3` 块平滑退回树索引，与候场队列按统一 GPU-s 价格公平竞价。

#### 3. 动态 `Q90` 输出预留与无老化四层准入序
- **动态输出槽位预留（`_hybrid_output_reserve`）**：为缓解 Stage A 延续的“按最大可能生成长度 `max_tokens` 全额预留”在 `784`-token 大块 Mamba 上的保守性拥堵，`v2.13` 追踪最近 **`128` 条完赛请求的实际生成块数分位数 `Q90`**，结合硬件页对齐下界 $[\max(256, 2\cdot\text{page\_size}),\, \_MAX\_NEW\_TOKENS]$ 形成紧致而不易引发溢出重算的残余槽预留。
- **四层确定性等待队列排序（`_hybrid_waiting_key`）**：在尊重排空头队标记 `(not drain_head)` 后，所有等待请求严格按 4 个刚性层级入列：
  - **Tier 0 (`holds_kv`)**：当下在 GPU 仍持有着活跃 KV 槽位的重入请求（直接复用热前缀、释放阻塞流）；
  - **Tier 1 (`HBM-hit`)**：核心前缀完全或主体驻留在 HBM 的热续推请求；
  - **Tier 2 (`Host-warm`)**：前缀位于 Host DRAM、只需低开销 H2D 即可续算的温请求；
  - **Tier 3 (`Cold`)**：完全冷启动请求（`turn-0` 或已完全掉出双层缓存），内部严格按 **`(-turns, num_prompt_tokens, 0, arrival_time)`** 排序（**高轮次优先 + 短新提示词优先，且 `v2.13` 实证彻底废除一切基于等待时间的 `turn-0` FIFO 老化插队**——见附录 G 四轮对照消融）。

#### 4. 有界拥堵信用 `credit`、单调报价剪枝与几何冷回填
当准入某候选请求需要腾挪 `needed > 0` 个 GPU 槽时，调度器不再做盲目全额接纳，而是通过两步经济对齐完成裁决：
1. **有界拥堵信用（`credit`）与 `quote_only` 树试算**：在总可回收余量充足（`slack >= 0`）且 Host 端确实装得下拟退避块（`host_free >= needed`）的前提下，等待者累加受限信用：
   $$\text{credit} = \text{gain} + \min\left(\text{dma},\; \frac{\text{age}}{\max(1,\, \text{running\_n})}\right) \cdot \mathbb{I}[\text{slack} \ge 0 \land \text{host\_free} \ge \text{needed}]$$
   并将该预算传给 `plan_eviction(..., quote_only=True, max_priority=4)` 对比树给出的精确 `exact_loss`。只要 `exact_loss > credit` 或触发 `slack < 0` / `host_blocked`，当即优雅拒单而**绝不触发 `DrainWitness`（已在 `v2.9` 实证否决）**。
2. **精确单调报价剪枝与几何递减冷回填**：当冷队列多个同质大需求请求排队时，若前一个请求 `(demand = d0, credit = c0, excluded = e0)` 已因损失超标被拒，任何随后出现且满足 **`demand >= d0 and credit <= c0 and e0 <= excluded`** 的更大/更低价冷请求直接 $O(1)$ 跳过（注：严格拒绝不严谨的“斜率凸性剪枝 `credit * d0 <= c0 * demand`”，因其在 30-block Mamba 阶跃代价模型下存在合法请求被误杀的反例）。同时，为防止高并发破冰初期冷启动全盘堵死但又不让大提示词冷启把卡内热工作集撕碎，`v2.13` 在连续冷拒单 **`cold_quote_rejects >= 3`** 后启用**`3/4` 几何需求递减冷回填（单轮上限 `6` 次）**——只允许需求显著小于最小被拒请求的短冷请求见缝插针填补零散 GPU 算力空隙。
3. **分层精确重醒（Stratified `wake_at` Backoff）**：当整条候选因某特定瓶颈被拒时，按代价边界分级设置冷却时钟而非全队列盲目空转——仅等待已备份 `P3` 达冷价窗设 **`1.0 s`**、`host_blocked` 等待异步写回清空设 **`2.0 s`**、触及高代价硬悬崖设 **`4.0 s`**。

---

## 8. `v2.13` 双模型可审计 L20X 实证与 Stage B 开放核心问题

### 8.1 `CleanJoint Stage B v2.13` 双模型全量实证对照

以下双表汇集了 `v2.13 (5589521)` 在无任何外来 PID 抢占与严格单卡阻断预约下的真实 L20X 全轨迹回放结果（分别由 [GEMMA3_CELLB_V2_ATTEMPT24_REPORT.md](file:///data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/GEMMA3_CELLB_V2_ATTEMPT24_REPORT.md)、[QWEN38_64X32_V2_ATTEMPT16_REPORT.md](file:///data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/QWEN38_64X32_V2_ATTEMPT16_REPORT.md) 与联合汇总 [v213_dual_codex_summary.md](file:///data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/v213_dual_codex_summary.md) 验证归档）。

#### 表 8.1 · `Gemma-3 12B IT`（40 SWA + 8 Full，`AgentX 40/20 Cell B`，`49,151` HBM 槽 / `106,093` Host 槽）

| 对照版本 | 定位与机制摘要 | Makespan (s) | Mean JCT (s) | HBM / Ext / Total 命中 | H2D 块数 | 抢占 | TTFT P50 / P95 / Max (s) | TPOT P50 / P95 (ms) | Replay / In-flight SM | 门槛与完整性 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`CleanJoint v2.13 Att24`（Best）** | **`5589521`：无 Tier-3 老化 + `3/4` 几何回填 + `P3 wake=1s` + CPU 批优化** | **`2,661.81`** | **`1,036.09`** | **`64.55% / 25.07% / 89.62%`** | `1,399,985` | `3` | `0.45 / 57.29 / 174.75` | `25.09 / 51.13` | **`90.54% / 92.12%`** | **`3/4` PASS** (`11/11`) |
| `CleanJoint v2.10 Att21` | `6ae1f6a`：去 `drain_ready`，合入批 SWA 发布（含早先 CPU 开销） | `2,732.65` | `1,060.75` | `64.47% / 25.01% / 89.48%` | `1,443,591` | `1` | `0.46 / 58.96 / 147.04` | `25.75 / 56.16` | `88.76% / 90.53%` | `3/4` (`11/11`) |
| `CleanJoint v2.3.8 Att13` | `f6a3949`：Phase 1 树权威独占缓存基线（未改调度） | `2,882.66` | `1,115.42` | `65.16% / 24.16% / 89.32%` | `1,393,840` | `6` | `0.55 / 66.15 / 102.29` | `27.85 / 63.32` | `82.70% / 85.90%` | `1/4` (`11/11`) |
| `CleanJoint v2.3.5 Att12` | `58f3a32`：Phase 1 早先定版 | `2,814.46` | `1,090.47` | `64.00% / 26.01% / 90.01%` | `1,386,538` | `5` | `0.54 / 55.05 / 98.89` | `26.86 / 62.49` | `83.91% / —` | — |
| `CleanJoint v2.1c Att05` | `eae9b05`：Stage B 早期原型（无树权威驱逐） | `2,939.05` | `1,162.92` | `50.86% / 32.10% / 82.96%` | `1,647,026` | `1` | `0.62 / 81.63 / 102.95` | `26.13 / 62.86` | `91.19% / —` | — |
| `MORI 11 (v5.2.1)` | 外部强基线（完全关闭老化致极端长尾 TTFT） | `3,005.33` | `1,191.85` | `58.38% / 26.12% / 84.50%` | **`1,129,791`** | **`0`** | `0.43 / 38.08 / 1,141.46` | **`22.55`** `/ 64.17` | `92.93% / 95.08%` | *(未过自身 JCT 线)* |
| `PT`（静态保活基线） | 请求节流对比基线 | `3,114.32` | `1,238.78` | `25.73% / 53.99% / 79.72%` | `3,734,411` | `1` | `0.56 / 60.01 / 315.45` | `23.82 / 73.06` | `93.71% / —` | — |
| `Vanilla (vLLM)` | 原生 FIFO + Host 无联合选择 | `3,038.60` | `1,191.28` | `11.51% / 66.12% / 77.63%` | `4,607,136` | `15` | `8.44 / 22.63 / 55.33` | `32.41 / 89.96` | `95.94% / —` | — |

#### 表 8.2 · `Qwen3.8-27B`（48 GDN/Mamba + 16 Full，`AgentX 64×32`，`1,483` HBM 槽 / `2,165` Host 槽）

| 对照版本 | 定位与机制摘要 | Makespan (s) | Mean JCT (s) | HBM / Ext / Total 命中 | H2D 块数 | 抢占 | TTFT P50 / P95 / P99 / Max (s) | TPOT P50 / P95 (ms) | Replay / In-flight SM | 门槛与完整性 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`CleanJoint v2.13 Att16`（Best）** | **`5589521`：无 Tier-3 老化 + `3/4` 几何回填 + `P3 wake=1s`** | **`5,170.45`** | `2,038.37` | **`75.23%`** `/ 15.62% /` **`90.84%`** | `23,729` | **`0`** | `0.88 / 172.01 / 561.38 / 2,239.30` | **`37.44`** `/ 120.89` | **`96.36% / 98.52%`** | **`3/4` PASS** (`13/13`) |
| `CleanJoint v2.8 Att10` | `ddce432`：去 `P3` 硬保护（在 Gemma 引发 `32.4%` HBM 崩塌） | `5,176.10` | `1,992.79` | `70.81% / 20.45% / 91.26%` | `31,789` | `0` | `1.14 / 141.37 / 472.96 / 1,999.59` | `39.24 / 108.50` | `94.08% / 96.62%` | `3/4` *(Gemma 0/4)* |
| `CleanJoint v2.3.8 Att05` | `f6a3949`：Phase 1 树权威独占缓存基线 | `5,351.12` | `2,041.16` | `74.04% / 15.98% / 90.02%` | `24,394` | `0` | `0.87 / 154.09 / 535.83 / 1,640.30` | `42.18 / 103.82` | `95.28% / 97.63%` | `2/4` (`13/13`) |
| `CleanJoint v2.2 Att02` | `90889ba`：早期原型（无树权威独占 Host） | `6,103.79` | `2,375.35` | `26.81% / 57.04% / 83.85%` | `51,425` | `0` | `4.47 / 223.85 / 365.09 / 598.53` | `55.46 / 160.38` | `96.86% / —` | — |
| `MORI 11 (v5.2.1)` | 外部强基线 | `5,314.82` | `2,105.10` | `70.72% / 18.37% / 89.09%` | `33,751` | `0` | `0.52 / 95.62 / 869.83 / 2,647.26` | `41.40 / 124.81` | `97.04% / 99.64%` | — |
| `MORI 04` | 早先外置缓存对照 | `6,306.90` | `2,495.19` | `15.79% / 66.64% / 82.43%` | `139,355` | `0` | `10.41 / 224.77 / 299.23 / 343.24` | `69.62 / 156.15` | `97.34% / —` | — |
| `PT` | 请求节流对比基线 | `6,845.13` | `2,762.88` | `15.67% / 63.74% / 79.41%` | `135,517` | `23` | `1.99 / 313.69 / 328.02 / 344.53` | `69.86 / 212.34` | `96.79% / —` | — |
| `Vanilla` | 原生 FIFO + Host 无联合选择 | `12,535.68` | `5,583.20` | `10.42% / 35.34% / 45.76%` | `75,775` | `55` | `93.07 / 163.01 / 178.50 / 196.30` | `184.53 / 402.91` | `97.35% / —` | — |

> **关键读数与诚实边界声明**：
> 1. **双模型同步领跑幅度**：在 **`Gemma-3 Cell B`** 上，`v2.13 Att24` 比 `MORI 11` 快 **`-343.52 s (-11.43%)`**、平均 JCT 快 **`-155.76 s (-13.07%)`**、总命中率高 **`+5.12 pp`**（`89.62%` vs `84.50%`）、HBM 命中高 **`+6.17 pp`**，且将最大排队 TTFT 由 `1,141.46 s` 砍至 `174.75 s`。在极限窄容量的 **`Qwen3.8-27B`** 上，`v2.13 Att16` 比 `MORI 11` 快 **`-144.37 s (-2.72%)`**、平均 JCT 低 **`-66.73 s`**、HBM 命中高 **`+4.51 pp`**（`75.23%` vs `70.72%`）、总命中率高达 **`90.84%`**、H2D 搬运块数少 **`29.7%`**（`23,729` vs `33,751`），`0` 抢占。
> 2. **未达 `8/8` 与测量口径说明**：`v2.13` 尚未满足全部 `8` 项预设门槛——Gemma 出现 **`3` 次抢占（目标 `≤ 2`）**；Qwen Mean JCT 为 **`2,038.37 s`（目标 `< 2,000 s`）**。同时两个模型在 Prometheus `/metrics` 端点均未暴露 `Completed D2H blocks` 指标（表格留 `—`），SM 利用率采用同机独立 NVML 采样（分为包含收尾客户端静默期的 `Replay-window SM` 与剔除空载采样后的 `In-flight SM`）。

### 8.2 Stage B Phase 2 开放科学问题（为何只是稳赢、还需更深层重构？）

尽管 `v2.13` 已取得全栈最优与双模型全胜，但 `Gemma 3` 次抢占、Qwen 仍卡在 `2,038.37 s` JCT（仅小幅超越 `MORI 11` `144.4 s`、`+0.0%` 数量级尚未拉开代差），说明**在不触动两级联合决策本体框架的微调已经接近边际上限**。结合离线轨线深度诊断（见图 8.1–8.3，位于 `figures/`）与早期 `JointKV v5/v6` 的设计初衷，当前摆在团队与审稿人面前有三个亟待探讨的核心科学问题：

1. **突发长 Tool Call 导致的预测滞后与连续饥饿**：
   ![Chronological tool gaps](figures/fig1_chronological_tool_gaps.png)
   如上图实测工作负载轨迹所示，多轮 Agent 在连续数轮 `0.3 s` 超短工具调用之后，经常突然出现跳变至 **`314 s`–`410 s`** 的重外部执行（例如样本 `1410a6a3` 由 `0.3 s -> 410 s`、`5931c964` 由 `0.3 s -> 314 s`、`SWE 8077087d` 单段达 `402.3 s`）。无论固定历史窗口还是渐忘平滑模型，`EmpiricalHazard` 在突发转变瞬间的窗口期内依然会给出“马上回来”的乐观判定，导致在途突发请求占满 HBM `hard_acting_hot_slots` 并饿死同卡就绪请求。

2. **比例/时间指标的尺度盲视（Scale Blindness）与大块低产出浪费**：
   ![Scale blindness and queue anatomy](figures/fig3_scale_blindness_and_queue_anatomy.png)
   即使两个程序的外部思考与内部计算时间之比相近（例如 `(10 s reasoning, 3 s tool)` 对阵 `(100 s reasoning, 20 s tool)`），其绝对驻留窗口与并发排队的相互拥堵代价截然不同；叠加并发运行时推理耗时自身也被同卡并发批宽拉长，使得“以单边时间或比例衡量紧迫度”失效。在 `Qwen3.8` 上，`88.6%` 的响应输出仅 `<= 784` tokens（正好落在 `1` 个物理块内），但 `KV < 70% 且 waiting >= 5` 的样本仍高达 **`41.88%`**（`214/511` 采样点，对比 `Gemma 10.23%`），`TTFT Max` 攀升至 `2,239.30 s`，直接把 Mean JCT 拖在 `2,038.37 s`。

3. **Oracle 未来界限启示与回归“真·一次联合决策（Admission + KV 放置）”**：
   ![Oracle future k comparison](figures/fig2_oracle_future_k_comparison.png)
   对 `AgentX` 与 `SWE` 工作负载的 `Oracle k=1 / k=3` 回溯诊断显示：当下基于窗口外推的缓存保护在 `Qwen` 轨迹上累计产生了 **`125–300 M token·s`**（`SWE` 达 **`28–107 M token·s`**）的“**保护期结束后程序仍未返回、等价纯浪费掉的保护**”。更本质地回顾我们最早构想的 `JointKV v5/v6` 核心命题：**当前 `v2.13` 仍是“等待队列选人 + 被动读取树给的驱逐代价 + 启发式 `credit` 试探”，尚未实现单次调度同时联合决定“准入谁 + 谁降级/逐出 + 放在 HBM 还是 DRAM”**。如何在极度敏感、存在相变突变的混合注意力工作集下，直接建模**“立即逐出某份旧缓存后的未来重算期望代价” vs “为保护它而强行推迟就绪请求的排队关键路径延迟”**，并且做到**一切保护超时未返回即精准止损、零无效僵尸占用**，将是下一代演进的核心突破口。

---

## 附录（系统工程细节、完整数学式与可审计证据台账）

### 附录 A · 核心符号总表

| 符号 | 含义 | 量纲 / 取值域 | 备注 |
|---|---|---|---|
| $u, m_u, m_u^{\text{unb}}$ | 物理闭合驱逐单元、独占 HBM 槽数、其中无合法 DRAM 副本槽数 | 闭包 / 整型槽数 | 跨组模型取多组向量或物理并集 |
| $C_{\text{HBM}}, C_{\text{DRAM}}, \text{unused}$ | HBM 总池、DRAM 总池、当下零驱逐可用自由槽 | 页/槽 | 严格排除 pinned 与在途引用 |
| $P_{\text{cont}}(p)$ | 程序 $p$ 下一轮输入与上轮完成前缀的外生结构延续比例 | $[0.15, 1.0]$ | 仅在下一轮到达后按 `block_hashes` 更新 |
| $P_{\text{ret}}(a;\, H)$ | 已挂起时长 $a$ 的持有者在未来 $[a, a+H]$ 内返回的条件概率 | $[0, 1]$ | Aalen-Johansen + Lomax 尾连续外推 |
| $H_{\text{HBM}}, H_{\text{AS}}$ | HBM Che 特征驻留时域与 `HBM+DRAM` 活跃集周转时域 | 秒（$[2, H_{\text{AS}}]$, $[30, 3600]$） | 外生流量驱动，绝缘策略驱逐自反馈 |
| $C_{\text{prefill}}(N), s_{\text{pf}}, t_{\text{dec}}$ | 在线校准的 Prefill 秒数函数、算力倍率、纯 Decode 步长 | 秒（$s_{\text{pf}} \in [1, 100]$） | 连续忙步可归因采样更新 |
| $\text{BW}_{\text{H2D}}, \text{BW}_{\text{D2H}}$ | 实测 PCIe DMA 有效带宽 | Bytes/s（$[2\text{G}, 200\text{G}]$） | `1000.0 * bytes / cuda_ms` 轻量无跟踪更新 |
| $G, \Delta L$ | 并发权重发射节余、增量多级缓存保护损失（含严格一次性 `host` 消耗） | 秒（无权重） | R6 核心双量；净盈余 $\Delta J = G - \Delta L$，按 $\Delta J / \max(0.05, T_{\text{pf}}+t_{\text{h2d}})$ 排序 |

---

### 附录 B · 在线因果估计与物理秒校准完整数学公式

1. **外生结构延续率 $P_{\text{cont}}(p)$（`v9.py:31-40, 561-579`）**：
   - 由于 vLLM 前缀块哈希采用累加链式哈希，$H_m[k-1] = H_{m+1}[k-1] \iff \forall i < k,\ H_m[i] = H_{m+1}[i]$，因此在 $O(\log D_m)$ 内可精确求得 $\text{LCP}_{\text{blk}}$。
   - 对每个非 Turn-1 到达观测 $y_{p, m+1} = \text{LCP}_{\text{blk}} / \max(1, D_m)$：
     $$\hat{\mu}_{\text{glob}} = \frac{1.7 + \sum_{k=1}^{N_{\text{glob}}} y_k}{2.0 + N_{\text{glob}}}, \qquad \hat{P}_{\text{cont}}(p) = \max\!\left(0.15,\; \frac{2.0\,\hat{\mu}_{\text{glob}} + \sum_{j=1}^{n_p} y_{p,j}}{2.0 + n_p}\right)$$
   - 全局滑窗长度 $W = 256$；程序终止销毁其局部记录但保留全局分布。

2. **外生容量周转视界 $H_{\text{HBM}}, H_{\text{AS}}$（`v9.py:107-140, 301-346`）**：
   - 在滑动 `60 s` 忙时窗 $W_{\text{busy}}$（先验权 $W_0 = 5.0\text{ s}$，冷启标称 $H_{\text{HBM}}^{(0)} = 10\text{ s}, H_{\text{AS}}^{(0)} = 120\text{ s}$）统计：
     $$\hat{\Lambda}_{\text{ctx}} = \frac{\sum \lfloor\text{tokens}_r / P\rfloor + W_0 C_{\text{HBM}} / I_{\text{prior}}}{W_{\text{busy}} + W_0}, \qquad \hat{\Lambda}_{\text{new}}^{\text{exog}} = \frac{\sum \Delta N_{\text{new}}^{\text{exog}}(r) + W_0 (C_{\text{HBM}}+C_{\text{DRAM}}) / 120}{W_{\text{busy}} + W_0}$$
   - 二分反解 20 步单调分段线+Lomax 积分方程 $\int_0^{H_{\text{HBM}}} S_{\text{exit}}(a)\,da = \frac{\max(0.25 C_{\text{HBM}}, C_{\text{HBM}} - \bar{R}_{\text{run}})}{\hat{\Lambda}_{\text{ctx}}}$，夹紧在 $[2.0\text{ s}, H_{\text{AS}}]$。

3. **Aalen-Johansen 竞争风险平滑生存与隐式僵尸治愈率（`v9.py:43-106, 581-606`）**：
   - 将 `"return"` 与 `"terminal"` 同时从风险集 `risk` 中退出计算总退出生存 $S_{\text{exit}}(t_i)$ 与专属返回累加分布 $F_{\text{ret}}(t_i)$；在每个相邻观测结间做线性插值消除区间平顶零斜率。
   - 在已观测最大退出支撑 `support` 之后，对仍未退出的删失样本计算隐式不回质量（超参 $n_0 = 5, \alpha = 1.2$）：
     $$\hat{\pi}_x = S_{\text{exit}}(\text{support}) \cdot \frac{\sum_{C_i > \text{support}} \bigl(1 - (1 + (C_i - \text{support}) / \theta)^{-\alpha}\bigr)}{|\{C_i > \text{support}\}| + 5}$$
   - 每积攒 4 次完成事件或当 `open_gaps` 非空且距离上次重拟合超过 `2.0 s` 时触发惰性更新。

4. **连续忙步可归因物理校准（`v9.py:259-299`）**：
   - 纯 Decode 更新条件（`EMA` 平滑系数 `0.1`）：上一步存在计算 (`busy`)、无同步加载、`prefill == 0`、`decode > 0`，得 $t_{\text{dec}} \in [0.002, 0.25]\text{ s}$。
   - Prefill 主导更新条件：`busy`、无同步加载、`prefill >= 1024`，用实测步长减去若含 decode 时的 $t_{\text{dec}}$ 再除以当步增量二次工作量 $\sum (q(M_r+c_r) - q(M_r))$，更新 $s_{\text{pf}} \in [1.0, 100.0]$（冷启 `10.0`）。
   - 精确非线性的段重算开销（`v9.py:274-277`）：`s_pf * (end - start) * (1e-6 + 1e-10 * (end + start))`。
   - DMA 实测：`sample = 1000.0 * byte_count / cuda_ms`，分别 EWMA 更新 $\text{BW}_{\text{H2D}}, \text{BW}_{\text{D2H}} \in [2\times 10^9, 200\times 10^9]\text{ B/s}$。

---

### 附录 C · `< 500 µs` 运行时数据结构与执行路径（`R6 <= 500` 行架构）

1. **$O(1)$ `_OwnerBucket` 四元计数与 `< 20 µs` 桶级报价（`hiradix.py` + `clean_joint_v9.py`）**：
   - 取消 `V9.1` 的逐页 `_actions()` 大对象生成器（曾在 `4939194` 产生 `5,919` 个短暂 Python 对象）与跨候选协程，改为在 `hiradix.py` 的 `_OwnerBucket` 上直接以 $O(1)$ 增量维护每桶物理槽计数字段（如 `dev_backed` / `dev_unbacked` 等，严格满足 `dev_backed + dev_unbacked == ready` 不变量）；
   - 调度热路径仅对 $K$ 个非空桶（$K \le 128$）算一遍单价并消费唯一可用的 `host_free` 与互斥 `host_only` 受害者，实现 **`quote_ns p99 < 20 µs`**、**`sched_cpu_ns p99 < 500 µs`**，整个 R6 专有逻辑（`v9.py` + `clean_joint_v9.py`）严格控制在 **`<= 500` 行** 内。
2. **唯一胜者单次 `plan_v8()` 原子提交与 `WS -> Cold` 直弃分支（`hiradix.py` + `clean_joint_v9.py`）**：
   - 竞争期间**不对任何落选候选调用 `plan_v8()`** (`loser_plans == 0`)；仅在选出唯一最优 $\rho(r^*)$ 赢家后至多运行 1 次 `plan_v8()`（并将 `backed is not None` 完整透传至 `_retention` 回调，在 `not page.host` 且无存活 Host / `pending_backing` 子孙页且 `c_cold < c_store` 时走显式 `WS -> Cold` 分支），确认同修订 `ΔJ > 0` 后由 `stage_v8(plan=plan)` 直接提交，彻底保留原生 `agentinfer/scheduling/clean_joint/v8.py`（与 `25fbab0` 二进制一致）。
3. **双标量线性 Decode 步长在线校准（`v9.py`）**：
   - 用可归因无干扰忙步实时拟合 $t_{\text{step}}(w) = t_0 + w\, c_b$ 中的共享权重加载常项 $t_0$ 与并发边际项 $c_b$，驱动 R6 方程一 $G(r)$，不再维护高噪声的跨轮释放日历。

---

### 附录 D · `vLLM 0.31.0 (commit gdb9527a46)` `Model β` 底层接缝规范

以下契约已通过 Phase B0 原生源码探针及 CPU 单测核验，用于在后续 Stage B1/B2 中实现无摩擦接入：

1. **`BlockPool.popleft_n(n)` 最窄选址契约（`vllm/v1/core/block_pool.py:681-703`）**：替换 GPU 与 CPU 两级池中空闲队列的弹出钩子，返回精确 `n` 个互异、非 null、`ref_cnt == 0` 槽位；保留 `evict_blocks`、CoW 与原生计数器逻辑，通过 `_insert_block_hash` / `_remove_cached_block_hashes` / `move_block_hashes` / `reset_prefix_cache` 内部钩子同步 `UnifiedHybridRadix` 与 `HybridOccupancy` 双视图，**绝不在外部自己镜像计数 `ref_cnt`**。
2. **两项混合注意力边界陷阱的源码保证**：
   - **`#61281`（GDN 边界早释放）**：在 `build_connector_meta` 排空写回前登记 `(group_id, block_id, boundary_tokens)`；实现 `register_finished_partial_tail` 登记结束边沿页并**恒返回 `False`**；平时禁止滥用 `touch()`，只对在途 DMA 槽位实施作用域保护。
   - **Gemma SWA 孪生提前释放（`q = E + 15`）**：在 `retention_interval=0` 下，滑窗第 1 页会在 Decode 前进到 $E + 15$（而非 $E + 1024$）即被 `remove_skipped_blocks` 放回队列；须在跨过哈希边界 $E = 16 \lfloor (P-1)/16 \rfloor$ 时立即向工作集索引登记完整安全窗口。
3. **`SimpleCPUOffloadScheduler` 与 `G1/G2/G3` 精确门限**：
   - 必须以 `lazy_offload=False` 初始化以激活部分前缀匹配（并接管原生两条 eager 写回路径）；B1/B2 阶段保持 `supports_divergent_local_hybrid_hits=False`（避免局部混合匹配返回 0 却不重试的死锁）；
   - `G1/G2/G3` 仅校验原生物理可行性（含 Gemma 冷入口 $K=1089$ 引起的 `p + 5 min(p, K)` 放大，Qwen 异步对齐 `p + 9` 包络，及 `#65938` 中 `R_park` 消除已分配目的槽重复扣减）。

---

### 附录 E · 可审计证据台账与版本修订记录

#### 版本演进日志
- **`v0.2` (2026-12-09)**：补录 `V9.1 (f098ba5)` 在 SWE 请求 52 的空闲游标冻结与 `V9.1 (4939194)` 实机 `1,856 / 2,435` 止损取证（`bs = 1.0052`、`pos = 0 / 1,857`、`D2H = 3,248 GB`、`70.08 ms` 加压 CPU）；同步三方收敛的 **`R6 (Occam's Razor CleanJoint)`** 全套三方程形式化、Smith 法则速率排序、`O(K)` 桶报价及 `<= 500` 行架构重构。
- **`v0.1` (2026-12-09)**：完成 `D3 (V9 @ 5d14b6d)` 13 项耦合根因剖解与三方收敛后的 `R5 (CleanJoint V9.1 @ 9148a4c)` 全量形式化，同时纳入 Phase B0 (`run-a02`) 已完成的 `D1/D2/D4/D5` 实证。记录代码层 1 项待修高危隐患（`clean_joint_v9.py:997` `_crowding` 分母误用 `max(1, demand)`）与 `10,000/10,000` `budget_stops` 早停讨论项。

#### 已验证证据路径清单（严格区分已测与未测）
- **Stage A `V8.8` 基线报告**：[stage_a_v8_milestone_report.md](file:///data/zx/agent-kvc/results/clean-joint-20261203/stage_a_v8_milestone_report.md)（SWE `2,396.83 / 2,421.97 s`；AgentX `2,206.02 s`）。
- **Stage A `D3 V9` 实证与 `V9.1` CPU 门禁报告**：[D3_V9_EMPIRICAL_REPORT.md](file:///data/zx/agent-kvc/results/clean-joint-20261203/b0_diagnostics/D3_V9_EMPIRICAL_REPORT.md)（含 `593 passed` pytest、`11 passed` MORI compat、`V8` blob 校验 `93dab54a56a658f744ab3c0e0e18a4a81969242b`）。
- **`V9.1` 源码工作区（分支 `local/clean-joint-v9-delta-j @ 9148a4c`）**：[v9.py](file:///data/zx/agent-kvc/.worktrees/clean-joint-v9-delta-j/agentinfer/scheduling/clean_joint/v9.py) · [clean_joint_v9.py](file:///data/zx/agent-kvc/.worktrees/clean-joint-v9-delta-j/agentinfer/agentcache/mori/clean_joint_v9.py) · [geometry-summary.json](file:///data/zx/agent-kvc/results/clean-joint-20261203/b0_diagnostics/d3-v91-validation-gP71xmGp/geometry/geometry-summary.json)。
- **Phase B0 在途实证报告（GPU 5）**：[B0_EMPIRICAL_REPORT.md](file:///data/zx/agent-kvc/results/clean-joint-20261203/b0_diagnostics/B0_EMPIRICAL_REPORT.md) · [d1-d2-gates.json](file:///data/zx/agent-kvc/results/clean-joint-20261203/b0_diagnostics/run-a02/d1-d2-gates.json) · [agentbench-summary.json (Gemma eager)](file:///data/zx/agent-kvc/results/clean-joint-20261203/b0_diagnostics/run-a02/d2-gemma-full-n32-eager/agentbench-summary.json)。
- **尚未运行项声明（Non-run Disclosure）**。R6 已完成 SWE 虚拟时钟与两种 Stage B 几何的 CPU 回放。三组的调度和报价 p99 均高于门限，SWE 32/16 与 AgentX 64/32 均未提交 R6 GPU。早期 `V9.1 (4939194)` 的 SWE 止损记录保留于实证报告。Phase B0 的 Qwen3.8 与 D6 终表状态沿用上版。证据 `../b0_diagnostics/d3-r6-cpu-aE2k9li1/r6-gates.json:16-99`、`../b0_diagnostics/D3_V9_EMPIRICAL_REPORT.md:212-220`。

- **`v0.3` (2026-12-09)**。R6 候选 `8771106` 共 498 行，589 项 CPU 测试通过，V8 blob 前后一致。全量 SWE 复现覆盖和安全性指标达标。Gemma 与 Qwen3.8 各完成 10,000 个采样步，各有 8,000 次加压准入。CPU 报价和调度尾延迟限制了实卡验证。证据 `../b0_diagnostics/d3-r6-cpu-aE2k9li1/static-gates-final.log:1-44`、`../b0_diagnostics/d3-r6-cpu-aE2k9li1/virtual-final/summary.json:2-57`、`../b0_diagnostics/d3-r6-cpu-aE2k9li1/geometry-final/geometry-summary.json:2-71`。

- **`v0.4`（2026-12-09，R6 Run 2）**。本地候选 `57a0d03` 共 500 行，596 项 CPU 测试与 Ruff 门禁通过，V8 blob 与 `25fbab0` 一致。修复虚拟准入时钟、限制长尾返回间隔对生存估计的影响、按代价构建桶报价、按乐观上界筛选候选，并增加未备份页的原生写回父链快路径。报价重建覆盖全部可回收桶并按速率排序，移除了先按插入顺序截断的做法。证据 `../b0_diagnostics/d3-r6-run2-cpu-tc1Bo7Q3/candidate-commit.txt:1-23`、`../b0_diagnostics/d3-r6-run2-cpu-tc1Bo7Q3/pytest.log:24-24`、`agentinfer/agentcache/mori/clean_joint_v9.py:17-61`、`agentinfer/agentcache/mori/clean_joint_v9.py:191-206`。
- **Run 2 回放证据与未运行项**。最大观测返回间隔为 1,979.916826 s，期末生存尺度为 0.5 s。虚拟 makespan 较 `8771106` 下降 23.99%，仍超过统一时钟 `V8.8` 基线（`3,164.17 s`）。报价和调度 CPU 的 p50 / p99 / max 分别为 **1 / 115,098 / 789,936 ns** 和 **81,386 / 10,417,458 / 591,706,040 ns**。SWE 门禁退出码为 1，Gemma、Qwen3.8 全量门禁与两组 D3 GPU 均无 Run 2 测量（仅完成独立的 1,000-tick Stage B 探针 `878 / 718 µs`）。
- **`v0.5`（2026-12-09，`R6.1` 三方终锁收敛）**：由 `Carbon + Opus + Astra` 完成 `57a0d03` 实证复盘并定稿 `R6.1`（精确 `batching_gain`、去虚假 `local` 惩罚、`cold-(write+cb)` Host 槽指派、同计划 `L_later` + 拒绝凭证、`O(1)` 固定群保填 `DrainWitness`、右删失 `Survival` 及 `hiradix` 常驻批量优化）；同步建立带版本管理的系统设计规范文档 [clean_joint_system_design_v1_0.md](file:///data/zx/agent-kvc/results/clean-joint-20261203/system_design/clean_joint_system_design_v1_0.md) (`v1.0`)。`R6.1 (Run 3)` 正进入代码实现与 CPU/GPU 门禁验证，尚无 `R6.1` 实测值。

- **`v0.5 · R6.1 Run 3`（2026-12-09）**。签署候选 `93902fc` 保持 500 行和 V8 源码 blob，600 项 CPU 测试及 Ruff 通过。两次完整 CPU 尝试保留原始数据与命令。最终 SWE 虚拟时长比统一时钟 V8.8 慢 411.89 s，prefill 为 1,124.55 s，显式 GC 的 17.79 CPU s 均记录在调度计时之外。SWE 32/16 与 AgentX 64/32 均未提交 D3 GPU，无新 L20X 数据。证据 `../b0_diagnostics/d3-r61-run3-cpu-bZ9316se/candidate-commit.txt:1-14`、`../b0_diagnostics/d3-r61-run3-cpu-bZ9316se/cpu-gates.sh:26-41`、`../b0_diagnostics/d3-r61-run3-cpu-bZ9316se/virtual/summary.json:10-12`、`../b0_diagnostics/d3-r61-run3-cpu-bZ9316se/virtual/summary.json:63-72`、`../b0_diagnostics/d3-r61-run3-cpu-bZ9316se/exit-status.txt:1-2`。

- **`v0.6 · R6.2 Run 4`（2026-12-09）**。DCO 签署的 `427f0a0` 保持 500 行和 V8 blob，605 项 CPU 测试及 Ruff 均通过。按设备和 Host 各自桶的截断回流概率计入延迟损失，应用 ACTING 曝光限幅与衰减、HBM 单独热度增益、有序前缀报价和可负担 Host 容量预查。SWE CPU 与两组几何均完成，门禁退出码均为 1。SWE 32/16 和 AgentX 64/32 未提交 D3 GPU，本轮无 L20X 实测。证据 `../b0_diagnostics/d3-r62-run4-cpu-si8PNPqt/candidate-commit.txt:1-14`、`../b0_diagnostics/d3-r62-run4-cpu-si8PNPqt/pytest.log:24-24`、`../b0_diagnostics/d3-r62-run4-cpu-si8PNPqt/cpu-gates.sh:26-41`、`../b0_diagnostics/d3-r62-run4-cpu-si8PNPqt/run4-gates.json:5-47`。

- **`v0.7 · R6.3b Run 6c`（2026-12-10）**。DCO 签署提交 `bfe64bd` 严格保持 `499` 行专有代码（`v9.py` `149` 行 + `clean_joint_v9.py` `350` 行）与 `v8.py` 源码二进制一致（`93dab54a56a658f744ab3c0e0e18a4a81969242b`），`392` 项 Ruff check/format 与 `103` 项聚焦 CPU 测试全过。通过对齐 `config.py` 中 `v9` 阈值与 `V8`（删去 V6 遗留的 `swap_wait_s=20.0` 等）、删除破坏性非热 `bypass`、修复零损失 Tier-0 回收判定、在 `scheduler.py` 增加无热保护的常驻 Decode 重试、利用 `prefix_revision` + 单调 `no_admit` 缓存及统一 `index.reclaimable` / `bucket not in self.v9.prices` 报价表，Run 6c 在单核绑定 `taskset -c 124` 下**全部通过 CPU 门禁**：SWE 2,435 虚拟总时长 **`3,141.38 s`**（净胜 V8.8 基准 `3,164.17 s` 达 `-22.79 s`，`bs=1.945`, `pos=676`, `rej=53`, `0` 抢占/`0` 未来读取/`0` 败者规划，`quote p99 = 16,384 ns`, `sched p95 = 142,935 ns`, `sched p99 = 4,380,002 ns`）；Gemma 几何 `quote p99 = 7,171 ns`、`sched p99 = 791,733 ns`；Qwen3.8 几何 `quote p99 = 12,320 ns`、`sched p99 = 789,954 ns`。证据 `../b0_diagnostics/d3-r63b-run6c-cpu-6fa8ca41/candidate-commit.txt:1-22`、`../b0_diagnostics/d3-r63b-run6c-cpu-6fa8ca41/static.log:1-4`、`../b0_diagnostics/d3-r63b-run6c-cpu-6fa8ca41/pytest.log:1-27`、`../b0_diagnostics/d3-r63b-run6c-cpu-6fa8ca41/geometry/geometry-summary.json:1-94`、`../b0_diagnostics/d3-r63b-run6c-cpu-6fa8ca41/virtual/summary.json:1-86`。
- **`R6.3b Run 6c` Stage A L20X GPU 7 实卡中止与三方根因**：SWE 32/16 在物理 L20X GPU 7 推进至 **`2,410 / 2,435`** 时 `live_makespan_lower_bound_s = 2,461.88 s` 超过 `2,420.83 s` 护栏被 watchdog 中止（`reuse = 86.04%`，HBM `63.88%`，D2H `1,542,346` / H2D `1,128,946` / Host 驱逐 `413,388`，较 V8.8 多 `+1,592,000` token 重算 ≈ `+65.90 s` prefill；`0` 抢占/`0` 未来读取；`sched p95 = 325.5 µs`、`p99 = 7.37 ms`、`quote p99 = 110.2 µs`）；AgentX64 按止损规则跳过。`Carbon + Opus + Astra` 联合审计确认根因：① `schedule_batch.py:227` 在 H2D ACK 前移除了 `state.queued`，致使 `collect_restored_host` 丢失 `restored` 拥有者；② `note_completion` 将整段前缀计入 `context_pages` 把 `h_hbm` 压低至 `2.0–2.32 s`，而 `ch` 仍硬编码 `5.0 s` 未联动 `self.h_hbm`；③ `_reset_idle_ratio()` 未清零 `previous_forward`，`quote()` 使用墙钟 `perf_counter_ns()`，且 `replay_clean_joint_v91.py:329` 仍残留低于 vLLM `3.61 ms` 下界的 `< 1 ms` `cpu_p99` 门限。证据 `../b0_diagnostics/d3-r63b-run6c-gpu-2239b1c2/swe-abort-metrics.json:1-53`、`../b0_diagnostics/d3-r63b-run6c-gpu-2239b1c2/swe/verdicts.json:1-15`、`../b0_diagnostics/d3-r63b-run6c-gpu-2239b1c2/stage-a-report.txt:1-35`。
- **`v0.8 · R6.3c Run 7c`（2026-12-10）**：DCO 签署提交 `1c465ce` 保持 `499` 行专有实现（`149 + 350`）与 `v8.py` 锁定（`93dab54a56a658f744ab3c0e0e18a4a81969242b`），`392` 项 Ruff 及 `105` 项聚焦 CPU 测试全过（含两项 `R6.3c` 回归单测）。在修复 H2D `_load_programs` 恢复归属、外生增量 `context_pages` 通量、`_reset_idle_ratio` 清除 `previous_forward` 与 `thread_time_ns()` 报价计时的基础上，保留 `10.0 s` 固定边际 Host 置换视界 (`ch = -expm1(-rate * 10.0) * max(0, recompute - load)`；避免 `h_hbm` 低至 `5.77–9.10 s` 或在 drain 尾段拉高引发拒单波动)。单核绑定 `taskset -c 124` 全套 CPU 门禁通过：SWE 2,435 **`3,149.57 s`**（净胜 V8.8 `-14.60 s`, `bs=1.926`, `pos=626`, `rej=284`, `d2h=1,278,180`, `h2d=959,127`, `quote p99 = 16,384 ns`, `sched p95 = 142,935 ns`, `sched p99 = 4,380,002 ns`）；Gemma `quote p99 = 7,316 ns` / `sched p99 = 803,200 ns`；Qwen3.8 `quote p99 = 13,655 ns` / `sched p99 = 824,759 ns`。证据 `../b0_diagnostics/d3-r63c-run7c-cpu-71d57e88/candidate-commit.txt`、`../b0_diagnostics/d3-r63c-run7c-cpu-71d57e88/geometry/geometry-summary.json`、`../b0_diagnostics/d3-r63c-run7c-cpu-71d57e88/virtual/summary.json`。
- **`R6.3c Run 7c` Stage A L20X GPU 7 `SWE 32/16` 实机突破与 `AgentX` 跳过声明**：提交 `1c465ce` 在 L20X GPU 7 上跑完 `2,435/2,435` 闭环，实测 **`mk_s = 2,342.501 s`**——直接击败 `V8.8 (25fbab0)` Parity 基线（`2,396.83 / 2,421.97 s`）**`-54.33 s`**（`bs = 1.805`、`hits = 87.813%` [HBM `66.44%` / DRAM `21.37%`]、`H2D 1,731.26 GB / D2H 2,237.48 GB`、`pos = 777`、`0` 抢占/`0` 未来读取、`sched p95 = 311,744 ns`、`sched p99 = 7,053,950 ns`、`prometheus_counters = true`）。因 476 次外部 `nvidia-smi` 隔离采集中第 67 行单次超过 12 s 超时造成 `18.311 s` 未知盲区（其余 475 次均 `0` 竞争 PID），门禁脚本文件将 `gpu_isolation` 判为 `false` 并按规则跳过 `AgentX 64/32`。证据 `../b0_diagnostics/d3-r63c-run7c-gpu-2ac60605/stage-a-report.txt:1-37`、`../b0_diagnostics/d3-r63c-run7c-gpu-2ac60605/swe/verdicts.json:1-24`、`../b0_diagnostics/d3-r63c-run7c-gpu-2ac60605/swe/swe/attempt-01/metrics.json:1-132`、`../stage_a_v4/gpu_v9_20261209T213400Z_3469403/pair-01/swe/clean_joint/gpu-telemetry.jsonl:67-67`。
- **`R6.3c Run 7c` 补测 L20X GPU 7 `AgentX 64/32` 中止与调度 CPU 退化暴露**：提交 `1c465ce` 在 L20X GPU 7 上单独回放 `AgentX 64/32`（`--workload agentx64`），推进至 **`2,150 / 2,151`** 首步（`2,149` 完成）时 `live_makespan_lower_bound_s` 达 **`2,246.321 s`** 超过 `2,228.08 s` 护栏被 watchdog 中止（后续确认性 `SWE` 依规跳过）。其局部复用率已达 **`94.540%`**（紧贴 V8.8 `94.61%`）、`0` 抢占与 `0` 未来读取，但 **`sched_cpu_ns` 在 `123,301` 步上飙升至 `p95 = 3,377,443 ns`（`3.38 ms`）、`p99 = 15,384,775 ns`（`15.38 ms`、`max = 295.1 ms`），且 `native_quote_ns p95 / p99 = 13.78 / 404.28 µs`**（较 `SWE 32/16` 的 `311.7 µs / 7.05 ms` 显著恶化），暴露出 64 并发下热表/计划/准入扫描在主调度路径中引入了显著 CPU 开销。证据 `../b0_diagnostics/d3-r63c-run7c-agentx-gpu-e18fc19e/stage-a-report.txt:1-27`、`../b0_diagnostics/d3-r63c-run7c-agentx-gpu-e18fc19e/agentx-abort-metrics.json:1-94`。
- **`v0.9 · R6.3d Run 8h`（2026-12-10，Commit `a1ffb99`）**：针对 `1c465ce` 在高并发下暴露的**高批宽拖延悖论（Procrastination Paradox）**与大 Prompt 卡死重扫瓶颈，`Carbon + Opus + Astra` 收敛修订并在全量 CPU 门禁通过后落盘：① 经济增益由依赖 `longest` 区间差的 `batching_gain` 简化为一阶临界重叠加成 $G_{\text{first}}(r) = \min(D_r, d_{\text{first}})\, t_0$（$B=1$ 时精确退化等价、$B \ge 2$ 时严格正值）；② 对高比例 DRAM 命中（$\ge 50\%$ 且零 HBM 局部滞留）但遭遇短输出“负剪刀差”的成熟会话，在 Host 裕量充足（`host_free >= needed`）且等待满周期对齐宽限 $\max(4.0, b_{\text{dma}})$ 后授予严格上界为 $b_{\text{dma}} + \epsilon$ 的有界破冰信用；③ 跳过 `needed <= released_ready` 时的冗余 `quote()`、修复 `_commit()` 精确拒绝分支绕过 `no_admit` 的早退 Bug，并完善按 `prefix_revision` 键控的每请求 `index.matches` 缓存与去除 `limit` 逐 token 抖动失效的 `index.offers` 缓存。`a1ffb99` 严格通过 `500` 行上限（`149 + 351`）、`v8.py` 锁定、`392` Ruff、`175 passed` pytest、Gemma (`q99 = 6,764 ns / s99 = 810,806 ns`)、Qwen3.8 (`q99 = 12,016 ns / s99 = 795,399 ns`，同核复测通过) 与 SWE 2,435 闭环（**`3,073.128 s`**, 净胜 V8.8 **`-91.04 s`**, `q99 = 10,173 ns`, `s95 = 136,875 ns`, `s99 = 3.846 ms`, `rej = 26`, `pos = 698`, `0` 抢占/`0` 未来读取）；多负载虚拟对照中 `AgentX64` 提速 **`-65.17 s`**（`1,883.16 -> 1,817.99 s`）、排队总量降 **`84.2%`**。该提交已标注为本地 Stage A 里程碑标签 `clean-joint-stage-a-r63d`，并与论文/系统文档一并归档至分支 `local/clean-joint-artifacts-20261203`（`6ef663d`）。证据 `../b0_diagnostics/d3-r63d-run8h-cpu-e29a7c14/static.log`、`../b0_diagnostics/d3-r63d-run8h-cpu-e29a7c14/pytest.log`、`../b0_diagnostics/d3-r63d-run8h-cpu-e29a7c14/geometry-recheck/geometry-summary.json`、`../b0_diagnostics/d3-r63d-run8h-cpu-e29a7c14/virtual/summary.json`。
- **`v1.0 · Stage B Hybrid Unified`（2026-12-10，三方理论与系统架构终锁）**：基于并行工作树 `local/mori-hybrid-safe @ eb49937`（`v4.1`）与真实 L20X `attempt 01–07` 全链路复盘，`Carbon + Opus + Astra` 完成混合注意力统一方案收敛并升级第 5 节理论与架构：① 从纯观察者 `Model β` 演进为 **`HybridHiRadix` 权威查找 + `(node, group)` 分歧恢复 + 3-Zone 字节加权经济定价**；② 以不变量 A/B 解决 $\kappa = 1$ 孤立 Full 塌方；③ 以 `HybridKVAdmissionBudget` 单决策取代 L3/L2 双门互殴，并将分歧温热回归统一为 `mixed_restorable_tokens >= 0.5 * prompt_tokens`；④ 设计独立 H2D/D2H 双流全双工卸载与请求局部 Decode 让步。**未运行项声明**：截至 `v1.0` 发布，Stage B1（`gemma-3-12b-it Cell B`, `49,151` 槽）与 Stage B2（`Qwen3.8-27B`, `1,483` 槽）的 CleanJoint 混合版代码实现与真实 GPU 回放均**尚未执行**（前序实验基准引自 `local/mori-hybrid-safe` 实证记录）。

---

### 附录 F · Stage A (`R6.3d`) 关键设计权衡的通俗解读与实证复盘

为了让非大模型推理或缓存调度领域的读者也能直观理解 `R6.3d` 的三项关键取舍，本节用日常排队与账本类比说明我们在 Stage A（`AgentX 64/32` 与 `SWE 32/16`）收敛过程中遇到的真实反直觉现象及对比实证。

1. **为什么把拼车收益公式简化为“只看最快退场的那一位”（$G_{\text{first}} = \min(D_r, d_{\text{first}})\, t_0$），以及 DRAM 破冰宽限为何选 `max(4.0, b_dma)`？**
   - **高并发“拖延悖论”的生活类比**：想象一家超市只有一位收银员（GPU 计算核心每次发权重的时间 `t0` 固定），原本的设计思想是“如果队里有人本来就要结很久的账（`longest = 250` 步），而新客人只需 100 步、哪怕等前面最快结完的那个人（`first = 80` 步）之后再进场，总耗时 `80 + 100 = 180` 依然被最长客人 `250` 完全包住，那新人晚点进场似乎不延长总工期（旧公式算出 `batching_gain = 0`）”。这一直觉在只有 `1–2` 位客人（如 SWE 并发批宽 $B \approx 1.8$）时非常准确；但在 64 并发 AgentX 下（场内同时坐着 7–8 位客人，`longest` 几乎永远覆盖别人），结果就是新来的 99% DRAM 缓存命中请求即使只需挤掉一点冷显存就能秒上车，也会因为系统算出“增益 = 0”而被硬生生按在门外干等 **`80.2 s` 饥饿兜底超时**。
   - **一线简化修复**：只要当下场内还有人在跑，让新人现在进来与最快离开的那位客人**并行共享收银员权重发射的那一段时间** $\min(D_r, d_{\text{first}})$，就是实实在在赚到的物理时间 $G_{\text{first}}(r) = \min(D_r, d_{\text{first}})\, t_0$。当场内只有 1 位客人（$B=1$，即 $d_{\text{first}} = D_{\max}$）时，这个公式与旧式严格区间差**数学恒等**；当 $B \ge 2$ 时，它自然大于零从而粉碎零增益拖延，同时也不会像中间方案 `d_cover` 那样为了凑足缺页数一口气跳去锚定 `longest`、在 SWE 上误判可省时间而引起过度换出。
   - **DRAM 破冰等待阈值（`max(4.0, b_dma)` vs 纯内生 `0.5 * h_hbm`）**：对于已经在 DRAM 保住 `50%+` 历史上下文、但本轮只需生成极短回复（比如 13 个 token，导致常规并发增益 `~0.1 s` 低于搬运 H2D+D2H 开销 `b_dma ~ 0.12 s`）的熟客，若一直不放它就会白白等到 `80 s`。我们只需等它超过一段有界宽限期后再授信 `b_dma + eps` 让它破冰上车。对比发现：复用系统现有 4 秒价格周期边界的 `max(4.0, b_dma)` 与纯内生零常数版本 `max(0.5 * h_hbm, b_dma)` 在 SWE 闭环表现**完全一致**（同为 **`3,073.13 s`**），而 `max(4.0, b_dma)` 在 AgentX64 虚拟对照中更稳健（比 `0.5 * h_hbm` 少 `1.51 s` 总时长并节省 `12.8 GB` D2H），因此工程定稿采用 `max(4.0, b_dma)` 并在论文中诚实记录这一简洁性对比。

2. **为什么“头队被拒后放行后排小请求插队（`plan_backoff`）”反而变慢——队列级 `no_admit` 的优先级反转反例**
   - **直观疑问**：假设排在队列第 1 位的请求 `A` 在最终精确物理检查 `_commit()` 时因代价过高（`exact_loss >= gain`）被拒单，如果像现在这样直接在整个调度队列层面打上最长 `4 s` 静默标记 `no_admit`，排在 `A` 身后的第 2 个较小候选 `B`（原本可能花少量显存就能赚回收益）不就跟着白等了吗？
   - **实证反例（`SWE 2,435` 同核对照，见 [test_clean_joint_v8_engine.py](file:///data/zx/agent-kvc/.worktrees/clean-joint-v9-delta-j/tests/agentcache/mori/test_clean_joint_v8_engine.py) 验证背景与 `R6.3d` 对照）**：我们实测了 Astra 提出的“仅对 `A` 记 `plan_backoff` 静默 4 秒、下拍放行 `B` 竞争”方案。结果出乎意料但物理上完全自洽：**放行插队的 `B` 吃掉了场内仅剩的边缘显存与可回收低价页，直接把原本只差一点就能通过的头队 `A` 挤得更久（典型头队优先级反转），并且 `A` 在未进场期间不断拉高队列重新报价次数。** 实测 SWE 闭环总时长反而从 **`3,073.13 s`** 恶化 `+30.9 s` 至 **`3,104.03 s`**，同时报价尾延迟 `quote_ns p99` 从 `10,173 ns` 翻倍飙升至 `24,196 ns`（超过 `< 20,000 ns` CPU 门禁红线）。因此保留简单统一的队列级 `no_admit` 是经过反例验证的正确架构选择。

3. **为什么 `AgentX64` 虚拟 `sched_cpu_ns p99` 停在 `9.55 ms`——决策算法极快与底层引擎“逐页打卡税”分离**
   - `R6.3d` 加入按 `prefix_revision` 键控的多请求 `index.matches` 缓存与去 `limit` 抖动的 `index.offers` 缓存后，经济报价本身耗时在虚拟 `AgentX64` 上已经降至 **`quote_ns p99 = 1 ns`**，调度 `p95` 从实卡 `3.38 ms` 狂降至 **`0.194 ms`（提速 `17×`）**。
   - 对少数仍高达 `9.55 ms` 的 `p99` 尾步执行 `cProfile` 采样后发现：**`CleanJoint` 经济器本身花费不到 `1 ms`，真正吃掉 `4–6 ms` 的是底层 `vLLM / Mori` 在准入一个 `100K` token（`6,250` 个前缀块）超大请求时，必须在 Python 循环里对每一个命中页逐个执行 `allocate_slots` → `block_pool.touch()` → `hiradix.on_block_pinned()`（单次准入累计 `86,660` 次调用）**。这种 O(前缀页数) 的“逐页打卡税”属于物理池基础设施层开销，与经济决策复杂度正交，因此论文先冻结 Stage A 经济内核并在后续工程演进中单独对 `touch / on_block_pinned` 实施批量化改造。

- **`v1.1 · Stage B v3.0 Clean-Slate Architecture Pivot`（2026-12-10）**：记录 Stage B 首轮探索工作树（基于 `mori-hybrid-safe @ eb49937`）的两次 L20X Gemma-3 Cell B 实测取证——Attempt 01（`61eb36b`，`910/1,402`，`HBM = 4.47% / Ext = 69.76%`，纯 Decode 因 `_lookup_cache` 每步失效率 `100%` 致 SM 仅 `23–34%`、`TPOT P50 = 89.43 ms`）与 Attempt 02（`9bb6a21`，`1,030/1,402` 止损，`Total = 85.5%` 但受无限 DRAM Warm Breakout 诱发全量 HBM↔DRAM 乒乓，`HBM hit = 3.5% / Ext = 82.0%`、`Running = 9–10`、推算完赛仍 `~4,650 s`）。据此确立脱离并行 `eb49937` 栈、**从 Stage A 冻结基座 `a1ffb99` 完全独立重写 `local/clean-joint-stage-b-v2`** 的架构路线（详细设计见系统文档 [clean_joint_system_design_v1_0.md](file:///data/zx/agent-kvc/results/clean-joint-20261203/system_design/clean_joint_system_design_v1_0.md) 第 8 节）：以 **SGLang 风格路径压缩统一基数树（`CompressedHybridNode`）** 将 118K 长序列查表/更新从 $7,364$ 节点压至 $O(\text{forks})$、复用统一 `ScheduleBatch` 与按字节封顶双工/票据化 D2H，并以 **3 守卫防乒乓破冰（$S_{\text{WS}} \ge 0$ 不破 `hot` + 单步单发 Single-Flight + 有界授信）** 叠加 $\tau_{\text{hold}} \le 0.5 H_{\text{HBM}}$、$G = \min(D_r, d_{\text{first}})t_0 / B$ 完成闭环收拢。截至本条记录写入，`v1.1` 新分支代码与 CPU/GPU 实测均**尚未运行**。

- **`v2.2 · Stage B 独立底座双模型 L20X 实测、MORI 11 对照与 Dense/Hybrid 统一性审计`（2026-12-11）**：记录独立工作树 `local/clean-joint-stage-b-v2` 从 `v2.0 (ef0cdec)` $\to$ `v2.1a (7b960e1)` $\to$ `v2.1c (eae9b05)` $\to$ `v2.1d (72fc311)` $\to$ `v2.2 (90889ba)` 的完整 L20X 验证证据与跨栈对比：① **Gemma-3 12B IT Cell B**：Probe `07/08`（`398` 块恢复、`1,248` 外部命中、`32/32` token 确定性一致）全过；`v2.1c Att05` 以 **`2,939.05 s`**（均值 JCT `1,162.92 s`、`82.96%` 总命中、`91.19%` SM、`1` 次抢占）净胜 Vanilla（`3,038.60 s`）、PT（`3,114.32 s`）与 `MORI 11`（`3,005.33 s` / JCT `1,191.85 s`）；`v2.2 Att06`（`90889ba`，截至 `1,187/1,402` 在途采样）因 `50%` 热上限、`allow_hot` 击穿与全槽扫描出现严重回退（HBM `16.48%`、Ext `62.90%`、`3,346,774` H2D、SM 均值 `33.61%`、在途 `5,622.7 s`）。② **Qwen3.8-27B AgentX 64×32**：Probe `01/02`（`12,544` 共享边界、`19` H2D 块/分支、`16/16` token 一致）全过；`v2.2 Att02` 以 **`6,103.79 s`**（`83.85%` 总命中、`0` 抢占、Max TTFT `598.53 s`）胜 Vanilla/PT/`MORI 04/05/08`，但以 `+788.97 s` 负于同期 `MORI 11 (e13f421)`（`5,314.82 s`、`70.72%` HBM 命中、`89.09%` 总命中、`33,751` H2D、Max TTFT `2,647.26 s`）。新增第 7 节完成面向审稿人的统一性审计（定位 Hybrid 底层回退盲目 FIFO/LRU、缺少孤儿级联清理与 Mamba 检查点轮转/补写，以及 `v2.2` 调度补丁导致 Gemma-3 回退的双重根因）。证据文件：
  - Gemma-3：[GEMMA3_CELLB_V2_ATTEMPT01_REPORT.md](file:///data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/GEMMA3_CELLB_V2_ATTEMPT01_REPORT.md)、[GEMMA3_CELLB_V2_ATTEMPT03_REPORT.md](file:///data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/GEMMA3_CELLB_V2_ATTEMPT03_REPORT.md)、[GEMMA3_CELLB_V2_ATTEMPT05_REPORT.md](file:///data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/GEMMA3_CELLB_V2_ATTEMPT05_REPORT.md)、[probe-v2-gemma3-08.probe-gate.log](file:///data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-gemma3-08.probe-gate.log)、`gemma3-40x20-cellB-v2-clean_joint-06/{events.jsonl,metrics.jsonl,physical.tsv,engine.log}`（注：`Att06` 尚在 `task-5650` 运行收尾中，以上明确标注为 `1,187/1,402` 在途观测与终态区别）；
  - Qwen3.8：[QWEN38_64X32_V2_ATTEMPT01_REPORT.md](file:///data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/QWEN38_64X32_V2_ATTEMPT01_REPORT.md)、[QWEN38_64X32_V2_ATTEMPT02_REPORT.md](file:///data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/QWEN38_64X32_V2_ATTEMPT02_REPORT.md)、[probe-v2-qwen38-02.gates.log](file:///data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-02.gates.log)；
  - MORI 11 横向证据：[codex_attempt11_cellB_report.md](file:///data/zx/agent-kvc/results/mori-hybrid-safe-20261207/codex_attempt11_cellB_report.md)、[codex_attempt11_qwen_report.md](file:///data/zx/agent-kvc/results/mori-hybrid-safe-20261207/codex_attempt11_qwen_report.md)。
- **`v2.3.0–v2.3.8 · Stage B Phase 1 树权威缓存管理与独占式 Host 淘汰收敛`（2026-12-12）**：在独立工作树 `local/clean-joint-stage-b-v2` 上保持调度主干与 `v8.py` / `v9.py`（`150 + 350 = 500` 行）零修改，自 `623e581 (v2.3)` 演进至 `58f3a32 (v2.3.5)`、`85026fe (v2.3.6)`、`21e2608 (v2.3.7)` 与定稿 `f6a3949 (v2.3.8)`：① `HybridTierIndex` + `closure()` + 多组 SWA 尾批处理 + `quote_only=True` 使 `3,500` 块 HBM/Host 规划降至 `6.009 ms` / `5.430 ms`、`quote` 降至 `1.858 ms`、10 等待者 Decode 步长降至 `<= 6.714 ms`；`v2.3.5 Att12` 在 **Gemma-3 Cell B** 上创出 **`2,814.46 s`**（`90.01%` 总命中、Mean JCT `1,090.47 s`），全面击败 `Att05 (2,939.05 s)`、`MORI 11 (3,005.33 s)`、`Vanilla (3,038.60 s)` 与 `PT (3,114.32 s)`；② 修复 `forget_program(..., drop_unowned=False)`、Host 独占式 `P1(Host-only<HBM-backed) < P2 < P3a(pinned MRU) < P3b(unpinned hottest-first) < P4(Host-only)` 5 级序、主动写回 `max_priority=3` 守卫及 Mamba `retry_backups` 去重后，**Qwen3.8 AgentX 64/32** 先过 `Probe 06 (5/5)`，再于 `v2.3.8 Att05 (f6a3949)` 取得 **`5,351.12 s`**（`-39.97%` vs `Att03`, `-12.33%` vs `Att02`）、**`90.02%`** 全场最高总命中率与 **`2,041.16 s`** 全场最低平均 JCT。证据路径：[GEMMA3_CELLB_V2_ATTEMPT12_REPORT.md](file:///data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/GEMMA3_CELLB_V2_ATTEMPT12_REPORT.md)、[QWEN38_64X32_V2_ATTEMPT03_REPORT.md](file:///data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/QWEN38_64X32_V2_ATTEMPT03_REPORT.md)、[QWEN38_64X32_V2_ATTEMPT04_REPORT.md](file:///data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/QWEN38_64X32_V2_ATTEMPT04_REPORT.md)、[QWEN38_64X32_V2_ATTEMPT05_REPORT.md](file:///data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/QWEN38_64X32_V2_ATTEMPT05_REPORT.md)、`results/clean-joint-stage-b-v2.3.8/pytest-{stage-b,full-summary}.txt`。
- **`v2.4 · Stage B Phase 2 联合调度迭代收敛与最优轮次 `v2.13` 归档`（2026-12-13）**：保持 `v8.py` / `v9.py` 与 Phase 1 树权威独占底座零退让，完成 `v2.4 (cd86298)` $\to$ `v2.13 (5589521)` 共 10 轮联合调度方法迭代与双模型 L20X 全量实测。选出 **`v2.13 (5589521)`** 作为当前全局最优轮次并更新正文第 7–8 节：全 CPU 套件 **`2,435 passed, 45 skipped, 32 deselected` (`435.00 s`)**、`test_clean_joint_stage_b_v2.py` **`122 passed` (`76.55 s`)**；Gemma-3 Cell B `Att24` 以 **`2,661.81 s`** / `90.54%` Replay SM / `64.55%` HBM / `3` 抢占过 `11/11` 完整性与 `3/4` 门槛；Qwen3.8 64/32 `Att16` 以 **`5,170.45 s`** / `96.36%` Replay SM / `90.84%` Total Hit / `0` 抢占 / `2,038.37 s` JCT 过 `13/13` 完整性与 `3/4` 门槛；合计 **`6/8`** 全面领跑，已同步推送至 `origin/clean-joint/stage-b-v2`。证据：[v213_dual_codex_summary.md](file:///data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/v213_dual_codex_summary.md)、[GEMMA3_CELLB_V2_ATTEMPT24_REPORT.md](file:///data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/GEMMA3_CELLB_V2_ATTEMPT24_REPORT.md)、[QWEN38_64X32_V2_ATTEMPT16_REPORT.md](file:///data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/QWEN38_64X32_V2_ATTEMPT16_REPORT.md)、[pytest-full-summary.txt](file:///data/zx/agent-kvc/results/clean-joint-stage-b-v2.13/pytest-full-summary.txt)。

---

## 附录 G：Stage B 方法迭代完整演进史与消融账本（`v2.0–v2.13`）

本附录按时间与版本演进完整保存 Stage B 从早期原型到 Phase 1（树权威独占底座）再到 Phase 2（`v2.4–v2.13` 联合调度）的全部非最优轮次方法、对照实验指标、失败复盘与已否决路线，确保正文聚焦最优方案 `v2.13` 的同时，审稿人可对每一次假设验证做全面追溯。

### G.1 Phase 0 与 Phase 1 演进回顾（`v2.0–v2.3.8`，旧第 7–8 节迁移归档）

1. **Phase 0（`v2.0–v2.2`）—— 盲目物理链表退化与混改教训**：
   - 在 `v2.0 (ef0cdec)` $\to$ `v2.1a (7b960e1)` $\to$ `v2.1c (eae9b05)` 上，我们在宽松容量模型 `Gemma-3 Cell B (49,151 槽)` 将耗时压至 `2,939.05 s`（`82.96%` 总命中，`91.19%` SM）；但在紧窄容量 `Qwen3.8 (1,483 槽)` 上，`v2.2 (90889ba)` 虽然用局部调度限制冷并发将耗时从失效/抢卡态 `9,566.39 s` 压至 `6,103.79 s`，却使 HBM 命中仅 **`26.81%`**（落后 `MORI 11` `70.72%` 达 `788.97 s`），并且其引入的 `50%` 热上限、击穿机制与全槽扫描在 `Gemma-3 Att06` 反手制造了 `3,346,774+` 次 H2D 倒腾与 SM 跌至 `33.61%`（在途 `> 5,622.7 s`）。
   - **架构审计结论**：物理池仅在原生 FIFO/LRU 链表加布尔过滤器，导致三类物理破坏——“1 块穿孔引发 74K 上下文整体作废 + 僵尸后缀占坑”、“散弹咬碎多家热会话”以及“Mamba 快照缺 Last-2 轮转与补写”。由此确立**先锁调度、仅补齐树权威混合缓存**的隔离研究路线。
2. **Phase 1（`v2.3.0–v2.3.8`）—— 树权威独占底座与双模型 90% 命中**：
   - **工程去堵点（`v2.3.4–v2.3.5`）**：加入渐进式 `frontier_expand_epoch`、`valuation_revision`、SWA 同深度多组尾批合并 `_batch_backed_tail` 与零分配 `quote_only=True` 报价，使 `3,500` 块 HBM 淘汰规划从 **`338 ms -> 6.009 ms`**（纯报价 `1.858 ms`），10 等待者混合 Decode 步长从 **`965 ms -> 5.85–6.70 ms`**，`Gemma Att12 (58f3a32)` 在不改调度下跑出 **`2,814.46 s`（`90.01%` 总命中）**。
   - **独占律相变验证（`v2.3.6–v2.3.8`）**：对比 `v2.3.6 Att03`（包含式错误导致 Host 被 HBM 副本锁死 68%，总命中 **`66.33%`**、`8,914.35 s`）与 `v2.3.8 Att05`（严格独占 `P1(Host-only<HBM-backed) < P2 < P3a(pinned MRU) < P3b(unpinned hottest-first) < P4(Host-only)` + `max_priority=3` + `drop_unowned=False` + 去重 `retry_backups`），后者将 `Qwen3.8` 总命中狂涨 `+23.69 pp` 至 **`90.02%`**（`5,351.12 s`），同时点明“按 `max_tokens` 全序列预留”造成 `Waiting = 11.70 vs 0.44`，成为 Phase 2 的直接起点。

### G.2 Phase 2（`v2.4–v2.13`）全量方法演进与双模型实证账本

| 版本 | Commit | 核心方法与机制改动 | Gemma-3 Cell B (`Att` / `MK` / `SM` / `HBM` / `Ext` / `Pre` / `门槛`) | Qwen3.8 64/32 (`Att` / `MK` / `JCT` / `HBM` / `TotHit` / `SM` / `Pre` / `门槛`) | 核心结论与问题定位 |
|---|---|---|---|---|---|
| `v2.3.8` *(基线)* | `f6a3949` | Phase 1 树权威独占缓存定稿（零调度改动） | `Att13`: `2,882.66 s` / `82.70%` / `65.16%` / `24.16%` / `6` (`1/4`) | `Att05`: `5,351.12 s` / `2,041.16 s` / `74.04%` / `90.02%` / `95.28%` / `0` (`2/4`) | 全序列保守预留限制 Qwen 并发破冰 |
| **`v2.4`** | `cd86298` | 9 箱对数 `EmpiricalHazard` (`decay=0.90`)；两级 `hard_acting_hot_slots`；`Q90` 最近 128 完成输出预留；4 层 `_hybrid_waiting_key`；`age / n_act` 等待信用；`_host_writeback_plan` | `Att14`: `2,912.07 s` / `81.53%` / `41.28%` / `48.20%` / `7` (**`0/4`**) | `Att06`: `5,648.65 s` / `2,240.32 s` / `—` / **`90.95%`** / `86.33%` / `0` (**`1/4`**) | 对数风箱 + `Q90` 将 Qwen 命中推至 `90.95%`；但 `n_act` 分母稀释信用 + 队步失效拖低 SM |
| **`v2.5`** | `fb3b998` | 引入 SWA 瞬态保活 `transient_swa` 与 `skipped_hbm < 2`；去除信用 `dma` 封顶改用无上界 `age/running_n`；Tier-3 首试 `2*h_hbm` FIFO 老化；`_batch_unbacked_zero_tail` | `Att15`: `2,842.31 s` / `84.76%` / `63.78%` / `—` / `2` (`18.785 s` 守卫隙, **`1/4`**) | `Att07`: `7,861.46 s` / `3,263.24 s` / `—` / `74.03%` / `96.63%` / `4` (**外来PID FAIL**, **`0/4`**) | 无封顶信用使冷启请求强行拆毁活跃 `P4` Mamba 检查点，引发灾难性重算 |
| **`v2.6`** | `85b951b` | 恢复 `max_priority=4` 护栏；恢复 `min(dma, age/running_n)` 有界信用；精确 `(demand, credit)` 剪枝与 `min_deficit - 1`；`_host_p3_fail_state`；Tier-3 `min(swap_wait, 0.5*h_as)` | `Att16`: `2,840.08 s` / `83.19%` / **`66.25%`** / `—` / `3` (**`1/4`**) | `Att08`: **`5,077.84 s` Host 分配断言崩溃**（前 `86.82%` / `82.91%`, **CRASH `0/4`**) | 有界封顶稳住 Gemma HBM；写回与分配边界未先 `plan` 致 Host 分配断言崩溃 |
| **`v2.7`** | `31de082` | 修复 Host 先 `plan_eviction` 再 `begin_writeback` 与释放回滚；`_swa_leases` 批量化；分母改 `n_prog`；Tier-3 改 `0.25*h_as`；`wake_at >= 2.0 s` | `Att17`: `2,851.87 s` / `86.05%` / `65.76%` / `23.10%` / **`0`** (**`2/4`**) | `Att09`: `6,343.38 s` / `2,590.93 s` / `63.79%` / `82.83%` / **`97.35%`** / `0` (**`1/4`**) | 崩溃清零、Gemma 降为 `0` 抢占；`0.25*h_as` 老化 + `n_prog` 仍放任 `turn-0` 踩坏多轮缓存 |
| **`v2.8`** | `ddce432` | 移除 Tier-3 老化与 `n_prog`；`wake_at=1.0 s`；`_batch_unbacked_live_tail`；**从 `hard_acting_hot` 移除 Host-backed `P3`** | `Att18`: `2,850.90 s` / `83.70%` / **`32.40%`** / `57.18%` / `4` (**`0/4`**) | `Att10`: **`5,176.10 s`** / **`1,992.79 s`** / `70.81%` / **`91.26%`** / `94.08%` / `0` (**`3/4`**) | Qwen 首次冲至 `5,176 s` (`3/4`)；Gemma 暴露突发期移除 Host-backed 保护即致 H2D `3.34M` 雪崩 |
| **`v2.9`** | `11558df` | 恢复突发期 Host-backed `P3` 硬保护；**误引入 `drain_ready`（报价拒单 arm `DrainWitness`）**；重新引入 `swap_wait_s` 老化；`_swa_publish_entries` | `Att19`: **`33.02 s` `IndexError` 崩溃** (**CRASH `0/4`**) | `Att11`: `5,823.69 s` / `2,271.45 s` / `—` / `88.90%` / `92.10%` / `—` (**`0/4`**) | 否决 `drain_ready`（锁死并发与强杀 `P4`）；定位 SWA 发布前未先 `insert()` 获取路径的缺陷 |
| **`v2.10`** | `6ae1f6a` | 废除 `drain_ready` 与 Tier-3 老化；修复 `_swa_publish_entries`（先插树再发布 + `span_arrays`）；新增 `cold_quote_rejects >= 2` 早停 | `Att21`: **`2,732.65 s`** / `88.76%` / `64.47%` / `25.01%` / `1` (**`3/4`**) | `Att13`: `5,213.15 s` / **`1,987.81 s`** / `76.31%` / `91.24%` / `93.09%` (`In-flt 98.66%`) / `0` (**`2/4`**) | **`5/8` 双模型击败 MORI 11**；Gemma 仍存在调度 CPU 空档，Qwen `rejects>=2` 堵死短冷启 |
| **`v2.11`** | `ba57a87` | 合入 **4 项无损 Gemma CPU 加速**；backed `P3 wake_at=1.0 s`；`cold_quote_rejects >= 3`；**加回 Tier-3 `60 s` 老化** | `Att22`: **`2,707.63 s`** / `89.36%` (`In-flt 93.59%`) / **`65.92%`** / `23.79%` / `2` (**`3/4`**) | `Att14`: `5,362.14 s` / `2,089.43 s` / `76.21%` / **`91.38%`** / **`95.44%`** / `0` (**`2/4`**) | 4 项 CPU 优化拉高 Gemma 前三阶段 SM 至 `92.5–94.5%`；`60 s` 老化致 Qwen 步数暴增至 `147,167` |
| **`v2.12`** | `aff1311` | Tier-3 老化提至 `120 s`；新增 **`3/4` 几何需求递减冷回填（上限 `6`）**；`wake_at` 退至 `2.0 s` | `Att23`: **`2,699.39 s`** / `89.58%` / `64.19%` / `25.29%` / `1` (**`3/4`**) | `Att15`: *(12/13 释放竞态未评分)* `5,647.89 s` / `2,186.28 s` / `76.95%` / `89.91%` / `93.71%` / `0` (**`0/4`**) | `120 s` 老化仍导致 Qwen `+26` 次 `turn>0` 冷 miss；`wake_at=2.0` 略降 Gemma 活跃推进节奏 |
| **`v2.13` *(最优)*** | **`5589521`** | **彻底取消全部 Tier-3 老化**；**保留 `3/4` 几何冷回填（上限 `6`）+ 单调剪枝**；**恢复 backed `P3 wake_at=1.0 s`**；全套 `v2.11` CPU 优化 | **`Att24`**: **`2,661.81 s`** / **`90.54%`** / **`64.55%`** / `25.07%` / `3` (**`3/4`**, `11/11`) | **`Att16`**: **`5,170.45 s`** / `2,038.37 s` / **`75.23%`** / **`90.84%`** / **`96.36%`** / **`0`** (**`3/4`**, `13/13`) | **双模型同刷 `3/4` (`6/8`) 最优；归一化 `1.8585`** |

*(注：`v2.1–v2.13` 全部总结对比文档归档于 `stage_b_hybrid/v2{4..13}_dual_codex_summary.md`；每版完整 CPU 回归测试结果归档于 `results/clean-joint-stage-b-v2.{4..13}/pytest-full-summary.txt`。)*

### G.3 关键专项消融与已否决路线实证记录

1. **Tier-3 `turn-0` FIFO 老化插队——跨 4 轮版本的决定性否定消融**：
   直观上，为避免新进入的第 0 轮冷对话长期排队饥饿，给等待超时的 `turn-0` 请求加权重以插入高轮次温命中请求之前（FIFO 老化）看似合理；但实证在四个不同老化阈值（`0.25*h_as`、`60 s`、`120 s` 与 `0 / 无老化`）上反复给出了相反证据：

   | 对照组 | Tier-3 老化阈值 | Qwen Makespan (s) | Qwen 引擎总步数 | Qwen `turn > 0` 冷 Miss 数 | Gemma Makespan (s) |
   |---|---|---:|---:|---:|---:|
   | `v2.7 Att09` vs `v2.8 Att10` | `0.25 * h_as` $\to$ `关闭` | `6,343.38` $\to$ **`5,176.10`** (`-1,167.28 s`) | `117,900` $\to$ `126,898` | `369` $\to$ **`192`** | `2,851.87` $\to$ `2,850.90` |
   | `v2.11 Att14` / `v2.12 Att15` vs **`v2.13 Att16`** | `60 s` / `120 s` $\to$ **`关闭`** | `5,362.14` / `5,647.89` $\to$ **`5,170.45`** | `147,167` / `142,603` $\to$ **`129,730`** | `188` / `221` $\to$ `202` | `2,707.63` / `2,699.39` $\to$ **`2,661.81`** |

   物理原因清晰明确：每当老化的 `turn-0` 长提示词冷启动强行插队进窄容量 HBM（`1,483` 槽），它会一次性吃掉相当于数个活跃程序尾巴的宝贵槽位，立刻把已在台面热跑的多轮 Agent 撞成后续 `turn > 0` 冷重算或延长 Decode 拉锯步数；相反，彻底取消 Tier-3 FIFO 老化并用精确 `3/4` 几何短冷回填（`v2.13`）后，系统反而让出更高密度吞吐，把两模型 Makespan 同时推至历史最低。

2. **其余三项已正式否决路线与理论反例**：
   - **✘ 在报价拒单时触发 `DrainWitness`（`v2.9`）**：原试图在候选人多次报价被拒后强制启动“排空等待”让大请求破冰，但直接把平均并发与并行批宽锁死并连环踩碎活跃 `P4`，造成 `Qwen Att11` 倒退 `+647 s`（`5,823.69 s`）并永久移除；
   - **✘ 突发期移除 Host-backed `P3` 硬保护（`v2.8`）**：在 `Qwen` 极限窄卡上看似可略降 JCT，但在存在短工具爆发回环的 `Gemma-3` 上立刻把 `50%` 以上正在短暂思考的程序踢至 Host，引发 `3,339,528` 块 H2D 疯狂换页，直接把 HBM 命中从 `65%` 级腰斩到 `32.40%`；
   - **✘ “斜率凸性报价剪枝” `credit * d0 <= c0 * demand`**：经团队理论审计构建 `30`-block Mamba 检查点阶跃闭合反例证实——当某冷请求 `demand = d0` 时恰好差 1 块触发整条 `30` 块 Mamba 阶跃惩罚导致高损被拒，而另一个稍大（或同簇边界对齐恰好绕过额外全分支拆除）的请求在凸性线性外推下会被误判定为“必被拒”而遭错误跳过；因此坚持使用精确单调剪枝 `(demand >= d0 and credit <= c0 and e0 <= excluded)`。

3. **`v2.11` 保留于 `v2.13` 的四项无损 CPU 调度路径优化细节**：
   为压平 `Gemma-3` 在 `40` 个程序、单序列超十万 token 下每步调度树巡检引起的 GPU 空档气泡（在 `Att21` 中 `KV < 70%` 伴随等待排队与 0%-SM 采样依然偏高），`v2.11` 合入并在 `v2.13` 完整沿用了四项语义严格等价的纯 CPU 热路径优化：① 在 `HybridTierIndex` 引入连贯同价页批节点 `_HybridSimpleRun`，以懒展开替代每步展开 `.bundles`；② 推出批量哈希清理 `discard_detached_hashes_batch`；③ 将 `classify` 逻辑内联至 `pin_changed_batch` 并给 `publish_swa` 加上基于前缀指针的 $O(1)$ 早退守卫；④ 删去 `_allocate_hybrid_restore` 内重复构建的 `_valid_mixed_tables`。该组优化让 Gemma-3 前三阶段活跃期 SM 利用率抬升至 `92.5%–94.5%`，且保持对所有因果决策、驱逐序与数值输出比特级不变。
