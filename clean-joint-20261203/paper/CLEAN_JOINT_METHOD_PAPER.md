# 面向多轮闭环智能体推理的联合请求调度与两级异构 KV/状态缓存管理：方法论与设计文档

> **文档性质（Living Paper Draft）**：本文为独立、自包含的方法论与系统设计稿（版本 **`v0.5 — R6.1 Tri-Party Converged`**，2026-12-09；配套完整版本化系统设计与架构审计文档见 [clean_joint_system_design_v1_0.md](file:///data/zx/agent-kvc/results/clean-joint-20261203/system_design/clean_joint_system_design_v1_0.md)），刻意按**顶会论文体例**撰写，使非大模型推理领域的系统研究者也能从第一性原理读懂核心问题、数学模型、算法机制与设计权衡。正文第 1–6 节聚焦动机、形式化、算法直觉、算例剖析与实证演进；所有在线估计公式、$O(K)$ 桶级数据结构、`vLLM 0.31.0` 底层接缝与可审计实验台账均收入**附录 A–E**。本文随代码实证持续同步修订并在附录 E 追加修订记录。

---

> **最新里程碑与架构审视 `v2.2`（2026-12-11，Stage B 独立实现双模型实卡对齐 & Dense/Hybrid 统一性复盘）**。自冻结的 `Stage A (R6.3d @ a1ffb99)` 出发，我们彻底脱离外部 `MORI` 混合栈、在独立分支 `local/clean-joint-stage-b-v2` 实现了路径压缩 `HybridRadix` 底座，并完成了两类代表性混合注意力模型的真实 NVIDIA L20X 回放与 `MORI 11 (v5.2.1)` 横向对照：**① `Gemma-3 12B IT (SWA+Full)`**：`v2.1c (eae9b05)` 以 **`2,939.05 s`**（均值 JCT `1,162.92 s`，总命中 `82.96%`）击败 Vanilla (`3,038.60 s`)、PT (`3,114.32 s`) 与 `MORI 11 (3,005.33 s / JCT 1,191.85 s)`；但 `v2.2 (90889ba)` 叠入的多项工作集调度补丁使 Gemma-3 在途回放严重回退（`5,622.7 s` 时仅 `1,187/1,402`，HBM 命中跌至 `16.48%`、GPU SM 均值跌至 `33.61%`）。**② `Qwen3.8-27B (GDN/Mamba+Full)`**：`v2.2 (90889ba)` 将耗时从 `9,566.39 s` 大幅压降至 **`6,103.79 s`**（总命中 `83.85%`，`0` 抢占，大幅击败 Vanilla `12,535.68 s` 与 PT `6,845.13 s`），但仍落后同期 `MORI 11`（`5,314.82 s`，HBM 命中 **`70.72%`** vs 我们 `26.81%`）。**核心审视结论**：架构审计揭示 Stage B 混合缓存底层在实现演进中**意外回退为基于原生物理队列的盲目 FIFO/LRU 逐出（仅加布尔掩码）**，既打破了 Stage A“统一代价序、已备份优先、叶到根闭合回收”的设计原则，又在缺失孤儿级联清理与 Mamba 检查点轮转的情况下与局部调度补丁相互耦合，掩盖了因果归因。因此本文第 7 节系统梳理两阶段统一视角、暂停继续魔改调度、先行补齐 Hybrid 缓存管理底座。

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

## 7. 面向审稿人的两阶段全景梳理：Stage A 与 Stage B 统一性审计、实证复盘与隔离演进（`v2.2`）

本节专为**熟悉标准大模型推理（PagedAttention、前缀缓存、连续批处理与 CPU Offloading），但并不了解我们内部分支演进历史**的系统审稿人与工程评审撰写：从“**理想的一体化设计应该长什么样** $\to$ **当前 Stage B 实测走出了什么结果** $\to$ **到底哪里偏离了统一原则、为什么调度补丁与缺失的缓存治理会发生恶性耦合**”三个层次完整摊开。

### 7.1 一图看懂 CleanJoint 两阶段设计：什么应当统一，什么因模型物理特性而异？

在标准的多轮智能体工作负载下，一个长对话每经历一轮 `Thinking (GPU Prefill+Decode) -> Acting (外部工具等待)`，它的前缀都会带着极少改动回到推理引擎。因此，无论是标准 **Dense 全注意力模型**（Stage A，如 Llama/Qwen-Dense）还是新兴 **Hybrid 混合注意力模型**（Stage B，如 Gemma-3 的 SWA+Full、Qwen3.8 的 Mamba/GDN+Full），其核心控制哲学应当完全一致：

1. **统一的上层联合决策（Scheduling & Admission）**：
   - 把两级存储抽象为清晰的职责边界：**HBM 是工作集（Working Set）**，决定当下谁能高吞吐留在卡上跑；**HBM + DRAM 是活跃集（Active Set）**，决定多轮等待期间前缀是否被保住而不掉下“秒级重算悬崖”。
   - 每次从等待队列接纳候选请求、或从 HBM/DRAM 逐出旧页时，用**同构的“GPU-秒”净盈余方程** $\Delta J = G_{\text{batch}} - \Delta L_{\text{cache}}$ 做单一联合裁决：接纳新请求省下的权重加载与排队机会成本，必须严格高于把原有占用块降级（HBM $\to$ DRAM，毫秒级 DMA 费）或丢弃（$\to$ Cold，秒级重算期望）带来的期望损失。
2. **统一的中层权威淘汰（Cache Eviction Ordering）**：
   - 物理显存池不能靠传统的全局盲目 FIFO/LRU 随便“咬掉几块”。树索引必须作为物理块的**唯一淘汰序权威**：
     - **先回收零成本垃圾/已释放后缀**；
     - **HBM 淘汰时，优先释放已在 DRAM 留有副本且短期最不可能回归的完整分支后缀（叶到根）**，绝不优先去拆尚未备份的孤本前缀；
     - **DRAM 淘汰时，优先淘汰 HBM 仍有副本的冗余备份或最冷整枝**，绝不出现“咬掉树根第 0 块、留着后面 99 块不可用僵尸占坑”的反常现象。
3. **唯一因模型物理而异的底层机制（Model-Specific Prefix Continuity）**：
   - **Dense（Stage A）**：任意切掉尾部几个块，前面所有块依然天然连续可用；前缀有效长度即连续块的深度。
   - **SWA + Full（Stage B1，如 Gemma-3）**：全注意力层要求全前缀连续，但局部滑窗层（Window `W`）只依赖末尾最后 `W` 个块；历史上滑出窗口的旧 SWA 块是“无用废品”，无需写回 DRAM；一旦切在某个中间前缀节点，必须保住该节点前完整的 `W` 块窗口才可恢复推理。
   - **Mamba/GDN + Full（Stage B2，如 Qwen3.8）**：线性状态层每步只有极少物理块（如每槽 `49 MiB`），仅在固定对齐里程碑保存可恢复的状态快照。**全前缀即使保留了全部 Full 注意力块，只要缺失末端那唯一 1 份对齐的 Mamba 状态块，整条上下文便无法续推（$\kappa = 1$ 重算悬崖）**；同时历史轮次产生的老旧 Mamba 状态快照如果只留不删，也会白白挤占物理池。

```mermaid
flowchart TB
    subgraph Unified["应当跨 Stage A / Stage B 完全统一的决策与缓存主干"]
        S["联合准入调度 (GPU-s 权衡)<br/>接纳收益 G vs 逐出损失 ΔL (HBM WS / DRAM AS)"]
        E["权威淘汰排序 (Tree-Authoritative Eviction)<br/>1. 死/过期后缀免费清理<br/>2. Leaf-to-Root 整枝淘汰 + 已备份优先<br/>3. 绝不随机咬碎活跃程序或留下僵尸孤儿块"]
        S <-->|"同快照保护集与精准价格反馈"| E
    end

    Unified --> D["Stage A: Dense 模型<br/>1 组注意力<br/>任意块均可截断恢复"]
    Unified --> B1["Stage B1: Gemma-3 (SWA + Full)<br/>压缩前缀树 + 每块 SWA 位掩码<br/>保留末尾 W 块有效滑窗"]
    Unified --> B2["Stage B2: Qwen3.8 (GDN/Mamba + Full)<br/>压缩前缀树 + 状态快照检查点<br/>保护/轮转 Last-2 对齐状态 + 缺失级联回收"]
```

### 7.2 Stage B 独立演进历程与可审计实证主表（含 `MORI 11` 对照）

为了摆脱早期并行分支对外部混合底座的依赖，我们在完全独立的分支 `local/clean-joint-stage-b-v2` 上从 Stage A 冻结底座重新搭建了 **SGLang 风格路径压缩混合前缀树**（将 118K 长序列的数千个单块节点压缩为仅在分叉处分裂的高效边节点）与分向异步 DMA，依次迭代到 `v2.0` $\to$ `v2.1c` $\to$ `v2.2`，并在完全相同的回放硬件（NVIDIA L20X）、工作负载指纹与并发契约下，与原生 `Vanilla`、`Progress-TTL (PT)` 及同期最新 `MORI 11 (v5.2.1 @ e13f421)` 进行了全量对照。

#### 表 7.1 · `Gemma-3 12B IT`（40 SWA + 8 Full，`AgentX 40/20 Cell B`，`49,151` HBM 槽位）实证对比

| 方案版本 | 状态 | Makespan (s) | Mean JCT (s) | HBM 命中 | Ext (DRAM) 命中 | 总命中率 | H2D 搬运块数 | TTFT P50 / Max (s) | TPOT P50 (ms) | GPU SM 均值 | 抢占数 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Vanilla`（原生 vLLM） | 完赛 | `3,038.60` | `1,191.28` | `11.51%` | `66.12%` | `77.63%` | `4,607,136` | `8.44 / 55.33` | `32.41` | `95.94%` | `15` |
| `PT`（静态保活基线） | 完赛 | `3,114.32` | `1,238.78` | `25.73%` | `53.99%` | `79.72%` | `3,734,411` | `0.56 / 315.45` | `23.82` | `93.71%` | `1` |
| `MORI 07` | 完赛 | `5,226.46` | `2,219.82` | `18.03%` | `52.33%` | `70.36%` | `2,018,028` | `6.15 / 545.39` | `67.36` | `62.50%` | `0` |
| **`MORI 11 (v5.2.1)`** | 完赛 | `3,005.33` | `1,191.85` *(未过 JCT)* | **`58.38%`** | `26.12%` | **`84.50%`** | **`1,129,791`** | `0.43 / 1,141.46` | **`22.55`** | — *(0%-SM `3.21%`)* | **`0`** |
| `CleanJoint v2.0` (`ef0cdec`, Att01) | 完赛 | `3,947.57` | `1,612.87` | `9.71%` | `50.00%` | `59.70%` | `3,049,457` | `9.38 / 120.41` | `45.48` | `94.08%` | `0` |
| `CleanJoint v2.1a` (`7b960e1`, Att03) | 完赛 | `3,389.97` | `1,391.28` | `45.59%` | `35.64%` | `81.23%` | `1,929,253` | `0.83 / 146.00` | `36.94` | `79.84%` | `0` |
| **`CleanJoint v2.1c` (`eae9b05`, Att05)** | **完赛（当前最优）** | **`2,939.05`** | **`1,162.92`** | `50.86%` | `32.10%` | `82.96%` | `1,647,026` | `0.62 / 102.95` | `26.13` | `91.19%` | `1` |
| `CleanJoint v2.2` (`90889ba`, Att06) | **在途观测（严重回退）** | **`> 5,622.7`** *(仅完成 `1,187/1,402`)* | — | **`16.48%`** | **`62.90%`** | `79.38%` | **`3,346,774`** *(未完已超 2×)* | `19.80 / 245.63` | **`111.40`** | **`33.61%`** *(末段 `28.41%`)* | `1` |

*(注：Gemma-3 Cell B 上 `MORI 11` 记录 `Replay 0%-SM = 3.21%`、Decode TPOT `22.55 ms` 更快，但因完全关闭老化防饥饿导致最长等待飙至 `1,141.46 s`，使 Mean Replay JCT 略逊于 Vanilla 而未能通过 MORI 自己的 JCT 门禁；`CleanJoint v2.1c (Att05)` 是该场景唯一在 Makespan、JCT 与最大尾延迟之间同时取胜的版本。)*

#### 表 7.2 · `Qwen3.8-27B`（48 GDN/Mamba + 16 Full，`AgentX 64×32`，`1,483` HBM 槽位 / `2,165` DRAM 槽位）实证对比

| 方案版本 | 状态 | Makespan (s) | Mean JCT (s) | HBM 命中 | Ext (DRAM) 命中 | 总命中率 | 本地重算 Tokens | `Prog T2+` 零命中次数 | H2D 搬运块数 | TTFT P50 / Max (s) | TPOT P50 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Vanilla` | 完赛 | `12,535.68` | `5,583.20` | `10.42%` | `35.34%` | `45.76%` | `86.23M` | `1,093` (`80.0M`) | `75,775` | `93.07 / 196.30` | `184.53` |
| `PT` | 完赛 | `6,845.13` | `2,762.88` | `15.67%` | `63.74%` | `79.41%` | `32.74M` | `375` (`25.1M`) | `135,517` | `1.99 / 344.53` | `69.86` |
| `MORI 04` | 完赛 | `6,306.90` | `2,495.19` | `15.79%` | `66.64%` | `82.43%` | `27.94M` | `324` (`20.5M`) | `139,355` | `10.41 / 343.24` | `69.62` |
| `MORI 08` | 完赛 | `6,614.93` | `2,672.52` | `69.67%` | `11.31%` | `80.97%` | `30.25M` | `339` (`22.3M`) | `13,845` | `0.47 / 3,255.25` | `62.54` |
| `CleanJoint v2.1d` (`72fc311`, Att01)* | 无效（外进程抢卡） | `9,566.39` | `4,106.77` | `25.63%` | `37.01%` | `62.64%` | `~59.4M` | `~457` | `38,839` | `42.28 / 1,111.55` | `107.10` |
| **`CleanJoint v2.2` (`90889ba`, Att02)** | **完赛（干净单卡）** | **`6,103.79`** | **`2,375.35`** | **`26.81%`** | **`57.04%`** | `83.85%` | `25.68M` | `289` (`18.39M`) | `51,425` | `4.47 / 598.53` | `55.46` |
| **`MORI 11 (v5.2.1)`** | **完赛（全面领跑）** | **`5,314.82`** | **`2,105.10`** | **`70.72%`** | `18.37%` | **`89.09%`** | **`17.35M`** | **`162` (`9.00M`)** | **`33,751`** | `0.52 / 2,647.26` | **`41.40`** |

*(观察聚焦：当 GPU 容量充裕时 [`Gemma-3`: 49,151 槽可装全部活跃并发]，`CleanJoint v2.1c` 跑得最快；而一旦来到极限窄容量区 [`Qwen3.8`: 1,483 HBM 槽 vs ~32 并发、单槽 49 MiB]，`CleanJoint v2.2` 虽然通过限制冷并发、优先复用把耗时从 9,566 s 压到 6,104 s，却在 `HBM 命中率` [`26.8% vs 70.7%`] 与 `总命中率` [`83.9% vs 89.1%`] 上被 `MORI 11` 拉开 `789 s` 差距；与此同时，正是 `v2.2` 里引入的一系列针对 Qwen 的调度/保护上限补丁，反手把 Gemma-3 从 `2,939 s` 打垮到了 `5,622 s+`。)*

### 7.3 为什么会出现这种反差？—— 四个面向审稿人的深度根因剖析

我们对 `Qwen3.8` 的 `2,151` 条请求与 `Gemma-3` 在途日志做了逐请求配对解剖，发现核心原因并非单一超参，而是**“缓存底层背离了 Stage A 的树权威原则”与“调度层临时补丁混改”双重作用的结果**：

1. **架构断层 I：Stage B 的物理缓存池意外回退为“盲目 FIFO/LRU + 布尔保护掩码”，打破了与 Stage A 的战略统一**。
   - **审稿人直觉问题**：一个两级前缀缓存树索引好了谁热谁冷、谁有 DRAM 备份、谁属于同一个会话闭包；为什么 Stage A 的 `HiRadix` 能做到“优先淘汰已有 DRAM 备份的叶子后缀”，而 Stage B 的 `HybridRadix` 却没有做到？
   - **事实真相**：在快速构建独立 `HybridRadix` 底座时，为了避免重写多组 `BlockPool` 的全部哈希索引，实现只在引擎原生 FIFO/LRU 空闲链表上加了一层“受保护集合不可碰”的布尔过滤器。这意味着**一旦某个块不在布尔保护集合内（例如刚过了几秒保活窗口，或处于 DRAM 空闲链表中），底层池子依然纯粹按最古老的物理 FIFO 顺序随便挑几个块吐出来**。
   - **由此引发三大物理破坏（占了 Qwen3.8 比 `MORI 11` 少命中的 `+10.70M` token 中 **`150 / 151`** 次同程序连续复用断档）**：
     - **“1 块穿孔 + 僵尸占坑”**：FIFO 顺手清掉某会话最老的第 0 个前缀块（或唯一 1 块 Mamba 状态）时，整条长达 95 块（~74K tokens）的高价上下文瞬间从第 0 个 token 失效；但底层没有级联清理，剩下已完全不可用的 94 个“僵尸后缀块”继续占着 DRAM/HBM 池，等未来再轮流咬坏其他正常会话。
     - **“散弹咬碎多家”取代“精准舍弃一家”**：当新请求要分配 95 块 HBM 时，FIFO 会从 4–8 个不同等待会话里各咬掉几块（包括未备份热块），一次操作同时废掉半个集群的前缀；而 `MORI 11` 继承自树权威淘汰序（叶到根整段、已备份优先、同一冷程序 Full+State 一同让位），仅牺牲 1 个最冷会话就能完整保全其余十几个工作集会话。
     - **Mamba 历史状态堆积与 `turn_end`/补写缺失**：对 `Qwen3.8` 每轮都新生成的状态快照未作 Last-2 轮转回收，同时未在回合完成时补齐最新输出对齐块的异步备份、也未在“DRAM 副本已被清退而 HBM 仍在”的会话结束时补写 DRAM，导致短思考返回时 HBM 与 DRAM 双空。

2. **架构断层 II：在“盲目缓存底座”之上强行叠加 `v2.2` 调度补丁，引发 `Gemma-3` 算力塌方与 `Qwen3.8` HBM↔DRAM 乒乓**。
   - **为什么 `Qwen3.8` 在 `v2.2` 下依然只有 `26.8%` HBM 命中（对比 `MORI 11` 的 `70.7%`）？**
     `v2.2` 将 HBM 热保护硬砍半至总显存的 `50%`（741 槽 ≈ 7 个程序），并允许刚从 DRAM 恢复的请求直接击穿热保护去挤占刚进入 `~0.9 s` 短暂工具思考期的 HBM 程序；报价公式只计算了被踢者的单程 H2D 费（约 `0.09 s`），漏算了入侵者自身搬运费与连环换入换出代价。结果 ~28 个程序在仅容纳 ~15 个程序的 HBM 与 ~22 个程序的 DRAM 之间形成剧烈乒乓（T2+ 命中请求的 TTFT 中位从 `MORI 11` 的 `0.46 s` 拉慢到 `2.12 s`，且活跃期系统生成吞吐从 `178.1` 降为 `155.5 tok/s`）。
   - **为什么这套补丁把 `Gemma-3 Cell B` 从 `2,939 s` 直接劣化到 `5,622 s+`（混改致退证据）？**
     1. **工作集扫描与保护失效引起的调度 CPU/阻塞雪崩**：在 `Gemma-3` 上每个会话长达数千块，`40` 个程序共计十几万物理槽；`v2.2` 新增的“每步遍历全部程序去重统计活跃槽数”配合热保护缓存遇到任何单块解锁就整包作废的逻辑，严重阻塞并压碎了持续批处理并发，实测 NVML GPU 利用率由 `v2.1c` 的 **`91.19%`** 断崖跌至 **`33.61%`**（后段仅 `28%`），单 Token Decode 延迟由 `26.1 ms` 暴涨 **4.3×** 至 **`111.4 ms`**。
     2. **`50%` 热上限 + 击穿机制把本来装得下的 `Gemma-3` 逼出 HBM**：`Gemma-3` 原本 `49,151` 槽完全装得下主要工作集（`v2.1c` 实现 `50.86%` HBM 命中），硬锁死 `50%` 上限并放行击穿后，HBM 命中率狂跌 **34 个百分点**至 `16.48%`，迫使引擎在途已执行超过 **`334 万` 块无谓 H2D 倒腾**（超出 `v2.1c` 全程总量的 `2 倍`）。

3. **方法论教训：为什么必须“先冻结/回调度、先补齐缓存管理配套”，实现严格隔离消融**。
   - 当底层缓存池还是盲目 FIFO、孤儿块得不到级联清理、Mamba 快照未做 Last-2 轮转且未补齐写回时，任何上层调度层的并发限流或热保护截断都只能在“漏水的桶”上打补丁——在一个模型（Qwen3.8）上看似掩盖了症状，在另一个模型（Gemma-3）上立刻暴露副作用，且开发者与审稿人都无法分辨收益究竟来自“缓存不泄露”还是“准入改了顺序”。
   - **收敛决定**：**暂停调度算法层的新增改动**，先回到经过验证的 CleanJoint 调度主干，**仅补齐与 Stage A 严格对齐的 Hybrid 缓存管理底座**（权威代价序 + 已备份优先 + 叶到根闭合淘汰 + 孤儿级联清理 + Mamba Last-2 轮转及补写），在两张卡上单独测清纯缓存层的净提升，再决定是否以及如何对调度层做工作集/尾延迟权衡优化（包括审视 `MORI 11` 彻底关闭老化换取极端高命中却牺牲 `2,647 s` 尾延迟这一核心取舍）。

---

---

## 8. Stage B Phase 1 树权威混合缓存管理收敛与双模型实证突破（`v2.3.0–v2.3.8`）

围绕 §7.3 确立的**阶段隔离演进原则**，我们在工作树 `.worktrees/clean-joint-stage-b-v2`（分支 `local/clean-joint-stage-b-v2`）中**保持核心调度框架锁定不改**（`v8.py` 源码二进制与 V9 `150 + 350 = 500` 行边界零变更），专攻“**按联合调度意图执行 Hybrid 树权威缓存管理**”（Phase 1），完成了从 `v2.3 (623e581)` 到 `v2.3.8 (f6a3949)` 的收敛。实证结果给出了非常清晰的双模型对照答案：**仅靠把树权威缓存管理做对，Gemma-3 SWA 与 Qwen3.8 Mamba 两个差异极大的混合注意力模型就双双把总前缀命中率推上了 `90.01%–90.02%`。**

### 8.1 为什么“修好缓存底座”就能把双模型命中率同时推上 90%？

为了让仅熟悉常规大模型推理的审稿人与读者直观理解，Phase 1 的关键收敛可以概括为四件相互咬合的物理机制：

1. **用树权威索引接管物理池，消掉“盲目 FIFO + 瞎报价”的双重割裂（`v2.3–v2.3.5`）**。
   - 当调度器在 `HybridRadix` 树上根据悬崖损耗与重返概率算出一组最值得保住的前缀时，底层的 `MoriBlockPool` 必须**真正按树给出的驱逐计划发页**，而不能像旧版那样只在调度层估算价格、底层池子却仍旧按原始空闲链表 FIFO 顺手抽掉一条 70 块前缀中间的核心页。
   - **解决长序列批处理与报价卡顿**：针对 `Gemma-3` 长达 `100K`、且每个位置挂载 1 个 Full 组 + 5 个同深度 SWA 组的特殊结构，早期逐块建堆在 10 并发等待队列上会导致单步 Decode 调度耗时长达 `965 ms`（致使 `Att09` `5,252 s`、`Att10` `6,970 s`）。我们在 `v2.3.4–v2.3.5` 引入了三项无损工程加固：① 用渐进式 `frontier_expand_epoch` + `valuation_revision` + `room` 单调门控替代全域 `pin_epoch` 失效风暴；② 通过多组 SWA 同深度尾批处理（`_batch_backed_tail`）与“零拷贝/零分配仅估价模式（`quote_only=True`）”一次批量掠过同价安全尾部；③ 在 `offload.py` 中钉住 SWA 写回的已保留 Host 依赖（`retained` pins）。结果将 `3,500` 块 HBM 淘汰规划从 **`338 ms` 压低至 `6.009 ms`**（纯报价 **`1.858 ms`**），10 等待者混合 Decode 步长从 **`965 ms` 降至 `5.85–6.70 ms/步`**。

2. **两级容量的“包容 vs 独占”相变定律——揭开 `Qwen3.8` 从 `66.33%` 跃升至 `90.02%` 的决定性物理根源（`v2.3.7`）**。
   - 在 **Gemma-3 Cell B** 上，`HBM = 49,151` 槽，`Host DRAM = 106,093` 槽（为 HBM 的 `2.16×`），而 20 并发程序在 `v2.3.5 Att12` 回放中活跃工作集均值约 `90,570` 槽（峰值 `110,819` 槽）。绝大多数活跃前缀本来就能完整装进 Host（**包含式策略**尚可成立）。
   - 但在 **Qwen3.8 AgentX 64×32** 上出现了典型的**工作集与两级容量相对比例相变**：每个块高达 `784` token 加上 float32 状态，使单卡仅剩 **`1,483` 个 HBM 槽**，而 `103.6 GB` Host DRAM 仅合 **`2,165` 槽**（仅为 HBM 的 `1.46×`！）；与此同时，32 并发成熟智能体回合在稳态下共有 **`3,100–3,401` 个活跃块**（均值约 `3,200` 块）。
   - 按鸽巢原理直接一算便知：
     - 若 Host 采取**“HBM-backed 优先保护（近似包含式 Cache）”**（`v2.3.4/v2.3.6` 的错误方向：`P3 = 活 Host-only < P4 = 活 HBM-backed`），约 `1,100–1,483` 个仍在 GPU 里的页会把 Host 死死锁住 68% 的空间，Host 只剩几百个独享槽位给另外 20 个正在思考的程序——两级合并有效去重容量坍缩到 `2,165 / 3,401 = 63.7%`！这与 `Att03 (v2.3.6)` 实测的 **`66.33%` 总命中率**（稳态 `min 20..110` 崩塌、`550 / 818` 个排队 $\ge 60\text{ s}$ 的请求在候场期间 Host 副本被活活踢空、完赛拖慢至 `8,914.35 s`）严丝合缝。
     - 反之，若利用好 **`HBM ∪ Host = 1,483 + 2,165 = 3,648` 槽（达到峰值工作集 `3,401` 块的 `107%`！）** 构建**严格独占式多级缓存（Exclusive Multi-Tier Cache）**，两级合起来刚好稳稳兜住 32 并发全部活跃工作集！

3. **双向防反转 5 级驱逐序 + 写回防自毁守卫（`v2.3.7–v2.3.8`）**：
   - 在 **HBM (`tier = 0`)** 上保持不变：**`P0`**（Mamba 无主尾/冗余块/已退订过期 SWA）$\to$ **`P1`**（已退订 dead 程序，其中有 Host 备份者先出）$\to$ **`P2`**（活跃程序已滑出窗口的过期 SWA）$\to$ **`P3`**（活跃程序仍有 Host 备份的页，按 $P_{\text{ret}}(H_{\text{HBM}})\cdot c_{\text{H2D}}$ 升序淘汰最冷的）$\to$ **`P4`**（活跃程序仅 HBM 独存页，按 $P_{\text{ret}}(H_{\text{AS}})\cdot \max(0, \text{cliff})$ 升序淘汰）。
   - 在 **Host DRAM (`tier = 1`)** 上实行对仗的**独占式“已备份优先 + 死亡期近用优先”** 5 级序：
     - **`P0–P1`**：优先清理死数据，且在 `P1`（dead 程序）内部维持 **`Host-only`（`sub=0`）先于 `HBM-backed`（`sub=1`）** 的 `int(backed == tier)` 规则——`v2.3.7 (21e2608)` 曾在 `P1` 上误翻转成“先删 `dead HBM-backed`”，结果在 `Probe 05` 双分叉压测中先把刚完成分叉 1 恢复却已退订的 `prime` 从 Host 踢掉、随后 GPU 溢出再踢掉 `prime` 的 GPU 副本而失败；`v2.3.8 (f6a3949)` 恢复 `P1` 对称规则后立刻在 `Probe 06` 上双分支 `12,544` 全过。
     - **`P2`**：活跃程序已过期的 SWA 块（零悬崖代价）。
     - **`P3a`（GPU-pinned HBM-backed，`sub=0`）**：对端 GPU 槽当下正被执行请求锁住（`ref_cnt > 0`），按 `-edge.accessed`（最新启动/最热请求先脱掉 Host 冗余副本、保留共用树干与即将完结请求）1-for-1 回收 Host，**零独享 token 损失**且毫不削减可供 HBM `pre_plan` 腾挪的未锁 `HBM-backed` 缓冲池。
     - **`P3b`（GPU unpinned HBM-backed，`sub=1`）**：对端在 GPU 处于空闲可淘汰态，严格按 **HBM 留存价降序（`-price, -edge.accessed`）** ——即**先让最热、刚受 HBM 保护的请求撤掉多余的 Host 镜像，把宝贵的 Host 备份留给最冷、马上要从 HBM 退到 Host 的请求**，与 HBM 端的冷先出策略形成完美互补（Exclusive Invariant）。
     - **`P4`（活跃 Host-only）**：全系统唯一副本，损失即触发完整前缀或 70 块 Mamba 悬崖重算，仅在真实新准入或真正物理必需时最后触发，而**后台主动写回（`queue_hybrid_checkpoint` / `queue_swa_writeback`）一律传入 `max_priority=3`**，严禁一条 HBM 驻留请求的例行写回为了制造冗余备份去踩碎另一条活跃请求的唯一 `P4` 独本！

4. **Mamba 检查点释放隔离与 D2H 去重防乒乓（`v2.3.6–v2.3.8`）**：
   - 修复 `/programs/release` 调用 `forget_program(program)` 时误传 `drop_unowned=True` 导致已退订但仍被后续分叉引用的 Mamba 检查点被立即连根拔起的缺陷（改为 `drop_unowned=False`，退订检查点沉降至 `P1` 惰性清理）；
   - 将 `retry_backups()` 限制在请求结束边界（`finish_hybrid`），按 `cp.units` 从深到浅**单次只入队 1 个 `storing` 检查点**（等最深检查点把整条共享 Full 链路发布到 Host 后再检查剩余脏检查点），并移除生成过程中每对齐一次块就重扫全部修复队列的 mid-decode `retry_backups`，彻底切断 `P3a` 下的 `141` 块级 D2H 乒乓。

### 8.2 Phase 1 双模型可审计 L20X 实证结果（零调度改动隔离验证）

#### 表 8.1 · `Gemma-3 12B IT`（`AgentX 40/20 Cell B`, `49,151` HBM / `106,093` Host 槽）Phase 1 实证定稿

| 对照版本 | 代码 / 机制 | Makespan (s) | Mean JCT (s) | HBM / Ext / Total 命中率 | H2D 恢复块数 | 抢占次数 | TTFT P50 / P95 / Max (s) | TPOT P50 / P95 (ms) | Mean SM (全文/活跃窗口) | 证据摘要 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`CleanJoint v2.3.5 Att12`（Ours）** | **`58f3a32`：树权威 5 级序 + SWA 多组批处理 + `quote_only`** | **`2,814.46`** | **`1,090.47`** | **`64.00% / 26.01% / 90.01%`** | **`1,386,538`** | **`5`** | **`0.54 / 55.05 / 98.89`** | **`26.861 / 62.491`** | **`83.91% / 85.78%`** | [ATTEMPT12_REPORT](file:///data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/GEMMA3_CELLB_V2_ATTEMPT12_REPORT.md) |
| `CleanJoint v2.3.4 Att11` | `ee113fc`（未开多组 SWA 批处理 / `quote_only`） | `3,044.56` | `1,175.10` | `62.59% / 26.92% / 89.50%` | `1,474,143` | `10` | `0.62 / 81.03 / 182.42` | `28.981 / 70.987` | `76.73%` | [ATTEMPT11_REPORT](file:///data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/GEMMA3_CELLB_V2_ATTEMPT11_REPORT.md) |
| `CleanJoint v2.1c Att05` | `eae9b05`（旧 Phase 0 无树权威驱逐） | `2,939.05` | `1,162.92` | `50.86% / 32.10% / 82.96%` | `1,647,026` | `1` | `0.62 / 81.63 / 102.95` | `26.129 / 62.860` | `91.19%` | [ATTEMPT05_REPORT](file:///data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/GEMMA3_CELLB_V2_ATTEMPT05_REPORT.md) |
| `MORI 11` | `e13f421` | `3,005.33` | `1,191.85` | `58.38% / 26.12% / 84.50%` | `1,129,791` | `0` | `0.43 / 38.08 / 1,141.46` | `22.551 / 64.174` | `92.93%` | `codex_attempt11_cellB_report.md` |
| `Vanilla (vLLM)` | 原生 FIFO + Host 无联合选择 | `3,038.60` | `1,191.28` | `11.51% / 66.12% / 77.63%` | `4,607,136` | `15` | `8.44 / 22.63 / 55.33` | `32.412 / 89.957` | `95.94%` | `ATTEMPT12_REPORT.md` |
| `PT (Prefill-Throttled)` | 请求节流对比基线 | `3,114.32` | `1,238.78` | `25.73% / 53.99% / 79.72%` | `3,734,411` | `1` | `0.56 / 60.01 / 315.45` | `23.817 / 73.063` | `93.71%` | `ATTEMPT12_REPORT.md` |

> **关键读数（Gemma-3）**：`CleanJoint v2.3.5 Att12` 刷新了该基准的全部历史纪录——Makespan **`2,814.46 s`** 净胜 `Att05` **`-4.24%`**（`-124.59 s`）、净胜 `MORI 11` **`-6.35%`**（`-190.87 s`）、净胜 `Vanilla` **`-7.38%`**（`-224.14 s`）、净胜 `PT` **`-9.63%`**（`-299.86 s`）；总命中率由 `82.96%` 拔高至 **`90.01%`**（HBM `50.86% -> 64.00%`），Mean JCT 压至 **`1,090.47 s`**，Peak/P95 TPOT 与生成吞吐（`210.55 tok/s`）均居全场第一，且最大 TTFT 仅 **`98.89 s`**（对照 `MORI 11` 高达 `1,141.46 s`）；注：全文 Mean SM `83.91%` 含收尾客户端自然 `58.014 s` 空窗（`+0..+2400 s` 活跃窗口均值 `85.78%`），全程 `0` 报错/`0` 卡死/`0` 外来 PID。

#### 表 8.2 · `Qwen3.8-27B`（`AgentX 64×32`, `1,483` HBM / `2,165` Host 槽）Phase 1 实证定稿

| 对照版本 | Makespan (s) | Mean JCT (s) | HBM / Ext / Total 命中率 | H2D 恢复块数 | 抢占 | TTFT P50 / P95 / P99 / Max (s) | TPOT P50 / P95 (ms) | Mean SM | Waiting 均值/峰值 | 证据摘要 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`CleanJoint v2.3.8 Att05`（Ours）** | **`5,351.12`** | **`2,041.16`** | **`74.04% / 15.98% / 90.02%`** | **`24,394`** | **`0`** | **`0.87 / 154.09 / 535.83 / 1,640.30`** | **`42.176 / 103.815`** | **`95.28%`** | **`11.70 / 44`** | [ATTEMPT05_REPORT](file:///data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/QWEN38_64X32_V2_ATTEMPT05_REPORT.md) |
| `CleanJoint v2.3.6 Att03`（修复前包容陷阱） | `8,914.35` | `3,810.33` | `41.11% / 25.22% / 66.33%` | `42,448` | `0` | `41.46 / 188.74 / 329.46 / 704.01` | `89.371 / 224.365` | `98.34%` | `15.09 / 47` | [ATTEMPT03_REPORT](file:///data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/QWEN38_64X32_V2_ATTEMPT03_REPORT.md) |
| `CleanJoint v2.2 Att02`（旧混改/原生 LRU） | `6,103.79` | `2,375.35` | `26.81% / 57.04% / 83.85%` | `51,425` | `0` | `4.47 / 223.85 / 365.09 / 598.53` | `55.456 / 160.377` | `96.86%` | `11.26 / 44` | `ATTEMPT02_REPORT.md` |
| `MORI 11` | `5,314.82` | `2,105.10` | `70.72% / 18.37% / 89.09%` | `33,751` | `0` | `0.52 / 95.62 / 869.83 / 2,647.26` | `41.401 / 124.805` | `97.04%` | `0.44 / 27` | `codex_attempt11_qwen_report.md` |
| `MORI 04` | `6,306.90` | `2,495.19` | `15.79% / 66.64% / 82.43%` | `139,355` | `0` | `10.41 / 224.77 / 299.23 / 343.24` | `69.617 / 156.149` | `97.34%` | `0.50 / 29` | `ATTEMPT05_REPORT.md` |
| `PT` | `6,845.13` | `2,762.88` | `15.67% / 63.74% / 79.41%` | `135,517` | `23` | `1.99 / 313.69 / 328.02 / 344.53` | `69.858 / 212.338` | `96.79%` | `1.30 / 33` | `ATTEMPT05_REPORT.md` |
| `Vanilla` | `12,535.68` | `5,583.20` | `10.42% / 35.34% / 45.76%` | `75,775` | `55` | `93.07 / 163.01 / 178.50 / 196.30` | `184.530 / 402.910` | `97.35%` | `13.87 / 44` | `ATTEMPT05_REPORT.md` |

> **关键读数（Qwen3.8）**：与存在包含式容量锁死的 `Att03 (8,914.35 s, 66.33%)` 相比，`CleanJoint v2.3.8 Att05` 总命中率狂涨 **`+23.69 pp`** 至 **`90.02%`**（净挽回 **`+37,659,440`** 缓存 token、`576` 次从 0 变命中），Makespan 暴降 **`-3,563.22 s (-39.97%)`**；与此前的 `CleanJoint Att02`（`6,103.79 s`）相比净快 **`-752.66 s (-12.33%)`**、JCT 快 **`-14.07%`**、HBM 命中率由 `26.81%` 翻近 3 倍至 **`74.04%`**；对比此前领先的 `MORI 11`（`5,314.82 s`, `89.09%`），`CleanJoint Att05` 在 **总命中率（`90.02%` vs `89.09%`, `+1,484,896` 净缓存 token）、HBM 命中率（`74.04%` vs `70.72%`）、H2D 搬运量（`24,394` vs `33,751`, `-27.7%`）、平均 JCT（`2,041.16 s` vs `2,105.10 s`, `-3.04%`）、P95 TPOT（`103.815 ms` vs `124.805 ms`）、客户端累积 Decode 总耗时（`45,999 s` vs `50,034 s`, `-4,035 s`）以及尾部 TTFT（P99 `535.83 s` vs `869.83 s`、Max `1,640.30 s` vs `2,647.26 s`）** 上全部创出全场最优。
>
> **未运行与版本边界诚实声明（Non-Run Disclosure）**：① `Gemma-3 Cell B Att12` 的 L20X 实测运行于 `v2.3.5 (58f3a32)`，未在最终版 `v2.3.8 (f6a3949)` 上再次重跑（因 `v2.3.6–v2.3.8` 对 `tier=0` HBM 序与 `P0–P2` 逻辑严格恒等，而 Host `P3a/P3b` + `max_priority=3` 仅在 Host 超载尖峰期保护独本并经 `Gate 9a/9b/9e/9g` 全套随机预言机测试验证）；② `v2.3.8` 全量 CPU 套件已在本轮收尾运行验证，Phase 2 调度层改造尚未启动。

### 8.3 Phase 2 联合调度待讨论问题（为何 `Qwen3.8` 缓存全胜但总时长仍比 `MORI 11` 略慢 `36.3 s`？）

尽管 `CleanJoint Att05` 已经多命中 `+1.48M` 个缓存 token、少搬 `9,357` 个 H2D 块、少花了 `4,035 s` 请求平均解码时间并拿到全场最低平均 JCT（`2,041.16 s`），为何全局 Makespan（最后一名完成时刻）却比 `MORI 11`（`5,314.82 s`）微慢 `+36.31 s`（`+0.68%`）？配对 `events.jsonl` 揭开了极具研究价值的调度对照现象：

1. **最后收官的慢程序完全一致**：两轮实验中最终压哨完赛的都是同一条长尾程序 **`replay-000053`**（在最后一条前置请求于 `5,177.6 s` [`MORI 11`] / `5,223.0 s` [`Att05`] 结束后，两者分别经历了 **`123.2 s`** vs **`114.1 s`** 的相同客户端思考空窗才完成收尾，最终落点分别为 `5,314.8 s` vs `5,351.1 s`）。
2. **Stage A “全序列预留”门控在高块长 Mamba 模型上的排队保守性**：
   - `Qwen3.8` 上平均等待队列 `Att05 = 11.70`（峰值 `44`）而 `MORI 11 = 0.44`（峰值 `27`），`Running` 峰值也分别是 `19` vs `35`。原因在于 `CleanJoint` 现行准入检查延续了 Dense 阶段假定，为等待请求预留 `full_sequence`（含最大输出上限）的完整 GPU 槽位，在单槽位长达 `784` token、总共仅 `1,483` 槽的硬件上极易过早拒绝并行批，进而令极少数低优先级新请求滞后入场并推迟 `replay-000053` 等长程序进入尾程的绝对时间。
   - 因此，Phase 2 调度迭代面临一个非常清晰且适合与用户和团队共议的核心权衡：**在保住当下 `90.0%` 极高前缀命中与 `2,041 s` 低平均 JCT 的前提下，是否以及如何针对 `784`-token 大块/短产出 Mamba 请求放宽全序列占坑准入并优化高并发破冰节奏，以在不重演 `MORI 11` `2,647 s` 极端尾延迟的基础上把全局 Makespan 进一步压低至 `< 5,200 s`？**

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
