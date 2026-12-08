# 01 · 全历史研究沉淀与失败根因总复盘

本文沉淀 2026-08 至 2026-12 全部研究脉络、用户亲手设计的架构精华以及真机实证证伪的教训，作为 R4 新方案的出发基线。

---

## 1. 对原版 MORI 的四大结构性批判（为什么必须做 Clean-Slate）

原版 MORI（[TECHNICAL_REPORT §2](file:///data/zx/agent-kvc/results/joint-sched-kvc-local-20261201/TECHNICAL_REPORT_AGENT_JOINT_SCHED_KVC.zh-CN.md) · [RESEARCH_HANDOFF §1.2](file:///data/zx/agent-kvc/results/joint-sched-kvc-local-20261201/RESEARCH_HANDOFF_AND_NEW_DIRECTIONS.zh-CN.md)）用最近 $k=5$ 轮相对闲置率 $I_p = \frac{T_{\text{acting}}}{T_{\text{acting}} + T_{\text{reasoning}}}$ + 外置 `5 s` 周期 tick + 单组 `HiRadix` 管理缓存，存在四个第一性原理缺陷：

1. **历史窗口滞后（Regime-Shift Lag）**：SWE 32/32 个主任务存在相邻工具调用 $\ge 100\times$ 跳变，单次长工具调用会残留污染后续 4 个周期，导致“短转长时错留 HBM、长转短时饥饿超时”。
2. **尺度盲区（Scale Blindness）**：`(reasoning=100s, tool=100s)` 与 `(1s, 1s)` 的 $I_p$ 同为 `0.5`，丢失了 HBM 占用的字节-时间积分、单轮算力体量与释放速度。
3. **墙钟内生污染（Endogenous Distortion）**：分母中的 `reasoning` 用墙钟时间而非固有工作量，并发拥塞时 `reasoning` 被拉长反而人为压低 $I_p$。
4. **两级割裂与 `5 s` Tick 微时序脆弱性**：外层 `5 s` tick 看不到内层物理页与 batch 形态，同卡同轨迹 SWE Makespan 波动高达 **`2,794–3,661 s`（跨度 867 s）**；`Mori-Safe`（`mori_safe_relief`）修补了零活跃空转与 H2 死锁，将 SWE 压至 **`2,421.44 s`**，但仍停留在补丁层级且绑定 MORI/单组 `HiRadix`。

---

## 2. 已被真机与反例证伪的十大“坑”（严禁重蹈覆辙）

| # | 被证伪做法 | 决定性反证证据 |
|---|---|---|
| **1** | 闭环中按“最远返回时间（Belady）”淘汰即最优 | 闭环依赖反例 3/7 输给非 Belady 4/7；离线 gap 预测 `-12.48%` 实测反转 `+6.97%` |
| **2** | 命中率高就一定更快 / 无条件保护全部 `CPU suffix` | SWE `3cd475e` 命中 `+0.489 pp` 却使 MK 慢 `+5.00%`；错留共享/死缓存阻塞关键路径请求 |
| **3** | 固定短阈值老化超时（`aging=30s/60s`） | `Mori-Safe` `30s` 触发 79.7%–85.3% 级联波（MK `+219s`）；[eaca4705](conversation://eaca4705-1cfb-440a-8a3f-c2ce12c0d4cc) Qwen3.8 实测 `aging=60s` 使 HBM 命中从 `24.94M` 崩盘至 **`0.62M`（0.5%）**、TTFT P50 从 `1.46s` 崩盘至 **`122.05s`**（且 SWE `162/2,239` 合法返回间隔 `>60s`、最长 `828.54s`） |
| **4** | 在排他型卸载（`lazy_offload=False` 下双副本极少）做 `Replica-First` | 15 格真机 SWE `0 / 141,541` 淘汰冷叶有已备份同级 DRAM 替代叶（必须先做压力门控后台写回才有 `BOTH` 副本） |
| **5** | 常态路径激进重排或外层无界插队 | `aegis-inner` 破坏 HBM 局部性使 JCT `+241s`；`c4-reverse` 崩塌 `+707s` |
| **6** | 粗桶化近似索引（`epoch_width=64`）或 $O(L^2)$ 树扫 | `94/160` victim 漂移；V8.2 `_v8_released_suffix` 单次冻结 `53.4s`（AgentX64 累计 `830s`） |
| **7** | 重型语义预测 / LoRA 预测工具间隔 | LoRA MAE `31.5–44.5 ms` 逊于廉价条件经验分布；且不得引入未来信息泄漏 |
| **8** | 非因果或旁路未来检查（`v39`） | 必须从数据边界强制审计 **`future_oracle_reads == 0`**（禁止解析 `program_id`） |
| **9** | 模拟器与真机策略分叉 | 策略与账本必须单一真相源 |
| **10** | 在 `vllm 0.31.0` 上做 `touch()`-Overlay（Model α）或替换式 `HiRadix`（Model γ） | 见 [03 号文档](file:///data/zx/agent-kvc/results/clean-joint-20261203/knowledge_base/03_hybrid_phase_transition_and_model_beta.md)：α 存在 5 个源码级硬伤（假满池误抢占、破坏 cascade 等），γ 需重做 4 组 CoW/别名/不动点协商 |

---

## 3. JointKV V4/V5/V6（愿景正确 vs. 实测失败的 4 项硬教训）

你在 [kv (2).md](file:///data/zx/agent-kvc/.worktrees/joint-kv-v5/design/joint-kv-v5/source/kv%20(2).md) 与 [JointKV V6](file:///data/zx/agent-kvc/.worktrees/joint-kv-v5-real-20261118/design/joint-kv-v6/optimization-review.zh-CN.md) 中奠定的核心经济学直觉**完全正确**：
- **`HBM` 是 Working Set，`HBM + DRAM` 是 Active Set**；
- 一次调度原子决定**“请求准入 + 多级放置/搬运 + Victim 集合淘汰”**；
- 统一在**秒**维度权衡“重算代价 vs 推迟就绪请求的排队/算力损失”。

但 V5/V6 当年在 AgentX / SWE 上输给扩容 PT 与固定 PR（SWE JointKV `3,149–3,420 s` vs 固定 PR `2,621.76 s`），源码与日志已精确定位出 **4 个真实工程/数学缺陷**：

1. **兑现鸿沟（Realization Gap & 外排死等）**：
   - 外层预览（512 块 chunk）与原生 `full_sequence_must_fit`（2,937 块）脱节触发 SWE18 **1,635 次重复拒收**；
   - V5 `Branch 2` 软票（`branch2_granted_quota`）占用活跃额度却不启动 GPU（V6 规范虽删软票，但 V6 第 14 轮仍在 AgentX 27 次 / SWE 18 次采样抓到 **`RUNNING == 0` 却被 `182K–270K` `ACTING` 逻辑预留卡死**）；
   - `can_start` 遇原生已有等待者即停止扫描，使 SWE 外排暴涨 **`+4.50–4.69 s/req`**、第 `600–1800 s` 原生并发从 `2.183` 跌至 `1.733`（输出 `185.31 -> 124.66 tok/s`）。
2. **未接管 `BlockPool` 淘汰导致热前缀被原生扩页打穿 + DRAM 断链**：
   - 原生 prefill 扩页绕开影子账本，打穿 SWE **`783/838`** 条外排续轮前缀（**115,097 次**无备份覆写，比固定 PR 少命中 `6.92M` tokens）；
   - 第 12 轮 SWE 60s 快照出现 **`19,773` 个受保护断链 DRAM 页**（需第 14 轮结束回填才归零）。
3. **代价函数代数漏洞 & 无“永不返回（Cure）”模型**：
   - 提交 `78683ee` 的重叠比较等价于 `min(T_decode, T_DMA) >= 0`，代数恒非负，根本表达不出“宁可等也不拆”；
   - V5 `U_rem` 只用已返回样本 `I_p` 外推，缺乏“程序可能永久不返回（终止/一次性分支）”的治愈质量建模。
4. **全树扫描规划开销**：SWE 累计 wrapper CPU 达 `394.38 s`（其中前批已无在途的暴露窗口 `6.39 s`）。

---

## 4. Stage A `CleanJoint V8.8` 的里程碑意义与局限

- **已取得的硬件真相突破**：[stage_a_v8_milestone_report.md](file:///data/zx/agent-kvc/results/clean-joint-20261203/stage_a_v8_milestone_report.md) 记录 `V8.7/V8.8` 在 100% 脱离 MORI（`5s` tick 归零、`0` 抢占）下将 SWE Makespan 压至 **`2,348.50 s`（-3.01% vs `relief`）**、`V8.8` 实现 `TTFT P99 = 73.35–74.97 s` / `Max = 84.9–86.8 s` / `D2H = 2,033 GB (-23.1%)`、AgentX64 `MK = 2,206.02 s (+0.47%)`、`HBM = 87.66%`、`D2H = 732 GB (-38.3%)`。
- **为什么 V8 仍不是最终答案**：
  1. `acting_hold_ttl = clamp(..., 0.75, 6.0) s` 在轮末冻结，与就绪队列脱节，靠静态 `P_hot` 墙拦截 `G2` 准入，从未在秒级直接权衡 `Gain(admit r now)` vs `Cost(displace V)`，导致 SWE decode 批宽仅 `bs = 1.77`（`33%–41%` 时间仅有 1 个请求运行）；
  2. 底层仍依赖 1,711 行单组权威 `mori/hiradix.py`，无法直接扩展到 Gemma-3（6 组）与 Qwen3.8（4 组）。
- **R4 的历史合流**：把 **JointKV V5/V6 的“单次统一秒级联合决策 + 两层工作集/活跃集 + 永不返回治愈损耗”** 经数学严格修复后，直接运行在 **V8 + `eaca4705` 共同验证的 Model β（原生 `HybridKVCacheCoordinator` + 双视图统一混合基数树接管 `BlockPool` 淘汰序）** 底座上。
