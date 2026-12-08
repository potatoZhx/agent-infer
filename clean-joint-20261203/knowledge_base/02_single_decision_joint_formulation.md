# 02 · 单次统一秒级联合调度公式（R4 终锁规范：J1–J3）

本文记录 `Carbon + Opus + Astra` 在 Round 4 达成的 `100%` 收敛数学规范，彻底取代 V8 的静态 `acting_hold_ttl` / `P_hot` 硬墙以及 V5/V6 的 `Branch 2` 软票。

---

## 1. J1 · 一次原子决策同时定“准入 + 混批切分 + 多级 KVC 放置”

在每个引擎调度事件时刻 $t$（当前在跑批为 $B_t$），系统只做**一次联合决策**：在候选举措集合中同时选定：
$$a = \bigl(r,\ c,\ V_{\text{demote}}^{\text{WS}\to\text{AS}},\ V_{\text{evict}}^{\text{AS}\to\text{Cold}}\bigr)$$
其中 $r$ 为待准入就绪请求、$c$ 为本步分配的 chunked-prefill 块长（作为决策变量参与优化）、$V_{\text{demote}}$ 为从 **Working Set（HBM）** 让渡至 **Active Set（DRAM）** 的闭包子集、$V_{\text{evict}}$ 为从 **Active Set（HBM+DRAM）** 彻底驱逐至冷算的闭包子集。

竞争动作是**“推迟到释放日历 $\mathcal{E} = \{t_k\}$ 上的下一个有资助事件 $t_k$”**（包括运行中请求预计结束、在途 H2D/D2H ACK、以及无日历进展时的风险穿越定时器；$\Delta_k = t_k - t$）。

### 1.1 统一净期望收益公式（全部以无权目标秒为单位）

比较“立即执行 $a_{\text{now}} = (r, c, V_{\text{now}}^*)$”相对“推迟到事件 $t_k$ 再执行（产生残余替代集 $V_k^*$）”的纯目标秒盈余：

$$\Delta J\bigl(r, c, V_{\text{now}}^* \text{ vs } t_k\bigr) = \underbrace{\Bigl[\Delta_k + \bigl(T_r(B_t^{(k)}, c) - T_r(B_t \cup \{r\}, c)\bigr) - \sum_{j \in B_t} \delta T_j(r, c \mid B_t)\Bigr]}_{G(X):\ \text{省下的排队与批内服务变化} - \text{对在跑 batch 的干扰}} - \underbrace{\Bigl[\sum_{u \in V_{\text{now}}^* \cap V_k^*} \ell_u \cdot P_{\text{hit}}(u) \cdot P_{\text{ret}}(a_u; \Delta_k) + \sum_{u \in V_{\text{now}}^* \setminus V_k^*} \ell_u \cdot P_{\text{hit}}(u) \cdot P_{\text{ret}}(a_u; \hat{\tau}_{\text{tier}})\Bigr]}_{L(X, V):\ \text{整集合闭包置换的差分期望损失}} > 0$$

关键防错约束（R4 审计锁定）：
1. **整集合评估（2-近似最小覆盖背包）取代逐页/逐闭包密度**：
   - Astra 反例：缺 2 槽时闭包 A（3 槽，3s）与闭包 B（2 槽，2.2s），纯按密度必先选 A 从而误拒 2.5s 请求（实际选 B 净赚 0.3s）。
   - 算法：密度 $\ell_u P_{\text{hit}} P_{\text{ret}} / \text{Slots}_{\text{excl}}(u)$ 仅用于生成候选，对每个 $r$ 比较「密度前缀」$\cup$「恰好补齐残余缺口的最便宜单个闭包」构成的有限候选集，在 `HybridOccupancy` 上按**物理槽去重并集**计算精确秒数。多余出的零散槽位退回 Bucket 0。
   - **完全删除 `G2` 里的静态 `P_hot` 截断门槛**：`G1/G2/G3` 保持纯原生物理可兑现性，策略准入门限完全由 $\Delta J > 0$ 一锤定音。
2. **区分“仍被置换”与“可被豁免”的有限时域**：
   - 对 $u \in V_{\text{now}}^* \cap V_k^*$（等到 $t_k$ 仍得踢）：仅计短期窗口 $\Delta_k$ 的差分损失（$H_{\text{diff}} = \Delta_k$），避免对同一闭包重复计全生涯成本；
   - 对 $u \in V_{\text{now}}^* \setminus V_k^*$（等到 $t_k$ 能被释放的垃圾/余量救下）：用该层观测到的未触动驻留寿命 $\hat{\tau}_{\text{tier}}(u)$ 作有限窗口，避免在释放前 `40 ms` 把价值 `15 s` 的闭包按 `0.04 s` 概率贱卖。
3. **Model β 下的完成供给记账（绝不重复加自由余量）**：
   - 在跑请求完成时，它原有的闭包 $u_k$ 并**不会**变成零成本垃圾，而是以 `a = 0`（极高要价）作为新鲜闭合持有者重新加入供给；
   - 仅**真垃圾**（滑窗外 SWA、被取代的 GDN、未哈希尾块）与**未消耗的增长预留**构成零成本供给释放（且预留只在 LHS 减 `R` **或** RHS 加 `F` 中计 **1 次**）。
4. **Chunk 大小 $c$ 联合优化 & 功守恒防空转规则**：
   - 允许调整 $c$ 最大化净增益（权衡 prefill 效率与同批 decode 干扰 $\delta T_j$），仅以单条物理服务差记账，不重复计 $r$ 自身守恒工作量；
   - 若日历 $\mathcal{E}$ 中**没有任何有资助的进展事件**（既无 running 也无在途 DMA ACK），触发**功守恒进展规则**放行净代价最小的可行动作（杜绝 `RUNNING==0` 空转；但在在途 DMA ACK 即将在数十毫秒内到达时不盲目破坏未落盘闭包）。
5. **规划尾延迟与公平正交解耦**：
   - 公平与防饥饿保持正交：`aging_threshold_s = None` + 非破坏性有界超车（`DrainWitness` 仅锁自然释放增量，绝不引入 $O(\text{age})$ 线性混加）；
   - 稳态 decode 走 $O(1)$ miss-cache，重规划设定 `1 ms` anytime 预算并在实验中完整汇报 `plan_ns`/`step_ns` 的 `p50/p99/max`。

---

## 2. J2 · 未兑现缓存保护浪费（Unredeemed Protection Waste）精确定义与因果估计

> **核心原则（用户明确界定）**：*只要为了保住某份缓存在 HBM（乃至 DRAM）而付出了代价，若该请求**最终没有在我们保护期间返回并成功准入计算兑现命中**，这部分保护就是 100% 浪费。*

### 2.1 正式定义：四种“未兑现保护浪费”情形

定义闭包 $u$ 在保护期 $d$ 内的**真实兑现事件**：
$$\mathcal{E}_{\text{consumed}}(u, d) \equiv \{\text{Owner 在 } d \text{ 内返回}\} \;\cap\; \{\text{返回请求在 } u \text{ 被驱逐前实际准入 GPU 计算}\} \;\cap\; \{\text{前缀匹配实际消费边界 } b_u\}$$

只要花费 HBM/DRAM 资源保护了 $u$（或为此推迟了就绪请求）却未触发 $\mathcal{E}_{\text{consumed}}$，一律计为 **`unredeemed_protection_byte_seconds`**，细分为 4 类可观测根因：
1. **过期未回（`expired_before_return`）**：保护期届满被驱逐后，程序才返回（典型如 V5/V8 保护 6s 但工具调用耗时 20s）；
2. **排队期间被覆写缩水（`shrunk_while_queued`）**：程序虽在保护期内返回，但因准入排队延迟或缺乏写槽保护，在进批计算前缓存已被他人覆写（如 V6 第 9 轮 SWE `783` 条前缀缩水）；
3. **前缀分叉未复用（`diverged_lcp`）**：程序返回后，实际上下文发生偏离导致 `LCP < b_u`，已保住的后缀/锚点未被消费；
4. **永久不返回 / 静默退出（`never_returned_or_terminal`）**：程序已终止、一次性探索分支（1–3 轮子 Agent）或静默掉线不再发起后续请求。

### 2.2 严格因果在线概率模型（`future_oracle_reads == 0`）

为同时刻画上述风险，对闲置间隔 $T$ 建立**混合治愈生存模型（Mixture Cure-Survival）**：
$$S_{\text{all}}(a \mid x) = \pi_x + (1 - \pi_x)\, S_x(a)$$
其中 $\pi_x \in [0, 1)$ 为永久不返回质量，$S_x(a)$ 为最终返回者的条件生存函数。在**有限观测支撑 $[0, a_{\max}^{\text{obs}}]$ 内**采用按严格因果协变量分层的 Kaplan-Meier 条件概率：
- **允许使用的唯一在线协变量**：`turn_bucket ∈ {1, 2–3, >=4}` + 历史实测前缀命中比例 $P_{\text{hit}}$（**严禁解析 `program_id` 字符串**；客户端仅在请求到达时显式携带的 `role` 元数据才可用）；
- **支撑之外的尾外推**：禁止把 $a_{\max}^{\text{obs}}$ 处的 KM 平台直接当作真实治愈率 $\hat{c}_0$ 归零（Carbon/Astra 已给出反例：否则运行中遇到最长的在等待工具如 `828.54 s` 时会瞬间误归零！）；支撑外采用显式重尾 Lomax 连续延拓并上报其敏感性，KM 尾部仅作为有限随访下的治愈率上界汇报；
- **收到显式 `/release` 通知**：立即将该 owner 从闭包集合剥离，其独占物理页零成本退回 `Bucket 0 GARBAGE`（保留内容作匿名命中）。

### 2.3 SWE 真实释放审计结论与双臂验证设计

Astra 对 V8.8 SWE 实机回放日志的核验（`2,435` reqs，[release.jsonl](file:///data/zx/agent-kvc/results/clean-joint-20261203/stage_a_v4/gpu_ab_20261207T212007Z_1236273/pair-01/swe/clean_joint/release.jsonl)）揭示两项决定实验设计的事实：
1. 默认 AgentBench 会对 `196/196` 个 owner 发送显式 `/release`（完成到收悉中位 **`17.6 ms`**，P99 `296.3 ms`，最大 `543.4 ms`），显式模式下“永久不返回僵尸浪费”天然被限制在 $\le 0.54\text{ s}\times\text{bytes}$；
2. 跨合并并发的 `2,239` 次正返回间隔中，有 **`162` 次（`7.2%`）超过 `60 s`**（含 75 次 subagent，lead 最长 **`828.54 s`**），直接证伪任何固定 `60 s` 硬淘汰阈值！
3. **诚实双臂验证**：必须在 **(a) 默认显式释放臂**（捕捉 `expired_before_return`、`shrunk_while_queued` 与闭包分叉浪费）与 **(b) 屏蔽释放（Masked-Release / 无状态 HTTP）臂**（捕捉静默终止 `never_returned_or_terminal` 浪费）上分别量化 J2 的真实止损贡献。

---

## 3. J3 · 两层经济边界：`WS = HBM` vs `AS = HBM+DRAM`

置换单位闭包 $u$ 的条件单次损失 $\ell_u$ 精确编码了两级存储的经济学差异：

$$\ell_u = \begin{cases}
e_u(X_u + Q_{\text{pcie}}) + \Delta \hat{W}_{\text{ret}}(u \mid r), & u \text{ 已有完整合法 DRAM 副本（仅降出 Working Set，留在 Active Set）} \\
(1 + \eta)\, C_{\text{cliff}}(u) + \Delta \hat{W}_{\text{ret}}(u \mid r), & u \text{ 失去最后完整副本（被逐出 Active Set，触发重算悬崖）}
\end{cases}$$

其中 $\Delta \hat{W}_{\text{ret}}(u \mid r)$ 是本次准入/驱逐**额外引发**的该返回者再次上卡排队延迟增量（不包含其本来就有的基础排队）。

由此自动涌现出三条无硬编码阈值的相变规律：
1. **DRAM 有余量 + HBM 算力/容量宽松（$\Delta \hat{W}_{\text{ret}} \approx 0$）**：降级损失仅 $X_u \sim 3\text{–}50\text{ ms}$（要价 $\sim 0.16\text{ s/s} \ll 1$），**从不推迟可带来正收益的就绪计算请求**；
2. **DRAM 有余量 + HBM 拥塞排队（$\Delta \hat{W}_{\text{ret}} \approx 2\text{–}5\text{ s}$）**：热 holder 的要价上升至 $\sim 6\text{ s/s}$，**自然涌现出约 `1–2 s` 的 HBM 热保护期**（无任何硬编码 `clamp(0.75, 6.0)` 常数即复现 V8.8 `-700 s` 热归来优势！）；
3. **Active Set（HBM+DRAM）溢出**：$\ell_u$ 跃升至 $C_{\text{cliff}} \sim 3\text{–}20\text{ s}$（$\Gamma = C/X$ 在混合模型上达 `69–310×`），公式自动收紧冷请求准入以死保活跃集闭包。

**后台写回与抢占边界**：
- **压力门控整闭包写回（`WS -> AS` Pre-Backing）**：仅当存在准入压力（$\lambda > 0$）或净可用 HBM 跌破低水位时，异步拷贝缺失的 `[b_prev, b)` Full 增量 + 稀疏 `Anchor(b)`；**只有收到 fence 确认且整条闭包在当前连接器上可达时（如 B1/B2 要求 `[J'_HBM, b)` 连续）才赋予 `BOTH` 减损信用**（杜绝 V6 断链假备份；低压区零冗余 D2H）。
- **零策略性抢占为基准**：B1/B2 中由空闲队列中的 `ref_cnt==0` holder 充当弹性缓冲，**严格保持在跑请求零策略抢占**（避免 Qwen 未哈希 running-GDN 状态被抢占后从头重算）；受控增长借用/软超卖作为独立对比因子放到后续消融。
