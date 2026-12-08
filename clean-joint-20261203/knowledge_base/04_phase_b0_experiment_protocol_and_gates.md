# 04 · Phase B0 原生体检 + Stage A `D3` 验证协议与 Go/Pivot 门禁

在动工编码 Model β 混合引擎（Phase B1/B2）之前，必须先用真实 L20X GPU 数据完成 **Phase B0 (`D1, D2, D4, D5, D6`)** 与 **Stage A `D3`（单次秒级 $\Delta J$ 决策验证）**，避免盲目开发。

---

## 1. Stage A `D3`：先在 Dense 基线上验证单次联合决策 $\Delta J > 0$

- **独立工作树**：`/data/zx/agent-kvc/.worktrees/clean-joint-v9-delta-j`（从 `V8.8 @ 25fbab0` 拉出，保持 `v8.py` 完全不动以便同台对比）。
- **改动边界**：用 [02 号文档](file:///data/zx/agent-kvc/results/clean-joint-20261203/knowledge_base/02_single_decision_joint_formulation.md) 的 $\Delta J = G - L > 0$（2-近似覆盖背包整集评估、释放日历 `E`、有限窗口 `H_diff / H_spared`、差分 `ΔŴ_ret`、因果 KM + Lomax 延拓、Chunk 协同选择、功守恒进展、`1 ms` anytime 上限与 `O(1)` 稳态 miss-cache）替换 V8 的静态 `acting_hold_ttl`、`P_hot` 截断墙与静态 `waiting_score`。
- **L20X 验证（仅单卡 `GPU 6/7` 避开 `23:00–05:00` 黑名单）**：
  - 同合同跑 SWE-bench 32/16 与 AgentX 64/32（对照 `V8.8`: SWE `MK = 2,396.83 s`, `bs = 1.77`, `TTFT P99 = 74.97 s`; AgentX `MK = 2,206.02 s`）；
  - 重点观测 `bs` 是否脱离 `1.77`、`unredeemed_protection_byte_seconds` 4 分类分布、`plan_ns/step_ns` (`p50/p99/max`)、`0` 抢占与 `future_oracle_reads == 0`；
  - **门禁**：若 2 次配对均值慢于 `V8.8` 超过 `1%` 或出现 `p99 plan_ns` 异常尖峰，立即回退诊断。

---

## 2. Phase B0（`D1, D2, D4, D5, D6`）：混合注意力原生体检与相变验证

### 2.1 标准原版 `vllm serve` 启动模板（禁用 `mori_serve.py`！）

```bash
# Qwen3.8-27B 示例（必须用原版 vllm 0.31.0，显式设置 --prefix-match-unit 16）
/data/zx-envs/agentinfer-vllm-0.31.0/bin/vllm serve /data/models/Qwen3.8-27B \
  --tensor-parallel-size 1 --dtype bfloat16 --max-model-len 65536 \
  --enable-prefix-caching --enable-chunked-prefill \
  --mamba-cache-mode align --prefix-match-unit 16 \
  --max-num-batched-tokens 16384 \
  --kv-transfer-config '{"kv_connector":"SimpleCPUOffloadConnector","kv_role":"kv_both","kv_connector_extra_config":{"cpu_bytes_to_use":68719476736,"lazy_offload":false}}'
```
*(Gemma 3 12B IT 使用 `/data/models/gemma-3-12b-it` 并去掉 `--mamba-cache-mode` 与 `--prefix-match-unit`；通过改变 `--kv-cache-memory-bytes` 与并发数构造压力矩阵。)*

### 2.2 五项核心诊断模块（只读观察，无策略侵入）

1. **`D1` 原生几何、Roofline 与等待拆解**：
   - 记录 Gemma-3 与 Qwen3.8 真实 HMA 分组、stride、物理块数、`G1/G2/G3` 实际需求与 `W_peak`；
   - 微基准标定 L20X Roofline `t_step(prefill, decode_ctx, batch_width)`（含混批干扰）及实际 PCIe H2D/D2H GB/s（Gemma `128 KiB` vs Qwen `3 MiB` 分片粒度）；
   - 拆解就绪请求等待时间占比（holder 阻塞 / Gemma `K=1089` 入口阻塞 / 算力或带宽排队 / 搬运暴露）。
2. **`D2` 满卡 L20X 并发相变扫频 + 等比池对照**：
   - 在满卡 HBM 上扫并发数 `N ∈ {16, 32, 48, 64}`（以及等比缩容 KV 池对照 `{1/5.2× Gemma, 1/3.7× Qwen}` 解耦模型 FLOPs 与容量压力 $\Pi$）；
   - 实测 11 项只读指标：命中率分解（**orphan-miss / full-loss / align-miss / hit**）、HBM/DRAM **orphan byte-seconds**、D2H/H2D 分类字节、`BoundaryStoreStats` 丢弃数、`#61281` & SWA `E+15` 悬崖实例、`shared_full_dram_anchor_resumes`（B3 分歧恢复触发门槛，分支丢失 GPU-s $\ge 5\%$ 时立项）、以及回放 vs 少量 live 样本的 LCP 连续性。
3. **`D4` 未兑现缓存保护浪费（`unredeemed_protection_byte_seconds`）与双臂 Cure 校准**：
   - 在日志中追踪 4 类浪费（`expired_before_return`, `shrunk_while_queued`, `diverged_lcp`, `never_returned_or_terminal`）；
   - 对比默认 **显式释放臂** 与 **屏蔽释放（Masked-Release）臂**，校准在线条件 KM + Lomax 延拓参数并验证“隐藏未来完成与 DAG 后缀时因果决策逐点一致 + `future_oracle_reads == 0`”。
4. **`D5` 开销与正确性观测**：记录原生调度耗时、`rejected_offers`、`quote_underestimates (==0)`、以及 Gemma/Qwen token + logprob 确定性校验框架。
5. **`D6` 离线 Closure-Oracle 上界与同底座消融准备**：
   - 离线严格仅作分析用脚本回放日志算出 `Closure-Cure-Oracle` 理论下界；
   - 为 B1/B2 准备好在**完全相同 Model β 底座**上的五臂公平对比与 **2×2×2 因子分解**：`Vanilla HMA`, `HMA+SimpleCPU (eager/lazy)`, `FlashStates-style (closure LRU/GDS + FCFS)`, `Continuum-style (page TTL)`, `Model-β 独立最优(请求+缓存)` vs **`Model-β 单次联合 ΔJ`**，检验决定性差值 $J_{\text{both\_independent}} - J_{\text{joint}}$ 的可复现净胜空间。

---

## 3. 硬性 Go / Pivot 门禁

| 检验维度 | 触发条件 | 决策动作 |
|---|---|---|
| **J1 核心空间（`D1`）** | 若所有压力格中 `holder 阻塞 + entry 阻塞 < 10%` | Pivot：转为纯混批干扰感知调度（不做重缓存耦合） |
| **混合悬崖空间（`D2`）** | 若越过 $N_{\text{mem}}^*$ 后原生 `cliff + orphan < 3% GPU-s` | 撤回 $\kappa$ 悬崖核心主张，仅保留轻量工作集与混批控制 |
| **综合可优化净空（`D6`）** | `0.5×W_peak` 下相对 `Closure-Oracle` 节余空间 $H < 5\%$（或 `SimpleCPU` 已达同水平） | 立即停工复盘（$H \ge 10\%$ 且 `(Zombie + Orphan) >= 15%` 为强 **GO**） |
| **D3 Stage A 验证** | `D3 V9` 相对 `V8.8` 在 2 次配对上慢 `> 1%` 或产生异常抢占/延迟尖峰 | 暂停 B1/B2，召回三方排查 $\Delta J$ 校准偏差 |

**只要完成 B0 + D3 或触发上述任一门禁，必须召回 `Carbon + Opus + Astra` 复核实测数据后，才能启动 B1/B2 Model β 正式编码。**
