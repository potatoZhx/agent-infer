# AgentInfer 闭环联合调度与混合注意力缓存知识库（R4 终锁版）

- **版本与日期**：2026-12-08（Stage A `CleanJoint V8.8` 里程碑后、R4 三方终锁重建）
- **三方设计委员会（终锁共识）**：`Gemini 4 Carbon (High)` × `Claude Opus 5.5 (High)` × `Codex Astra (gpt-6.2-astra)`
- **核心基准与环境**：
  - Stage A 代码底座：`/data/zx/agent-kvc/.worktrees/clean-joint-v8-20261207`（分支 `origin/clean-joint/v8 @ 25fbab0`）
  - Stage A `D3` 单次决策实验分支：`/data/zx/agent-kvc/.worktrees/clean-joint-v9-delta-j`（基于 `25fbab0`）
  - 推理引擎：`vllm 0.31.0+cu129`（`commit gdb9527a46`，`/data/zx-envs/agentinfer-vllm-0.31.0/lib/python3.12/site-packages/vllm`）
  - 硬件平台：NVIDIA L20X（`143,771 MiB ≈ 140 GiB` HBM3e，PCIe Gen5 x16，Host 2 TB）
  - 目标模型：
    - Dense（Stage A 对照）：`Qwen3-Coder-30B-A3B-FP8` / `Qwen2.5-7B-Instruct-1M`
    - Hybrid B1（Full + SWA）：`/data/models/gemma-3-12b-it`（40 SWA-1024 + 8 Full）
    - Hybrid B2（Full + GDN/Linear）：`/data/models/Qwen3.8-27B`（48 GDN + 16 Full）

---

## 知识库导航

| 文档 | 核心内容 |
|---|---|
| [01_historical_synthesis_and_postmortem.md](file:///data/zx/agent-kvc/results/clean-joint-20261203/knowledge_base/01_historical_synthesis_and_postmortem.md) | 4 个月全历史沉淀与根因复盘：MORI 四大结构缺陷、10 个已证伪“坑”、JointKV V4/V5/V6 正确愿景与 4 类真实失败原因、Stage A V8.8 成就与解耦局限、`eaca4705`（`aging=60s` 崩盘）实证 |
| [02_single_decision_joint_formulation.md](file:///data/zx/agent-kvc/results/clean-joint-20261203/knowledge_base/02_single_decision_joint_formulation.md) | **R4 三方终锁核心公式（J1–J3）**：单次秒级联合决策 $\Delta J = G - L > 0$、2-近似最小覆盖背包集评估、释放日历与 Model β 供给不重复记账、**未兑现缓存保护浪费（Unredeemed Protection Waste）**精确定义、两层经济边界（`WS = HBM` vs `AS = HBM+DRAM`） |
| [03_hybrid_phase_transition_and_model_beta.md](file:///data/zx/agent-kvc/results/clean-joint-20261203/knowledge_base/03_hybrid_phase_transition_and_model_beta.md) | **混合注意力相变（J4）与 Model β 物理底座**：Dense → Gemma-3 → Qwen3.8 工作集/入口峰值/刚度 $\kappa$ 量化对照、为什么 Model β 严格优于 α 与 γ、`BlockPool` 最窄接缝契约、`#61281`/SWA `q=E+15`/`#65938`/`G1-G2-G3` 源码保证 |
| [04_phase_b0_experiment_protocol_and_gates.md](file:///data/zx/agent-kvc/results/clean-joint-20261203/knowledge_base/04_phase_b0_experiment_protocol_and_gates.md) | **Phase B0 (`D1–D6`) + Stage A `D3` 验证协议**：原版 `vllm serve` 启动合同（禁用 `mori_serve.py`）、`unredeemed_protection_byte_seconds` 诊断口径、Go/Pivot 门禁与同底座独立 vs 联合决定性检验 |

---

## 一手源档案与委员会评审索引

- **历史交接与理论底座**：
  - [RESEARCH_HANDOFF_AND_NEW_DIRECTIONS.zh-CN.md](file:///data/zx/agent-kvc/results/joint-sched-kvc-local-20261201/RESEARCH_HANDOFF_AND_NEW_DIRECTIONS.zh-CN.md)
  - [07_user_codex_dialogues_and_ideas.md](file:///data/zx/agent-kvc/research_summary/07_user_codex_dialogues_and_ideas.md) · [08_joint_optimization_and_guarantees_analysis.md](file:///data/zx/agent-kvc/research_summary/08_joint_optimization_and_guarantees_analysis.md)
  - JointKV V4/V5 原稿：[kv (1).md](file:///data/zx/agent-kvc/.worktrees/joint-kv-v5/design/joint-kv-v5/source/kv%20(1).md) · [kv (2).md](file:///data/zx/agent-kvc/.worktrees/joint-kv-v5/design/joint-kv-v5/source/kv%20(2).md)
  - JointKV V6 规范与复盘：[README.md](file:///data/zx/agent-kvc/.worktrees/joint-kv-v5-real-20261118/design/joint-kv-v6/README.md) · [optimization-review.zh-CN.md](file:///data/zx/agent-kvc/.worktrees/joint-kv-v5-real-20261118/design/joint-kv-v6/optimization-review.zh-CN.md) · [ATTEMPTS.zh-CN.md](file:///data/zx/agent-kvc/results/joint-kv-v6/ATTEMPTS.zh-CN.md)
- **Stage A 与本轮 Stage B 委员会完整审计文档**：
  - [stage_a_v8_milestone_report.md](file:///data/zx/agent-kvc/results/clean-joint-20261203/stage_a_v8_milestone_report.md) · [stage_b_converged_design.md](file:///data/zx/agent-kvc/results/clean-joint-20261203/stage_b_converged_design.md)（R1–R2 历史档案）
  - [codex_stage_b_council_r1.md](file:///data/zx/agent-kvc/results/clean-joint-20261203/codex_stage_b_council_r1.md) · [codex_stage_b_council_r2_signoff.md](file:///data/zx/agent-kvc/results/clean-joint-20261203/codex_stage_b_council_r2_signoff.md)
  - [astra_radix_coordinator_audit.md](file:///data/zx/agent-kvc/results/clean-joint-20261203/astra_radix_coordinator_audit.md) · [astra_r4_true_joint_design.md](file:///data/zx/agent-kvc/results/clean-joint-20261203/astra_r4_true_joint_design.md)
  - [opus_r4_one_price_joint_design.md](file:///data/zx/.gemini/antigravity/brain/dfff0037-84d9-408d-842b-b6c150061851/opus_r4_one_price_joint_design.md)
  - 外部混合注意力调研：[混合注意力推理系统深度调研.md](file:///data/zx/.gemini/antigravity/brain/47744edd-1086-459c-a7a4-13dfe340645c/.user_uploaded/media_1796692293545_7e89d49e.md)

---

## 硬性科研与工程协作守则

1. **GPU 使用与无人值守规则**：
   - **23:00–05:00 CST 严禁使用 GPU 0–3**（若任务可能在 23:00 前未结束，提交时即只用单卡 `gpu run --gpu-ids <4|5|6|7>`；其余时间可自由单卡调度 `0–7`，严禁逗号列表锁多卡）。
   - **`gpu status`、`gpu run` 提交、进度与异常监控全权交由 Codex 执行**，仅在结果产出或异常发生时上报。
2. **方案变更治理红线**：
   - 算法实现与实验由 Codex 推进（允许使用任意 Codex 模型与 `--fast`）；
   - **任何方案/架构级变更迭代，必须先召回 `Carbon` + `Opus`（通过内部子 Agent / Swarm）+ `Astra` 三方讨论至收敛**，禁止单方面拍脑袋改架构。
3. **因果与 Git 纪律**：
   - 数据边界严格执行 **`future_oracle_reads == 0`**（严禁解析 `program_id` 或预读 replay plan）。
   - 所有代码提交必须带 DCO `Signed-off-by:`、禁止带 agent co-author；**严禁向主仓 `JiusiServe/AgentInfer` 推送**，仅向个人仓 `origin`（`potatoZhx/agent-infer`）的独立分支与 `origin/clean-joint/artifacts-20261203` 同步去重备份；历史文档与已审计实验结果一律只追加、不破坏性重写。
