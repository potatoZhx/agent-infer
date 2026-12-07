已在指定 worktree 实现 Clean Joint V5，仅修改 3 个跟踪文件。验证全程使用 CPU。

- **Tier 1**：ACTING 基础保留时间为未成熟会话 0.5–1.5 秒、成熟会话 1.5–5 秒。推理并发为 0 时可立即卸载，为 1 或 2 时分别取基础保留时间的 10% 或 25%，上限分别为 0.25 秒和 0.75 秒，并发至少为 3 时使用完整保留时间。`core.py:70-76`、`core.py:507-522`、`test_clean_joint_v4.py:379-410`
- **Tier 2**：DRAM 保留分采用成熟度 × 二次重算成本密度 × 有界近期性因子 `[0.5, 1.0]`。68K 主会话（15 轮、120 秒）的得分约为 15K 子会话（1 轮、5 秒）的 **4.85 倍**，回归测试确认实际淘汰的是子会话。HBM 排序仍使用返回 hazard，`EmpiricalOutputReserve` 保持原样。`core.py:79-98`、`core.py:525-535`、`test_clean_joint_v4.py:345-376`
- **大请求排空**：阈值设为 36%，等待 75 秒，饥饿兜底 150 秒，冷却 30 秒。回归验证了 122K HBM 下 44K 请求的触发边界，以及 `future_oracle_reads == 0`。`config.py:9-14`、`test_clean_joint_v4.py:449-550`

指定的三组 CPU pytest 共 **397 项通过**，耗时 55.31 秒，有 14 条 PyTorch 弃用警告。`ruff check`、`ruff format --check` 和 `git diff --check` 均通过。完整命令与结果见 [验证记录](/data/zx/agent-kvc/.worktrees/clean-joint-v5-20261206/.pytest_cache/clean-joint-v5-validation.txt:1)，证据范围为 `.pytest_cache/clean-joint-v5-validation.txt:1-12`。