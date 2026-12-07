已在指定工作树实现 Clean Joint V4.1，未运行 GPU 命令。

- **单 holder 排空。** HBM 需求达到 38% 且等待满 45 秒，或任一可行请求等待满 90 秒，即可触发。成熟会话优先，同类按等待时间排序。先尝试原子换出 `ACTING` 程序，空间不足时再按已完成轮次从少到多标记必要的运行程序。被标记的轮次完成后立即换出并尝试准入 holder。EASY backfill 只使用预留后的余量。DRAM 容量不足时沿用 V4 的 `INACTIVE` 兜底。证据 `agentinfer/scheduling/clean_joint/core.py:379-444`、`:512-542`。
- **冷却从 native 首步开始。** holder 在 dispatch 后保持占位，首步清除占位并启动 15 秒冷却。DRAM-warm 排序改为按线性 H2D 恢复成本加未缓存后缀的 prefill 成本计分。证据 `agentinfer/agentcache/mori/schedule_batch.py:195-206`、`agentinfer/scheduling/clean_joint/core.py:220-236`、`:496-501`。

指定 CPU pytest 共 **340 通过**，其中 V4 文件 **21 通过**。回归覆盖 60K holder 的受保护 backfill 与同回调准入、冷却防连锁、AgentX64 类低压负载零 drain，以及 `future_oracle_reads == 0`。`ruff check`、`ruff format --check`、`git diff --check` 均通过。证据 `tests/scheduling/test_clean_joint_v4.py:313-444`、`.pytest_cache/clean-joint-v4-1.txt:8-34`、`.pytest_cache/clean-joint-v4-checks.txt:1-6`。