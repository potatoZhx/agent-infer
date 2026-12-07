V5.1 已在指定工作树实现。指定的 CPU 测试 **404 项全部通过**，耗时 **51.89 秒**。未运行 GPU 命令。

- **双档 ACTING hold**。DRAM 可容纳 HBM 缺口时沿用 V5 快速换入换出，回迁候选释放的 warm 空间计入余量。余量不足时，`ar=0` 立即放行，`ar=1` 等待半个 `hold_s`，`ar>=2` 等待完整 `hold_s`。Drain 仍先尝试非强制降级，再尝试强制降级。证据 `agentinfer/scheduling/clean_joint/core.py:388-401`、`:427-445`、`:487-527`。
- **保护成熟 HBM 前缀**。优先回收 non-ready 条目。只有这些空间不足、且严格低于当前 victim 的 ready 条目能补足缺口时，才按保留价值从低到高回收。候选和 drain holder 受保护，同一批次中的条目只回收一次。回归测试覆盖 70K lead 从满 DRAM 中腾出空间，以及 12K victim 无法淘汰更高价值的 70K lead。证据 `agentinfer/scheduling/clean_joint/core.py:549-607`、`tests/scheduling/test_clean_joint_v4.py:381-431`。
- **Drain 默认值**为 `0.36 / 90s / 180s / 40s`。回归测试验证了双档 hold 边界、drain 时间和 `future_oracle_reads == 0`。证据 `agentinfer/scheduling/clean_joint/config.py:8-14`、`tests/scheduling/test_clean_joint_v4.py:465-507`、`:547-674`。

```bash
CUDA_VISIBLE_DEVICES='' taskset -c 96-111 /data/zx-envs/agentinfer-vllm-0.31.0/bin/python -m pytest --basetemp /dev/shm/pytest-clean-joint-v5-1 tests/scheduling tests/agentcache/core tests/agentcache/mori/test_scheduler.py
```

三个改动文件均通过 `ruff check` 和 `ruff format --check`，`git diff --check` 通过。全仓 Ruff 检查报告 65 条已有 lint 问题和 15 个待格式化文件。示例证据 `inferrsi/evidence/modular-refactor-20261013/validator/compare.py:1-17`。