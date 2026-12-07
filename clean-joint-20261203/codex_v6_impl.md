已在指定 worktree 实现 Clean Joint V6，仅修改白名单内的 3 个文件。

- 恢复 V4 晋升评分与 ACTING 保留规则。受害者选择优先寻找整组能放入 DRAM 的方案，最多 12 个时精确搜索，超过 12 个时使用贪心。常规晋升会计入候选释放的 DRAM 容量。[core.py:316–350](/data/zx/agent-kvc/.worktrees/clean-joint-v6-20261206/agentinfer/scheduling/clean_joint/core.py:316) · [core.py:401–504](/data/zx/agent-kvc/.worktrees/clean-joint-v6-20261206/agentinfer/scheduling/clean_joint/core.py:401)
- DRAM 空间不足时，仅在逐出整批条目的预期损失严格小于丢弃 HBM 受害者的损失时执行逐出，否则将受害者直接降级到 `INACTIVE`。[core.py:487–554](/data/zx/agent-kvc/.worktrees/clean-joint-v6-20261206/agentinfer/scheduling/clean_joint/core.py:487)
- 冷请求达到 HBM 容量的 38% 时，等待满 60 秒可优先使用空闲 HBM，满 280 秒可尝试原子交换 ACTING 程序。每轮尾部保护最多提交一次，随后继续常规调度。已移除暂停标记、容量预留和冷却状态，保留 `on_native_first_step` 空操作兼容入口。[config.py:8–13](/data/zx/agent-kvc/.worktrees/clean-joint-v6-20261206/agentinfer/scheduling/clean_joint/config.py:8) · [core.py:224–226](/data/zx/agent-kvc/.worktrees/clean-joint-v6-20261206/agentinfer/scheduling/clean_joint/core.py:224) · [core.py:353–399](/data/zx/agent-kvc/.worktrees/clean-joint-v6-20261206/agentinfer/scheduling/clean_joint/core.py:353)

CPU 验证 **348 项通过**，共 14 条 PyTorch 弃用警告。回归测试覆盖交换失败后继续调度，以及 AgentX64 类低压场景中两个尾部计数和 `future_oracle_reads` 均为 0。`ruff check`、`ruff format --check` 和 `git diff --check` 均通过。未运行 GPU 命令。[test_clean_joint_v4.py:418–527](/data/zx/agent-kvc/.worktrees/clean-joint-v6-20261206/tests/scheduling/test_clean_joint_v4.py:418)

```bash
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' taskset -c 96-111 \
  /data/zx-envs/agentinfer-vllm-0.31.0/bin/python -m pytest \
  --basetemp /dev/shm/pytest-clean-joint-v6 -p no:cacheprovider \
  tests/scheduling tests/agentcache/core
```