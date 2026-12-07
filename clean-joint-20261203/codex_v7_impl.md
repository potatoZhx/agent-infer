已在 `clean-joint-v7-20261206` worktree 移植 V7-B，只修改了指定的三个文件。

- 新增 `α=0.90`、`β=1.05`、保护前 6 个 root、逃生并发阈值 2，保留 V6 的 60 秒和 280 秒尾部调度阈值。[config.py:9-17](/data/zx/agent-kvc/.worktrees/clean-joint-v7-20261206/agentinfer/scheduling/clean_joint/config.py:9)
- 按首个冒号划分 root，共享父子程序的 cohort 成员资格。已驱逐但仍存活的程序继续计入工作集，最后一个程序释放时清理 root 状态。超限时按 LIFO 暂停未受保护的 root，按 FIFO 处理待准入 root。普通晋升和尾部提权均经过 cohort 门控，已驻留 HBM 的程序保留快速返回路径。[core.py:154-282](/data/zx/agent-kvc/.worktrees/clean-joint-v7-20261206/agentinfer/scheduling/clean_joint/core.py:154) · [core.py:284-455](/data/zx/agent-kvc/.worktrees/clean-joint-v7-20261206/agentinfer/scheduling/clean_joint/core.py:284)
- 回归覆盖了同 root 子程序立即晋升、LIFO 暂停与进度保护、超预算逃生、最终释放清理，以及 AgentX64 类负载的零暂停和零未来信息读取。[test_clean_joint_v4.py:502-604](/data/zx/agent-kvc/.worktrees/clean-joint-v7-20261206/tests/scheduling/test_clean_joint_v4.py:502)

CPU 验证 **352 项通过**，耗时 50.35 秒，另有 14 条 PyTorch 弃用警告。三个改动文件均通过 `ruff check`、`ruff format --check` 和 `git diff --check`。本次验证限于 CPU 测试。

```bash
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' taskset -c 96-111 \
  /data/zx-envs/agentinfer-vllm-0.31.0/bin/python -m pytest \
  --basetemp /dev/shm/pytest-clean-joint-v7 -p no:cacheprovider \
  tests/scheduling tests/agentcache/core
```