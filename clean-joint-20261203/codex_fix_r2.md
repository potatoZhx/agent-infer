已在 `.worktrees/clean-joint-20261204/` 完成三项修复。

- **压力与低压直通**。按「活跃或固定页 + 本轮净需求」计算压力。低于 85% 时跳过 shortlist 评分和投机 D2H，满池的可驱逐缓存仍可走 FIFO。[clean_joint.py:43-52](/data/zx/agent-kvc/.worktrees/clean-joint-20261204/agentinfer/agentcache/mori/clean_joint.py:43) [clean_joint_scheduler.py:395-416](/data/zx/agent-kvc/.worktrees/clean-joint-20261204/agentinfer/agentcache/mori/clean_joint_scheduler.py:395)
- **准入与分块 prefill**。逐步复核可用物理页，等待请求推进后立即清除 `drain_request`。高压下为已启动的分块 prefill 保留完成剩余 prompt 所需的净页。16-token 回归场景中，该请求完成且抢占次数为 0。[clean_joint_scheduler.py:160-210](/data/zx/agent-kvc/.worktrees/clean-joint-20261204/agentinfer/agentcache/mori/clean_joint_scheduler.py:160) [test_clean_joint_native.py:570-606](/data/zx/agent-kvc/.worktrees/clean-joint-20261204/tests/agentcache/mori/test_clean_joint_native.py:570)
- **批量回收与 ACK**。合并同一步的 restore、extend、decode 缺口，优先立即释放已有 DRAM 副本的 HBM 叶页，单批上限提高到 4,096 页。回归验证了单批写回 299 页，以及多批重叠时各批源页仍须等各自的 DMA ACK 才能复用。[clean_joint.py:224-308](/data/zx/agent-kvc/.worktrees/clean-joint-20261204/agentinfer/agentcache/mori/clean_joint.py:224) [config.py:15-30](/data/zx/agent-kvc/.worktrees/clean-joint-20261204/agentinfer/scheduling/clean_joint/config.py:15) [test_clean_joint_native.py:698-758](/data/zx/agent-kvc/.worktrees/clean-joint-20261204/tests/agentcache/mori/test_clean_joint_native.py:698)

**验证**。指定的 CPU pytest 共 **228 项通过**，`ruff check`、`ruff format --check` 和 `git diff --check` 均通过。AgentX64 与 SWE 的实机耗时未复测。

```bash
CUDA_VISIBLE_DEVICES='' taskset -c 96-111 /data/zx-envs/agentinfer-vllm-0.31.0/bin/python -m pytest \
  --basetemp /dev/shm/pytest-clean-joint-fix2 \
  tests/agentcache/mori tests/agentcache/test_mori_vllm_components.py \
  tests/scheduling/test_clean_joint_strategy.py
```