Implemented Stage A `clean_joint` in `.worktrees/clean-joint-20261204`. The serving scheduler and zero-GPU simulator import the same pure-Python `CleanJoint` core. The serving path makes decisions at EngineCore event boundaries and runs without MORI’s idleness heuristic or rebalance timer. [Decision core](/data/zx/agent-kvc/.worktrees/clean-joint-20261204/agentinfer/scheduling/clean_joint/core.py:160) [EngineCore scheduler](/data/zx/agent-kvc/.worktrees/clean-joint-20261204/agentinfer/agentcache/mori/clean_joint_scheduler.py:308) [Simulator import](/data/zx/agent-kvc/results/clean-joint-20261203/sim_engine.py:11)

Native admission checks physical capacity for the remaining prompt and bounded decode growth before committing a request. Reclaim checks physical page references, protects READY sessions ahead of ACTING sessions, and retains DMA source pins through ACK. Speculative writeback uses uncached DRAM only. [Admission](/data/zx/agent-kvc/.worktrees/clean-joint-20261204/agentinfer/agentcache/mori/clean_joint_scheduler.py:178) [Reclaim and writeback](/data/zx/agent-kvc/.worktrees/clean-joint-20261204/agentinfer/agentcache/mori/clean_joint.py:229)

The CPU trace test joined **2,435/2,435 SWE** and **2,151/2,151 AgentX** IDs through the frozen extractor’s join logic. A worktree-local paired harness dry-run verified four balanced crossover pairs against `mori_safe_relief` and parsed both frozen CleanJoint server command lines. No GPU commands ran. Live DMA behavior, replay joins, and scheduler overhead remain unverified. [Join test](/data/zx/agent-kvc/.worktrees/clean-joint-20261204/tests/agentcache/mori/test_clean_joint_native.py:207) [Harness check](/data/zx/agent-kvc/.worktrees/clean-joint-20261204/results/clean-joint-validation/harness-check.log:1)

### Verification

**Pytest passed 558 tests**, including all 24 new cases. [Pytest log](/data/zx/agent-kvc/.worktrees/clean-joint-20261204/results/clean-joint-validation/pytest.log:47)

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 taskset -c 96-111 \
  /data/zx-envs/agentinfer-vllm-0.31.0/bin/python -m pytest \
  --basetemp /dev/shm/pytest-clean-joint-20261204 -p no:cacheprovider \
  tests/scheduling tests/agentcache tests/agentbench/replay/test_transport.py \
  -k 'mori or serve_profile or scheduling or test_transport'
```

**`validate.py` passed 6/6** with its legacy import name bound to the packaged core in the validation process. [Validator log](/data/zx/agent-kvc/.worktrees/clean-joint-20261204/results/clean-joint-validation/validate.log:1)

```bash
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 taskset -c 56-95 \
  /data/zx-envs/agentinfer-vllm-0.31.0/bin/python -B -c \
  'import runpy, sys; from pathlib import Path; from agentinfer.scheduling.clean_joint import core; target = Path("../../results/clean-joint-20261203").resolve(); sys.path.insert(0, str(target)); sys.modules["clean_joint_core"] = core; runpy.run_path(str(target / "validate.py"), run_name="__main__")'
```

**Ruff passed on the worktree files** and `git diff --check` passed. The separate Ruff run on historical `sim_engine.py` reported five pre-existing findings outside the permitted import edit. [Worktree Ruff](/data/zx/agent-kvc/.worktrees/clean-joint-20261204/results/clean-joint-validation/ruff.log:1) [Diff check](/data/zx/agent-kvc/.worktrees/clean-joint-20261204/results/clean-joint-validation/diff-check.log:1) [Historical baseline](/data/zx/agent-kvc/.worktrees/clean-joint-20261204/results/clean-joint-validation/ruff-historical-baseline.log:1) [Historical Ruff](/data/zx/agent-kvc/.worktrees/clean-joint-20261204/results/clean-joint-validation/ruff-historical.log:1)

```bash
ruff_bin=/data/zx/.cache/pre-commit/repo69h7lh6d/py_env-python3.12/bin/ruff
git ls-files -m -o --exclude-standard -z -- '*.py' |
  xargs -0 "$ruff_bin" check --no-cache --config pyproject.toml
"$ruff_bin" check --no-cache --config pyproject.toml --output-format concise \
  ../../results/clean-joint-20261203/sim_engine.py
git diff --check
bash -n results/clean-joint-stage-a/run_gpu_ab_ready.sh
bash results/clean-joint-stage-a/run_gpu_ab_ready.sh --dry-run --gpu-id 4
```

### Files changed

- Core: `agentinfer/scheduling/clean_joint/{__init__,config,core,strategy}.py`
- EngineCore and telemetry: `agentinfer/agentcache/mori/{admission_api,bridge,clean_joint,clean_joint_scheduler,connector,hiradix,ipc,kv_cache_manager,offload,policy_trace,schedule_batch,scheduler}.py`
- CLI and replay: `agentinfer/agentcache/entrypoints/cli/{mori_serve,serve_profile}.py`, `agentinfer/agentbench/replay/transport.py`
- Tests: `tests/scheduling/test_clean_joint_strategy.py`, `tests/agentcache/mori/test_clean_joint_native.py`
- Paired harness: `results/clean-joint-stage-a/{run_gpu_ab_ready.sh,extract_gpu_ab.py,stage-a.patch}`
- Validation artifacts: `results/clean-joint-validation/{pytest,focused,validate,ruff,ruff-historical,ruff-historical-baseline,diff-check,harness-check,harness-dry-run}.log`
- Outside the worktree: [historical `sim_engine.py`](/data/zx/agent-kvc/results/clean-joint-20261203/sim_engine.py:11), import only.