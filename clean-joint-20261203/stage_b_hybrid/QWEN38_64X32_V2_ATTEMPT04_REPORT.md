# Qwen3.8-27B AgentX 64/32 · CleanJoint Stage B v2.3.7 Attempt 04

**Attempt 04 not run.** Probe 05 did not pass the required gates. `probe-v2-qwen38-05.parity-audit.log:1-12` `stage-b-v237-qwen38-worker.log:1-2`.

## Run contract

```bash
/usr/bin/gpu run -G 3 -t 30m -- /data/zx-envs/agentinfer-vllm-0.31.0/bin/python /data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe_qwen38_v2.py 05
```

`probe-v2-qwen38-05.preflight.log:1-48`

## Probe 05 parity

Physical GPU 3. Scheduler exit=1. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-05.launch.log:1-199`  
external_restore_observed=FAIL (False). `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-05/generation-host.json:1-185`  
both_full_boundaries_external=FAIL (False). `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-05/generation-host.json:1-185`  
identical_continuation=PASS (True). `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-05/generation-host.json:1-185`  
distinct_cold_outputs=PASS (True). `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-05/generation-host.json:1-185`  
usable_gpu_slots=PASS (1483). `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-05/ready.metrics:567-567`  
Checks passed=3/5. Probe contract verified=True. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-05/contract.json:1-16`  
Guard polls=105, errors=0, stalls at 180s=0, foreign=[], unresolved=[]. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-05.checkpoints.jsonl:1-106`  
Terminal release=True. Clean worktree=True. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-05.terminal-audit.log:1-8`  
Follow-up release=True. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-05.post-release-gpu.log:1-2`  
Child exits={"generation-host": 0, "engine": 0}. `/data/zx/agent-kvc/results/clean-joint-20261203/stage_b_hybrid/probe-v2-qwen38-05/process-exits.json:1-4`  
Parity gate FAIL.  


| Branch | Prompt tokens | Continuation tokens | Pressure requests | Cold / post-pressure cached tokens | External hit tokens | H2D blocks |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 12558 | 16 | 12 | 0 / 12,544 | 12,544 | 19 |
| 2 | 12556 | 16 | 12 | 0 / 0 | 0 | 0 |

Shared boundary measured 12,544 tokens. `probe-v2-qwen38-05/generation-host.json:1-185`.

GPU release evidence `probe-v2-qwen38-05.terminal-audit.log:1-8` `probe-v2-qwen38-05.terminal-gpu-verification.log:1-2` `probe-v2-qwen38-05.post-release-gpu.log:1-2`.

The 5 s guard recorded 105 polls, 89 with an owned GPU PID. The longest interval was 6.921 s during teardown. Independent terminal and follow-up NVML queries on the reserved GPU UUID both returned empty compute and graphics PID lists. The preflight and terminal worktree checks recorded clean revision `21e26082afcafd729cf2967ebb2155d0406622af`. `probe-v2-qwen38-05.checkpoints.jsonl:1-106` `probe-v2-qwen38-05.checkpoints.jsonl:104-106` `probe-v2-qwen38-05.terminal-gpu-verification.log:1-2` `probe-v2-qwen38-05.post-release-gpu.log:1-2` `probe-v2-qwen38-05.preflight.log:1-4` `probe-v2-qwen38-05.terminal-audit.log:1-4`.

## Failure evidence

The branch checker exited 0 and wrote the parity receipt. The probe wrapper asserted on the two false aggregate gates and `gpu run` returned 1. `probe-v2-qwen38-05.launch.log:194-199` `probe_qwen38_v2.py:142-151`.

### Comparison with passing Probe 04


| Branch | Probe 05 cached tokens after pressure | External hit tokens 05 / 04 | H2D blocks 05 / 04 | External hit tokens / H2D blocks Δ | Evidence |
| --- | --- | --- | --- | --- | --- |
| 1 | 12,544 | 12,544 / 12,544 | 19 / 19 | +0 / +0 | `probe-v2-qwen38-05/generation-host.json:61-82` `probe-v2-qwen38-04/generation-host.json:61-82` |
| 2 | 0 | 0 / 12,544 | 0 / 19 | -12,544 / -19 | `probe-v2-qwen38-05/generation-host.json:141-162` `probe-v2-qwen38-04/generation-host.json:141-162` |

Branch 2 returned zero cached tokens and created 12,544 cache tokens. Its continuation matched the cold control. Both external restore counters stayed flat, so the branch failed the external-restore and full-boundary checks. `probe-v2-qwen38-05/generation-host.json:141-165` `../../qwen38-agentx64-mori-20261201/check_host_branches.py:65-82`.

## Replay validation

Replay metrics, trace, and pairing deltas against Att03, Att02, Att01, MORI 11, MORI 04, MORI 05, MORI 08, PT, and Vanilla are unavailable because Attempt 04 was gated on a passing probe. `probe-v2-qwen38-05.parity-audit.log:1-12` `stage-b-v237-qwen38-worker.log:1-2`.
