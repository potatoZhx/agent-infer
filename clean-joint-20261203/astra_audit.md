**判定：Go，仅做 Stage A 真机配对验证；No-Go，不能据此宣称提速 30% 或联合策略胜出。** SWE 上 `clean_joint_a` 比仅改请求调度快 0.20%，但平均 slot JCT 慢 0.27%，已错过原联合胜出门槛。下文未加目录的证据均在 `results/clean-joint-20261203/`。`matrix_index.json:10-42`

**1．泄漏与基线公平性。** 未见核心读取未来轮次。未来扰动测试通过，但只比较前 5 秒的两次准入，`future_oracle_reads` 也是常量。回放按当前 prompt 加计划输出全额预留；只有线上同样可见该 `max_tokens`，这一输入才具因果性。`validate.py:66-81`，`validation.log:1-11`，`sim_engine.py:289-299,719-727`

**−30.15% 高度依赖 relief 的等待模型。** 固定其余参数，按（冷等、宽限）计，模拟 relief 的 MK 为（0,0）1632.8 秒、（90,0）1609.5 秒、（0,12）2185.0 秒、（90,12）2317.7 秒。A 为 1618.9 秒，双关后优势仅 **0.85%**。模拟器在需要驱逐时按条件从请求到达计时，A 绕过此门控。Round 5 relief 关闭 aging，按 ACTING 时长占比、容量和可回收页原子准入。90/12 秒是拟合参数；真机收益中有多少来自调度，尚不可识别。`calibration.json:2626-2632,2779-2785,3238-3244,3391-3397`，`matrix_index.json:275-279`，`sim_engine.py:445-464,489-501`，`.worktrees/joint-sched-kvc-20261201/agentinfer/scheduling/mori_safe/strategy.py:127-173`，`results/joint-sched-kvc-local-20261201/ROUND5_PREREGISTERED_ANALYSIS_ADDENDUM.zh-CN.md:11-15`

**2．EngineCore 三大风险。**

1. 原生前缀块跨请求共享；按会话后缀计算释放量可能重复计页，必须核对物理块引用计数。`sim_engine.py:260-283`，`clean_joint_core.py:182-202`
2. 整段预留掩盖 chunked prefill 与 decode 增长竞争；逐步分配时需验证抢占、重算及回滚。`sim_engine.py:289-304,553-568`
3. DMA 完成前复用源页会破坏 KV；同时持锁选 victim 会拖慢调度，回放只记录 CPU 耗时。`sim_engine.py:380-407,508-522,680-689`，`clean_joint_core.py:263-280`

**3．拟预注册合同。** 同一 L20X UUID、vLLM 0.31.0、模型、容量及冻结轨迹；A 直接调用同一核心，B 用真实 Round 5 relief。SWE 32/16、AgentX 64/32 各做四对，AB/BA 各两对，每格冷启。须分别完成 2435/2151 个请求并逐一对齐，容量、DMA、回滚违例为零。以配对为单位，取 A/B 对数比的单侧 95% *t* 上界再取指数：SWE 的 MK、平均 slot JCT 均须 <1，P99 TTFT ≤1；AgentX 前两项均须 ≤1.01。任一失败即 No-Go。`ZERO_GPU_DIAGNOSTIC_REPORT.md:7-9`，`run_experiments.py:258-275`