# 03 · 混合注意力“相变”与 Model β 物理执行底座

本文汇集 `vllm 0.31.0 (commit gdb9527a46)` 的源码级实测探针、混合模型相对于 Dense 模型的“相变”定量预测，以及唯一全票收敛的 **Model β** 底层执行架构。

---

## 1. J4 · 从 Dense 到 Hybrid Attention 的定量“相变”

混合注意力在物理上改变了三个量：**每 Program 驻留 KV 缩小（HBM 工作集并发数暴增）**、**入口峰值与活跃峰值分化（Gemma 入口放大 / Qwen 异步多槽）**、**重算/搬运比与前缀结构复杂化（$\kappa: 0 \to 1$）**。

### 1.1 同构口径容量与代价对照（Astra 在 `vllm 0.31.0` 上实测对齐）

基准配置：NVIDIA L20X `140 GiB`，示意 KV 池 `48 GiB HBM / 96 GiB DRAM`，TP=1 BF16 KV，对齐恢复边界 **`32,144` tokens**（`2009×16 = 41×784`）。

| 模型 | 架构与组几何 | 32K 冷入口 `G1` / 活跃峰值 / 停泊态（MiB/prog） | 48 GiB HBM 并发数 | HBM+DRAM 活跃集容量 | 刚度 $\kappa$ & $\Gamma = C/X$ |
|---|---|---:|---:|---:|---|
| **Llama-3.3-70B**（Dense） | 80L Full (`320 KiB/tok`) | `10,045 / 10,045 / 10,045` | **`4`** | `13–14` | $\kappa \approx 0$ |
| **Qwen3-Coder-30B-A3B**（Stage A） | 48L Full (`96 KiB/tok` BF16) | `3,013.5 / 3,013.5 / 3,013.5` | **`16`** | `48` | $\kappa \approx 0$，$\Gamma \approx 12\times$ |
| **Gemma-3 12B IT**（Stage B1） | 40 SWA-1024 + 8 Full（6 组，`1 MiB/槽`, `B=16`） | **`7,454`** (`K=1089`!) / `2,334` 稳态 / `2,329` | **`21`**（稳态，受冷入口卡） | `63` | **$\kappa = 1$**，$\Gamma \approx 69\text{–}138\times$ |
| **Qwen3.8-27B**（Stage B2） | 48 GDN + 16 Full（4 组，`49 MiB/槽`, `B=784`, `match=16`） | `2,156` / **`2,450`** (`p+9` 异步!) / `2,156` | **`20`** | `67–68` | **$\kappa = 1$**，$\Gamma \approx 150\text{–}310\times$ |

*(注：在 L20X 满卡实际启动下，Gemma KV 池实测约 **`104.18 GiB`**、Qwen 约 **`71.02 GiB`**，可容纳活跃并发数还会进一步扩大；Gemma 在 `32,768` tokens 下 `K=1089` 对应冷/稳态精确页数为 **`7,493 / 2,373`** 槽。)*

### 1.2 三重状态与单公式跨相变统一（可证伪假说）

- **Stage A SWE 32/16**（`11.46 GiB` 池）：$\Pi_{\text{HBM}} \approx 4.3$，受 HBM 容量严重死锁（算力欠饱和，`bs = 1.77`）；
- **满卡 L20X Hybrid SWE 32/16**（预测，待 B0 `D2` 实测检验）：工作集相对同参数规模 Dense 扩大 `3.7–5.2×`，且 12B/27B 稠密计算量是 3B-active A3B 的 `5–10×` → 系统处于 $\Pi \approx 0.37\text{–}0.48 < 1$ 的 **计算/混批干扰主导态**（外加 Gemma `K=1089` 入口脉冲）；此时 $\Delta J$ 自动以 $(1 - \iota_r(c))$ 决定最佳混批与关键路径，零缓存开销；
- **Hybrid 高并发 / 超长上下文态**（$N > N_{\text{mem}}^* \approx 33\text{–}43$ 并发 32K，或 AgentX `75K×32` 预计 $\Pi \approx 1.6\text{–}2.1$）：HBM 容量重新吃紧，但一旦越界不再是渐变退化，而是 **$\kappa = 1$ 悬崖**（丢 1 块 147 MiB GDN 或 1 块 SWA 尾部窗口造成 `~2 GiB` Full KV 成孤儿、`69–310×` 损失）；此时同一条 $\Delta J > 0$ 公式自动开启 `WS -> AS` 搬运权衡与 `AS -> Cold` 整闭包保护。

---

## 2. 为什么选择 **Model β** 作为唯一执行底座（对比 α 与 γ）

| 模型 | 架构边界 | `vllm 0.31.0` 源码判定 |
|---|---|---|
| **Model γ**（替换查表树，如 `mori/hiradix.py`） | 自研树替换 `HybridKVCacheCoordinator` | **否决**：必须重做多组不动点协商、`prefix_match_unit=16`、运行态 CoW `move_block_hashes`、null 空洞、同步 Mamba 哨兵，极易出现静默 logprob 漂移。 |
| **Model α**（`touch()`-Overlay） | 原生查表，上层靠 `BlockPool.touch()` 硬钉保留页 | **仅作历史硬 TTL 对照臂**：实证 **5 个硬伤**——(1) 移出自由队列导致 3 处容量门限误判满池并抢占 `running[-1]`；(2) 破坏 `reset_prefix_cache`；(3) 虚高 `get_usage()` 并诱发 CPU 池 `dropped_cpu_full`；(4) 钉住未哈希块破坏 `is_block_writable` 断言；(5) **Astra 探针实测**打破 cascade attention `block.ref_cnt == len(req_to_blocks)`（私有前缀被误判为公共前缀）。 |
| **Model β（三方锁定）** | **原生 `HybridKVCacheCoordinator` + `BlockPool` `ref_cnt` 权威；双视图 `UnifiedHybridRadix` + `HybridOccupancy` 接管 GPU & CPU 两级池 `popleft_n(n)` 淘汰选址与 Connector 写回** | **零冲突最优解**：`ref_cnt == 0` 缓存页全部留在 `free_block_queue` 内，原生容量计数、CoW、查找、reset、cascade 完全保真；上层基数树拥有 `100%` 淘汰次序与写回控制权。 |

---

## 3. 已源码核验的 `vllm 0.31.0 (gdb9527a46)` 关键事实与接缝契约

### 3.1 `BlockPool` 最窄接缝契约（GPU + CPU 两级池同步安装）
- **选址钩子**（`vllm/v1/core/block_pool.py:681-703`）：替换 `free_block_queue.popleft_n(n)`；**硬契约**：给定请求数量 `n`（含 `n=0`），从当前实际在队列中的槽位返回精确 `n` 个**互异、非 null、`ref_cnt == 0`** 的物理槽；保留后续 `evict_blocks`、hash 移除、ref 获取与统计逻辑。
- **内部事件回调**（公共 KV Events 不足，因 `move_block_hashes` 刻意不发公共事件）：必须挂接 `_insert_block_hash`、`_remove_cached_block_hashes`、`move_block_hashes(src, dst)`、实际入队/出队（从而自动跳过处于 `deferred_frees` 栅栏后 `ref_cnt >= 1` 的块）、`reset_prefix_cache`（先清 ledger 视图，再重置池，但保留在途 DMA 引用直到 ACK）。
- **淘汰队列分层与原子清理**：
  - `Bucket 0 (GARBAGE)`：$O(1)$ 侵入式链表收容未哈希块、同键冗余物理副本（`len(replicas) > 1`）、滑窗外死 SWA 与失效孤儿；
  - **闭包级原子失效**：当某 `ref_cnt == 0` 槽的弹出打破某闭包最后一处可用副本时，原子注销该不可用端点，保留共享主干，并**只对 `ref_cnt == 0` 的独占孤儿页**调 `block_pool.evict_blocks()` 剥离 hash 后移入 `Bucket 0`（**严禁**对 `ref_cnt > 0` 调 `evict_blocks()`，**严禁**对 `ref_cnt == 0` 调 `free_blocks()`）。
- **双视图职责分离（绝不镜像 `ref_cnt`）**：
  - `UnifiedHybridRadix` 按 `(tier, group_id, block_hash) -> set[block_id]` 管理前缀树与可恢复闭包端点；
  - `HybridOccupancy` 按 `(tier, block_id, alloc_gen)` 直接读取 `BlockPool` 的 `block.ref_cnt` 与在队状态，算去重物理并集、`bytes_excl(u)` 与已消费供给。

### 3.2 `#61281`、SWA `E+15` 孪生陷阱、`lazy_offload` 与三门限准入源码证据

1. **`#61281`（GDN 边界早释放）**：Astra CPU 探针实测 `remove_skipped_blocks("test", 785)` 使 4 组 refcount 变为 `[0,0,0,1]`（3 GDN + 1 Full），一分配立即销毁 GDN hash（`[False,False,False,True]`）。
   - **Model β 解法**：在 `build_connector_meta` 排空 `boundary_state_offloads` 前登记 live `(group_id, block_id, boundary_tokens)`；实现 `register_finished_partial_tail`（`base.py:600`，`scheduler.py:2982`）登记 1-token 结束源页并 **恒返回 `False`**（stock `SimpleCPUOffloadWorker` `finished_sending` 恒 `None`，返回 `True` 会永久卡死请求！）。**平时不靠 `touch()` 保热闭包，仅对在途 D2H/H2D（DMA-scoped）加 `touch()`！**
2. **SWA 孪生提前退休（`q = E + 15`）**：在 `retention_interval=0` 下，Gemma SWA 实际哈希边界为 $E = 16 \lfloor(P - 1)/16\rfloor$（实测 `P=2048` 保留 `[1008, 2032)` 而非 `[1024, 2048)`）；更致命的是，当 decode 推进到 **`q = E + 15`** 时，窗口第一页就会被 `remove_skipped_blocks` 放回队列（不是等到 `E + 1024`）！必须在缓存跨越 `E`（或外部加载 ACK）时立即向 `UnifiedHybridRadix` 登记 `[E-1024, E)`。
3. **`SimpleCPUOffloadScheduler` 必须以 `lazy_offload=False` 构造**：因为 `lazy_offload=True` 会关闭 CPU 协调器的 `enable_partial_hash_hits`；同时必须覆写两条原生 eager 写回路径（`offload/manager.py:676-735` 与 `1218-1257`）、实现 `has_pending_block_frees()` 防误抢占、并在 `schedule()` 退出清理失败候选的 `_pending_cpu_hits` 临时 CPU pin。
4. **`supports_divergent_local_hybrid_hits` 策略与 B3 路径**：B1/B2 保持 **`False`**（Astra 实测 `1568/784` 反例下 `True` 导致 SimpleCPU 返回 `0` 且不重试）；B3 “GPU Full + DRAM 纯 State” 采用 Astra 实证的双端点 `(L, T)` 适配器汇报 `ext = T - L > 0` 并透传常驻 Full `[0, T)`，在不改 DMA worker 的前提下保留 100% Full ID 仅搬运稀疏态。
5. **纯闭式无副作用 Quote 与 `G1/G2/G3`（含 `#65938` `R_park`）**：
   - 绝不推测调用 `MambaManager.get_num_blocks_to_allocate`（会污染 `_checkpoints`）；
   - **G1（预回收全 ISL，`kv_cache_manager.py:519-536`）**：$A_{\text{ISL}} + W + R_{\text{ISL}}^{\neg r} \le F_{\text{before}}$（Gemma 冷入口 $A_{\text{ISL}} = p + 5\min(p, K)$，$2\times 8192$ 异步下 $K = 1089$，`p=2048` 需 `7,493` 页）；
   - **G2（步长门限，`:552-576`）**：$A_{\text{step}} + W + R_{\text{step}}^{\neg r} \le F_{\text{after}}$（以 processed tokens `total_computed - in_flight` 结算 retire，计入零引用采用、CoW、lookahead）；
   - **G3（decode 增长，`scheduler.py:747`）**：$A_{\text{grow}} + R_{\text{grow}}^{\neg r} \le F_{\text{grow}}$（Qwen 异步对齐包络为 $p + N_{\text{gdn}}(1 + \text{max\_concurrent\_batches})$ = **`p + 9`**，不同于冷入口 `p+3`；`deferred_frees` 仍持 `ref >= 1` 已不在 `F` 中，切勿再减 `D_def`）；
   - **`R_park` 不重计**：已物理分配的目的地槽不再留在 `R_park` 中重复扣减，且所有请求推进时剔除自身可支出份额。
6. **无损并发前提与启动器卫生**：移除 V8 的 `mnbt % block_size == 0` 断言，公平扫参后冻结；原生对照必须使用原版 `vllm serve`（`mori_serve.py:48-62` 会静默覆写 connector）；必须显式传 `--prefix-match-unit 16`（默认 `None`）与 MTP 关闭（Replay 下 decode-tail LCP = 0，B2 严格零额外块）。
