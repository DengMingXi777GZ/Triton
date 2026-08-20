# AI Infra / Triton 面试训练

## 回答协议

性能题先说输入/硬件/目标，再推导流量或复杂度，提出 limiter 假设，最后说如何测。系统题先澄清 SLO/workload/cost，再做容量与 failure model。遇到不知道的硬件细节，明确不确定并给区分实验；不要猜 counter 名字。

## 每周 coding drills

每周分两条线，不要只刷 kernel：一题 45 分钟通用 DS&A/C++ gate，再做一题 45–75 分钟 GPU/系统题。前者按 `可编译代码 + tests + 复杂度 + edge cases` 评分；后者按证据链评分。

通用题按阶段轮换：array/hash/queue → binary search/tree/graph → heap/greedy/DP → producer-consumer/concurrent queue/LRU/rate limiter。C++ 必须覆盖 RAII、move/ownership、线程同步、atomics/memory ordering 与简单 CMake；Linux 必须能调 process/file/socket、日志和资源限制。

GPU/系统题：

1. 给 `n` 与 block，手算 pid/offset/mask，写 vector add/AXPY。
2. 写 row sum/max，处理非 2 次幂和 stride。
3. 从 naive 推导 stable softmax；解释 online softmax。
4. 画 blocked matmul 的 M/N/K tiles 与 grouped ordering。
5. 写 RMSNorm，讨论 FP32 accumulation、fallback 与融合。
6. 设计 RoPE + KV write 或 activation + quant fusion 的 contract/tests。
7. 找出一段 benchmark 的异步计时、JIT、cherry-pick 错误。
8. 给 Nsight 摘要，按证据选下一项唯一改动。

评分：正确性 40%、边界/数值 20%、性能推理 25%、沟通 15%。仅写出语法但不能解释内存流量不算通过。

## 高频口述清单

### GPU / Triton

- Triton program 与 CUDA thread block 的抽象差异是什么？
- coalescing、L1/L2/shared/register 分别怎样影响一个 kernel？
- arithmetic intensity/roofline 如何指导优化？
- occupancy 低一定坏吗？register pressure 与 ILP 如何权衡？
- `tl.constexpr`、autotune key、num_warps/num_stages 决定什么？
- 如何 debug wrong answer、越界、race、compiler failure、performance regression？

### Transformer / serving

- prefill 与 decode 的计算/内存特征为何不同？
- KV cache 大小如何从 layer/head/dtype/sequence/batch 推导？
- PagedAttention 解决什么浪费；block size 的 trade-off？
- continuous batching/chunked prefill 怎样影响 TTFT 与 TPOT？
- quantization 的 scale/granularity 如何影响精度、带宽和 tensor core？
- speculative decoding 下 ITL 与 TPOT 为什么可能不同？

### Distributed / production

- TP/PP/DP/EP 分别切什么；通信 volume/latency 怎么算？
- all-reduce、all-gather、reduce-scatter 用在哪；如何 overlap？
- 怎样定义 goodput、capacity、admission control 和 overload behavior？
- 如何 rollout 一个新 kernel：gating、canary、observability、fallback、rollback？
- 某次 tokens/s 下降如何从 fleet → server → engine → kernel 缩小范围？

## 四场毕业 mock

1. **Kernel coding（60 分钟）**：stable softmax 或 RMSNorm，从 contract 到 tests。
2. **Performance debug（60 分钟）**：给 trace/counters/shape table，找假 benchmark并选下一项实验。
3. **Inference system design（75 分钟）**：设计多租户 LLM serving，给 workload/SLO/GPU budget，覆盖 routing、KV、batching、capacity、failure。
4. **Project deep dive（45 分钟）**：面试官攻击你简历数字、baseline、限制、review decision；每个数字必须能下钻。

每场录音并只修一个最大弱点。两周后用不同输入重测，避免背答案。

## System design 练习题

- 8×H100 节点上部署 70B 模型，SLO 为 p99 TTFT/TPOT；如何选 parallelism 与 admission control？
- 长上下文/短输出 workload 的 KV 与 prefill 如何拆分？何时考虑 disaggregated prefill？
- 新 Triton RMSNorm micro 快 25%，但 tokens/s 只快 0.5%；是否上线，下一步测什么？
- 多租户模型服务如何处理 cache isolation、priority、noisy neighbor、failure/rollback？
- 如何建从 microbench 到 cost-to-serve 的性能模型，并持续校准？
