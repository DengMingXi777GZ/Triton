# 24 周课程地图：从 tile 到 serving

## 使用方式

- 标准投入：每周 12–15 小时，其中 65% 写代码，15% 测量/profile，10% 读一手资料，10% 写复盘/讲解。
- 每周节奏：`预测 → 实现 → correctness gate → benchmark → profile → 一次优化 → 复盘`。
- 任何周可以延长；不要带着错误 benchmark 或未解释的数值误差前进。
- 每周额外 45 分钟观察 vLLM/Triton issue 与 PR。先学习 maintainer 如何定义问题，不急着抢 issue。

## Phase 0：建立可相信的反馈环（Week 0）

| 周 | 核心问题 | 实践与产物 | Gate |
|---|---|---|---|
| 0 | 我的代码究竟跑在哪一层？ | 修复 WSL GPU；隔离环境；运行 doctor；记录 CPU/GPU/driver/Torch/Triton；完成 Lab 00 | 能画出 Python → Triton JIT → TTIR/TTGIR → LLVM/PTX → GPU；环境诊断可复现 |

## Phase 1：GPU 与 Triton 基础（Week 1–4）

| 周 | 核心问题 | Quest | Gate / 可展示产物 |
|---|---|---|---|
| 1 | program 如何覆盖数据？ | Lab 01 vector add；Triton Puzzles 1–4；stride/mask/tail | 8 种 edge shape 全过；报告 p20/median/p80 与有效 GB/s |
| 2 | broadcast、reduction、布局如何落到地址？ | Puzzles 5–9；row sum、broadcast add；故意制造越界并用 interpreter/debug ops 定位 | 能手算任意 program 的 offset/mask；解释 contiguous/coalesced |
| 3 | 数值稳定性为什么是 kernel 设计的一部分？ | 实现 naive → stable → fused softmax；测试极值、非 2 次幂、FP16/FP32 | 与 PyTorch 对齐；解释 online max/sum 与误差容限 |
| 4 | tiling 如何产生数据复用？ | 从 naive matmul 到 blocked matmul；grouped program ordering；官方 matmul tutorial | 正确覆盖 odd M/N/K；用图解释 L2 reuse 与 tile trade-off |

Boss Fight 1：90 分钟从空文件实现 row-wise stable softmax，不看 solution；最后 10 分钟口述 grid、mask、reduction 与瓶颈。

Open-source runway：Week 2 起只观察当前 vLLM/Triton issue 与 review；Week 4 在最新 main 上复现一个真实问题并先发含环境、最小复现和测试计划的 comment。Week 5–8 尝试窄 test/docs/benchmark PR，让 review 周期尽早开始；kernel/perf PR 仍放在具备可信 benchmark 与真实硬件之后。

## Phase 2：性能工程（Week 5–8）

| 周 | 核心问题 | Quest | Gate / 可展示产物 |
|---|---|---|---|
| 5 | “快”如何被证伪？ | 建统一 benchmark harness；冷编译/热执行；shape/dtype 分层；roofline 估算 | 完成一份符合 `docs/03-benchmarking.md` 的报告 |
| 6 | GPU 时间花在哪里？ | Nsight Systems 先定热点；Nsight Compute 看 memory workload、occupancy、warp stall、roofline；compute-sanitizer | 对一个慢 kernel 提出 3 个假设，只改最大 limiter 并复测 |
| 7 | autotune 在搜索什么？ | matmul configs：BLOCK_M/N/K、warps、stages；缓存与 pruning；比较 cuBLAS/PyTorch | 画性能热图；解释至少两个 shape 的最优配置为何不同 |
| 8 | 调度与新硬件原语何时值得？ | group GEMM、persistent matmul/TMA 只做适配硬件分支；不支持则读 IR/profile | 写 4 页 `Matmul Optimization Case Study`，包含负结果 |

Boss Fight 2：给一个故意低效 kernel；45 分钟 profile，45 分钟只做一次优化，30 分钟写决策记录。分数看推理链，不看绝对加速比。

## Phase 3：Transformer kernel 套件（Week 9–12）

| 周 | 核心问题 | Quest | Gate / 可展示产物 |
|---|---|---|---|
| 9 | reduction + elementwise 怎样融合？ | RMSNorm forward；可选 backward；非连续/大 hidden size 的 fallback | 50+ 随机 case；与 PyTorch、torch.compile 比性能和显存 |
| 10 | 推理中的小算子为何仍重要？ | fused SwiGLU；RoPE；RoPE + KV-cache write 融合原型 | 至少一个融合减少 HBM round-trip，并用 profiler 证明 |
| 11 | 低精度真正难在哪里？ | per-token/per-channel quantize/dequantize；FP8/INT8；scale/饱和/误差分析 | 同时报 accuracy、GB/s/TFLOPS；明确硬件与 dtype 支持矩阵 |
| 12 | FlashAttention 为什么是 IO 算法？ | 从 PyTorch attention 到 tiled online softmax；读官方 fused attention 与论文 | 小 shape 正确；能推导不物化 N×N score 的内存收益 |

阶段产物 `KernelForge v0.1`：至少 vector add、softmax、matmul、RMSNorm、SwiGLU、RoPE 六个 op；每个都有 reference、tests、benchmark 和支持矩阵。

## Phase 4：PyTorch 与编译器集成（Week 13–15）

| 周 | 核心问题 | Quest | Gate / 可展示产物 |
|---|---|---|---|
| 13 | eager 快为什么不代表可组合？ | `torch.compile`、dynamic shapes、graph breaks；直接 Triton 调用 vs `torch.library.triton_op` | op 在 eager/compile 下正确；解释 guards、recompile、fullgraph |
| 14 | production custom op 需要哪些契约？ | fake/meta、CPU fallback、autograd、opcheck、mutation/alias schema | `torch.library.opcheck()` 通过；CI 有 CPU 与 GPU 分层 |
| 15 | 编译器怎样改变我的程序？ | dump TTIR/TTGIR/LLVM/PTX；读 MLIR dialect；用 interpreter/static/device assert 定位问题 | 选一个 kernel 做逐层 IR 注释；能分清 frontend/backend bug |

Boss Fight 3：给出 dynamic-shape 模型与一个 custom op；要求消除不必要 graph break，并证明没有只对单一 shape 特化。

## Phase 5：LLM 推理系统（Week 16–20）

| 周 | 核心问题 | Quest | Gate / 可展示产物 |
|---|---|---|---|
| 16 | 一次请求穿过 vLLM 哪些进程？ | trace API server → EngineCore → Scheduler/KV manager → GPU worker；阅读 V1 代码 | 输出调用路径图和 15 分钟讲解，不靠背名词 |
| 17 | KV cache 为什么像虚拟内存？ | 读 PagedAttention；写纯 Python block allocator、prefix sharing 与 fragmentation 仿真 | property tests 无泄漏/重复释放；画 workload 下的利用率 |
| 18 | continuous batching 如何改变延迟？ | 写 prefill/decode scheduler simulator；chunked prefill；优先级与抢占 | 同一 trace 下解释 TTFT/TPOT/throughput 三者冲突 |
| 19 | 单卡结论如何扩展？ | TP/PP/DP/EP/context parallel；NCCL collective microbench；首次云端双卡实验 | 计算参数、KV、激活和通信量；解释 compute/communication overlap |
| 20 | 生产 serving 怎样被度量和保护？ | `vllm serve` + `vllm bench serve`；负载扫 concurrency；goodput/SLO；OOM/故障注入 | 找到同时满足 TTFT/TPOT SLO 的最大并发；写容量建议 |

阶段产物 `ServingLab`：scheduler + KV simulator、可复现 workload、服务 benchmark 与一次从 kernel 到 E2E 的关联分析。

## Phase 6：作品集、开源与面试（Week 21–24）

| 周 | 核心问题 | Quest | Gate / 可展示产物 |
|---|---|---|---|
| 21 | 哪个问题值得优化？ | 从真实 issue/trace 选 capstone；写设计、baseline、成功/退出标准；先发 RFC/issue comment | maintainer/同伴能复述你的问题；scope < 500 LOC 或先走 RFC |
| 22 | 怎样交付可 review 的变化？ | 实现最小 patch、randomized tests、benchmark；按 review 拆 commit | 本地/上游相关 CI 通过；PR 描述含 before/after 与复现命令 |
| 23 | 加速能否迁移到真实硬件/服务？ | 第二次云端 H100/B200 复核；E2E tokens/s/TTFT/TPOT/显存；负结果也保留 | 不夸大单 GPU；明确适用/退化 shape 与置信区间 |
| 24 | 如何让面试官 3 分钟看到信号？ | 清理 README、演示视频/博客、简历 bullets；两轮 coding + 两轮 system/perf mock | 能从白板推导到 profile；每个简历数字可追到 artifact/commit |

## 并行补强轨（每周 2–3 小时）

Triton 不是 AI Infra 的全部。每周固定做一题 45 分钟通用 coding（写测试并口述复杂度），再做一次 45–90 分钟 C++/Linux 小练习；这些是大厂常见的独立 gate，不能用 kernel 项目替代。按阶段穿插：

- Week 1–4：array/hash/stack/queue；Linux process/file/network、Git、pytest、C++ value/reference/RAII。
- Week 5–8：binary search/tree/graph；C++ ownership、threads/atomics，CUDA memory model、streams/events、PTX。
- Week 9–12：heap/greedy/基础 DP；C++ templates/CMake，Transformer numerics、quantization、Flash/PagedAttention。
- Week 13–16：producer-consumer/concurrent queue；ABI、Ninja、FX/Dynamo/Inductor、MLIR/LLVM。
- Week 17–20：LRU/rate limiter/trace replay；asyncio/RPC、NCCL/RDMA、containers/Kubernetes/observability。
- Week 21–24：每周两场限时 coding + 一场 C++/concurrency 口述；design review、故障复盘与 system design。

## 毕业 rubric（不是“看完 24 周”）

每项 0–3 分，至少 24/30 且无 0 分：

1. Correctness：随机/边界/dtype/数值/错误输入。
2. Benchmark rigor：warmup、分布、环境、baseline、原始数据。
3. GPU reasoning：memory hierarchy、roofline、occupancy、profile 证据。
4. Kernel breadth：elementwise、reduction、matmul、attention/quantization。
5. PyTorch integration：compile、dynamic shape、custom op、fallback/test。
6. Inference systems：KV、scheduler、serving metrics、capacity。
7. Distributed awareness：parallelism 与 communication cost。
8. Production quality：CI、docs、failure handling、reproducibility。
9. Open source：issue/PR/review 互动。
10. Communication：设计、复盘、讲解、简历证据链。
