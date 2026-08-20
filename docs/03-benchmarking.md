# Benchmark 与 Profiling 规范

一条性能结论只有在别人能复现、能反驳、能看见适用边界时才有价值。以下规范适用于每个 lab、作品集和 PR。

## 1. 先写实验问题

每次实验在跑代码前写四行：

1. **Hypothesis**：例如“融合 RMSNorm + residual 可少一次读写，hidden=4096 的 decode 小 batch 会更快”。
2. **Primary metric**：kernel median latency、GB/s 或 TFLOP/s；服务则是指定 SLO 下的 goodput。
3. **Baselines**：PyTorch eager、`torch.compile`/Inductor、vendor library、上游原实现。
4. **Exit criterion**：例如“若任一真实 shape 回退 >3%，或 E2E 收益 <1%，不合入”。

## 2. Correctness gate

性能计时前必须通过：

- 有独立 reference，不能拿同一实现的另一条路径互相证明。
- shape 覆盖 tiny、非对齐、2 次幂边界两侧、真实模型分布和最大支持尺寸。
- dtype/设备/stride 支持矩阵明确；不支持的输入应安全 fallback 或清晰报错。
- 浮点容差基于误差模型说明，不能为了过测试随意放宽。
- reduction/attention/quantization 覆盖极端值、NaN/Inf 策略、溢出/下溢。
- 有 randomized/property tests；有 backward 时做 gradient check/opcheck。
- 用 compute-sanitizer 或相应工具检查至少一次越界/竞态风险。

## 3. 固定实验条件

每份结果保存：

```text
date, git commit, dirty status
GPU name + compute capability + memory
driver, CUDA/ROCm runtime, Torch, Triton, Python
power limit / clock policy（若可控）
shape, dtype, stride/layout, batch/concurrency
command, env vars, warmup/repetition, synchronization method
```

GPU 温度、boost/功耗、同卡其他进程会造成漂移。正式 A/B 在同一会话交错运行，至少重复三轮；不要拿周一的 A 与周五的 B 比。

## 4. 分开四种时间

- **Cold compile**：第一次 JIT/`torch.compile`/autotune；单独报告。
- **Warm compile/cache hit**：编译 cache 已存在的启动成本。
- **Kernel-only**：稳定态设备执行；用 CUDA event、`triton.testing.do_bench` 或 profiler。
- **End-to-end**：包含 Python/dispatcher、launch、传输、调度、网络等用户实际看到的路径。

异步 GPU 调用不能用普通 `time.perf_counter()` 包住后直接读数。必须使用设备 event 或在边界显式同步。同步策略要与 baseline 一致。

`triton.autotune` 会反复运行 kernel；若 kernel 修改输入/输出，使用 `reset_to_zero`、`restore_value` 或 hooks，避免 autotune 自己破坏正确性。把 tuning 时间与最佳配置写入 artifact。

## 5. Shape 是实验的一部分

不要只测漂亮方阵。最小矩阵：

- tiny/launch-bound、mid-size、large/steady-state；
- power-of-two 的 `-1 / exact / +1`；
- square、skinny-M、skinny-N、ragged-K；
- transformer 实际 hidden/head/vocab/MoE expert shape；
- prefill 与 decode 的不同 batch/sequence 分布；
- contiguous 与承诺支持的 strided layout。

报告几何平均或按真实 workload 加权的总体指标，同时保留逐 shape 表。不能用总体平均隐藏关键回退。

## 6. 最低流量与指标

带宽型 kernel：

```text
effective GB/s = algorithmic bytes / latency seconds / 1e9
```

算法字节数只计必须的读写，是 roofline 下界，不等于 profiler 观察到的 DRAM traffic。vector add FP32 最低为 `3 × n × 4` bytes。使用 `coursekit.effective_bandwidth_gbps` 保持计算一致。

计算型 kernel：

```text
TFLOP/s = FLOP count / latency seconds / 1e12
matmul FLOPs ≈ 2 × M × N × K
arithmetic intensity = FLOPs / algorithmic bytes
```

同时给 latency；TFLOP/s 会让小 shape 看起来很差，却可能正是 decode latency 的关键路径。

延迟不要只报最快值。课程默认 `p20 / median / p80`；服务再报 `p90/p99`。`min` 可用于接近无干扰硬件上限，但不能冒充典型延迟。

## 7. Profile 的顺序

遵循 APOD：Assess → Parallelize → Optimize → Deploy。一次只追最大 limiter。

1. Nsight Systems：确认端到端热点、CPU gap、launch、sync、communication；先确定“该优化哪个 kernel”。
2. Nsight Compute：看 Speed of Light/roofline、memory workload、occupancy、warp stall、register/shared memory、source correlation。
3. 改一件事；立即在完整 shape matrix 上复测。保留负结果。

常用命令（按本机工具版本校对参数）：

```bash
nsys profile -o artifacts/run --trace=cuda,nvtx python your_benchmark.py
ncu --set full --target-processes all -o artifacts/kernel python your_benchmark.py
compute-sanitizer --tool memcheck python your_test.py
TRITON_PRINT_AUTOTUNING=1 python your_benchmark.py
```

编译器定位：

```bash
TRITON_INTERPRET=1 python minimal_repro.py
MLIR_ENABLE_DUMP=kernel_name python minimal_repro.py
LLVM_IR_ENABLE_DUMP=1 python minimal_repro.py
TRITON_REPRODUCER_PATH=artifacts/repro.mlir python minimal_repro.py
```

WSL 的 profiler/NVML/Unified Memory 支持有额外限制；正式报告注明是在 WSL、容器还是裸 Linux 运行。

## 8. 从 micro 到 serving

kernel 提速不能直接换算成 tokens/s。先测 op 在 trace 中的时间占比，再做 A/B 服务实验。至少记录：

- request/output/total token throughput；
- TTFT（首 token）、TPOT（除首 token后的每 token 时间）、ITL、E2E latency；
- p50/p90/p99 与失败率；
- 在 TTFT/TPOT SLO 下的 goodput；
- GPU utilization、显存/KV cache 使用、batch/concurrency、功耗（可得时）；
- 模型、输入/输出长度分布、sampling/spec-decode 配置。

vLLM 的 TPOT 定义为 `(E2E - TTFT) / (output_tokens - 1)`；speculative decoding 下 ITL 与 TPOT 可能显著不同。比较系统时看公式和测量点，不只看指标名字。

## 9. 报告模板

每个结论至少有下表：

| shape/dtype | baseline median | candidate median | delta | p20–p80 | GB/s/TFLOP/s | correctness |
|---|---:|---:|---:|---:|---:|---|
| ... | ... | ... | ... | ... | ... | pass |

然后回答：

1. 最大 limiter 原来是什么？哪条 profiler 证据支持？
2. 修改改变了数据流、指令、occupancy 或 launch 的哪一项？
3. 哪些 shape 提升、持平、回退？为什么？
4. 编译/内存/复杂度成本是多少？
5. micro 收益在 E2E 中占多少；是否达到 exit criterion？

使用 [实验记录模板](../templates/experiment.md) 开始，不要实验结束后凭记忆补写。

## 常见“假加速”

- 忘记同步；A 计了同步、B 没计。
- 只测 JIT 后的 candidate，却把 baseline 首编译算进去。
- 输出未被使用，编译器删除或跳过工作。
- 输入不同、精度/语义不同、使用 in-place 改坏后续迭代。
- autotune 在被累加的输出上运行。
- 只选对自己有利的 shape 或最快一次。
- GPU 尚在升温/降频，或同卡有其他进程。
- Triton 快了 30%，但该 op 只占 E2E 1%。
- 与老旧 baseline 比，忽略当前 Inductor/vendor kernel。
- 把消费卡结果外推到 H100/B200，或把 WSL 结果外推到裸 Linux。

权威入口：[Triton testing API](https://triton-lang.org/main/python-api/triton.testing.html)、[NVIDIA Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)、[CUDA Best Practices](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)、[vLLM Benchmark CLI](https://docs.vllm.ai/en/latest/benchmarking/cli/)。
