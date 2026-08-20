# Lab 导航

| Lab | 周 | 主题 | 本地内容 | Gate |
|---|---:|---|---|---|
| 00 | 0 | stride/program/mask | CPU starter + solution + tests | 手算地址与最低流量 |
| 01 | 1 | vector add | Triton starter + solution + benchmark | edge shapes + GB/s 分布 |
| 02 | 3 | stable fused softmax | Triton starter + solution + tests | 数值稳定 + profile 假设 |
| 03 | 4–8 | blocked matmul/autotune | 固定的官方 tutorial snapshot | odd shapes + real-shape TFLOPS + Nsight |
| 04 | 9/13 | RMSNorm/custom op | Triton starter + solution + tests | random matrix + Inductor/opcheck |
| 05 | 10–12 | SwiGLU/RoPE/quant/attention | 在 KernelForge 项目中自建 | 至少一次可信融合 |
| 06 | 17 | KV block pool | CPU starter + solution + tests | allocation/refcount invariant |
| 07 | 18 | continuous batching | ServingLab simulator | TTFT/TPOT/goodput trade-off |
| 08 | 20 | vLLM serving benchmark | 官方 CLI + experiment template | SLO 最大并发 |
| 09 | 15 | compiler/IR | 上游 snapshot + minimal repro | Python→TTIR→TTGIR→PTX 注释 |
| 10 | 19 | distributed | 云端 NCCL/collective microbench | communication cost model |

Lab 03 前先运行 `python scripts/fetch_materials.py triton-upstream`。核心材料在 `materials/triton-upstream/python/tutorials/03-matrix-multiplication.py`。不要复制粘贴后宣称完成；按以下顺序重建：naive row-major → blocked K loop → grouped program ordering → autotune → fused epilogue，每一步都保留 correctness/performance diff。

Lab 05 故意不提供完整 solution。到了作品集阶段，问题定义、支持矩阵与实验设计本身就是考核；可以读上游实现，但需在 README 标明来源和你真正改变的部分。
