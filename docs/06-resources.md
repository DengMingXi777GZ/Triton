# 资料地图：少而精，按问题读取

筛选原则：官方文档/源码/论文优先；第三方材料只在它明显改善练习反馈时使用。课程复现基线锁在 **Triton 3.7.1**，在线 `main` 只用于查新。API、编译 pipeline 和硬件支持会变，不要把旧博客当规范。

> 这里的 Triton 指 `triton-lang` GPU 编程语言/编译器，不是 NVIDIA Triton Inference Server。

## 必读主线

### 0. 心智模型（Week 0–1）

1. [Triton Programming Guide: Introduction](https://triton-lang.org/main/programming-guide/chapter-1/introduction.html) — 当前 blocked SPMD 模型。
2. [OpenAI: Introducing Triton](https://openai.com/index/triton/) — DRAM/SRAM/ALU 与 tile 直觉；2021 年文章的 API/后端细节已过时，只取模型。
3. [CUDA Programming Model](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/programming-model.html) — SM、warp、grid/block、memory hierarchy。
4. [CUDA Best Practices](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/) — coalescing、occupancy、shared memory、APOD。
5. [Roofline 原论文页面](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.html) — 先会用 FLOPs/byte 判断方向，再谈调参。

选读：[Triton MAPL 2019 paper](https://research.ibm.com/publications/triton-an-intermediate-language-and-compiler-for-tiled-neural-network-computations)，理解 tile abstraction 与编译器动机；不用于当前 API。

### 1. 语言与第一批 kernels（Week 1–4）

按官方建议顺序走 [Triton tutorials](https://triton-lang.org/main/getting-started/tutorials/)：

1. [Vector Addition](https://triton-lang.org/main/getting-started/tutorials/01-vector-add.html)
2. [Fused Softmax](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html)
3. [Matrix Multiplication](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html)
4. [Low-Memory Dropout](https://triton-lang.org/main/getting-started/tutorials/04-low-memory-dropout.html)
5. [Layer Normalization](https://triton-lang.org/main/getting-started/tutorials/05-layer-norm.html)

查阅而非通读：[Triton semantics](https://triton-lang.org/main/python-api/triton-semantics.html)、[core API](https://triton-lang.org/main/python-api/triton.html)、[language API](https://triton-lang.org/main/python-api/triton.language.html)。类型提升/broadcast 与 Python/NumPy 不完全相同，遇到“代码看似对、结果怪”时先回这里。

强化练习：[GPU MODE Triton-Puzzles](https://github.com/gpu-mode/Triton-Puzzles)。它被官方 Triton README 推荐，interpreter 模式无 GPU 可运行，正反馈优于被动看教程。课程脚本已固定一个可复现提交。

### 2. Debug 与性能（Week 5–8）

- [Debugging Triton](https://triton-lang.org/main/programming-guide/chapter-3/debugging.html) — static/device print/assert、interpreter、sanitizer。interpreter 不原生支持 bf16，也不支持 pointer-chasing 间接 load。
- [Triton testing](https://triton-lang.org/main/python-api/triton.testing.html) — `do_bench`、`perf_report`、Proton timing。
- [`triton.autotune`](https://triton-lang.org/main/python-api/generated/triton.autotune.html) — 特别注意多次执行与有副作用的输出。
- [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) — roofline、memory workload、occupancy、stall。
- [Proton quickstart](https://github.com/triton-lang/triton/blob/main/third_party/proton/README.md) 与 [intra-kernel profiling](https://github.com/triton-lang/triton/blob/main/third_party/proton/docs/intra-kernel.md) — 高级阶段再用。

### 3. Transformer/新硬件（Week 9–12）

- [Fused Attention tutorial](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html) + [FlashAttention paper](https://arxiv.org/abs/2205.14135) — 先推导 IO，再读 kernel；不要把复制官方实现当作品集。
- [Grouped GEMM](https://triton-lang.org/main/getting-started/tutorials/08-grouped-gemm.html) — 对 MoE/设备端调度直接相关。
- [Persistent Matmul](https://triton-lang.org/main/getting-started/tutorials/09-persistent-matmul.html) — persistent/TMA/CLC/Proton。教程提示某些小 shared-memory GPU 会失败；按硬件分支学习。
- [Block-Scaled Matmul](https://triton-lang.org/main/getting-started/tutorials/10-block-scaled-matmul.html) — FP4/FP8，仅在支持第五代 Tensor Core/CC10 或 AMD CDNA4 时必做。
- [Blackwell Tuning Guide](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html) — 本机 RTX 5060/SM12.0 的架构选读；实际支持仍由具体 wheel/kernel 决定。

本机 8 GiB Blackwell 能做小尺寸实验，却不能替代数据中心 B200 的 HBM/互联/功耗结论。

### 4. PyTorch 生产集成（Week 13–15）

- [User-Defined Triton Kernels with torch.compile](https://docs.pytorch.org/tutorials/recipes/torch_compile_user_defined_triton_kernel_tutorial.html) — `triton_op`、`wrap_triton`、dynamic shapes、autograd、CPU fallback；高求职 ROI。
- [Custom C++/CUDA Operators](https://docs.pytorch.org/tutorials/advanced/cpp_custom_ops.html) — schema、fake/meta、`opcheck`。
- [Triton debugging/hacking knobs](https://github.com/triton-lang/triton#tips-for-hacking) — TTIR/TTGIR/LLVM dump、reproducer、override。
- [MLIR LangRef](https://mlir.llvm.org/docs/LangRef/) 与 [Toy tutorial](https://mlir.llvm.org/docs/Tutorials/Toy/Ch-1/) — 只补理解 Triton IR 所需章节。

当前 NVIDIA pipeline 大致是 `Python AST → TTIR → TTGIR → LLVM IR → PTX → cubin`；AMD 则落到 AMDGCN/HSACO。这是 backend/version-dependent 实现，不是永恒的语言规范。源码入口：[JIT frontend](https://github.com/triton-lang/triton/blob/main/python/triton/runtime/jit.py)、[compiler orchestration](https://github.com/triton-lang/triton/blob/main/python/triton/compiler/compiler.py)、[dialect docs](https://triton-lang.org/main/dialects/dialects.html)。

### 5. vLLM 与 serving（Week 16–20）

- [vLLM Architecture Overview](https://docs.vllm.ai/en/latest/design/arch_overview/) — 进程、EngineCore、worker、parallel ranks。
- [PagedAttention paper](https://arxiv.org/abs/2309.06180) — KV block 管理与 sharing 的原始动机；论文 benchmark 是历史结果，不可冒充当前版本。
- [vLLM Benchmark CLI](https://docs.vllm.ai/en/latest/benchmarking/cli/) — TTFT/TPOT/ITL/E2E 的测量点和公式。
- [Parallelism and Scaling](https://docs.vllm.ai/en/latest/serving/parallelism_scaling/) — TP/PP/DP/EP 等按当前版本查阅。
- [vLLM contributing](https://docs.vllm.ai/en/latest/contributing/) — 所有 PR 前重新阅读。

## 固定教材快照

```bash
python scripts/fetch_materials.py triton-puzzles
python scripts/fetch_materials.py triton-upstream
python scripts/fetch_materials.py vllm-upstream
```

`triton-upstream` 固定 v3.7.1；另外两个固定 2026-08-20 核验提交。第三方源码保持自身 Git/许可证，不提交到你的作品集仓库。每月做一次“版本雷达”：读 Triton/PyTorch/vLLM release notes，只有当现有实验全绿并有明确收益时才升级 snapshot。

## 后期选修，不要提前分心

- [Triton Conference 2025 videos](https://www.youtube.com/playlist?list=PLc_vA1r0qoiQqCdWFDUDqI90oY5EjfGuO) — 完成基础后追工业前沿。
- [Gluon tutorials](https://triton-lang.org/main/getting-started/tutorials/gluon/index.html) — 显式 layout/data movement/asynchrony 的实验前沿；要求已经熟悉 Triton，且不少内容面向 Hopper/Blackwell。
- [Meta TritonBench](https://github.com/meta-pytorch/tritonbench) — 真实 operator 回归，但环境重、默认 nightly；单独 venv + 固定 commit。
- [triton-lang/kernels](https://github.com/triton-lang/kernels) — 官方组织下的新 kernel 仓库，适合跟踪/code reading，成熟度与 API 需按 commit 判断。
- AMD 路线：[ROCm workload optimization](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/optimization/workload-optimization.html) 与 ROCm profiler；只有明确投 AMD/异构岗位时替换 NVIDIA profiler 支线。

## 明确跳过

- 不按明星数复制十几个第三方 kernel repo。
- 不把旧版本博客中的 benchmark 数字、API 或“比 cuBLAS 快”当当前事实。
- 不在基础阶段深入 PTX 每条指令、TMA/warp specialization/Gluon；先能 profile 普通 kernel。
- 不把刷完 tutorial 数量作为进度。一个带严谨证据的 RMSNorm 项目比十个复制 notebook 更有简历价值。
