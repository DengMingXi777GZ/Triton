# 能力矩阵、作品集与简历路线

## 最优定位：T-shaped Inference Performance Engineer

对你的背景（Python、EE 硕士、AI Infra 新手），最高 ROI 不是一开始把自己包装成编译器专家，也不是只刷 Triton 题。建议主标签是：

> **AI Inference / Performance Engineer，具备 Triton kernel 深度，能把 microbenchmark 连接到 vLLM serving、分布式与成本。**

这条定位既利用 EE 的硬件/性能直觉，又保留 Python/系统工程入口。完成课程后可投：AI Infra Engineer、Inference Engineer、ML Systems/Performance Engineer、GPU Kernel Engineer（初中级）、vLLM/SGLang Runtime Engineer。纯 compiler backend/CUDA architecture senior 岗需要更长的 C++/MLIR/生产积累，作为第二阶段方向。

## 岗位反推（2026-08 快照）

[OpenAI GPT Infrastructure](https://openai.com/careers/software-engineer-gpt-infrastructure-san-francisco/) 同时要求：系统语言，Linux/network/storage/container/distributed，profiling/benchmark，GPU memory/interconnect/collectives，CUDA/ROCm/Triton/LLVM/MLIR，以及 vLLM/SGLang 和 sharding/parallelism。它还强调可重复验证、artifact provenance、regression 与 observability。

[OpenAI Inference Performance Optimization](https://openai.com/careers/software-engineer-inference-performance-optimization-san-francisco/) 把工作范围明确放在 application → model → fleet：由 microbenchmark 建 cost-to-serve 模型，权衡 latency、capacity、utilization、cost。

[NVIDIA Senior Software Engineer – AI Inference](https://nvidia.wd5.myworkdayjobs.com/en-US/NVIDIAExternalCareerSite/job/Senior-Software-Engineer---AI-Inference_JR2016392) 把 upstream vLLM/SGLang、benchmark/tests、batching/scheduling/KV paging、Python→C++/CUDA hot path、multi-GPU 列进职责/加分项；公开的 vLLM/Triton/NCCL PR 是直接信号。[NVIDIA 上海 Deep Learning Performance](https://nvidia.wd5.myworkdayjobs.com/en-US/NVIDIAExternalCareerSite/job/Deep-Learning-Performance-Software-Engineer_JR2004388) 还直接涉及 Triton CUDA TileIR backend，说明 C++/compiler 支线对中国岗位也有价值。

所以作品集必须跨越：

```text
correctness → kernel/profile → PyTorch integration → engine/SLO → distributed/reliability
```

只写一个“比 torch 快”的玩具 kernel 不足以支撑 AI Infra 叙事。

## 能力 → 可验证证据

| 能力 | 面试官要看的信号 | 本课程证据 |
|---|---|---|
| GPU/Triton | 能预测瓶颈、处理边界/数值、读 profile | KernelForge tests + roofline/Nsight case study |
| 性能方法 | 不 cherry-pick，能解释回退 | 原始 CSV、shape matrix、p20/median/p80、负结果 |
| PyTorch/compiler | dynamic shape、custom op、fallback、IR/debug | `triton_op` + opcheck + TTIR→PTX 注释 |
| LLM inference | KV、prefill/decode、batch/scheduler、quant/attention | ServingLab simulator + vLLM trace |
| Serving/SRE | TTFT/TPOT/goodput、capacity、failure/rollback | 负载曲线、SLO 最大并发、故障注入报告 |
| Distributed | TP/PP/DP/EP、collective cost、overlap | 双卡云实验 + communication model |
| 软件工程 | Linux、Git、CI、C++、测试、文档、可维护 API | 清洁 repo、CI、design doc、review-ready commits |
| 协作/开源 | 能理解 scope、响应 review、遵守规范 | upstream PR、issue reproduction、review log；accepted 是额外强信号 |
| 沟通 | 从需求到硬件讲清因果 | 4 页报告、15 分钟录屏/博客、mock interview |

## 三件作品足够，但要做深

### 1. KernelForge

不是 kernel 大杂烩。选择 6–8 个 transformer 常用 op，统一 correctness、benchmark、profile、fallback 和 PyTorch 集成。重点展示“如何知道什么时候优化完了”。完整规格见 [KernelForge](../projects/kernel_forge/README.md)。

### 2. ServingLab

把 PagedAttention/continuous batching 从名词变成可以修改 workload 的 simulator，再接真实 vLLM benchmark。重点展示 kernel 变快为何可能不改善 SLO。规格见 [ServingLab](../projects/serving_lab/README.md)。

### 3. vLLM Impact

课程可控目标是至少一次真实复现和一个 review-ready upstream PR；被接受是优先追求的高价值结果，但不把维护者排期当毕业硬门槛。先复现/测试/benchmark，再做小而清晰的 kernel/perf patch。重点展示能在别人的大仓库里协作，而不是 PR 数。规格见 [vLLM Impact](../projects/vllm_impact/README.md)。

## vLLM 共享代码值得吗？

值得，而且通常比自建一个无人使用的“mini vLLM”简历信号强，但前提是贡献真实解决维护者的问题：

- 高质量 issue reproduction、测试或 benchmark PR 就有价值，尤其对第一个贡献。
- kernel PR 必须带支持矩阵、fallback、随机/edge tests 与多个真实 shape；单一显卡的最好数字不够。
- 在 PR 描述中把 micro 收益与 E2E/适用路径分开，不夸张。
- 被 review 后的迭代、回答问题、补 regression tests，是协作能力证据；不要用大量低质量 AI 生成 PR 刷存在感。

详见 [vLLM contribution playbook](05-vllm-contribution.md)。

## 简历 bullet：数字必须可追溯

不要写：

> 熟悉 Triton、CUDA、vLLM，优化推理性能。

完成后按事实填空：

> Designed and integrated a Triton `<op>` kernel for `<model/workload>` on `<GPU>`, covering `<N>` randomized/edge configurations across `<dtypes>`; improved median kernel latency by `<X%>` vs `<current baseline>` on `<shape distribution>` with worst-case regression `<Y%>`, validated by `<Nsight evidence>`.

> Built a reproducible vLLM serving benchmark across concurrency `<range>` for `<model/GPU>`; identified `<bottleneck>` and increased SLO-compliant goodput by `<X%>` while holding p99 TTFT `<limit>` and TPOT `<limit>`, with raw traces and capacity model published.

> Contributed `<feature/fix>` to `vllm-project/vllm` (`PR #...`), adding `<tests/benchmark/fallback>`; addressed `<N>` review rounds and prevented regression on `<hardware/input domain>`.

每个数字维护一条证据链：`resume bullet → README table → raw artifact → exact command → git commit`。如果没有测量就不写数字；如果只在 RTX 5060 测过，就明确写 RTX 5060，不暗示 H100。

## 公开呈现顺序（招聘者 3 分钟路径）

1. Repo 首页：一句问题、一个可信结果表、一张结构图、三条复现命令。
2. `results/`：真实 shape、baseline、硬件、环境、原始数据。
3. `docs/case-study.md`：profile → hypothesis → change → outcome → limitations。
4. tests/CI：正确性与支持矩阵。
5. PR/blog/demo：展示沟通与 upstream 影响。

不要在首页堆 40 张 profiler 截图；先给结论与边界，证据可下钻。

## 求职节奏

- Week 1：建立公开 GitHub repo、英文 README 骨架与 weekly log，不等“学完”。
- Week 6：发布第一篇短文：如何证伪一次 vector/softmax 性能结论。
- Week 9：开始联系 2–3 位从业者做 20 分钟作品集 review；带具体问题，不求泛泛内推。
- Week 12：KernelForge v0.1 可展示，开始投实习/初级/相邻 infra 岗以校准面试差距。
- Week 4：在当前 main 复现一个上游 issue，先提交有环境、最小复现和测试计划的 comment。
- Week 6–8：尝试第一个窄 test/docs/benchmark PR，尽早给 review/merge 留时间；不要用 typo PR 刷量。
- Week 16：根据前一轮 review 选择第二个更深贡献；每周做一场 coding/performance mock。
- Week 20：ServingLab 完成，开始系统投递；按 JD 为四类角色调整项目排序。
- Week 24：capstone + upstream + 四场 mock 完成，集中投递与复盘漏斗。

用表格跟踪 `岗位 → JD 能力 → 现有证据 → 缺口 → 下一项最小行动`。拒绝/面试失败只更新能力模型，不用临时狂学一套新框架。

## 面试优先级

1. 手写/解释：indexing、reduction、stable softmax、blocked matmul、RMSNorm。
2. 性能推理：roofline、coalescing、occupancy、register/shared pressure、launch overhead、profile 流程。
3. 推理系统：prefill/decode、KV cache、continuous batching、TTFT/TPOT/goodput、quant/spec decode。
4. 分布式：TP/PP/DP/EP、all-reduce/all-gather/reduce-scatter、通信量与 overlap。
5. 工程：Linux、Python concurrency、C++ ownership/ABI、testing/CI、observability、rollout/rollback。
6. 系统设计：多租户 LLM serving、capacity/SLO、模型路由、故障与成本。

“我不知道，但我会先测 X 来区分 A/B”通常比猜一个硬件事实更强。性能岗的核心不是背 counter，而是建立可证伪的因果链。
