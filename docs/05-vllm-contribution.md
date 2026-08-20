# vLLM 开源贡献 Playbook

这条路线的目标不是收集 PR 数，而是证明：你能在快速变化的大型推理系统里找到真实问题、与维护者对齐、交付可回归的修复，并对每个性能数字负责。

规则会变。每次开工前重新读 [vLLM Contributing](https://docs.vllm.ai/en/latest/contributing/)，本页只是 2026-08-20 的训练快照。

## 贡献梯度

### Level 0：侦察与复现

- 从 [Good first issues / selected onboarding tasks](https://github.com/vllm-project/vllm/contribute) 或自己遇到的问题开始。
- 搜索已有 issue/PR/讨论，确认没有重复和现任 owner。
- 在固定 commit、最小模型/shape 上复现；贴 `collect_env`、命令、期望/实际、最小日志。
- 找到相关 test、benchmark、design doc、CODEOWNERS/最近修改者。

产物：即使尚未改代码，一份 maintainer 能直接运行的 reproducer 也是有效贡献。

### Level 1：文档、测试、benchmark

优先选择有意义的系统性缺口，而不是单个 typo/busywork：

- 为已知 bug 增加 regression test；
- 补一个现有 kernel 的 edge shape/dtype/fallback coverage；
- 修正文档与当前行为的系统性偏差；
- 为性能 dashboard/benchmark 增加真实 workload 覆盖或结果比较。

这是熟悉 CI、风格、review 和 DCO 的最佳第一 PR，不“低级”。

### Level 2：窄 kernel/perf PR

适合完成 KernelForge 后：

- 已有 Triton kernel 的 correctness/support gap；
- 一个有 trace 证据的 hot-path fusion；
- quantization/MoE/RMSNorm/RoPE/KV write 等真实 shape 的退化区间；
- dispatch/support predicate/fallback 或 JIT warmup/regression coverage。

先写 issue comment：硬件、版本、shape、baseline、初测与计划。不要先写 500 行再问维护者要不要。

### Level 3：Core / scheduler / KV / distributed

适合完成 ServingLab 后：batching、chunked prefill、KV paging/prefix/offload、metrics/observability、parallel/distributed correctness。这里的错误影响面大；先写 design/RFC，带 workload 与 failure model。架构变化超过约 500 LOC（不含 kernel/data/config/test）时，上游明确期待 RFC issue。

## Issue 选择评分卡

每项 0–2，至少 8/12 再投入：

1. 本机/可负担云硬件能否稳定复现？
2. acceptance criterion 是否可写成 test/metric？
3. 是否与最近活跃 maintainer/roadmap 对齐？
4. 是否没有被认领或重复 PR？
5. 两周内能否交付 reviewable vertical slice？
6. 是否补强你当前缺口，而非重复第七个相同 kernel？

对 8 GiB RTX 5060，优先 correctness/dispatch/small-model/benchmark 工具；H100-only FP8/TMA、multi-node 或大模型问题只有预先拿到云预算和 maintainer 对齐才选。

## 开发环境

Python-only 修改可复用官方预编译 artifacts：

```bash
git clone https://github.com/vllm-project/vllm.git
cd vllm
uv venv --python 3.12 --seed
source .venv/bin/activate
VLLM_USE_PRECOMPILED=1 uv pip install --editable . --torch-backend=auto
uv pip install 'pre-commit>=4.5.1'
pre-commit install
```

改 C++/CUDA/kernel 时不能用 Python-only build。按当日 GPU installation 安装匹配 Torch/build dependencies，再 editable full build；使用 incremental compilation、`MAX_JOBS`、ccache/sccache 缩短循环。不要把本课程 venv 和 vLLM dev venv 混在一起。

## 先建立 baseline

提交前至少有：

```text
upstream commit + dirty state
collect_env / GPU / driver / Torch / CUDA / Triton
minimal correctness command
microbenchmark raw data and current baseline
real model/path evidence when claiming E2E impact
success and rollback criterion
```

性能 PR 的 shape 由真实模型/路径决定；同时覆盖 tiny/odd/boundary/large。对新 fast path 明确 architecture/version gate 与 fallback。不要只在一张卡、一个 shape 上写“up to 2x”。

## Kernel PR 硬门槛

当前官方贡献指南要求/建议：

- custom kernel 有 PyTorch schema 和一个或多个实现；
- 返回 Tensor 的 custom op 有 Python meta/fake function，以支持 dynamic dims；
- 用 `torch.library.opcheck()` 验证注册与 meta；
- C++ signature 变化同步 schema；
- unit + integration tests、文档、lint；
- 使用 incremental compilation workflow；
- >500 LOC 架构变化先 RFC。

此外按本课程标准补齐：随机/edge/dtype/stride、数值容差、unsupported fallback、当前 baseline、p20/median/p80、回退区间、原始 artifact、必要时 compute-sanitizer/Nsight。

vLLM 的 `CustomOp`、`torch.compile`/Inductor、vLLM IR 和 provider dispatch 正在演进。先读当前 [CustomOp design](https://docs.vllm.ai/en/latest/design/custom_op/)、[vLLM IR](https://docs.vllm.ai/en/latest/design/vllm_ir/) 与目标文件的最近 PR，不根据旧教程猜接入点。

## Commit、DCO 与 AI 辅助

所有 commit 必须同意 DCO 并含 `Signed-off-by`：

```bash
git commit -s -m "[Kernel] Explain the measured change"
```

上游当前明确禁止“pure agent PR”：人类提交者必须逐行 review、理解、端到端验证并运行相关测试。AI 对代码有非平凡帮助时：

1. 在 PR 描述中披露 AI-generated/assisted code；
2. commit 用 `Co-authored-by:` 等 trailer 标注；
3. 你仍对正确性、测试、文档、许可证和所有 review 回复负责。

本课程/AI 给出的 starter、建议或代码若进入 vLLM PR，不要隐瞒。最安全做法是你重新推导、改写、测试每行，并按当时政策明确披露。

## PR 结构

标题用规定分类：`[Bugfix]`、`[CI/Build]`、`[Doc]`、`[Model]`、`[Frontend]`、`[Kernel]`、`[Core]`、`[Hardware][Vendor]` 等。

描述按 [PR template](../templates/pr-description.md) 写：why、最小 change、correctness、performance、support/fallback、复现命令。推荐 commit 顺序：

1. regression test/reproducer；
2. minimal implementation；
3. benchmark/docs（若不适合与实现同 commit）。

避免混入格式化、重命名、依赖升级。大 PR 很难 review，也让性能归因不清。

## Review 与 CI 礼仪

- 回复每条 comment；不理解/不同意时给 evidence 并询问，不要机械“done”。
- upstream 说明 reviewer 通常在分配后每 2–3 天更新；7 天无 review 可礼貌 ping。
- 新 contributor 不能假设所有昂贵 CI 自动跑。ready/approved 后按权限使用 `/ci run`、`/ci retry`、`/amd-ci ...`；不要用无意义 force-push 消耗队列。
- rebase/修改 kernel 后复跑相关 correctness/benchmark，更新数据与 commit。
- 同时开放 PR 有上限（当前无 write 权限 contributor 上限 6）；课程阶段保持 1–2 个高质量进行中即可。

## 三种高信号首贡献方案

1. **Kernel coverage PR**：找到现有 Triton op 未覆盖的 odd/boundary/dtype，先证明 bug/回退，再补最小 test/fix。
2. **Benchmark/regression PR**：把真实模型 shape/SLO 场景纳入持续 benchmark，或修复结果比较/可复现元数据。
3. **Documented performance investigation**：某个 suspected optimization 最终无收益，但给出高质量 reproducer/profile 并关闭错误方向；若代码不需要改，issue/comment 同样可建立声誉。

不建议第一个 PR 就碰当前 `good first issue` 里需要特定 PTX/INT4/B200 的任务，仅因标签好看。标签是入口，不是难度保证。

## 何时能写进简历

- merged/accepted：可写 “contributed ... PR #”；数字仍要限定硬件/shape。
- open but actively reviewed：可列公开作品链接，写 “proposed/implemented”，不能写 upstreamed。
- closed/rejected：可转成 case study，说明假设为何被证伪；不写成项目采用。
- issue reproduction/review：可在项目页展示协作证据，但简历主 bullet 优先 merged impact。
