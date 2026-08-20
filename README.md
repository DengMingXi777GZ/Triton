# Triton × AI Infra 求职训练营

这不是“看完一套视频”的课程，而是一条可验证的工程训练路径：写 kernel、证明正确、测出瓶颈、接进推理系统、把结果变成开源贡献和简历证据。

> 当前课程快照：2026-08-20；面向有 Python/工程基础、刚进入 AI Infra 的学习者。主线 24 周，每周 12–15 小时，约 300 小时。若每周只有 6–8 小时，保持顺序并把周期拉长，不要压缩实验。

## 先做这三步

1. 阅读 [本机环境与安装路线](docs/01-environment.md)。本机 WSL GPU 桥接目前会卡死，先修 P0；不要在现有 `base` Conda 环境继续叠包。
2. 即使 GPU 尚未修好，也可立即完成纯 Python 的 [Lab 00](labs/lab00_addressing/README.md)，然后拉取无 GPU 可运行的 Triton Puzzles。
3. 先执行 [前 7 天计划](docs/00-first-7-days.md)，再沿 [24 周课程地图](docs/02-curriculum.md) 前进；每周只有通过 gate 才进入下一周。

```powershell
python scripts/doctor.py
python -m pytest tests labs/lab00_addressing/test_solution.py --impl solution -q
python scripts/fetch_materials.py triton-puzzles
```

WSL GPU 修好并把仓库放进 WSL ext4 后：

```bash
bash scripts/bootstrap_wsl.sh
python -m pytest -q
```

CPU 课程依赖由 `uv.lock` 固定；bootstrap 再从 PyTorch 官方 CUDA 13.0 index 安装 `torch==2.13.0`，并用真实 Triton compile/launch smoke test 做最终兼容性 gate。

## 训练营的五条规则

1. **正确性先于性能。** 随机 shape、尾块、dtype、非连续输入、数值稳定性都要有测试。
2. **性能结论必须可复现。** 固定环境、warmup、原始样本、p20/median/p80、显式 baseline、冷/热启动分开。
3. **microbenchmark 不等于业务收益。** 最终要落到 TTFT、TPOT、吞吐、goodput、显存或成本。
4. **每次优化都写假设。** profile → 最大 limiter → 一次改动 → 重新测量；不要凭感觉堆参数。
5. **公开证据比“熟悉”两个字值钱。** 代码、测试、benchmark、profile、设计文档、review 记录和上游 PR 才能进入简历。

## 你最终要交付什么

- `KernelForge`：6–8 个 transformer 常用 Triton kernels，含 PyTorch reference、property tests、benchmark、Nsight 分析和 `torch.compile` 集成。
- `ServingLab`：可解释 continuous batching、KV block 管理与调度权衡的小型推理系统实验；能测 TTFT/TPOT/goodput。
- `vLLM Impact`：至少完成一次真实 issue 复现并提交 1 个 review-ready PR；目标是被上游接受，理想组合是 1 个测试/benchmark PR + 1 个 kernel/perf PR。合并时间由维护者决定，不作为不可控的毕业硬门槛。
- 一份硬件可复现的性能报告、一场 15 分钟技术讲解、一个经过 mock interview 的系统设计方案。

这些产物与当前岗位要求的映射见 [能力矩阵与简历路线](docs/04-career-portfolio.md)，vLLM 的切入方式见 [开源贡献 playbook](docs/05-vllm-contribution.md)。

## 目录

```text
coursekit/      可测试的性能计算辅助代码
docs/           课程、环境、资料、求职与贡献指南
labs/           小步实验；starter 与 reference solution 分开
projects/       三个作品集项目的规格与验收门槛
scripts/        环境诊断、教材快照和安装脚本
templates/      benchmark、设计、PR 与简历证据模板
artifacts/      你生成的日志、原始 benchmark 与 profiler 报告（默认不入库）
results/        精选的小型报告、图和聚合数据（进入作品集 Git）
materials/      固定上游提交的教材缓存（默认不入库）
```

## 一点点游戏感

- 每个 lab 是一个 Quest；通过测试得 10 XP，可信 benchmark 得 10 XP，200 字复盘得 5 XP。
- 每阶段有一次 Boss Fight：从空文件实现、profile、解释，不看答案。
- 100/250/450/700/1000 XP 分别解锁 `Tile Scout`、`Bandwidth Ranger`、`Kernel Smith`、`Serving Navigator`、`Infra Builder`。
- XP 只奖励证据，不奖励“看过”。卡住并写出高质量故障报告，同样有 5 XP——真实 infra 工作就是这样。

仓库还自带项目 skill `$triton-course-coach`。在 Codex 中说“用 `$triton-course-coach` 继续下一关”，它会读取当前 lab/gate，用逐级提示辅导、守住 correctness/benchmark 证据门槛，并按真实产物结算 XP；不会默认把 solution 直接贴出来。

## 对目标的现实校准

24 周可以把你从新手带到“有强作品集、能应对初中级 AI Infra/Kernels 面试并能向 vLLM 贡献”的状态；它不能诚实地保证你自动具备多年生产事故、数千卡集群或特定公司内部栈经验。课程用云端限时实验、开源 review 和系统设计补齐可模拟的部分，并明确留下需要在工作中积累的边界。
