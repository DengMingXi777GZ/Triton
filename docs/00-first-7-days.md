# 你的前 7 天：先拿到第一段正反馈

目标不是“学完 GPU”，而是拿到一条完整证据链：预测一个 kernel → 写对 → 测对 → 解释一个性能现象。每天约 90–150 分钟。

## Day 1：地图与地址（现在即可）

```powershell
python scripts/doctor.py
python -m pytest labs/lab00_addressing/test_solution.py --impl starter -q
```

完成 Lab 00 starter，不看 solution；画出 `n=10, block=4` 的三个 programs。读 programming guide introduction。日志写：为什么 shape 不等于地址、mask 保护什么、vector add 最低流量。

## Day 2：修反馈环

按 [环境路线 P0](01-environment.md) 保存 WSL 工作、`wsl --shutdown`、完整重启并验证 `nvidia-smi -L`。不要在 WSL 装 Linux display driver，也不要修补 Conda base。为 Day 3 准备固定教材：

```text
python scripts/fetch_materials.py triton-upstream
```

如果仍阻塞：整理 10 行故障报告，同时继续 materials 中的 Triton-Puzzles 概念题/阅读；阻塞环境不等于停止学习。

## Day 3：先预测，再写 vector add

读官方 `materials/triton-upstream/python/tutorials/01-vector-add.py`，但先关闭文件，回答：

- grid 是多少？tail program 的 offsets/mask 是什么？
- FP32 每元素最低读写多少 bytes？预期 memory-bound 还是 compute-bound？
- 小 `n` 为什么不可能跑满带宽？

然后在 Lab 01 starter 自己实现。

## Day 4：Correctness day

在已通过严格 doctor 的 Linux GPU 环境：

```text
python -m pytest labs/lab01_vector_add/test_solution.py --impl starter --run-gpu -q
```

先故意删掉 mask，观察哪个 shape 抓住 bug；再恢复。用 `TRITON_INTERPRET=1` 在极小 shape 打印 offsets。

## Day 5：Measurement day

运行 benchmark，保存 CSV。分别解释：JIT cold、warm dispatch、kernel-only。画 `n → effective GB/s`；报告 p20/median/p80，不挑 min。

```bash
python -m labs.lab01_vector_add.benchmark --impl starter
```

## Day 6：Profile day

先用 Nsight Systems 判断 launch/CPU gap，再对一个代表 shape 用 Nsight Compute。只回答一个问题：离 memory roofline 还有多远，最可能的当前 limiter 是什么？不要为了“必须优化”乱改 block size。

## Day 7：发布第一份证据

用 [experiment template](../templates/experiment.md) 写 1–2 页：假设、环境、correctness、结果表/图、profile、限制、下一项实验。把它讲给一个人或录 5 分钟视频；对方能复述你的结论才算通过。

本周满分 50 XP：Lab 00 10、Lab 01 correctness 10、可信 benchmark 10、profile 10、复盘/讲解 10。卡在 WSL 但提交可复现故障报告可得 5 XP。
