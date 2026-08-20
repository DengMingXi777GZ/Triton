# Lab 00：在没有 GPU 时先练“地址直觉”

目标：把 Triton 里最常见的三件事变成肌肉记忆：stride、program/block、mask。

## 任务

1. 在 `starter.py` 实现 `offset_2d`。不要假定连续内存；用显式 stride。
2. 实现 `program_offsets`。例如 `n=10, BLOCK=4, pid=2` 时，offset 是 `[8,9,10,11]`，mask 是 `[T,T,F,F]`。
3. 计算 `C=A+B` 的最低算法流量：读 A、读 B、写 C。先不考虑 cache 和 write allocate。
4. 用环境变量让测试加载你的 `starter`；通过后再看参考答案。

```text
python -m pytest labs/lab00_addressing/test_solution.py --impl starter -q
```

## 口述检查（面试式）

- 为什么 shape 不能唯一决定地址计算？
- mask 防止的是什么；为什么不能只把 grid 向下取整？
- 向量加法更可能是 memory-bound 还是 compute-bound？如何用数据证明？

## 通关奖励：10 XP

在 `results/learning-log.md` 写下三句话：一个新概念、一个错误、一个可以测量的假设。
