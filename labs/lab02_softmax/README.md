# Lab 02：Softmax 熔炉

这一关第一次把性能、reduction 与数值稳定性放在一起。PyTorch 的逐算子写法通常需要多次读取/写回整行；融合 kernel 目标是把中间值留在片上。

## Quest

1. 先写一个**错误但直观**的 `exp(x) / sum(exp(x))` reference，用 `[10000, 9999]` 观察溢出。
2. 在 `starter.py` 实现 subtract-max 的稳定 softmax。tail lane load 必须用 `-inf`，不能用 0。
3. 解释为何这个教学实现要求整行放进一个 program，以及 `next_power_of_2` 带来的 wasted lanes。
4. 扩充 tests：空行策略、NaN/Inf 策略、极大/极小值、padded row stride、非连续最后一维的明确拒绝。
5. 参考官方 tutorial 添加 benchmark，比较 PyTorch eager、`torch.compile` 与 Triton；按 `(rows, cols, dtype)` 报告，不挑单一最好 shape。

```text
python -m pytest labs/lab02_softmax/test_solution.py --impl starter --run-gpu -q
```

## Profile 假设

- 小行：launch overhead/低并行度占主导。
- 中等行：融合减少 HBM traffic，应明显受益。
- 很宽行：寄存器压力、occupancy 和单 program 上限开始主导。

用 Nsight Compute 验证，而不是把这三句当答案。记录何时应该 fallback 到 vendor/Inductor 或 multi-pass 实现。

## 通关奖励：30 XP + `Numerical Alchemist` 徽章

Boss 题：不看 solution，从空文件在 90 分钟内完成 stable softmax、5 个 edge tests 与 3 分钟口述。
