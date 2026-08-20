# Lab 01：点亮第一个 GPU kernel

任务很小，但验收按生产标准来：正确、覆盖边界、可复现、能解释性能。

## Quest

1. 只编辑 `starter.py` 中的 kernel body，依次写出 `program_id → offsets → mask → load → add → store`。
2. 用 `--impl starter` 让测试加载你的实现，覆盖 `n=1/255/256/257/65539` 与 FP16/FP32。
3. 运行 benchmark；不要用单次 wall-clock，也不要把 JIT 首编译时间混进稳态延迟。
4. 计算最低字节流量，画出元素数与有效 GB/s 的关系，解释小 tensor 为什么慢。
5. 用 `TRITON_INTERPRET=1` 和一个很小的 shape 单步观察 offsets/mask；再在 GPU 上运行。

```text
python -m pytest labs/lab01_vector_add/test_solution.py --impl starter --run-gpu -q
python -m labs.lab01_vector_add.benchmark --impl starter
```

## 必答题

- grid、program、block size 分别决定什么？它们与 CUDA grid/block/thread 有何异同？
- 为什么 `BLOCK_SIZE` 是 `tl.constexpr`？
- 这个 kernel 的算术强度是多少 FLOP/byte？瓶颈预期是什么？
- 为什么“比 PyTorch 快 2 倍”没有 shape、dtype、GPU、统计方法时毫无意义？

## 性能门槛

没有固定的“必须快过 PyTorch”要求；门槛是结果可信：同一功耗/时钟状态，至少三种规模，报告 p20/median/p80，有 warmup，保存环境与原始 CSV。大 tensor 的有效带宽应呈现接近平台带宽上界的趋势，否则继续 profile。

## 通关奖励：20 XP + `Memory Cartographer` 徽章

原始数据先写入 `artifacts/lab01_vector_add.csv`；把聚合 CSV、一张图、环境摘要和 200 字结论整理到 `results/lab01/`，提交进自己的学习分支。大体积 profiler 文件留在 `artifacts/`，报告中保留复现命令与归档位置。
