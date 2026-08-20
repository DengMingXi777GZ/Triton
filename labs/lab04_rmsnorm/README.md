# Lab 04：RMSNorm Kernel Smith

RMSNorm 是适合作品集的第一个 transformer op：有 reduction、mixed-precision accumulation、真实 hidden sizes、融合机会和明确的 PyTorch/vLLM 集成路径。

## Quest

1. 用数学式写出 reference；说明为什么 accumulation 用 FP32、输出再 cast。
2. 完成 starter；invalid tail lane 必须以 0 参与平方和，weight 的无效 lane 也不能越界。
3. 测 `[1,17,127,128,129,1024,4096,4097]` hidden sizes、1D/2D/3D、FP16/FP32；有 bf16 支持时补测。
4. 明确当前 wrapper 的 layout 合约。扩展支持 padded rows 时先写地址测试；不要假装支持任意转置。
5. 加 benchmark：PyTorch reference、`torch.nn.functional.rms_norm`（版本支持时）、Inductor、Triton。
6. 用 `torch.library.triton_op` 包装，添加 CPU fallback、fake/meta 与 opcheck；再考虑 fused residual/RMSNorm。

```text
python -m pytest labs/lab04_rmsnorm/test_solution.py --impl starter --run-gpu -q
```

## 性能叙事

单独 RMSNorm 通常偏带宽型；融合 residual 或 quantization 的价值来自减少中间 HBM round-trip。但融合也扩大 API/测试/寄存器压力。先在 trace 中确认相邻 ops 与占比，再决定融合。

## 通关奖励：40 XP + `Kernel Smith` 徽章

作品集 gate：至少 50 个 random cases、当前 baseline 的完整 shape table、一个 Nsight limiter 证据、一个明确回退区间、一个失败实验。
