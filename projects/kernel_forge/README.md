# Project 1：KernelForge

## 一句话

构建一个小而可信的 transformer kernel 套件，证明你能从数值契约一路做到 PyTorch 集成、profile、性能回归与硬件 fallback。

## 推荐 op

必做：stable softmax、blocked matmul、RMSNorm、SwiGLU、RoPE、一个 quantize/dequantize。二选一：简化 attention、grouped GEMM/MoE。vector add 只作为校准，不算主作品。

## 每个 op 的统一接口

```text
reference.py       独立 PyTorch reference
kernel.py          Triton implementation + safe fallback
op.py              triton_op/custom-op integration
test_correctness.py
benchmark.py
results/<gpu>.csv  或外部 artifact 链接
README.md          contract/support/performance/limitations
```

## 验收

- 至少 50 个随机/edge configurations；shape/dtype/stride/architecture 明确。
- PyTorch eager 与 `torch.compile` 下正确；适用时通过 opcheck/autograd。
- 对比当前 PyTorch eager、Inductor/vendor baseline，不拿旧实现垫底。
- 报 cold compile、warm dispatch、kernel-only；含 p20/median/p80。
- 至少两个 op 有 Nsight case study；至少保留一个失败优化。
- CI 的 CPU 层验证 API/reference；GPU 层可在受控 runner/手工 artifact 验证。
- 一张总表展示提升/回退，绝不只放最佳数字。

## 差异化建议

不要把“复刻 FlashAttention”作为唯一亮点，太常见且容易变成抄教程。更高信号选题是：真实 vLLM path 中一个小融合（如 RoPE + KV write）、动态 quantization + reduction、或多实现 dispatch/support matrix；它更接近生产约束。
