"""
Triton 进阶示例4: Layer Normalization
展示了如何实现一个完整的深度学习算子，包括均值、方差计算
"""

import torch
import triton
import triton.language as tl


@triton.jit
def layer_norm_kernel(
    input_ptr, weight_ptr, bias_ptr, output_ptr,
    mean_ptr, rstd_ptr,
    stride_m, stride_n,
    N,
    eps: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Layer Normalization Kernel
    
    公式: y = (x - mean) / sqrt(var + eps) * weight + bias
    """
    # 获取当前行
    row = tl.program_id(0)
    
    # 当前行的起始位置
    row_input_ptr = input_ptr + row * stride_m
    
    # 初始化累加器
    _mean = 0.0
    _var = 0.0
    
    # 第一步：计算均值
    for off in range(0, N, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        x = tl.load(row_input_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        _mean += tl.sum(x, axis=0)
    
    _mean = _mean / N
    
    # 第二步：计算方差
    for off in range(0, N, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        x = tl.load(row_input_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        diff = x - _mean
        _var += tl.sum(diff * diff, axis=0)
    
    _var = _var / N
    rstd = 1.0 / tl.sqrt(_var + eps)
    
    # 保存均值和倒数标准差 (用于反向传播)
    if mean_ptr is not None:
        tl.store(mean_ptr + row, _mean)
    if rstd_ptr is not None:
        tl.store(rstd_ptr + row, rstd)
    
    # 第三步：归一化并应用权重和偏置
    row_output_ptr = output_ptr + row * stride_m
    for off in range(0, N, BLOCK_SIZE):
        cols = off + tl.arange(0, BLOCK_SIZE)
        mask = cols < N
        x = tl.load(row_input_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        weight = tl.load(weight_ptr + cols, mask=mask, other=1.0)
        bias = tl.load(bias_ptr + cols, mask=mask, other=0.0)
        
        # Layer Norm 计算
        normalized = (x - _mean) * rstd
        output = normalized * weight + bias
        
        tl.store(row_output_ptr + cols, output, mask=mask)


def layer_norm(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps=1e-5):
    """
    使用 Triton 实现的 Layer Normalization
    """
    if not x.is_cuda:
        x = x.cuda()
    if not weight.is_cuda:
        weight = weight.cuda()
    if not bias.is_cuda:
        bias = bias.cuda()
    
    M, N = x.shape
    output = torch.empty_like(x)
    mean = torch.empty(M, device=x.device, dtype=torch.float32)
    rstd = torch.empty(M, device=x.device, dtype=torch.float32)
    
    # 确定 block 大小
    BLOCK_SIZE = triton.next_power_of_2(N)
    BLOCK_SIZE = min(BLOCK_SIZE, 4096)
    
    # 启动 kernel
    grid = (M,)
    layer_norm_kernel[grid](
        x, weight, bias, output,
        mean, rstd,
        x.stride(0), x.stride(1),
        N,
        eps=eps,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    
    return output, mean, rstd


def test_layer_norm():
    """
    测试 Layer Normalization
    """
    print("=" * 60)
    print("测试4: Layer Normalization")
    print("=" * 60)
    
    # 创建测试数据
    batch_size, hidden_dim = 256, 1024
    x = torch.randn((batch_size, hidden_dim), device='cuda', dtype=torch.float32)
    weight = torch.ones(hidden_dim, device='cuda', dtype=torch.float32)
    bias = torch.zeros(hidden_dim, device='cuda', dtype=torch.float32)
    
    # PyTorch 参考结果
    ln_torch = torch.nn.LayerNorm(hidden_dim, elementwise_affine=True, device='cuda')
    ln_torch.weight = torch.nn.Parameter(weight)
    ln_torch.bias = torch.nn.Parameter(bias)
    output_torch = ln_torch(x)
    
    # Triton 结果
    output_triton, _, _ = layer_norm(x, weight, bias)
    
    # 验证结果
    max_diff = torch.max(torch.abs(output_torch - output_triton))
    print(f"输入形状: ({batch_size}, {hidden_dim})")
    print(f"最大误差: {max_diff:.6f}")
    print(f"测试结果: {'✓ 通过' if max_diff < 1e-4 else '✗ 失败'}")
    
    # 性能基准测试
    print("\n性能对比:")
    ms_torch = triton.testing.do_bench(lambda: ln_torch(x))
    ms_triton = triton.testing.do_bench(lambda: layer_norm(x, weight, bias))
    
    print(f"PyTorch: {ms_torch:.3f} ms")
    print(f"Triton:  {ms_triton:.3f} ms")
    print(f"加速比:  {ms_torch/ms_triton:.2f}x")
    print()


if __name__ == "__main__":
    if not torch.cuda.is_available():
        print("警告: CUDA 不可用，请在 GPU 环境下运行此示例")
    else:
        print(f"使用 GPU: {torch.cuda.get_device_name(0)}")
        test_layer_norm()
