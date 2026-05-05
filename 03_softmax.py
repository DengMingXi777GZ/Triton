"""
Triton 进阶示例3: Softmax
展示了在线 softmax 算法，这是深度学习中常用的算子
"""

import torch
import triton
import triton.language as tl


@triton.jit
def softmax_kernel(
    input_ptr, output_ptr,
    input_row_stride, output_row_stride,
    n_rows, n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    """
    Softmax Kernel - 每行计算 softmax
    使用 online softmax 算法避免数值溢出
    """
    # 获取当前处理的行
    row_idx = tl.program_id(0)
    
    # 计算当前行的起始位置
    row_start_ptr = input_ptr + row_idx * input_row_stride
    
    # 初始化最大值和累加和
    m_i = float("-inf")  # 当前最大值
    l_i = 0.0  # 累加和
    
    # 第一步：计算最大值 (用于数值稳定性)
    for block_start in range(0, n_cols, BLOCK_SIZE):
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_cols
        x = tl.load(row_start_ptr + offsets, mask=mask, other=float("-inf"))
        m_i = tl.maximum(m_i, tl.max(x, axis=0))
    
    # 第二步：计算 exp(x - max) 的和
    for block_start in range(0, n_cols, BLOCK_SIZE):
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_cols
        x = tl.load(row_start_ptr + offsets, mask=mask, other=0.0)
        z = tl.exp(x - m_i)
        l_i += tl.sum(z, axis=0)
    
    # 第三步：计算 softmax 并写回
    output_row_start_ptr = output_ptr + row_idx * output_row_stride
    for block_start in range(0, n_cols, BLOCK_SIZE):
        offsets = block_start + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_cols
        x = tl.load(row_start_ptr + offsets, mask=mask, other=0.0)
        z = tl.exp(x - m_i) / l_i
        tl.store(output_row_start_ptr + offsets, z, mask=mask)


def softmax(x: torch.Tensor):
    """
    使用 Triton 实现的 Softmax (按行)
    """
    if not x.is_cuda:
        x = x.cuda()
    
    n_rows, n_cols = x.shape
    output = torch.empty_like(x)
    
    # Block 大小 (通常是 warp 大小的倍数)
    BLOCK_SIZE = triton.next_power_of_2(n_cols)
    BLOCK_SIZE = min(BLOCK_SIZE, 2048)  # 限制最大大小
    
    # 每行使用一个 block
    grid = (n_rows,)
    
    softmax_kernel[grid](
        x, output,
        x.stride(0), output.stride(0),
        n_rows, n_cols,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    
    return output


def test_softmax():
    """
    测试 Softmax
    """
    print("=" * 60)
    print("测试3: Softmax")
    print("=" * 60)
    
    # 创建测试数据
    batch_size, num_classes = 256, 1024
    x = torch.randn((batch_size, num_classes), device='cuda', dtype=torch.float32)
    
    # PyTorch 参考结果
    output_torch = torch.softmax(x, dim=1)
    
    # Triton 结果
    output_triton = softmax(x)
    
    # 验证结果
    max_diff = torch.max(torch.abs(output_torch - output_triton))
    print(f"输入形状: ({batch_size}, {num_classes})")
    print(f"最大误差: {max_diff:.6f}")
    print(f"测试结果: {'✓ 通过' if max_diff < 1e-5 else '✗ 失败'}")
    
    # 性能基准测试
    print("\n性能对比:")
    ms_torch = triton.testing.do_bench(lambda: torch.softmax(x, dim=1))
    ms_triton = triton.testing.do_bench(lambda: softmax(x))
    
    print(f"PyTorch: {ms_torch:.3f} ms")
    print(f"Triton:  {ms_triton:.3f} ms")
    print(f"加速比:  {ms_torch/ms_triton:.2f}x")
    print()


if __name__ == "__main__":
    if not torch.cuda.is_available():
        print("警告: CUDA 不可用，请在 GPU 环境下运行此示例")
    else:
        print(f"使用 GPU: {torch.cuda.get_device_name(0)}")
        test_softmax()
