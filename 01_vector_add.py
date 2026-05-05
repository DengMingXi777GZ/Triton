"""
Triton 入门示例1: 向量加法 (Vector Addition)
这是学习 Triton 最基础的示例，展示了如何编写简单的 GPU 算子
"""

import torch
import triton
import triton.language as tl


@triton.jit
def vector_add_kernel(
    x_ptr,  # 输入张量 x 的指针
    y_ptr,  # 输入张量 y 的指针
    output_ptr,  # 输出张量的指针
    n_elements,  # 元素总数
    BLOCK_SIZE: tl.constexpr,  # 每个 block 处理的元素数量
):
    """
    向量加法的 Triton Kernel
    每个 program 处理一个 block 的数据
    """
    # 获取当前 program ID (即 block ID)
    pid = tl.program_id(axis=0)
    
    # 计算当前 block 需要处理的元素范围
    block_start = pid * BLOCK_SIZE
    offsets = block_start + tl.arange(0, BLOCK_SIZE)
    
    # 创建 mask 防止越界访问
    mask = offsets < n_elements
    
    # 从全局内存加载数据
    x = tl.load(x_ptr + offsets, mask=mask)
    y = tl.load(y_ptr + offsets, mask=mask)
    
    # 执行加法运算
    output = x + y
    
    # 将结果写回全局内存
    tl.store(output_ptr + offsets, output, mask=mask)


def vector_add(x: torch.Tensor, y: torch.Tensor):
    """
    使用 Triton 实现的向量加法
    """
    # 确保输入在 GPU 上
    if not x.is_cuda:
        x = x.cuda()
    if not y.is_cuda:
        y = y.cuda()
    
    output = torch.empty_like(x)
    
    # 元素总数
    n_elements = output.numel()
    
    # 定义 block 大小 (通常是 2 的幂次，如 1024)
    BLOCK_SIZE = 1024
    
    # 计算 grid 大小
    grid = lambda meta: (triton.cdiv(n_elements, meta['BLOCK_SIZE']),) #cdiv向上整除法
    
    # 启动 kernel
    vector_add_ kernel[grid](x, y, output, n_elements, BLOCK_SIZE=BLOCK_SIZE)
    
    return output


def test_vector_add():
    """
    测试向量加法
    """
    print("=" * 60)
    print("测试1: 向量加法 (Vector Addition)")
    print("=" * 60)
    
    # 创建测试数据
    size = 98432
    x = torch.rand(size, device='cuda')
    y = torch.rand(size, device='cuda')
    
    # PyTorch 参考结果
    output_torch = x + y
    
    # Triton 结果
    output_triton = vector_add(x, y)
    
    # 验证结果
    max_diff = torch.max(torch.abs(output_torch - output_triton))
    print(f"输入大小: {size}")
    print(f"最大误差: {max_diff:.6f}")
    print(f"测试结果: {'✓ 通过' if max_diff < 1e-5 else '✗ 失败'}")
    
    # 性能基准测试
    print("\n性能对比:")
    ms_torch = triton.testing.do_bench(lambda: x + y)
    ms_triton = triton.testing.do_bench(lambda: vector_add(x, y))
    
    print(f"PyTorch: {ms_torch:.3f} ms")
    print(f"Triton:  {ms_triton:.3f} ms")
    print(f"加速比:  {ms_torch/ms_triton:.2f}x")
    print()


if __name__ == "__main__":
    # 检查 CUDA 是否可用
    if not torch.cuda.is_available():
        print("警告: CUDA 不可用，请在 GPU 环境下运行此示例")
    else:
        print(f"使用 GPU: {torch.cuda.get_device_name(0)}")
        test_vector_add()
