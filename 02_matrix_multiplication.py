"""
Triton 进阶示例2: 矩阵乘法 (Matrix Multiplication)
展示了分块矩阵乘法的实现，是 Triton 最核心的应用之一
"""

import torch
import triton
import triton.language as tl


@triton.jit
def matmul_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """
    分块矩阵乘法 Kernel
    
    参数:
        a_ptr, b_ptr, c_ptr: A, B, C 矩阵的指针
        M, N, K: 矩阵维度 (A: MxK, B: KxN, C: MxN)
        stride_*: 各维度步长
        BLOCK_*: 分块大小
    """
    # 获取当前 block 的坐标
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    
    # 计算当前 block 在 C 矩阵中的起始位置
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    
    # 初始化累加器
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    
    # 分块循环计算
    for k in range(0, K, BLOCK_K):
        # 加载 A 矩阵的 block
        offs_k = k + tl.arange(0, BLOCK_K)
        a_ptrs = a_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
        a_mask = (offs_m[:, None] < M) & (offs_k[None, :] < K)
        a = tl.load(a_ptrs, mask=a_mask, other=0.0)
        
        # 加载 B 矩阵的 block
        b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn)
        b_mask = (offs_k[:, None] < K) & (offs_n[None, :] < N)
        b = tl.load(b_ptrs, mask=b_mask, other=0.0)
        
        # 矩阵乘法累加
        acc += tl.dot(a, b)
    
    # 将结果写回 C 矩阵
    c_ptrs = c_ptr + (offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn)
    c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(c_ptrs, acc, mask=c_mask)


def matmul(a: torch.Tensor, b: torch.Tensor):
    """
    使用 Triton 实现的矩阵乘法
    """
    # 确保输入在 GPU 上
    if not a.is_cuda:
        a = a.cuda()
    if not b.is_cuda:
        b = b.cuda()
    
    M, K = a.shape
    K2, N = b.shape
    assert K == K2, "矩阵维度不匹配"
    
    # 分配输出内存
    c = torch.empty((M, N), device=a.device, dtype=a.dtype)
    
    # 定义 block 大小
    BLOCK_M = 32
    BLOCK_N = 32
    BLOCK_K = 32
    
    # 计算 grid 大小
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    
    # 启动 kernel
    matmul_kernel[grid](
        a, b, c,
        M, N, K,
        a.stride(0), a.stride(1),
        b.stride(0), b.stride(1),
        c.stride(0), c.stride(1),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
    )
    
    return c


def test_matmul():
    """
    测试矩阵乘法
    """
    print("=" * 60)
    print("测试2: 矩阵乘法 (Matrix Multiplication)")
    print("=" * 60)
    
    # 创建测试数据 (确保是 2 的幂次便于分块)
    M, K, N = 512, 512, 512
    a = torch.randn((M, K), device='cuda', dtype=torch.float32)
    b = torch.randn((K, N), device='cuda', dtype=torch.float32)
    
    # PyTorch 参考结果
    output_torch = torch.matmul(a, b)
    
    # Triton 结果
    output_triton = matmul(a, b)
    
    # 验证结果
    max_diff = torch.max(torch.abs(output_torch - output_triton))
    print(f"矩阵维度: A({M}x{K}) @ B({K}x{N}) = C({M}x{N})")
    print(f"最大误差: {max_diff:.6f}")
    print(f"测试结果: {'✓ 通过' if max_diff < 1e-3 else '✗ 失败'}")
    
    # 性能基准测试
    print("\n性能对比:")
    ms_torch = triton.testing.do_bench(lambda: torch.matmul(a, b))
    ms_triton = triton.testing.do_bench(lambda: matmul(a, b))
    
    print(f"PyTorch: {ms_torch:.3f} ms")
    print(f"Triton:  {ms_triton:.3f} ms")
    print(f"加速比:  {ms_torch/ms_triton:.2f}x")
    print()


if __name__ == "__main__":
    if not torch.cuda.is_available():
        print("警告: CUDA 不可用，请在 GPU 环境下运行此示例")
    else:
        print(f"使用 GPU: {torch.cuda.get_device_name(0)}")
        test_matmul()
