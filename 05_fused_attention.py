"""
Triton 高级示例5: Flash Attention 简化版
展示了如何融合多个算子以减少内存访问，这是大模型优化的核心技术
"""

import torch
import triton
import triton.language as tl


@triton.jit
def flash_attention_fwd_kernel(
    Q, K, V, Out,
    stride_qb, stride_qh, stride_qm, stride_qk,
    stride_kb, stride_kh, stride_kn, stride_kk,
    stride_vb, stride_vh, stride_vk, stride_vn,
    stride_ob, stride_oh, stride_om, stride_on,
    B, H, M, N, K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """
    简化的 Flash Attention Forward Kernel
    
    核心思想: 分块计算 attention，避免存储完整的 attention 矩阵
    """
    # 获取当前 block 位置
    block_idx_m = tl.program_id(0)
    batch_head_idx = tl.program_id(1)
    
    # 解算 batch 和 head 索引
    batch_idx = batch_head_idx // H
    head_idx = batch_head_idx % H
    
    # 计算 offset
    q_offset = batch_idx * stride_qb + head_idx * stride_qh
    k_offset = batch_idx * stride_kb + head_idx * stride_kh
    v_offset = batch_idx * stride_vb + head_idx * stride_vh
    o_offset = batch_idx * stride_ob + head_idx * stride_oh
    
    # 当前 block 的 Q 行范围
    start_m = block_idx_m * BLOCK_M
    offs_m = start_m + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    
    # 初始化输出累加器
    acc = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)
    
    # 在线 softmax 变量
    m_i = tl.zeros((BLOCK_M,), dtype=tl.float32) - float("inf")  # 最大值
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)  # 累加和
    
    # 加载 Q block
    q_ptrs = Q + q_offset + (offs_m[:, None] * stride_qm + offs_k[None, :] * stride_qk)
    q_mask = (offs_m[:, None] < M) & (offs_k[None, :] < K)
    q = tl.load(q_ptrs, mask=q_mask, other=0.0)
    
    # 遍历 K, V 的 blocks
    for start_n in range(0, N, BLOCK_N):
        # 加载 K block (转置用于计算 QK^T)
        k_ptrs = K + k_offset + (offs_n[None, :] * stride_kn + offs_k[:, None] * stride_kk)
        k_mask = (offs_n[None, :] < N) & (offs_k[:, None] < K)
        k = tl.load(k_ptrs, mask=k_mask, other=0.0)
        
        # 计算 QK^T
        qk = tl.dot(q, k)
        
        # 计算 softmax 的分子 (online softmax)
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp(qk - m_ij[:, None])
        l_ij = tl.sum(p, axis=1)
        
        # 更新 acc (在线 softmax)
        alpha = tl.exp(m_i - m_ij)
        acc = acc * alpha[:, None]
        
        # 加载 V block
        v_ptrs = V + v_offset + (offs_n[:, None] * stride_vk + offs_k[None, :] * stride_vn)
        v_mask = (offs_n[:, None] < N) & (offs_k[None, :] < K)
        v = tl.load(v_ptrs, mask=v_mask, other=0.0)
        
        # 计算 PV 并累加
        acc += tl.dot(p.to(v.dtype), v)
        
        # 更新统计量
        l_i = l_i * alpha + l_ij
        m_i = m_ij
        
        # 更新 offsets
        offs_n += BLOCK_N
    
    # 最终归一化
    acc = acc / l_i[:, None]
    
    # 写回结果
    o_ptrs = Out + o_offset + (offs_m[:, None] * stride_om + offs_k[None, :] * stride_on)
    o_mask = (offs_m[:, None] < M) & (offs_k[None, :] < K)
    tl.store(o_ptrs, acc, mask=o_mask)


def flash_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
    """
    使用 Triton 实现的简化版 Flash Attention
    
    参数:
        q: (batch, n_heads, seq_len, head_dim) 查询张量
        k: (batch, n_heads, seq_len, head_dim) 键张量
        v: (batch, n_heads, seq_len, head_dim) 值张量
    """
    if not q.is_cuda:
        q, k, v = q.cuda(), k.cuda(), v.cuda()
    
    batch, n_heads, seq_len, head_dim = q.shape
    
    # 分配输出
    output = torch.empty_like(q)
    
    # 配置 block 大小
    BLOCK_M = 64
    BLOCK_N = 64
    BLOCK_K = head_dim
    
    # 计算 grid
    grid = (triton.cdiv(seq_len, BLOCK_M), batch * n_heads)
    
    # 启动 kernel
    flash_attention_fwd_kernel[grid](
        q, k, v, output,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        output.stride(0), output.stride(1), output.stride(2), output.stride(3),
        batch, n_heads, seq_len, seq_len, head_dim,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
    )
    
    return output


def test_flash_attention():
    """
    测试 Flash Attention
    """
    print("=" * 60)
    print("测试5: Flash Attention (简化版)")
    print("=" * 60)
    
    # 创建测试数据
    batch = 2
    n_heads = 8
    seq_len = 512
    head_dim = 64
    
    q = torch.randn((batch, n_heads, seq_len, head_dim), device='cuda', dtype=torch.float32)
    k = torch.randn((batch, n_heads, seq_len, head_dim), device='cuda', dtype=torch.float32)
    v = torch.randn((batch, n_heads, seq_len, head_dim), device='cuda', dtype=torch.float32)
    
    # PyTorch 参考结果 (标准 attention)
    scores = torch.matmul(q, k.transpose(-2, -1)) / (head_dim ** 0.5)
    attn = torch.softmax(scores, dim=-1)
    output_torch = torch.matmul(attn, v)
    
    # Triton 结果
    output_triton = flash_attention(q, k, v)
    
    # 验证结果
    max_diff = torch.max(torch.abs(output_torch - output_triton))
    print(f"输入形状: ({batch}, {n_heads}, {seq_len}, {head_dim})")
    print(f"最大误差: {max_diff:.6f}")
    print(f"测试结果: {'✓ 通过' if max_diff < 1e-3 else '✗ 失败'}")
    
    # 性能基准测试
    print("\n性能对比:")
    def pytorch_attn():
        scores = torch.matmul(q, k.transpose(-2, -1)) / (head_dim ** 0.5)
        attn = torch.softmax(scores, dim=-1)
        return torch.matmul(attn, v)
    
    ms_torch = triton.testing.do_bench(pytorch_attn)
    ms_triton = triton.testing.do_bench(lambda: flash_attention(q, k, v))
    
    print(f"PyTorch: {ms_torch:.3f} ms")
    print(f"Triton:  {ms_triton:.3f} ms")
    print(f"加速比:  {ms_torch/ms_triton:.2f}x")
    print()


if __name__ == "__main__":
    if not torch.cuda.is_available():
        print("警告: CUDA 不可用，请在 GPU 环境下运行此示例")
    else:
        print(f"使用 GPU: {torch.cuda.get_device_name(0)}")
        test_flash_attention()
