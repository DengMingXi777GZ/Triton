"""Starter RMSNorm kernel. Complete the reduction and normalization."""

from __future__ import annotations

try:
    import torch
    import triton
    import triton.language as tl
except ImportError:
    torch = None
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def rmsnorm_kernel(
        x_ptr,
        weight_ptr,
        output_ptr,
        row_stride,
        n_cols,
        eps,
        BLOCK_SIZE: tl.constexpr,
    ):
        # TODO: derive row/column offsets and a tail mask. Load x as fp32, compute
        # mean(x^2), reciprocal sqrt, multiply weight, then store valid lanes.
        return


def rms_norm(x, weight, eps: float = 1e-6):
    if torch is None or triton is None:
        raise RuntimeError("Linux/WSL with compatible torch and triton is required")
    if not x.is_cuda or not weight.is_cuda:
        raise ValueError("x and weight must be CUDA tensors")
    if x.ndim < 1 or weight.ndim != 1 or x.shape[-1] != weight.numel():
        raise ValueError("weight must be 1-D and match the final dimension of x")
    if x.device != weight.device or x.dtype != weight.dtype:
        raise ValueError("x and weight must have the same device and dtype")
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("RMSNorm supports float16, bfloat16, and float32")
    if eps <= 0:
        raise ValueError("eps must be positive")
    if not x.is_contiguous() or not weight.is_contiguous():
        raise ValueError("this teaching kernel currently requires contiguous x and weight")
    n_cols = x.shape[-1]
    if x.numel() == 0:
        return torch.empty_like(x)
    block_size = triton.next_power_of_2(n_cols)
    if block_size > 65536:
        raise ValueError("this teaching kernel supports hidden sizes up to 65,536")
    output = torch.empty_like(x)
    n_rows = x.numel() // n_cols
    rmsnorm_kernel[(n_rows,)](
        x,
        weight,
        output,
        n_cols,
        n_cols,
        eps,
        BLOCK_SIZE=block_size,
        num_warps=4 if block_size < 2048 else 8,
    )
    return output
