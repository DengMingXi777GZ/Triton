"""Reference stable row-wise softmax; optimized for pedagogy before peak speed."""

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
    def softmax_kernel(
        input_ptr,
        output_ptr,
        input_row_stride,
        output_row_stride,
        n_cols,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(axis=0)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols
        values = tl.load(input_ptr + row * input_row_stride + cols, mask=mask, other=-float("inf"))
        values = values - tl.max(values, axis=0)
        numerator = tl.exp(values)
        denominator = tl.sum(numerator, axis=0)
        result = numerator / denominator
        tl.store(output_ptr + row * output_row_stride + cols, result, mask=mask)


def softmax(x):
    if torch is None or triton is None:
        raise RuntimeError("Linux/WSL with compatible torch and triton is required")
    if not x.is_cuda or x.ndim != 2:
        raise ValueError("expected a 2-D CUDA tensor")
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("softmax supports float16, bfloat16, and float32")
    if x.numel() == 0:
        return torch.empty_like(x)
    if x.stride(1) != 1:
        raise ValueError("the last dimension must be contiguous")
    n_rows, n_cols = x.shape
    block_size = triton.next_power_of_2(n_cols)
    if block_size > 65536:
        raise ValueError("this teaching kernel supports at most 65,536 columns")
    num_warps = 4 if block_size < 2048 else 8
    output = torch.empty_like(x)
    softmax_kernel[(n_rows,)](
        x,
        output,
        x.stride(0),
        output.stride(0),
        n_cols,
        BLOCK_SIZE=block_size,
        num_warps=num_warps,
    )
    return output
