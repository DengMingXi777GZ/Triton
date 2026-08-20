"""Reference implementation for the first Triton kernel."""

from __future__ import annotations

try:
    import torch
    import triton
    import triton.language as tl
except ImportError:  # Lets CPU-only tooling import the course tree.
    torch = None
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def vector_add_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
        program_id = tl.program_id(axis=0)
        offsets = program_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < n_elements
        x = tl.load(x_ptr + offsets, mask=mask)
        y = tl.load(y_ptr + offsets, mask=mask)
        tl.store(output_ptr + offsets, x + y, mask=mask)


def vector_add(x, y):
    if torch is None or triton is None:
        raise RuntimeError("This lab needs Linux/WSL with compatible torch and triton packages")
    if x.shape != y.shape or x.dtype != y.dtype or x.device != y.device:
        raise ValueError("x and y must have matching shape, dtype, and device")
    if not x.is_cuda:
        raise ValueError("vector_add expects CUDA tensors")
    if not x.is_contiguous() or not y.is_contiguous():
        raise ValueError("this first kernel intentionally accepts contiguous tensors only")
    output = torch.empty_like(x)
    n_elements = output.numel()
    if n_elements == 0:
        return output
    grid = (triton.cdiv(n_elements, 256),)
    vector_add_kernel[grid](x, y, output, n_elements, BLOCK_SIZE=256)
    return output
