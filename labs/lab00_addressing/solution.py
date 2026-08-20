"""Reference solution for Lab 00. Try the starter before opening this file."""

from __future__ import annotations


def offset_2d(row: int, col: int, stride_row: int, stride_col: int) -> int:
    if min(row, col, stride_row, stride_col) < 0:
        raise ValueError("indices and strides must be non-negative")
    return row * stride_row + col * stride_col


def program_offsets(pid: int, block_size: int, n_elements: int) -> tuple[list[int], list[bool]]:
    if pid < 0 or block_size <= 0 or n_elements < 0:
        raise ValueError("pid/n_elements must be non-negative and block_size must be positive")
    start = pid * block_size
    offsets = list(range(start, start + block_size))
    return offsets, [offset_ < n_elements for offset_ in offsets]


def vector_add_minimum_bytes(n_elements: int, itemsize: int = 4) -> int:
    if n_elements < 0 or itemsize <= 0:
        raise ValueError("n_elements must be non-negative and itemsize must be positive")
    # Two input reads plus one output write.
    return 3 * n_elements * itemsize
