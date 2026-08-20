"""Starter for Lab 00. Replace each ``NotImplementedError`` after reading README.md."""

from __future__ import annotations


def offset_2d(row: int, col: int, stride_row: int, stride_col: int) -> int:
    """Return an element offset for a strided 2-D tensor."""

    raise NotImplementedError


def program_offsets(pid: int, block_size: int, n_elements: int) -> tuple[list[int], list[bool]]:
    """Return offsets and the boundary mask owned by one 1-D Triton program."""

    raise NotImplementedError


def vector_add_minimum_bytes(n_elements: int, itemsize: int = 4) -> int:
    """Count algorithmic bytes for C = A + B with no cache reuse."""

    raise NotImplementedError
