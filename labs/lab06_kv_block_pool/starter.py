"""Starter block pool. Implement it without GPU or vLLM dependencies."""

from __future__ import annotations


class OutOfBlocks(RuntimeError):
    """Raised when an allocation cannot be satisfied atomically."""


class BlockPool:
    def __init__(self, num_blocks: int):
        raise NotImplementedError

    @property
    def free_count(self) -> int:
        raise NotImplementedError

    def refcount(self, block_id: int) -> int:
        raise NotImplementedError

    def allocate(self, count: int) -> tuple[int, ...]:
        """Allocate ``count`` blocks with initial refcount 1, or change nothing."""

        raise NotImplementedError

    def retain(self, block_ids: tuple[int, ...]) -> None:
        """Add one reference for every allocated block."""

        raise NotImplementedError

    def release(self, block_ids: tuple[int, ...]) -> None:
        """Drop references and return zero-refcount blocks to the free pool."""

        raise NotImplementedError

    def assert_consistent(self) -> None:
        """Raise AssertionError if free-list/refcount invariants are broken."""

        raise NotImplementedError
