"""Small reference-counted block pool inspired by paged KV cache management."""

from __future__ import annotations

import heapq
from collections.abc import Iterable


class OutOfBlocks(RuntimeError):
    """Raised when an allocation cannot be satisfied atomically."""


class BlockPool:
    def __init__(self, num_blocks: int):
        if num_blocks <= 0:
            raise ValueError("num_blocks must be positive")
        self._refcounts = [0] * num_blocks
        self._free = list(range(num_blocks))
        heapq.heapify(self._free)

    @property
    def free_count(self) -> int:
        return len(self._free)

    @property
    def num_blocks(self) -> int:
        return len(self._refcounts)

    def _validated_unique(self, block_ids: Iterable[int]) -> tuple[int, ...]:
        blocks = tuple(block_ids)
        if len(set(blocks)) != len(blocks):
            raise ValueError("a block may occur at most once per operation")
        if any(
            not isinstance(block, int) or block < 0 or block >= self.num_blocks
            for block in blocks
        ):
            raise ValueError("block id out of range")
        return blocks

    def refcount(self, block_id: int) -> int:
        (block,) = self._validated_unique((block_id,))
        return self._refcounts[block]

    def allocate(self, count: int) -> tuple[int, ...]:
        if count < 0:
            raise ValueError("count must be non-negative")
        if count > self.free_count:
            raise OutOfBlocks(f"requested {count}, only {self.free_count} blocks are free")
        blocks = tuple(heapq.heappop(self._free) for _ in range(count))
        for block in blocks:
            assert self._refcounts[block] == 0
            self._refcounts[block] = 1
        return blocks

    def retain(self, block_ids: tuple[int, ...]) -> None:
        blocks = self._validated_unique(block_ids)
        if any(self._refcounts[block] == 0 for block in blocks):
            raise ValueError("cannot retain a free block")
        for block in blocks:
            self._refcounts[block] += 1

    def release(self, block_ids: tuple[int, ...]) -> None:
        blocks = self._validated_unique(block_ids)
        if any(self._refcounts[block] == 0 for block in blocks):
            raise ValueError("cannot release a free block")
        for block in blocks:
            self._refcounts[block] -= 1
            if self._refcounts[block] == 0:
                heapq.heappush(self._free, block)

    def assert_consistent(self) -> None:
        assert len(self._free) == len(set(self._free)), "duplicate free-list entry"
        assert all(0 <= block < self.num_blocks for block in self._free), "invalid free block"
        free = set(self._free)
        for block, refcount in enumerate(self._refcounts):
            assert refcount >= 0, "negative refcount"
            assert (refcount == 0) == (block in free), "free/refcount partition mismatch"
