import pytest

from coursekit.lab import load_lab_implementation

implementation = load_lab_implementation("labs.lab06_kv_block_pool")
BlockPool = implementation.BlockPool
OutOfBlocks = implementation.OutOfBlocks


def test_allocate_retain_release_lifecycle() -> None:
    pool = BlockPool(4)
    blocks = pool.allocate(2)
    assert blocks == (0, 1)
    pool.retain(blocks)
    assert [pool.refcount(block) for block in blocks] == [2, 2]
    pool.release(blocks)
    assert pool.free_count == 2
    pool.release(blocks)
    assert pool.free_count == 4
    pool.assert_consistent()


def test_failed_allocation_is_atomic() -> None:
    pool = BlockPool(2)
    first = pool.allocate(1)
    with pytest.raises(OutOfBlocks):
        pool.allocate(2)
    assert pool.free_count == 1
    assert pool.refcount(first[0]) == 1
    pool.assert_consistent()


def test_shared_prefix_is_freed_after_last_owner() -> None:
    pool = BlockPool(3)
    prefix = pool.allocate(2)
    pool.retain(prefix)  # A forked sequence shares the same physical prefix.
    pool.release(prefix)
    assert pool.free_count == 1
    pool.release(prefix)
    assert pool.free_count == 3


@pytest.mark.parametrize(
    "operation",
    [
        lambda pool: pool.allocate(-1),
        lambda pool: pool.retain((0,)),
        lambda pool: pool.release((0,)),
        lambda pool: pool.refcount(99),
        lambda pool: pool.retain((0, 0)),
    ],
)
def test_invalid_operations(operation) -> None:
    pool = BlockPool(2)
    with pytest.raises(ValueError):
        operation(pool)
    pool.assert_consistent()
