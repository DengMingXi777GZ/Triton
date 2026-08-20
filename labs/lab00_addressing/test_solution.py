import pytest

from coursekit.lab import load_lab_implementation

implementation = load_lab_implementation("labs.lab00_addressing")
offset_2d = implementation.offset_2d
program_offsets = implementation.program_offsets
vector_add_minimum_bytes = implementation.vector_add_minimum_bytes


def test_row_major_and_transposed_offsets() -> None:
    assert offset_2d(2, 3, stride_row=10, stride_col=1) == 23
    assert offset_2d(2, 3, stride_row=1, stride_col=10) == 32


def test_tail_program_mask() -> None:
    offsets, mask = program_offsets(pid=2, block_size=4, n_elements=10)
    assert offsets == [8, 9, 10, 11]
    assert mask == [True, True, False, False]


def test_vector_add_traffic() -> None:
    assert vector_add_minimum_bytes(1024, itemsize=2) == 6144


@pytest.mark.parametrize(
    "call",
    [
        lambda: offset_2d(-1, 0, 1, 1),
        lambda: program_offsets(0, 0, 1),
        lambda: vector_add_minimum_bytes(-1),
    ],
)
def test_invalid_inputs(call) -> None:
    with pytest.raises(ValueError):
        call()
