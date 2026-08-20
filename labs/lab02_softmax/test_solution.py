from __future__ import annotations

import os

import pytest

from coursekit.lab import load_lab_implementation

torch = pytest.importorskip("torch")
pytest.importorskip("triton")


softmax = load_lab_implementation("labs.lab02_softmax").softmax


pytestmark = pytest.mark.skipif(
    os.environ.get("TRITON_COURSE_RUN_GPU") != "1" or not torch.cuda.is_available(),
    reason="pass --run-gpu after the strict doctor succeeds",
)


@pytest.mark.parametrize(
    "shape",
    [(0, 17), (3, 0), (1, 1), (3, 17), (128, 127), (19, 1024), (7, 4097)],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_matches_torch(shape: tuple[int, int], dtype) -> None:
    torch.manual_seed(7)
    x = torch.randn(*shape, device="cuda", dtype=dtype) * 3
    actual = softmax(x)
    expected = torch.softmax(x, dim=-1)
    tolerance = 2e-3 if dtype == torch.float16 else 2e-6
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)


def test_extreme_values_are_finite() -> None:
    x = torch.tensor([[10000.0, 9999.0, -10000.0]], device="cuda")
    actual = softmax(x)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual.sum(dim=-1), torch.ones(1, device="cuda"))


def test_supports_padded_row_stride() -> None:
    backing = torch.randn(8, 64, device="cuda")
    x = backing[:, :31]
    assert x.stride(0) == 64 and x.stride(1) == 1
    torch.testing.assert_close(softmax(x), torch.softmax(x, dim=-1), rtol=2e-6, atol=2e-6)


def test_rejects_integer_input() -> None:
    x = torch.ones(2, 3, device="cuda", dtype=torch.int32)
    with pytest.raises(ValueError, match="float16"):
        softmax(x)
