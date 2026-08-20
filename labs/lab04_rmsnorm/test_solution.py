from __future__ import annotations

import os

import pytest

from coursekit.lab import load_lab_implementation

torch = pytest.importorskip("torch")
pytest.importorskip("triton")


rms_norm = load_lab_implementation("labs.lab04_rmsnorm").rms_norm


pytestmark = pytest.mark.skipif(
    os.environ.get("TRITON_COURSE_RUN_GPU") != "1" or not torch.cuda.is_available(),
    reason="pass --run-gpu after the strict doctor succeeds",
)


def torch_reference(x, weight, eps: float):
    normalized = x.float() * torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + eps)
    return (normalized * weight.float()).to(x.dtype)


@pytest.mark.parametrize(
    "shape",
    [(0, 17), (3, 0), (1,), (3, 17), (8, 127), (2, 5, 1024), (4, 4097)],
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_matches_reference(shape: tuple[int, ...], dtype) -> None:
    torch.manual_seed(11)
    x = torch.randn(*shape, device="cuda", dtype=dtype)
    weight = torch.randn(shape[-1], device="cuda", dtype=dtype)
    actual = rms_norm(x, weight)
    expected = torch_reference(x, weight, 1e-6)
    tolerance = 3e-3 if dtype == torch.float16 else 2e-5
    torch.testing.assert_close(actual, expected, rtol=tolerance, atol=tolerance)


def test_rejects_transposed_hidden_dimension() -> None:
    x = torch.randn(8, 16, device="cuda").T
    weight = torch.ones(8, device="cuda")
    with pytest.raises(ValueError, match="contiguous"):
        rms_norm(x, weight)


def test_rejects_integer_and_nonpositive_epsilon() -> None:
    integer_x = torch.ones(2, 8, device="cuda", dtype=torch.int32)
    integer_weight = torch.ones(8, device="cuda", dtype=torch.int32)
    with pytest.raises(ValueError, match="float16"):
        rms_norm(integer_x, integer_weight)

    x = torch.ones(2, 8, device="cuda")
    weight = torch.ones(8, device="cuda")
    with pytest.raises(ValueError, match="positive"):
        rms_norm(x, weight, eps=0)
