from __future__ import annotations

import os

import pytest

from coursekit.lab import load_lab_implementation

torch = pytest.importorskip("torch")
pytest.importorskip("triton")


vector_add = load_lab_implementation("labs.lab01_vector_add").vector_add


pytestmark = pytest.mark.skipif(
    os.environ.get("TRITON_COURSE_RUN_GPU") != "1" or not torch.cuda.is_available(),
    reason="pass --run-gpu after the strict doctor succeeds",
)


@pytest.mark.parametrize("n_elements", [0, 1, 17, 255, 256, 257, 4096, 65539])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_matches_torch(n_elements: int, dtype) -> None:
    torch.manual_seed(0)
    x = torch.randn(n_elements, device="cuda", dtype=dtype)
    y = torch.randn(n_elements, device="cuda", dtype=dtype)
    actual = vector_add(x, y)
    torch.testing.assert_close(actual, x + y, rtol=0, atol=0)


def test_rejects_non_contiguous_input() -> None:
    x = torch.randn(16, 16, device="cuda")[:, ::2]
    with pytest.raises(ValueError, match="contiguous"):
        vector_add(x, x)
