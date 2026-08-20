import pytest

from coursekit.performance import effective_bandwidth_gbps, summarize_ms, tflops


def test_effective_bandwidth() -> None:
    assert effective_bandwidth_gbps(1_000_000_000, 10.0) == pytest.approx(100.0)


def test_tflops() -> None:
    assert tflops(10_000_000_000_000, 10.0) == pytest.approx(1000.0)


def test_summary_uses_interpolation() -> None:
    summary = summarize_ms([1.0, 2.0, 3.0, 4.0, 5.0])
    assert summary["min"] == 1.0
    assert summary["median"] == 3.0
    assert summary["p80"] == pytest.approx(4.2)
    assert summary["max"] == 5.0


@pytest.mark.parametrize(
    "call",
    [
        lambda: effective_bandwidth_gbps(-1, 1),
        lambda: effective_bandwidth_gbps(1, 0),
        lambda: effective_bandwidth_gbps(float("inf"), 1),
        lambda: effective_bandwidth_gbps(1, float("nan")),
        lambda: tflops(-1, 1),
        lambda: tflops(float("nan"), 1),
        lambda: tflops(1, float("inf")),
        lambda: summarize_ms([]),
        lambda: summarize_ms([float("nan")]),
    ],
)
def test_invalid_inputs(call) -> None:
    with pytest.raises(ValueError):
        call()
