"""Performance math kept separate from GPU timing code so it is easy to test."""

from __future__ import annotations

import math
from collections.abc import Iterable


def _require_finite(value: int | float, name: str) -> None:
    try:
        finite = math.isfinite(value)
    except (OverflowError, TypeError) as error:
        raise ValueError(f"{name} must be finite") from error
    if not finite:
        raise ValueError(f"{name} must be finite")


def effective_bandwidth_gbps(bytes_moved: int | float, latency_ms: float) -> float:
    """Return effective decimal GB/s for one operation.

    ``bytes_moved`` must count every algorithmically required read and write. The
    result is useful for a roofline *estimate*; profiler-observed traffic may differ
    because of cache hits, write allocation, or compiler-generated accesses.
    """

    _require_finite(bytes_moved, "bytes_moved")
    _require_finite(latency_ms, "latency_ms")
    if bytes_moved < 0:
        raise ValueError("bytes_moved must be non-negative")
    if latency_ms <= 0:
        raise ValueError("latency_ms must be positive")
    return float(bytes_moved) / (latency_ms * 1e-3) / 1e9


def tflops(flop_count: int | float, latency_ms: float) -> float:
    """Return achieved tera-floating-point operations per second."""

    _require_finite(flop_count, "flop_count")
    _require_finite(latency_ms, "latency_ms")
    if flop_count < 0:
        raise ValueError("flop_count must be non-negative")
    if latency_ms <= 0:
        raise ValueError("latency_ms must be positive")
    return float(flop_count) / (latency_ms * 1e-3) / 1e12


def summarize_ms(samples_ms: Iterable[float]) -> dict[str, float]:
    """Summarize timing samples without a NumPy dependency.

    The percentile implementation uses linear interpolation, matching the common
    definition used by NumPy. Report distributions, not only the fastest sample.
    """

    values = sorted(float(value) for value in samples_ms)
    if not values:
        raise ValueError("at least one sample is required")
    if any(not math.isfinite(value) or value < 0 for value in values):
        raise ValueError("samples must be finite and non-negative")

    def percentile(q: float) -> float:
        position = (len(values) - 1) * q
        lower = math.floor(position)
        upper = math.ceil(position)
        if lower == upper:
            return values[lower]
        weight = position - lower
        return values[lower] * (1 - weight) + values[upper] * weight

    return {
        "min": values[0],
        "p20": percentile(0.20),
        "median": percentile(0.50),
        "p80": percentile(0.80),
        "p99": percentile(0.99),
        "max": values[-1],
    }
