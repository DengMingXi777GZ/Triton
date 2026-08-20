"""Small, dependency-light helpers used by the Triton training camp."""

from .performance import effective_bandwidth_gbps, summarize_ms, tflops

__all__ = ["effective_bandwidth_gbps", "summarize_ms", "tflops"]
