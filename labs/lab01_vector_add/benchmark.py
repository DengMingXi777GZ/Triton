"""Benchmark vector add while reporting both timing distribution and effective GB/s."""

from __future__ import annotations

import argparse
import csv
import platform
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
import triton

from coursekit.lab import load_lab_implementation
from coursekit.performance import effective_bandwidth_gbps


def _git_metadata() -> tuple[str, str]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            check=False,
            text=True,
            timeout=2,
        )
        dirty = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            check=False,
            text=True,
            timeout=2,
        )
    except (OSError, subprocess.TimeoutExpired):
        return "unavailable", "unavailable"
    if commit.returncode != 0 or dirty.returncode != 0:
        return "unavailable", "unavailable"
    return commit.stdout.strip(), str(bool(dirty.stdout.strip())).lower()


def _environment_metadata() -> dict[str, str]:
    commit, dirty = _git_metadata()
    major, minor = torch.cuda.get_device_capability()
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": commit,
        "git_dirty": dirty,
        "command": shlex.join(sys.argv),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "triton": triton.__version__,
        "cuda_runtime": str(torch.version.cuda),
        "gpu": torch.cuda.get_device_name(),
        "compute_capability": f"{major}.{minor}",
    }


def benchmark(
    sizes: list[int],
    output: Path | None,
    implementation: str,
    dtype,
    warmup_ms: int,
    rep_ms: int,
) -> list[dict[str, float | int | str]]:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU is required for this benchmark")
    if not sizes or any(size <= 0 for size in sizes):
        raise ValueError("sizes must contain at least one positive element count")
    vector_add = load_lab_implementation("labs.lab01_vector_add", implementation).vector_add
    metadata = _environment_metadata()
    rows: list[dict[str, float | int | str]] = []
    for n_elements in sizes:
        x = torch.randn(n_elements, device="cuda", dtype=dtype)
        y = torch.randn_like(x)
        bytes_moved = 3 * n_elements * x.element_size()
        torch.testing.assert_close(vector_add(x, y), x + y, rtol=0, atol=0)
        providers = [
            ("triton", lambda x=x, y=y: vector_add(x, y)),
            ("torch", lambda x=x, y=y: x + y),
        ]
        for provider, function in providers:
            p20, median, p80 = triton.testing.do_bench(
                function,
                warmup=warmup_ms,
                rep=rep_ms,
                quantiles=[0.2, 0.5, 0.8],
            )
            row: dict[str, float | int | str] = {
                **metadata,
                "provider": provider,
                "implementation": implementation if provider == "triton" else "torch",
                "dtype": str(dtype),
                "warmup_ms": warmup_ms,
                "rep_ms": rep_ms,
                "n_elements": n_elements,
                "p20_ms": p20,
                "median_ms": median,
                "p80_ms": p80,
                "effective_gbps": effective_bandwidth_gbps(bytes_moved, median),
            }
            rows.append(row)
            print(
                f"{provider:6} n={n_elements:>10,} median={median:8.4f} ms "
                f"p20/p80={p20:.4f}/{p80:.4f} GB/s={row['effective_gbps']:.1f}"
            )

    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {output}")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", nargs="*", type=int, default=[2**k for k in range(10, 25, 2)])
    parser.add_argument("--output", type=Path, default=Path("artifacts/lab01_vector_add.csv"))
    parser.add_argument("--impl", choices=("starter", "solution"), default="starter")
    parser.add_argument("--dtype", choices=("float16", "float32"), default="float32")
    parser.add_argument("--warmup-ms", type=int, default=25)
    parser.add_argument("--rep-ms", type=int, default=100)
    args = parser.parse_args()
    if args.warmup_ms < 0 or args.rep_ms <= 0:
        parser.error("--warmup-ms must be non-negative and --rep-ms must be positive")
    dtype = {"float16": torch.float16, "float32": torch.float32}[args.dtype]
    benchmark(args.sizes, args.output, args.impl, dtype, args.warmup_ms, args.rep_ms)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
