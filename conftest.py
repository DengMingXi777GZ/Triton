"""Cross-platform learner switches for the course's pytest labs."""

from __future__ import annotations

import os


def pytest_addoption(parser) -> None:
    parser.addoption(
        "--impl",
        choices=("starter", "solution"),
        help="select the learner starter or the reference solution",
    )
    parser.addoption(
        "--run-gpu",
        action="store_true",
        help="run GPU tests after scripts/doctor.py --require-gpu --smoke-test passes",
    )


def pytest_configure(config) -> None:
    implementation = config.getoption("--impl")
    if implementation:
        os.environ["TRITON_COURSE_IMPL"] = implementation
    if config.getoption("--run-gpu"):
        os.environ["TRITON_COURSE_RUN_GPU"] = "1"
