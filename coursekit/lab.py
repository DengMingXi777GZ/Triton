"""Select starter or reference implementations without editing test files."""

from __future__ import annotations

import importlib
import os
from types import ModuleType


def load_lab_implementation(package: str, implementation: str | None = None) -> ModuleType:
    implementation = implementation or os.environ.get("TRITON_COURSE_IMPL", "solution")
    if implementation not in {"starter", "solution"}:
        raise ValueError("TRITON_COURSE_IMPL must be 'starter' or 'solution'")
    return importlib.import_module(f"{package}.{implementation}")
