from __future__ import annotations

import subprocess
from types import SimpleNamespace

from scripts import doctor


def test_run_command_distinguishes_nonzero_exit(monkeypatch) -> None:
    monkeypatch.setattr(doctor.shutil, "which", lambda _: "/fake/tool")
    completed = SimpleNamespace(returncode=7, stdout="", stderr="driver error")
    monkeypatch.setattr(doctor.subprocess, "run", lambda *args, **kwargs: completed)

    result = doctor.run_command(["tool", "--probe"])

    assert result.state == "failed"
    assert result.returncode == 7
    assert result.output == "driver error"


def test_run_command_distinguishes_timeout(monkeypatch) -> None:
    monkeypatch.setattr(doctor.shutil, "which", lambda _: "/fake/tool")

    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("tool", timeout=3)

    monkeypatch.setattr(doctor.subprocess, "run", timeout)
    result = doctor.run_command(["tool"], timeout=3)
    assert result.state == "timeout"


def test_strict_exit_requires_passes() -> None:
    checks = [
        doctor.Check("host", "PASS", "Linux"),
        doctor.Check("torch", "PASS", "2.x"),
        doctor.Check("triton", "WARN", "missing"),
        doctor.Check("accelerator", "PASS", "GPU"),
    ]
    assert doctor.exit_code(checks, require_gpu=False, smoke_test=False) == 0
    assert doctor.exit_code(checks, require_gpu=True, smoke_test=False) == 1
