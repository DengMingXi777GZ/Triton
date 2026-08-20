#!/usr/bin/env python3
"""Timeout-safe environment diagnosis for the Triton course.

Potentially hanging driver calls always run in child processes. Use ``--require-gpu
--smoke-test`` as the strict gate after setting up the Linux/WSL environment.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass


@dataclass
class Check:
    name: str
    status: str
    detail: str
    action: str = ""


@dataclass
class CommandResult:
    state: str
    output: str
    returncode: int | None = None


def run_command(command: list[str], timeout: float = 8.0) -> CommandResult:
    """Run a command with distinct missing/timeout/failed states."""

    executable = shutil.which(command[0])
    if executable is None:
        return CommandResult("missing", f"{command[0]} not found")
    try:
        completed = subprocess.run(
            [executable, *command[1:]],
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return CommandResult("timeout", f"timed out after {timeout:g}s")
    except OSError as error:
        return CommandResult("failed", f"{type(error).__name__}: {error}")
    output = (completed.stdout or completed.stderr).strip()
    if completed.returncode != 0:
        detail = output or f"exit code {completed.returncode}"
        return CommandResult("failed", detail, completed.returncode)
    return CommandResult("ok", output or "completed", completed.returncode)


def python_probe(source: str, timeout: float = 12.0) -> CommandResult:
    return run_command([sys.executable, "-c", source], timeout=timeout)


def package_version(name: str) -> CommandResult:
    source = (
        "import importlib; "
        f"m=importlib.import_module({name!r}); "
        "print(getattr(m, '__version__', 'unknown'))"
    )
    return python_probe(source)


GPU_PROBE = r"""
import json
import torch

payload = {
    "available": False,
    "torch": str(torch.__version__),
    "cuda_runtime": str(torch.version.cuda),
    "hip_runtime": str(torch.version.hip),
}
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    capability = torch.cuda.get_device_capability(0)
    payload.update(
        available=True,
        name=props.name,
        capability=list(capability),
        memory_gib=round(props.total_memory / (1024**3), 2),
        arch_list=torch.cuda.get_arch_list(),
    )
print("TRITON_COURSE_GPU=" + json.dumps(payload))
"""


SMOKE_PROBE = r"""
import torch
from labs.lab01_vector_add.solution import vector_add

x = torch.arange(257, device="cuda", dtype=torch.float32)
y = torch.ones_like(x)
actual = vector_add(x, y)
torch.cuda.synchronize()
torch.testing.assert_close(actual, x + y, rtol=0, atol=0)
print("vector-add compile/launch/correctness passed")
"""


def parse_gpu_probe(result: CommandResult) -> tuple[dict[str, object] | None, str]:
    if result.state != "ok":
        return None, result.output
    marker = "TRITON_COURSE_GPU="
    for line in reversed(result.output.splitlines()):
        if line.startswith(marker):
            try:
                return json.loads(line[len(marker) :]), ""
            except json.JSONDecodeError as error:
                return None, f"invalid probe JSON: {error}"
    return None, f"probe marker missing: {result.output[-500:]}"


def nvidia_arch_supported(payload: dict[str, object]) -> bool:
    capability = payload.get("capability")
    arch_list = payload.get("arch_list")
    if not isinstance(capability, list) or len(capability) != 2:
        return False
    if not isinstance(arch_list, list):
        return False
    target = f"sm_{capability[0]}{capability[1]}"
    return target in arch_list


def collect_checks(smoke_test: bool = False) -> list[Check]:
    checks: list[Check] = []
    is_wsl = bool(os.environ.get("WSL_DISTRO_NAME")) or "microsoft" in platform.release().lower()
    system = platform.system()
    checks.append(
        Check(
            "host",
            "PASS" if system == "Linux" else "WARN",
            f"{system} {platform.release()}" + (" (WSL)" if is_wsl else ""),
            "Use WSL2 Ubuntu or a Linux GPU host for the supported Triton path."
            if system != "Linux"
            else "",
        )
    )

    py_ok = (3, 10) <= sys.version_info[:2] < (3, 15)
    checks.append(
        Check(
            "python",
            "PASS" if py_ok else "FAIL",
            platform.python_version(),
            "Use Python >=3.10,<3.15 for the Triton 3.7.x baseline." if not py_ok else "",
        )
    )

    git = run_command(["git", "--version"])
    checks.append(
        Check(
            "git",
            "PASS" if git.state == "ok" else "WARN",
            git.output,
            "Install git before fetching materials or contributing upstream."
            if git.state != "ok"
            else "",
        )
    )

    versions: dict[str, str] = {}
    for package in ("torch", "triton"):
        result = package_version(package)
        ok = result.state == "ok"
        if ok:
            versions[package] = result.output.splitlines()[-1]
        checks.append(
            Check(
                package,
                "PASS" if ok else "WARN",
                result.output,
                f"Install an official Linux {package} build in the course venv." if not ok else "",
            )
        )

    gpu_result = python_probe(GPU_PROBE, timeout=10.0) if "torch" in versions else None
    payload, gpu_error = (
        parse_gpu_probe(gpu_result)
        if gpu_result is not None
        else (None, "torch is not importable; probe skipped")
    )
    accelerator_ok = False
    accelerator_status = "WARN"
    accelerator_detail = gpu_error
    accelerator_action = "GPU labs can wait; use Lab 00 and interpreter-based puzzles meanwhile."
    if gpu_result is not None and gpu_result.state == "timeout":
        accelerator_status = "FAIL"
        accelerator_action = (
            "The driver call hung. Repair the WSL/host GPU bridge before installing more packages."
        )
    elif payload is not None and payload.get("available"):
        is_rocm = payload.get("hip_runtime") not in {None, "None"}
        supported = is_rocm or nvidia_arch_supported(payload)
        accelerator_ok = supported
        accelerator_status = "PASS" if supported else "FAIL"
        capability = payload.get("capability", "unknown")
        accelerator_detail = (
            f"{payload.get('name')}; capability={capability}; "
            f"memory={payload.get('memory_gib')} GiB; arch_list={payload.get('arch_list')}"
        )
        if not supported:
            accelerator_action = (
                "The installed Torch wheel does not contain this GPU architecture. "
                "Install a matching official build."
            )
    checks.append(
        Check(
            "accelerator",
            accelerator_status,
            accelerator_detail or "unavailable",
            "" if accelerator_ok else accelerator_action,
        )
    )

    smi = run_command(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader",
        ],
        timeout=8.0,
    )
    smi_status = "PASS" if smi.state == "ok" else ("FAIL" if smi.state == "timeout" else "INFO")
    checks.append(Check("nvidia-smi", smi_status, smi.output.splitlines()[0]))

    for executable, purpose in [
        ("ncu", "Nsight Compute kernel profiling"),
        ("nsys", "Nsight Systems end-to-end profiling"),
        ("compute-sanitizer", "memory/race checking"),
    ]:
        path = shutil.which(executable)
        checks.append(
            Check(
                executable,
                "PASS" if path else "INFO",
                path or "not found (needed in the performance phase)",
                f"Install the matching toolkit when you reach {purpose}." if not path else "",
            )
        )

    if {"torch", "triton"} <= versions.keys():
        pair = f"torch={versions['torch']}, triton={versions['triton']}"
        checks.append(
            Check(
                "package-pair",
                "INFO",
                pair + "; imports passed, runtime compatibility not yet proven",
            )
        )

    if smoke_test:
        if not accelerator_ok or "triton" not in versions:
            checks.append(
                Check(
                    "runtime-smoke",
                    "FAIL",
                    "skipped because accelerator/Triton prerequisite failed",
                )
            )
        else:
            smoke = python_probe(SMOKE_PROBE, timeout=90.0)
            checks.append(
                Check(
                    "runtime-smoke",
                    "PASS" if smoke.state == "ok" else "FAIL",
                    smoke.output,
                    "Check the Torch/Triton/driver pair and compiler cache."
                    if smoke.state != "ok"
                    else "",
                )
            )
    return checks


def exit_code(checks: list[Check], require_gpu: bool, smoke_test: bool) -> int:
    if any(check.status == "FAIL" for check in checks):
        return 1
    if require_gpu:
        required = {"host", "torch", "triton", "accelerator"}
        if smoke_test:
            required.add("runtime-smoke")
        statuses = {check.name: check.status for check in checks}
        if any(statuses.get(name) != "PASS" for name in required):
            return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    parser.add_argument(
        "--require-gpu",
        action="store_true",
        help="fail unless Linux GPU prerequisites pass",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="compile and run the Lab 01 Triton kernel",
    )
    args = parser.parse_args()
    checks = collect_checks(smoke_test=args.smoke_test)

    if args.json:
        print(json.dumps([asdict(check) for check in checks], ensure_ascii=False, indent=2))
    else:
        width = max(len(check.name) for check in checks)
        for check in checks:
            print(f"[{check.status:4}] {check.name:<{width}}  {check.detail}")
            if check.action and check.status in {"FAIL", "WARN"}:
                print(f"       {'':<{width}}  -> {check.action}")
        print("\nPASS=ready, WARN=usable limitation, FAIL=blocking, INFO=optional/context.")
    return exit_code(checks, require_gpu=args.require_gpu, smoke_test=args.smoke_test)


if __name__ == "__main__":
    raise SystemExit(main())
