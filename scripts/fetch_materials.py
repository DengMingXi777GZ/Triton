#!/usr/bin/env python3
"""Fetch reproducible, license-preserving snapshots of selected teaching repos."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MATERIALS = ROOT / "materials"


@dataclass(frozen=True)
class Repository:
    name: str
    url: str
    commit: str
    sparse_paths: tuple[str, ...] = ()


REPOSITORIES = (
    Repository(
        "triton-puzzles",
        "https://github.com/gpu-mode/Triton-Puzzles.git",
        "4d794abed02292081500ebf4b1e35cd5fc5fb019",
    ),
    Repository(
        "triton-upstream",
        "https://github.com/triton-lang/triton.git",
        "f797708c0626e5f9840ca5b0a98790e2c7cb09ad",  # v3.7.1
        (
            "python/tutorials",
            "python/test/unit/language",
            "docs",
        ),
    ),
    Repository(
        "vllm-upstream",
        "https://github.com/vllm-project/vllm.git",
        "4b7cb949a9067e3906e0b89df115b22100036763",
        (
            "docs/contributing",
            "docs/design",
            "docs/benchmarking",
            "tests/kernels",
            "benchmarks",
            "vllm/model_executor/layers",
            "vllm/v1",
        ),
    ),
)


def run(*args: str, cwd: Path | None = None) -> None:
    subprocess.run(args, cwd=cwd, check=True)


def run_output(*args: str, cwd: Path) -> str:
    completed = subprocess.run(args, cwd=cwd, check=True, capture_output=True, text=True)
    return completed.stdout.strip()


def _normalized_remote(url: str) -> str:
    return url.replace("\\", "/").rstrip("/").removesuffix(".git")


def _assert_safe_existing(repository: Repository, destination: Path) -> None:
    if not destination.is_dir() or not (destination / ".git").is_dir():
        raise RuntimeError(f"Expected a Git checkout, found an incomplete path: {destination}")
    try:
        origin = run_output("git", "remote", "get-url", "origin", cwd=destination)
        status = run_output(
            "git", "status", "--porcelain", "--untracked-files=all", cwd=destination
        )
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"Cannot inspect material cache: {destination}") from error
    if _normalized_remote(origin) != _normalized_remote(repository.url):
        raise RuntimeError(f"Unexpected origin for {destination}: {origin}")
    if status:
        raise RuntimeError(
            f"Material cache has local changes; preserve them before updating: {destination}"
        )


def verify_snapshot(repository: Repository, destination: Path) -> None:
    _assert_safe_existing(repository, destination)
    try:
        head = run_output("git", "rev-parse", "HEAD", cwd=destination)
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"Cannot read HEAD for material cache: {destination}") from error
    if head != repository.commit:
        raise RuntimeError(
            f"Wrong HEAD for {repository.name}: expected {repository.commit}, found {head}. "
            "Rerun with --update after checking for work you need to keep."
        )
    missing = [path for path in repository.sparse_paths if not (destination / path).exists()]
    if missing:
        raise RuntimeError(
            f"Incomplete sparse checkout for {repository.name}: missing {', '.join(missing)}. "
            "Rerun with --update."
        )


def _checkout(repository: Repository, destination: Path) -> None:
    run(
        "git",
        "fetch",
        "--depth",
        "1",
        "--filter=blob:none",
        "origin",
        repository.commit,
        cwd=destination,
    )
    if repository.sparse_paths:
        run("git", "sparse-checkout", "init", "--cone", cwd=destination)
        run("git", "sparse-checkout", "set", *repository.sparse_paths, cwd=destination)
    run("git", "checkout", "--detach", "FETCH_HEAD", cwd=destination)


def fetch(repository: Repository, update: bool) -> None:
    destination = MATERIALS / repository.name
    if destination.exists():
        if not update:
            verify_snapshot(repository, destination)
            print(f"[ok] {repository.name}@{repository.commit[:12]} already verified")
            return
        _assert_safe_existing(repository, destination)
        _checkout(repository, destination)
        verify_snapshot(repository, destination)
        print(f"[done] {repository.name}@{repository.commit[:12]}")
        return

    MATERIALS.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{repository.name}-", dir=MATERIALS))
    try:
        run("git", "init", "--quiet", cwd=staging)
        run("git", "remote", "add", "origin", repository.url, cwd=staging)
        _checkout(repository, staging)
        verify_snapshot(repository, staging)
        staging.rename(destination)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    print(f"[done] {repository.name}@{repository.commit[:12]}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("names", nargs="*", help="optional subset of repository names")
    parser.add_argument("--update", action="store_true", help="refetch existing git snapshots")
    args = parser.parse_args()

    if shutil.which("git") is None:
        raise SystemExit("git is required")
    selected = set(args.names)
    known = {repository.name for repository in REPOSITORIES}
    unknown = selected - known
    if unknown:
        raise SystemExit(f"unknown material name(s): {', '.join(sorted(unknown))}")

    MATERIALS.mkdir(exist_ok=True)
    for repository in REPOSITORIES:
        if not selected or repository.name in selected:
            fetch(repository, args.update)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
