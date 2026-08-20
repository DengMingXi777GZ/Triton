from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from scripts import fetch_materials


def _git(cwd: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    )
    return completed.stdout.strip()


def _source_repository(path: Path) -> tuple[Path, str]:
    path.mkdir()
    _git(path, "init", "--quiet")
    _git(path, "config", "user.email", "course@example.com")
    _git(path, "config", "user.name", "Course Test")
    (path / "lesson.md").write_text("pinned lesson\n", encoding="utf-8")
    _git(path, "add", "lesson.md")
    _git(path, "commit", "--quiet", "-m", "lesson")
    return path, _git(path, "rev-parse", "HEAD")


def test_fetch_is_shallow_and_rejects_wrong_head(tmp_path, monkeypatch) -> None:
    source, pinned = _source_repository(tmp_path / "source")
    materials = tmp_path / "materials"
    monkeypatch.setattr(fetch_materials, "MATERIALS", materials)
    repository = fetch_materials.Repository("lesson", source.as_uri(), pinned)

    fetch_materials.fetch(repository, update=False)
    destination = materials / "lesson"
    assert _git(destination, "rev-parse", "--is-shallow-repository") == "true"
    fetch_materials.fetch(repository, update=False)

    _git(destination, "config", "user.email", "course@example.com")
    _git(destination, "config", "user.name", "Course Test")
    (destination / "local.md").write_text("different clean commit\n", encoding="utf-8")
    _git(destination, "add", "local.md")
    _git(destination, "commit", "--quiet", "-m", "different")
    with pytest.raises(RuntimeError, match="Wrong HEAD"):
        fetch_materials.fetch(repository, update=False)

    fetch_materials.fetch(repository, update=True)
    assert _git(destination, "rev-parse", "HEAD") == pinned


def test_fetch_rejects_partial_destination(tmp_path, monkeypatch) -> None:
    source, pinned = _source_repository(tmp_path / "source")
    materials = tmp_path / "materials"
    partial = materials / "lesson"
    partial.mkdir(parents=True)
    monkeypatch.setattr(fetch_materials, "MATERIALS", materials)
    repository = fetch_materials.Repository("lesson", source.as_uri(), pinned)

    with pytest.raises(RuntimeError, match="incomplete path"):
        fetch_materials.fetch(repository, update=False)
