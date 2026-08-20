"""Keep local Markdown links in the course usable after a fresh clone."""

from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
LINK = re.compile(r"(?<!!)\[[^]]*]\(([^)]+)\)")
SKIP_DIRS = {".git", ".pytest_cache", ".ruff_cache", "artifacts", "materials"}


def _course_markdown_files() -> list[Path]:
    return [
        path
        for path in ROOT.rglob("*.md")
        if not any(part in SKIP_DIRS or part.startswith(".venv") for part in path.parts)
    ]


def test_local_markdown_links_resolve() -> None:
    failures: list[str] = []
    for markdown in _course_markdown_files():
        for raw_target in LINK.findall(markdown.read_text(encoding="utf-8")):
            target = raw_target.strip().strip("<>")
            if target.startswith(("#", "http://", "https://", "mailto:")):
                continue
            target = unquote(target.split("#", 1)[0])
            if not target:
                continue
            resolved = (markdown.parent / target).resolve()
            if not resolved.is_relative_to(ROOT) or not resolved.exists():
                failures.append(f"{markdown.relative_to(ROOT)} -> {raw_target}")
    assert not failures, "broken local Markdown links:\n" + "\n".join(failures)
