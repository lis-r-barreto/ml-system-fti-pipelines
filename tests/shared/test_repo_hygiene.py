"""Repository hygiene checks ensuring local docs and artifacts remain untracked."""

from __future__ import annotations

import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_no_docs_or_markdown_files_are_tracked() -> None:
    result = subprocess.run(
        ["git", "ls-files", "*.md", "docs/**"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "", f"Tracked doc files found:\n{result.stdout}"


def test_gitignore_covers_docs_agents_and_pipeline_artifacts() -> None:
    gitignore_lines = {
        line.strip()
        for line in (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    expected_patterns = {
        "docs/",
        "*.md",
        "AGENTS.md",
        "CLAUDE.md",
        "GEMINI.md",
        "docs/agents/",
        ".venv/",
        ".env",
        "feature_repo/data/",
        "artifacts/",
        "mlruns/",
    }
    missing = expected_patterns - gitignore_lines
    assert not missing, f"Missing .gitignore patterns: {sorted(missing)}"
