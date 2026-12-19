"""Repository hygiene checks ensuring local docs and artifacts remain untracked."""

from __future__ import annotations

import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ALLOWED_TRACKED_MARKDOWN = {"README.md", "SECURITY.md"}


def test_only_allowed_root_markdown_files_are_tracked() -> None:
    docs_result = subprocess.run(
        ["git", "ls-files", "docs/**"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert docs_result.stdout.strip() == "", f"Tracked doc files found:\n{docs_result.stdout}"

    md_result = subprocess.run(
        ["git", "ls-files", "*.md"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    tracked_md = {line.strip() for line in md_result.stdout.splitlines() if line.strip()}
    disallowed = tracked_md - ALLOWED_TRACKED_MARKDOWN
    assert not disallowed, f"Disallowed tracked markdown files found: {sorted(disallowed)}"
    assert (REPO_ROOT / "README.md").is_file()
    assert (REPO_ROOT / "SECURITY.md").is_file()


def test_gitignore_covers_docs_agents_and_pipeline_artifacts() -> None:
    gitignore_lines = {
        line.strip()
        for line in (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    expected_patterns = {
        "docs/",
        "*.md",
        "!README.md",
        "!SECURITY.md",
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
