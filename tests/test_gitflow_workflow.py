from __future__ import annotations

import os
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_gitflow_scripts_exist_are_executable_and_valid_bash() -> None:
    for script_name in ("setup-gitflow.sh", "verify-feature-merge.sh"):
        script_path = REPO_ROOT / "scripts" / script_name
        assert script_path.is_file(), f"Missing {script_path}"
        assert os.access(script_path, os.X_OK), f"{script_path} must be executable"
        result = subprocess.run(
            ["bash", "-n", str(script_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr


def test_gitflow_branches_exist() -> None:
    branches = subprocess.run(
        ["git", "branch", "--list", "main", "develop", "feature/migrate-fti-pipelines"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    for expected in ("main", "develop", "feature/migrate-fti-pipelines"):
        assert expected in branches
