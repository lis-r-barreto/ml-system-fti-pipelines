"""Tests verifying GitHub Actions workflow hardening, SHA pinning, and GitFlow scripts."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tomllib
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
GITHUB_DIR = REPO_ROOT / ".github"
SHA_PIN_RE = re.compile(r"^[^@]+@[0-9a-f]{40}$")


def _load_yaml(path: Path) -> dict[str, Any]:
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict), f"Expected YAML mapping in {path}"
    return loaded


def test_github_workflows_and_actions_are_valid_yaml_and_least_privilege() -> None:
    workflow_files = sorted((GITHUB_DIR / "workflows").glob("*.yml"))
    action_files = sorted((GITHUB_DIR / "actions").rglob("action.yml"))
    assert len(workflow_files) >= 2
    assert len(action_files) >= 1

    for wf_path in workflow_files:
        data = _load_yaml(wf_path)
        assert data.get("permissions") == {}, f"{wf_path.name} must declare permissions: {{}}"

        jobs = data.get("jobs", {})
        assert isinstance(jobs, dict) and len(jobs) > 0
        for job_name, job in jobs.items():
            assert isinstance(job, dict)
            is_reusable_call = "uses" in job
            if is_reusable_call:
                uses_ref = str(job["uses"])
                if not uses_ref.startswith("./"):
                    assert SHA_PIN_RE.match(uses_ref), (
                        f"{wf_path.name}:{job_name} uses non-SHA-pinned ref: {uses_ref}"
                    )
                continue

            assert "timeout-minutes" in job, f"{wf_path.name}:{job_name} missing timeout-minutes"
            assert isinstance(job["timeout-minutes"], int) and job["timeout-minutes"] > 0

            for idx, step in enumerate(job.get("steps", [])):
                if "uses" not in step:
                    continue
                uses_ref = str(step["uses"])
                if not uses_ref.startswith("./"):
                    assert SHA_PIN_RE.match(uses_ref), (
                        f"{wf_path.name}:{job_name} step {idx} uses non-SHA-pinned ref: {uses_ref}"
                    )
                if uses_ref.startswith("actions/checkout@"):
                    step_with = step.get("with", {})
                    assert step_with.get("persist-credentials") is False, (
                        f"{wf_path.name}:{job_name} checkout must set persist-credentials: false"
                    )

    for action_path in action_files:
        data = _load_yaml(action_path)
        for idx, step in enumerate(data.get("runs", {}).get("steps", [])):
            if "uses" in step:
                uses_ref = str(step["uses"])
                if not uses_ref.startswith("./"):
                    assert SHA_PIN_RE.match(uses_ref), (
                        f"{action_path} step {idx} uses non-SHA-pinned ref: {uses_ref}"
                    )


def test_dependabot_monitors_uv_and_github_actions() -> None:
    dependabot_path = GITHUB_DIR / "dependabot.yml"
    assert dependabot_path.is_file()
    data = _load_yaml(dependabot_path)
    updates = data.get("updates", [])
    by_ecosystem = {entry["package-ecosystem"]: entry for entry in updates}
    assert {"uv", "github-actions"}.issubset(by_ecosystem)
    assert by_ecosystem["uv"]["target-branch"] == "develop"
    assert by_ecosystem["github-actions"]["target-branch"] == "develop"

    ignored = {
        item["dependency-name"]: item["versions"]
        for item in by_ecosystem["uv"].get("ignore", [])
    }
    assert ignored.get("pandas") == [">=3.0.0"]
    assert ignored.get("pandas-stubs") == [">=3.0.0"]


def test_github_scripts_syntax_and_safety_invariants() -> None:
    branch_script = GITHUB_DIR / "scripts" / "validate_branch.sh"
    assert branch_script.is_file()
    assert os.access(branch_script, os.X_OK), "validate_branch.sh must be executable"
    bash_check = subprocess.run(
        ["bash", "-n", str(branch_script)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bash_check.returncode == 0, bash_check.stderr

    cjs_files = sorted((GITHUB_DIR / "scripts").glob("*.cjs"))
    assert len(cjs_files) == 4
    node_bin = shutil.which("node")
    for cjs_path in cjs_files:
        text = cjs_path.read_text(encoding="utf-8")
        assert "financial_feature_store" not in text, f"Legacy import left in {cjs_path.name}"
        for forbidden in (
            "repos.merge",
            "createWorkflowDispatch",
            "listMatchingRefs",
            "auto_merge",
        ):
            assert forbidden not in text, (
                f"Forbidden automation pattern {forbidden!r} in {cjs_path.name}"
            )
        if node_bin is not None:
            node_check = subprocess.run(
                [node_bin, "--check", str(cjs_path)],
                capture_output=True,
                text=True,
                check=False,
            )
            assert node_check.returncode == 0, node_check.stderr

    tag_script = (GITHUB_DIR / "scripts" / "tag_release.cjs").read_text(encoding="utf-8")
    assert "getRef" in tag_script
    assert "getReleaseByTag" in tag_script

    dep_branch = "dependabot/uv/prometheus-client-0.26.0"
    disallowed = subprocess.run(
        ["bash", str(branch_script), dep_branch],
        cwd=REPO_ROOT,
        env={**os.environ, "ALLOW_DEPENDABOT": "false"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert disallowed.returncode == 1

    allowed = subprocess.run(
        ["bash", str(branch_script), dep_branch],
        cwd=REPO_ROOT,
        env={**os.environ, "ALLOW_DEPENDABOT": "true"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert allowed.returncode == 0, allowed.stderr


def test_ci_workflow_runs_modular_monolith_checks_and_no_legacy_refs() -> None:
    ci_path = GITHUB_DIR / "workflows" / "ci.yml"
    ci_text = ci_path.read_text(encoding="utf-8")
    assert "financial_feature_store" not in ci_text
    assert "fti-gitflow validate-commits" in ci_text
    assert "ruff check" in ci_text
    assert "mypy src/" in ci_text
    assert "lint-imports" in ci_text
    assert "pytest" in ci_text
    assert "pull_request_target" not in ci_text
    assert "secrets: inherit" not in ci_text

    ci_data = _load_yaml(ci_path)
    # PyYAML parses unquoted `on:` as boolean True.
    triggers = ci_data.get("on") or ci_data.get(True)
    assert isinstance(triggers, dict)
    pr_types = triggers["pull_request"]["types"]
    assert {"opened", "synchronize", "reopened", "edited"}.issubset(set(pr_types))


def test_pre_commit_config_enforces_local_gates_and_act_before_push() -> None:
    config_path = REPO_ROOT / ".pre-commit-config.yaml"
    assert config_path.is_file()
    data = _load_yaml(config_path)

    assert set(data.get("default_install_hook_types", [])) >= {
        "pre-commit",
        "commit-msg",
        "pre-push",
    }

    hooks_by_id: dict[str, dict[str, Any]] = {}
    for repo in data.get("repos", []):
        for hook in repo.get("hooks", []):
            hooks_by_id[hook["id"]] = hook

    expected_hooks = {
        "validate-branch",
        "ruff-check",
        "mypy-strict",
        "import-linter",
        "ci-and-boundary-tests",
        "conventional-commits",
        "validate-branch-push",
        "pytest-full",
        "act-ci-dryrun",
    }
    assert expected_hooks.issubset(hooks_by_id.keys())
    assert hooks_by_id["conventional-commits"]["stages"] == ["commit-msg"]
    assert hooks_by_id["validate-branch-push"]["stages"] == ["pre-push"]
    assert hooks_by_id["pytest-full"]["stages"] == ["pre-push"]
    assert hooks_by_id["act-ci-dryrun"]["stages"] == ["pre-push"]


def test_pr_automation_jobs_support_custom_token_with_fallback() -> None:
    expected_token = "${{ secrets.PR_AUTOMATION_TOKEN || github.token }}"

    ci_data = _load_yaml(GITHUB_DIR / "workflows" / "ci.yml")
    branch_step = next(
        step
        for step in ci_data["jobs"]["governance-and-quality"]["steps"]
        if step.get("name") == "Validate Conventional Branch 1.0.0"
    )
    expected_allow_dependabot = (
        "${{ github.event_name == 'pull_request' "
        "&& github.event.pull_request.user.login == 'dependabot[bot]' }}"
    )
    assert branch_step["env"]["ALLOW_DEPENDABOT"] == expected_allow_dependabot

    open_develop_pr_steps = ci_data["jobs"]["open-develop-pr"]["steps"]
    expected_feature_step = (
        "Idempotently open or update feature -> develop PR (auto-merge disabled)"
    )
    pr_step = next(
        step
        for step in open_develop_pr_steps
        if step.get("name") == expected_feature_step
    )
    assert pr_step["with"]["github-token"] == expected_token

    promo_data = _load_yaml(GITHUB_DIR / "workflows" / "pr-promotion.yml")
    promo_jobs = promo_data["jobs"]

    develop_to_release_job = promo_jobs["develop-to-release"]
    assert develop_to_release_job["permissions"] == {
        "contents": "write",
        "pull-requests": "write",
    }
    develop_to_release_step = next(
        step
        for step in develop_to_release_job["steps"]
        if step.get("name")
        == "Compute SemVer and open or update develop -> release PR (auto-merge disabled)"
    )
    assert develop_to_release_step["with"]["github-token"] == expected_token
    assert "HAS_PR_AUTOMATION_TOKEN" not in develop_to_release_step.get("env", {})

    release_to_main_step = next(
        step
        for step in promo_jobs["release-to-main"]["steps"]
        if step.get("name")
        == "Idempotently open or update release -> main PR (auto-merge disabled)"
    )
    assert release_to_main_step["with"]["github-token"] == expected_token

    main_to_develop_step = next(
        step
        for step in promo_jobs["main-to-develop"]["steps"]
        if step.get("name") == "Idempotently open or update main -> develop back-merge PR"
    )
    assert main_to_develop_step["with"]["github-token"] == expected_token


def test_phase2_security_gates_configs_and_blocking_invariants() -> None:
    # Ruff security rules (S) enabled in pyproject.toml.
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert "S" in pyproject["tool"]["ruff"]["lint"]["select"]

    # Security triage/rules configuration files exist and parse cleanly.
    osv_cfg_path = REPO_ROOT / ".osv-scanner.toml"
    assert osv_cfg_path.is_file()
    osv_cfg = tomllib.loads(osv_cfg_path.read_text(encoding="utf-8"))
    assert isinstance(osv_cfg, dict)

    assert (REPO_ROOT / ".trivyignore").is_file()

    opengrep_path = REPO_ROOT / ".opengrep" / "rules.yml"
    assert opengrep_path.is_file()
    opengrep_data = _load_yaml(opengrep_path)
    assert isinstance(opengrep_data.get("rules"), list) and len(opengrep_data["rules"]) >= 5

    zap_rules_path = REPO_ROOT / ".zap" / "rules.tsv"
    assert zap_rules_path.is_file()
    zap_lines = [
        line.strip()
        for line in zap_rules_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert len(zap_lines) >= 5
    for line in zap_lines:
        parts = line.split("\t")
        assert len(parts) == 3
        assert parts[1] in {"IGNORE", "INFO", "WARN", "FAIL"}

    # CI Phase 2 jobs, blocking OSV-Scanner, ZAP teardown, and open-develop-pr gating.
    ci_data = _load_yaml(GITHUB_DIR / "workflows" / "ci.yml")
    jobs = ci_data["jobs"]

    dep_step = next(
        step for step in jobs["dependency-scan"]["steps"] if "osv-scanner" in str(step.get("uses"))
    )
    assert dep_step.get("continue-on-error") is not True
    assert "--config=.osv-scanner.toml" in dep_step["with"]["scan-args"]

    expected_phase2_jobs = {
        "sast-opengrep",
        "ml-security-and-drift",
        "container-and-iac-security",
        "api-dast",
    }
    assert expected_phase2_jobs.issubset(jobs.keys())

    dast_steps = jobs["api-dast"]["steps"]
    zap_step = next(
        step for step in dast_steps if "zaproxy/action-api-scan" in str(step.get("uses"))
    )
    assert zap_step["with"]["allow_issue_writing"] is False
    assert zap_step["with"]["fail_action"] is True
    assert zap_step["with"]["rules_file_name"] == ".zap/rules.tsv"
    teardown_step = next(
        step for step in dast_steps if "docker rm -f" in str(step.get("run", ""))
    )
    assert teardown_step.get("if") == "always()"

    open_pr_job = jobs["open-develop-pr"]
    assert expected_phase2_jobs.union(
        {"governance-and-quality", "secret-scan", "dependency-scan", "workflow-audit"}
    ).issubset(set(open_pr_job["needs"]))
