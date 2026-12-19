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

    reusable_dast_data = _load_yaml(GITHUB_DIR / "workflows" / "reusable-api-dast.yml")
    dast_steps = reusable_dast_data["jobs"]["api-dast"]["steps"]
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
        {
            "governance-and-quality",
            "secret-scan",
            "dependency-scan",
            "workflow-audit",
            "module-feature",
            "module-training",
            "module-inference",
        }
    ).issubset(set(open_pr_job["needs"]))


def test_phase3_supply_chain_hardening_and_governance_invariants() -> None:
    repo_slug = "lis-r-barreto/ml-system-fti-pipelines"
    harden_runner_ref = (
        "step-security/harden-runner@2729a7c62761011636927c1fdd6ae297c79cf96c"
    )
    cosign_installer_ref = (
        "sigstore/cosign-installer@881c63bd87e38389154debd8331404ce7ca8a3ab"
    )
    attest_ref = "actions/attest-build-provenance@4d101475d8b20a2381f78447822ac1eab6504dd8"
    upload_artifact_ref = "actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9"
    scorecard_ref = "ossf/scorecard-action@23f22cd43608bae7a1f1fa2603d7314dee9538a5"
    codeql_sha = "536ab0cf61cdc964bbc218ac93b5274e7c297b2c"

    # Governance artifacts
    security_md = REPO_ROOT / "SECURITY.md"
    assert security_md.is_file()
    security_text = security_md.read_text(encoding="utf-8")
    assert "security/advisories/new" in security_text

    codeowners = GITHUB_DIR / "CODEOWNERS"
    assert codeowners.is_file()
    codeowners_text = codeowners.read_text(encoding="utf-8")
    for protected_path in (
        "/.github/",
        "/SECURITY.md",
        "/pyproject.toml",
        "/uv.lock",
        "/docker/",
    ):
        assert protected_path in codeowners_text, f"CODEOWNERS missing {protected_path}"

    readme_md = REPO_ROOT / "README.md"
    assert readme_md.is_file()
    readme_text = readme_md.read_text(encoding="utf-8")
    assert f"github.com/{repo_slug}/actions/workflows/ci.yml/badge.svg" in readme_text
    assert f"github.com/{repo_slug}/actions/workflows/codeql.yml/badge.svg" in readme_text
    assert f"github.com/{repo_slug}/actions/workflows/scorecard.yml/badge.svg" in readme_text
    assert f"api.scorecard.dev/projects/github.com/{repo_slug}/badge" in readme_text

    # Reusable workflows (workflow_call)
    reusable_files = [
        "reusable-fti-module.yml",
        "reusable-ml-security.yml",
        "reusable-container-supply-chain.yml",
        "reusable-api-dast.yml",
    ]
    for filename in reusable_files:
        wf_path = GITHUB_DIR / "workflows" / filename
        assert wf_path.is_file(), f"Missing reusable workflow: {filename}"
        data = _load_yaml(wf_path)
        assert data.get("permissions") == {}
        triggers = data.get("on") or data.get(True)
        assert isinstance(triggers, dict) and "workflow_call" in triggers

    ci_data = _load_yaml(GITHUB_DIR / "workflows" / "ci.yml")
    ci_jobs = ci_data["jobs"]
    expected_callers = {
        "module-feature": "./.github/workflows/reusable-fti-module.yml",
        "module-training": "./.github/workflows/reusable-fti-module.yml",
        "module-inference": "./.github/workflows/reusable-fti-module.yml",
        "ml-security-and-drift": "./.github/workflows/reusable-ml-security.yml",
        "container-and-iac-security": (
            "./.github/workflows/reusable-container-supply-chain.yml"
        ),
        "api-dast": "./.github/workflows/reusable-api-dast.yml",
    }
    for job_name, expected_uses in expected_callers.items():
        job = ci_jobs[job_name]
        assert job["uses"] == expected_uses
        assert "permissions" in job and isinstance(job["permissions"], dict)
        assert job.get("secrets") != "inherit"
        assert "detect-changes" in job["needs"]

    # Preserve branch-protection required status check names.
    required_names = {
        "Governance, Lint, Typecheck, Boundaries & Tests",
        "Conventional PR Title Lint",
        "Secret Scan (Gitleaks)",
    }
    actual_names = {
        str(job.get("name", "")) for job in ci_jobs.values() if isinstance(job, dict)
    }
    assert required_names.issubset(actual_names)

    # Harden-Runner present as first step on all runner jobs across workflows.
    all_workflow_names = [
        "ci.yml",
        "pr-promotion.yml",
        *reusable_files,
        "codeql.yml",
        "scorecard.yml",
    ]
    for wf_name in all_workflow_names:
        data = _load_yaml(GITHUB_DIR / "workflows" / wf_name)
        for job_name, job in data["jobs"].items():
            if "uses" in job or job_name == "check-visibility":
                continue
            steps = job.get("steps", [])
            assert steps, f"{wf_name}:{job_name} has no steps"
            first_step = steps[0]
            assert first_step.get("uses") == harden_runner_ref, (
                f"{wf_name}:{job_name} first step must be Harden-Runner"
            )
            assert first_step.get("with", {}).get("egress-policy") == "audit"

    # Cosign + SLSA provenance in reusable-container-supply-chain.yml
    supply_data = _load_yaml(
        GITHUB_DIR / "workflows" / "reusable-container-supply-chain.yml"
    )
    supply_job = supply_data["jobs"]["container-and-supply-chain"]
    assert supply_job["permissions"] == {
        "contents": "read",
        "id-token": "write",
        "attestations": "write",
    }
    supply_steps = supply_job["steps"]
    assert any(step.get("uses") == cosign_installer_ref for step in supply_steps)
    attest_step = next(step for step in supply_steps if step.get("uses") == attest_ref)
    assert attest_step.get("if") == "inputs.is_public"
    assert any(step.get("uses") == upload_artifact_ref for step in supply_steps)
    supply_text = (
        GITHUB_DIR / "workflows" / "reusable-container-supply-chain.yml"
    ).read_text(encoding="utf-8")
    assert "cosign sign-blob" in supply_text
    assert "cosign verify-blob" in supply_text
    assert "--no-signing-config" in supply_text

    # OpenSSF Scorecard workflow (visibility-guarded)
    scorecard_path = GITHUB_DIR / "workflows" / "scorecard.yml"
    assert scorecard_path.is_file()
    scorecard_data = _load_yaml(scorecard_path)
    assert scorecard_data.get("permissions") == {}
    sc_analysis = scorecard_data["jobs"]["analysis"]
    assert sc_analysis["if"] == "needs.check-visibility.outputs.is_public == 'true'"
    sc_steps = sc_analysis["steps"]
    sc_step = next(step for step in sc_steps if step.get("uses") == scorecard_ref)
    assert sc_step["with"]["publish_results"] is True
    assert any(
        step.get("uses") == f"github/codeql-action/upload-sarif@{codeql_sha}"
        for step in sc_steps
    )

    # CodeQL workflow (visibility-guarded)
    codeql_path = GITHUB_DIR / "workflows" / "codeql.yml"
    assert codeql_path.is_file()
    codeql_data = _load_yaml(codeql_path)
    assert codeql_data.get("permissions") == {}
    cq_analyze = codeql_data["jobs"]["analyze"]
    assert cq_analyze["if"] == "needs.check-visibility.outputs.is_public == 'true'"
    assert set(cq_analyze["strategy"]["matrix"]["language"]) == {"python", "actions"}
    cq_steps = cq_analyze["steps"]
    assert any(
        step.get("uses") == f"github/codeql-action/init@{codeql_sha}"
        for step in cq_steps
    )
    assert any(
        step.get("uses") == f"github/codeql-action/analyze@{codeql_sha}"
        for step in cq_steps
    )
