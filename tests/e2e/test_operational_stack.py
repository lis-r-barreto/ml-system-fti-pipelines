"""Contract tests for docker-compose.yml, Makefile, dvc.yaml, and params.yaml."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
COMPOSE_PATH = REPO_ROOT / "docker-compose.yml"
MAKEFILE_PATH = REPO_ROOT / "Makefile"
DVC_PATH = REPO_ROOT / "dvc.yaml"
PARAMS_PATH = REPO_ROOT / "params.yaml"

EXPECTED_PROFILES = frozenset({"feature", "training", "inference", "monitoring", "jupyter"})
LEGACY_PACKAGE_TOKENS = (
    "financial_feature_store",
    "financial_training_pipeline",
    "financial_inference_pipeline",
)


def _load_yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict), f"Expected YAML mapping in {path}"
    return data


def _resolve_param_path(params: dict[str, Any], dotted_key: str) -> bool:
    cursor: Any = params
    for segment in dotted_key.split("."):
        if not isinstance(cursor, dict) or segment not in cursor:
            return False
        cursor = cursor[segment]
    return True


def _extract_out_paths(outs: list[Any]) -> list[str]:
    paths: list[str] = []
    for entry in outs:
        if isinstance(entry, str):
            paths.append(entry)
        elif isinstance(entry, dict):
            paths.extend(str(key) for key in entry)
    return paths


def test_docker_compose_validates_all_profiles_single_mlflow_and_internal_resources() -> None:
    assert COMPOSE_PATH.is_file(), f"Missing {COMPOSE_PATH}"
    raw_text = COMPOSE_PATH.read_text(encoding="utf-8")
    for token in LEGACY_PACKAGE_TOKENS:
        assert token not in raw_text, f"Legacy token {token!r} found in docker-compose.yml"
    assert "additional_contexts" not in raw_text
    assert "../" not in raw_text

    compose = _load_yaml(COMPOSE_PATH)
    services = compose.get("services")
    assert isinstance(services, dict) and services

    # Profiles coverage
    discovered_profiles: set[str] = set()
    for svc in services.values():
        discovered_profiles.update(svc.get("profiles", []))
    assert EXPECTED_PROFILES.issubset(discovered_profiles)

    # Exactly one MLflow service serving artifacts across training, inference, and jupyter
    mlflow_services = [
        name
        for name, svc in services.items()
        if "mlflow" in name or "mlflow" in str(svc.get("image", "")).lower()
    ]
    assert mlflow_services == ["mlflow"], f"Expected single mlflow service, got {mlflow_services}"
    mlflow_svc = services["mlflow"]
    assert {"training", "inference", "jupyter"}.issubset(set(mlflow_svc.get("profiles", [])))
    mlflow_cmd = (
        " ".join(mlflow_svc.get("command", []))
        if isinstance(mlflow_svc.get("command"), list)
        else str(mlflow_svc.get("command", ""))
    )
    assert "--serve-artifacts" in mlflow_cmd

    # Every build context is repo-root with an existing Dockerfile
    for name, svc in services.items():
        if "build" in svc:
            build = svc["build"]
            assert isinstance(build, dict), f"{name}: build must be a mapping"
            assert build.get("context") == ".", f"{name}: build.context must be '.'"
            assert "additional_contexts" not in build
            dockerfile = build.get("dockerfile")
            assert isinstance(dockerfile, str) and dockerfile.startswith("docker/Dockerfile.")
            assert (REPO_ROOT / dockerfile).is_file(), f"{name}: missing {dockerfile}"

    # Internal-only volumes and networks (no external: true anywhere)
    volumes = compose.get("volumes")
    networks = compose.get("networks")
    assert isinstance(volumes, dict) and volumes
    assert isinstance(networks, dict) and networks
    for vol_name, vol_cfg in volumes.items():
        if isinstance(vol_cfg, dict):
            assert vol_cfg.get("external") is not True, f"Volume {vol_name} must be internal"
    for net_name, net_cfg in networks.items():
        if isinstance(net_cfg, dict):
            assert net_cfg.get("external") is not True, f"Network {net_name} must be internal"

    # ADR 0004/0005 read-only Feature Store mounts on Training, Jupyter, and Inference
    for svc_name in ("trainer", "jupyter", "api", "batch-scorer"):
        mounts = [str(m) for m in services[svc_name].get("volumes", [])]
        feast_mounts = [m for m in mounts if m.startswith("feast-data:")]
        assert feast_mounts, f"{svc_name} must mount feast-data"
        assert all(m.endswith(":ro") for m in feast_mounts), (
            f"{svc_name} must mount feast-data read-only (:ro), got {feast_mounts}"
        )

    # Alignment with Prometheus and Grafana configs & localhost port bindings
    for svc_name, svc in services.items():
        for port in svc.get("ports", []):
            assert str(port).startswith("127.0.0.1:"), (
                f"{svc_name}: port {port!r} must bind to 127.0.0.1 for local dev safety"
            )
    assert any(str(p).endswith(":8000") for p in services["api"].get("ports", []))
    assert any(str(p).endswith(":9090") for p in services["prometheus"].get("ports", []))
    grafana_mounts = [str(m) for m in services["grafana"].get("volumes", [])]
    assert "./monitoring/grafana/dashboards:/var/lib/grafana/dashboards:ro" in grafana_mounts
    assert "./monitoring/grafana/provisioning:/etc/grafana/provisioning:ro" in grafana_mounts

    # Distinct host-side domain/store env vars prevent multi-profile collisions
    ingest_env = services["feature-ingest"]["environment"]
    trainer_env = services["trainer"]["environment"]
    batch_env = services["batch-scorer"]["environment"]
    assert "FEATURE_INGEST_STORE_TYPE" in ingest_env["FEATURE_STORE_TYPE"]
    assert "FEATURE_INGEST_DOMAIN" in ingest_env["FEATURE_DOMAIN"]
    assert "TRAIN_STORE_TYPE" in trainer_env["FEATURE_STORE_TYPE"]
    assert "TRAIN_DOMAIN" in trainer_env["FEATURE_DOMAIN"]
    assert "BATCH_INFER_STORE_TYPE" in batch_env["FEATURE_STORE_TYPE"]
    assert "BATCH_INFER_DOMAIN" in batch_env["FEATURE_DOMAIN"]

    if shutil.which("docker"):
        for profile in sorted(EXPECTED_PROFILES):
            result = subprocess.run(
                [
                    "docker",
                    "compose",
                    "-f",
                    str(COMPOSE_PATH),
                    "--profile",
                    profile,
                    "config",
                    "-q",
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            assert result.returncode == 0, (
                f"docker compose config failed for {profile}: {result.stderr}"
            )


def test_makefile_defines_unified_fti_and_quality_targets_with_valid_syntax() -> None:
    assert MAKEFILE_PATH.is_file(), f"Missing {MAKEFILE_PATH}"
    text = MAKEFILE_PATH.read_text(encoding="utf-8")
    for token in LEGACY_PACKAGE_TOKENS:
        assert token not in text, f"Legacy token {token!r} found in Makefile"

    expected_targets = (
        "help",
        "install",
        "lint",
        "typecheck",
        "boundaries",
        "test",
        "test-e2e",
        "gitflow-check",
        "check",
        "feature-ingest",
        "feature-ingest-all",
        "train",
        "train-credit",
        "train-fraud-batch",
        "train-churn",
        "train-fraud-online",
        "infer-batch",
        "infer-api",
        "compose-config",
        "up-feature",
        "up-training",
        "up-inference",
        "up-monitoring",
        "up-jupyter",
        "up-all",
        "down",
    )
    declared = {
        line.split(":", 1)[0].strip()
        for line in text.splitlines()
        if ":" in line
        and not line.startswith(("\t", "#", ".", " "))
        and "=" not in line.split(":", 1)[0]
    }
    missing = [target for target in expected_targets if target not in declared]
    assert not missing, f"Missing Makefile targets: {missing}"

    assert "MLFLOW_TRACKING_URI ?=" in text
    assert "--mlflow-tracking-uri $(MLFLOW_TRACKING_URI)" in text

    if shutil.which("make"):
        for target in (
            "lint",
            "format-check",
            "typecheck",
            "boundaries",
            "test",
            "test-e2e",
            "feature-ingest",
            "feature-ingest-all",
            "train",
            "train-credit",
            "train-fraud-batch",
            "train-churn",
            "train-fraud-online",
            "infer-batch",
            "infer-api",
            "compose-config",
            "up-feature",
            "up-training",
            "up-inference",
            "up-monitoring",
            "up-jupyter",
            "up-all",
            "down",
        ):
            result = subprocess.run(
                ["make", "-n", target],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            assert result.returncode == 0, f"make -n {target} failed: {result.stderr}"


def test_dvc_pipeline_and_params_are_consistent_and_reference_real_paths() -> None:
    assert DVC_PATH.is_file(), f"Missing {DVC_PATH}"
    assert PARAMS_PATH.is_file(), f"Missing {PARAMS_PATH}"

    dvc_raw = DVC_PATH.read_text(encoding="utf-8")
    params_raw = PARAMS_PATH.read_text(encoding="utf-8")
    for label, content in (("dvc.yaml", dvc_raw), ("params.yaml", params_raw)):
        assert "../" not in content, f"Relative parent path found in {label}"
        for token in LEGACY_PACKAGE_TOKENS:
            assert token not in content, f"Legacy token {token!r} found in {label}"

    dvc = _load_yaml(DVC_PATH)
    params = _load_yaml(PARAMS_PATH)
    stages = dvc.get("stages")
    assert isinstance(stages, dict) and stages

    expected_stages = {
        "feature_ingest",
        "train_credit_batch",
        "train_fraud_batch",
        "train_churn_batch",
        "train_fraud_online",
        "infer_credit_batch",
        "infer_fraud_batch",
        "infer_churn_batch",
    }
    assert expected_stages.issubset(stages.keys())

    # Collect all declared outs (including metrics) and reject overlaps
    seen_outs: dict[str, str] = {}
    for stage_name, stage in stages.items():
        all_stage_outs = _extract_out_paths(stage.get("outs", [])) + _extract_out_paths(
            stage.get("metrics", [])
        )
        for out_path in all_stage_outs:
            norm = str(Path(out_path))
            for other_norm, other_stage in seen_outs.items():
                assert norm != other_norm, (
                    f"Overlapping DVC output {norm!r} between {other_stage} and {stage_name}"
                )
                assert not norm.startswith(f"{other_norm}/") and not other_norm.startswith(
                    f"{norm}/"
                ), (
                    f"Nested overlapping DVC outputs {norm!r} ({stage_name}) "
                    f"and {other_norm!r} ({other_stage})"
                )
            seen_outs[norm] = stage_name

    # Validate deps resolve either to another stage's output or to an existing path on disk
    produced_paths = set(seen_outs.keys())
    for stage_name, stage in stages.items():
        for dep in stage.get("deps", []):
            dep_norm = str(Path(str(dep)))
            is_produced = any(
                dep_norm == prod or dep_norm.startswith(f"{prod}/") for prod in produced_paths
            )
            if not is_produced:
                assert (REPO_ROOT / dep).exists(), (
                    f"Stage {stage_name}: dep {dep!r} not found on disk or in stage outputs"
                )

        # Validate every dotted param key resolves in params.yaml
        for param_key in stage.get("params", []):
            assert _resolve_param_path(params, str(param_key)), (
                f"Stage {stage_name}: param {param_key!r} missing in params.yaml"
            )

    # Confirm credit batch uses portfolio_summary.json and fraud/churn use summary.json
    credit_metrics = _extract_out_paths(stages["infer_credit_batch"].get("metrics", []))
    assert any(p.endswith("portfolio_summary.json") for p in credit_metrics)
    for stage_name in ("infer_fraud_batch", "infer_churn_batch"):
        stage_metrics = _extract_out_paths(stages[stage_name].get("metrics", []))
        assert any(p.endswith("/summary.json") for p in stage_metrics)

    # Confirm all train_* and infer_* stages pass --mlflow-tracking-uri for cross-stage state
    for stage_name, stage in stages.items():
        if stage_name.startswith(("train_", "infer_")):
            assert "--mlflow-tracking-uri" in str(stage.get("cmd", "")), (
                f"Stage {stage_name} must pass --mlflow-tracking-uri"
            )
            assert "mlflow.tracking_uri" in stage.get("params", []), (
                f"Stage {stage_name} must declare mlflow.tracking_uri in params"
            )


@pytest.mark.parametrize("profile", sorted(EXPECTED_PROFILES))
def test_docker_compose_profile_has_at_least_one_service(profile: str) -> None:
    compose = _load_yaml(COMPOSE_PATH)
    matching = [
        name for name, svc in compose["services"].items() if profile in svc.get("profiles", [])
    ]
    assert matching, f"Profile {profile!r} has no services"
