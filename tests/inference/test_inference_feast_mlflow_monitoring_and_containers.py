"""Tier 3 tests for Feast/MLflow integration, monitoring assets, containers, and isolation."""

from __future__ import annotations

import ast
import json
import re
import tomllib
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import yaml
from fastapi.testclient import TestClient
from prometheus_client import CollectorRegistry

from fti_pipelines.inference.api.app import InferenceSettings, create_app
from fti_pipelines.inference.api.metrics import InferenceMetrics
from fti_pipelines.inference.batch.credit_risk_scorer import (
    CreditRiskBatchScorer,
    load_credit_risk_config,
)
from fti_pipelines.shared.adapters.feast_store import FeastFeatureStore
from fti_pipelines.shared.adapters.mlflow_registry import MlflowModelRegistry
from fti_pipelines.shared.core.contracts import BATCH_CREDIT_RISK_OUTPUT_COLUMNS
from fti_pipelines.shared.core.validation import validate_batch_credit_risk_outputs

from .onnx_fixtures import populate_feature_store, register_synthetic_model

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIG_PATH = _REPO_ROOT / "configs" / "credit_risk.yaml"

_FORBIDDEN_CONTAINER_TOKENS = (
    "--extra feature",
    "--extra train",
    "lightgbm",
    "skl2onnx",
    "onnxmltools",
    "airflow",
    "--from=feature_store",
    "additional_contexts",
    "../",
    "README.md",
    "financial_feature_store",
    "financial_inference_pipeline",
)

_FORBIDDEN_INFERENCE_MODULES = frozenset(
    {
        "lightgbm",
        "airflow",
        "onnxmltools",
        "skl2onnx",
        "fti_pipelines.feature",
        "fti_pipelines.training",
    }
)


def _populate_feast_with_online(repo_path: Path, data_dir: Path) -> pd.DataFrame:
    store = FeastFeatureStore(repo_path=repo_path, data_dir=data_dir)
    apps = populate_feature_store(store, num_customers=20, num_apps=30, seed=41)
    start_dt = datetime(2025, 12, 31, tzinfo=UTC)
    end_dt = datetime(2026, 12, 31, tzinfo=UTC)
    store.materialize(start_dt, end_dt)
    return apps


def test_inference_end_to_end_with_feast_online_offline_and_mlflow(tmp_path: Path) -> None:
    repo_path = tmp_path / "feature_repo"
    data_dir = tmp_path / "feast_data"
    apps = _populate_feast_with_online(repo_path, data_dir)

    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').resolve()}"
    artifact_dir = tmp_path / "model_artifacts"
    cache_dir = tmp_path / "mlflow_cache"

    rw_store = FeastFeatureStore(
        repo_path=repo_path,
        data_dir=data_dir,
        apply_on_init=False,
        read_only=False,
    )
    rw_registry = MlflowModelRegistry(
        tracking_uri=tracking_uri,
        experiment_name="test_inference_integration",
        artifact_cache_dir=cache_dir,
    )
    register_synthetic_model(
        rw_store,
        rw_registry,
        artifact_dir,
        store_type="batch",
        domain="credit",
        promote=True,
        run_id_suffix="credit-v1",
    )
    register_synthetic_model(
        rw_store,
        rw_registry,
        artifact_dir,
        store_type="real_time",
        domain="fraud",
        promote=True,
        weight_value=0.15,
        run_id_suffix="fraud-v1",
    )

    ro_store = FeastFeatureStore(
        repo_path=repo_path,
        data_dir=data_dir,
        apply_on_init=False,
        read_only=True,
    )
    ro_registry = MlflowModelRegistry(
        tracking_uri=tracking_uri,
        experiment_name="test_inference_integration",
        artifact_cache_dir=cache_dir,
    )

    # 1. Batch Credit Risk via Feast Offline + MLflow Registry
    batch_cfg = load_credit_risk_config(
        _CONFIG_PATH,
        output_dir_override=tmp_path / "batch_predictions",
    )
    scorer = CreditRiskBatchScorer(
        feature_store=ro_store,
        model_registry=ro_registry,
        config=batch_cfg,
        model_resolution="champion",
        clock=lambda: datetime(2026, 6, 1, 12, 0, tzinfo=UTC) + timedelta(minutes=5),
    )
    batch_result = scorer.score()
    assert batch_result.rows_scored == len(apps)
    assert batch_result.registry_backend == "mlflow"
    assert batch_result.ai_system_class == "batch"
    scored_df = pd.read_parquet(batch_result.latest_predictions_path)
    assert tuple(scored_df.columns) == BATCH_CREDIT_RISK_OUTPUT_COLUMNS
    validate_batch_credit_risk_outputs(scored_df)
    assert Path(batch_result.prediction_log_path).is_file()

    # 2. Real-Time FastAPI Service via Feast Online + MLflow Registry
    online_sink_dir = tmp_path / "online_sink"
    settings = InferenceSettings(
        feast_repo_path=repo_path,
        feast_data_dir=data_dir,
        mlflow_tracking_uri=tracking_uri,
        mlflow_experiment_name="test_inference_integration",
        mlflow_artifact_cache_dir=cache_dir,
        model_resolution_mode="champion",
        credit_risk_config_path=_CONFIG_PATH,
        prediction_output_dir=tmp_path / "api_batch_predictions",
        online_sink_dir=online_sink_dir,
        preload_models=True,
    )
    app = create_app(
        feature_store=ro_store,
        model_registry=ro_registry,
        settings=settings,
        metrics=InferenceMetrics(registry=CollectorRegistry()),
    )
    with TestClient(app) as client:
        fraud_samples = client.get("/models/fraud_online/sample-entities?limit=2").json()["samples"]
        resp = client.post("/predict", json={"entities": fraud_samples})
        assert resp.status_code == 200
        body = resp.json()
        assert body["model_name"] == "fraud_online"
        assert body["model_version"] == 1
        assert body["feature_source"] == "feast_online"
        assert body["ai_system_class"] == "real-time"
        assert len(body["predictions"]) == 2

        # Register & promote v2, then hot-reload via /reload-models
        register_synthetic_model(
            rw_store,
            rw_registry,
            artifact_dir,
            store_type="real_time",
            domain="fraud",
            promote=True,
            weight_value=0.45,
            run_id_suffix="fraud-v2",
        )
        reload_resp = client.post("/reload-models?model_name=fraud_online")
        assert reload_resp.status_code == 200
        assert reload_resp.json()["reloaded"]["fraud_online"] == 2

        resp_v2 = client.post("/predict", json={"entities": fraud_samples})
        assert resp_v2.status_code == 200
        assert resp_v2.json()["model_version"] == 2

    sink_file = online_sink_dir / "fraud_online" / "predictions.jsonl"
    assert sink_file.is_file()
    log_rows = [json.loads(line) for line in sink_file.read_text(encoding="utf-8").splitlines()]
    assert len(log_rows) == 4
    assert log_rows[-1]["model_version"] == 2
    assert log_rows[-1]["ai_system_class"] == "real-time"


def test_prometheus_and_grafana_monitoring_assets_are_valid_and_aligned(tmp_path: Path) -> None:
    prom_path = _REPO_ROOT / "monitoring" / "prometheus" / "prometheus.yml"
    ds_path = (
        _REPO_ROOT / "monitoring" / "grafana" / "provisioning" / "datasources" / "prometheus.yml"
    )
    dash_prov_path = (
        _REPO_ROOT / "monitoring" / "grafana" / "provisioning" / "dashboards" / "dashboards.yml"
    )
    dash_json_path = (
        _REPO_ROOT / "monitoring" / "grafana" / "dashboards" / "inference_api_overview.json"
    )

    for path in (prom_path, ds_path, dash_prov_path, dash_json_path):
        assert path.is_file(), f"Missing monitoring asset: {path}"

    prom_cfg = yaml.safe_load(prom_path.read_text(encoding="utf-8"))
    jobs = {job["job_name"]: job for job in prom_cfg["scrape_configs"]}
    assert "financial-inference-api" in jobs
    assert jobs["financial-inference-api"]["metrics_path"] == "/metrics"
    assert jobs["financial-inference-api"]["static_configs"][0]["targets"] == ["api:8000"]

    ds_cfg = yaml.safe_load(ds_path.read_text(encoding="utf-8"))
    assert ds_cfg["datasources"][0]["uid"] == "prometheus"
    assert ds_cfg["datasources"][0]["url"] == "http://prometheus:9090"

    prov_cfg = yaml.safe_load(dash_prov_path.read_text(encoding="utf-8"))
    assert prov_cfg["providers"][0]["options"]["path"] == "/var/lib/grafana/dashboards"

    dash_raw = dash_json_path.read_text(encoding="utf-8")
    dashboard = json.loads(dash_raw)
    assert len(dashboard["panels"]) == 17
    panel_titles = {panel["title"] for panel in dashboard["panels"]}
    assert "Four Golden Signals — Overview" in panel_titles
    assert "ML Inference & Model Lifecycle" in panel_titles

    referenced_metrics = set(re.findall(r"inference_[a-z0-9_]+", dash_raw))
    assert referenced_metrics

    # Exercise API to populate metrics and verify every dashboard metric exists in /metrics
    from fti_pipelines.shared.adapters import InMemoryFeatureStore, InMemoryModelRegistry

    store = InMemoryFeatureStore()
    populate_feature_store(store, num_customers=10, num_apps=15, seed=5)
    registry = InMemoryModelRegistry()
    register_synthetic_model(
        store, registry, tmp_path / "models", store_type="real_time", domain="fraud", promote=True
    )
    app = create_app(
        feature_store=store,
        model_registry=registry,
        settings=InferenceSettings(
            credit_risk_config_path=_CONFIG_PATH,
            online_sink_dir=tmp_path / "sink",
            model_resolution_mode="champion",
            preload_models=True,
        ),
        metrics=InferenceMetrics(registry=CollectorRegistry()),
    )
    with TestClient(app) as client:
        samples = client.get("/models/fraud_online/sample-entities?limit=1").json()["samples"]
        assert client.post("/predict", json={"entities": samples}).status_code == 200
        assert client.post("/predict/nonexistent", json={"entities": samples}).status_code == 404
        metrics_text = client.get("/metrics").text

    for metric_name in sorted(referenced_metrics):
        assert metric_name in metrics_text, (
            f"Dashboard metric {metric_name!r} missing from /metrics"
        )


def test_inference_dockerfiles_use_serve_extra_and_in_repo_paths() -> None:
    api_df_path = _REPO_ROOT / "docker" / "Dockerfile.api"
    serve_df_path = _REPO_ROOT / "docker" / "Dockerfile.serve"
    assert api_df_path.is_file(), f"Missing {api_df_path}"
    assert serve_df_path.is_file(), f"Missing {serve_df_path}"

    api_df = api_df_path.read_text(encoding="utf-8")
    serve_df = serve_df_path.read_text(encoding="utf-8")

    for content in (api_df, serve_df):
        assert "ghcr.io/astral-sh/uv:0.13.8" in content
        assert "libgomp1" in content
        assert "USER 50000:0" in content
        assert "--extra serve" in content
        assert "--no-cache" in content
        for token in _FORBIDDEN_CONTAINER_TOKENS:
            assert token not in content

    assert '"fti_pipelines.inference.api.app:get_app"' in api_df
    assert "EXPOSE 8000" in api_df
    assert '"fti_pipelines.inference.batch.pipeline"' in serve_df

    pyproject = tomllib.loads((_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    serve_joined = " ".join(pyproject["project"]["optional-dependencies"]["serve"]).lower()
    for pkg in ("fastapi", "mlflow", "onnxruntime", "prometheus-client", "pydantic", "uvicorn"):
        assert pkg in serve_joined


def test_inference_code_and_tests_have_zero_training_or_feature_imports() -> None:
    scan_dirs = [
        _REPO_ROOT / "src" / "fti_pipelines" / "inference",
        _REPO_ROOT / "tests" / "inference",
    ]
    violations: list[str] = []
    for scan_dir in scan_dirs:
        for py_file in sorted(scan_dir.rglob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                targets: list[str] = []
                if isinstance(node, ast.Import):
                    targets = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    targets = [node.module]
                for target in targets:
                    if any(
                        target == forbidden or target.startswith(f"{forbidden}.")
                        for forbidden in _FORBIDDEN_INFERENCE_MODULES
                    ):
                        violations.append(f"{py_file}: imports forbidden module {target!r}")
    assert violations == [], f"Forbidden inference imports found: {violations}"
