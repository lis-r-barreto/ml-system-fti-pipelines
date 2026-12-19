"""End-to-end verification tests for the real Feature -> Training -> Inference lifecycle."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from prometheus_client import CollectorRegistry

from fti_pipelines.feature.pipeline import FeaturePipeline, run_feature_ingestion
from fti_pipelines.feature.simulator import BankingEventSimulator, SimulatorConfig
from fti_pipelines.inference.api.app import InferenceSettings, create_app
from fti_pipelines.inference.api.metrics import InferenceMetrics
from fti_pipelines.inference.batch.pipeline import run_domain_batch_inference
from fti_pipelines.shared.adapters import (
    FeastFeatureStore,
    InMemoryFeatureStore,
    InMemoryModelRegistry,
    MlflowModelRegistry,
)
from fti_pipelines.shared.core.contracts import (
    BATCH_CREDIT_RISK_OUTPUT_COLUMNS,
    CUSTOMER_PROFILES_CONTRACT,
)
from fti_pipelines.shared.core.validation import validate_batch_credit_risk_outputs
from fti_pipelines.shared.ports.feature_store import SchemaMismatchError
from fti_pipelines.training.gates import CreditRiskGateConfig
from fti_pipelines.training.pipeline import run_training

pytest.importorskip("lightgbm")

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = REPO_ROOT / "configs"


def _validate_prediction_log_rows(
    rows: list[dict[str, object]],
    *,
    expected_class: str,
    expected_model: str,
    expected_version: int,
) -> None:
    assert rows, f"Expected non-empty prediction logs for {expected_model}"
    for row in rows:
        assert row["model_name"] == expected_model
        assert row["model_version"] == expected_version
        assert row["ai_system_class"] == expected_class
        assert isinstance(row["entity_key"], str) and row["entity_key"]
        assert isinstance(row["timestamp"], str)
        parsed_ts = datetime.fromisoformat(row["timestamp"])
        assert parsed_ts.tzinfo is not None
        prob = row["probability"]
        assert isinstance(prob, (int, float)) and np.isfinite(prob) and 0.0 <= float(prob) <= 1.0


def test_e2e_fti_lifecycle_in_memory_seams_batch_and_realtime(tmp_path: Path) -> None:
    """Exercise real Feature -> Training -> Batch & Real-Time Inference over in-memory ports."""
    store = InMemoryFeatureStore()
    registry = InMemoryModelRegistry()
    artifact_dir = tmp_path / "models"
    preds_root = tmp_path / "predictions"
    online_sink_dir = preds_root / "online"

    # 1. Feature Pipeline -> FeatureStore (using params.yaml defaults)
    ingest = run_feature_ingestion(
        repo_path=REPO_ROOT / "feature_repo",
        data_source="simulator",
        num_customers=120,
        backfill_days=90,
        seed=42,
        incremental_batches=1,
        store_type="real_time",
        domain="fraud",
        feature_store=store,
    )
    assert ingest.batches_run == 2
    assert set(ingest.schema_hashes.keys()) == {
        "customer_profiles",
        "card_window_aggs",
        "credit_applications",
    }
    assert all(len(digest) == 64 for digest in ingest.schema_hashes.values())

    # 2. Training Pipeline (all 4 domain configs) -> ModelRegistry
    credit_res = run_training(
        repo_path=REPO_ROOT / "feature_repo",
        artifact_dir=artifact_dir,
        config_path=CONFIGS_DIR / "credit_risk.yaml",
        feature_store=store,
        model_registry=registry,
    )
    assert credit_res.model_name == "credit_risk_batch"
    assert credit_res.gate_passed is True
    assert credit_res.promoted is True
    assert credit_res.parity_pass is True
    assert credit_res.champion_version == 1

    for cfg_name, expected_model in (
        ("fraud_batch.yaml", "fraud_batch"),
        ("churn_batch.yaml", "churn_batch"),
        ("fraud_online.yaml", "fraud_online"),
    ):
        res = run_training(
            repo_path=REPO_ROOT / "feature_repo",
            artifact_dir=artifact_dir,
            config_path=CONFIGS_DIR / cfg_name,
            feature_store=store,
            model_registry=registry,
        )
        assert res.model_name == expected_model
        assert res.challenger_registered is True
        assert res.parity_pass is True

    # 3. Batch Inference across credit, fraud, and churn
    for domain, model_name, summary_file in (
        ("credit", "credit_risk_batch", "portfolio_summary.json"),
        ("fraud", "fraud_batch", "summary.json"),
        ("churn", "churn_batch", "summary.json"),
    ):
        out_dir = preds_root / model_name
        summary = run_domain_batch_inference(
            store_type="batch",
            domain=domain,
            config_path=CONFIGS_DIR / "credit_risk.yaml",
            output_dir=out_dir,
            model_resolution="champion_or_latest",
            feature_store=store,
            model_registry=registry,
        )
        assert summary["ai_system_class"] == "batch"
        assert summary["model_name"] == model_name
        rows_scored = summary["rows_scored"]
        assert isinstance(rows_scored, int) and rows_scored > 0
        latest_parquet = Path(str(summary["latest_predictions_path"]))
        assert latest_parquet.is_file()
        assert (out_dir / summary_file).is_file()
        if domain == "credit":
            credit_df = pd.read_parquet(latest_parquet)
            assert tuple(credit_df.columns) == BATCH_CREDIT_RISK_OUTPUT_COLUMNS
            validate_batch_credit_risk_outputs(credit_df)

        log_path = Path(str(summary["prediction_log_path"]))
        assert log_path.is_file()
        rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
        _validate_prediction_log_rows(
            rows,
            expected_class="batch",
            expected_model=model_name,
            expected_version=1,
        )

    # 4. Real-Time FastAPI Inference + Hot Reload (v1 -> v2)
    settings = InferenceSettings(
        feast_repo_path=REPO_ROOT / "feature_repo",
        credit_risk_config_path=CONFIGS_DIR / "credit_risk.yaml",
        prediction_output_dir=preds_root / "api_batch",
        online_sink_dir=online_sink_dir,
        model_resolution_mode="champion_or_latest",
        preload_models=True,
    )
    app = create_app(
        feature_store=store,
        model_registry=registry,
        settings=settings,
        metrics=InferenceMetrics(registry=CollectorRegistry()),
    )
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 200
        models_body = client.get("/models").json()
        assert "fraud_online" in {m["model_name"] for m in models_body["models"]}

        samples = client.get("/models/fraud_online/sample-entities?limit=2").json()["samples"]
        pred_v1 = client.post("/predict", json={"entities": samples})
        assert pred_v1.status_code == 200
        body_v1 = pred_v1.json()
        assert body_v1["model_name"] == "fraud_online"
        assert body_v1["model_version"] == 1
        assert body_v1["feature_source"] == "feast_online"
        assert body_v1["ai_system_class"] == "real-time"
        assert len(body_v1["predictions"]) == 2

        metrics_text = client.get("/metrics").text
        assert "inference_http_requests_total" in metrics_text
        assert "inference_predictions_total" in metrics_text

        # Train v2 and hot-reload
        res_v2 = run_training(
            repo_path=REPO_ROOT / "feature_repo",
            artifact_dir=artifact_dir,
            config_path=CONFIGS_DIR / "fraud_online.yaml",
            num_boost_round=120,
            feature_store=store,
            model_registry=registry,
        )
        assert res_v2.challenger_version == 2
        reload_resp = client.post("/reload-models?model_name=fraud_online")
        assert reload_resp.status_code == 200
        assert reload_resp.json()["reloaded"]["fraud_online"] == 2

        pred_v2 = client.post("/predict", json={"entities": samples})
        assert pred_v2.status_code == 200
        assert pred_v2.json()["model_version"] == 2

    online_log = online_sink_dir / "fraud_online" / "predictions.jsonl"
    assert online_log.is_file()
    online_rows = [json.loads(line) for line in online_log.read_text(encoding="utf-8").splitlines()]
    assert len(online_rows) == 4
    _validate_prediction_log_rows(
        online_rows[:2],
        expected_class="real-time",
        expected_model="fraud_online",
        expected_version=1,
    )
    _validate_prediction_log_rows(
        online_rows[2:],
        expected_class="real-time",
        expected_model="fraud_online",
        expected_version=2,
    )


def test_e2e_fti_lifecycle_feast_and_mlflow_adapters(tmp_path: Path) -> None:
    """Exercise full F -> T -> I lifecycle using real Feast and MLflow adapters."""
    repo_path = tmp_path / "feature_repo"
    data_dir = tmp_path / "feast_data"
    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').resolve()}"
    artifact_dir = tmp_path / "models"
    cache_dir = tmp_path / "mlflow_cache"
    preds_root = tmp_path / "predictions"

    # 1. Feature Pipeline -> real Feast offline Parquet + materialized online SQLite
    ingest = run_feature_ingestion(
        repo_path=repo_path,
        data_dir=data_dir,
        data_source="simulator",
        num_customers=120,
        backfill_days=90,
        seed=42,
        incremental_batches=1,
        store_type="real_time",
        domain="fraud",
    )
    assert ingest.online_materialized is True
    for filename in (
        "customer_profiles.parquet",
        "card_window_aggs.parquet",
        "credit_applications.parquet",
        "registry.db",
        "online_store.db",
    ):
        assert (data_dir / filename).is_file(), f"Missing Feast artifact: {filename}"

    # 2. Training Pipeline -> read-only Feast + MLflow 3 Model Registry
    credit_res = run_training(
        repo_path=repo_path,
        data_dir=data_dir,
        artifact_dir=artifact_dir,
        config_path=CONFIGS_DIR / "credit_risk.yaml",
        mlflow_tracking_uri=tracking_uri,
        mlflow_experiment="test_e2e_fti",
    )
    assert credit_res.registry_backend == "mlflow"
    assert credit_res.promoted is True

    fraud_res = run_training(
        repo_path=repo_path,
        data_dir=data_dir,
        artifact_dir=artifact_dir,
        config_path=CONFIGS_DIR / "fraud_online.yaml",
        mlflow_tracking_uri=tracking_uri,
        mlflow_experiment="test_e2e_fti",
    )
    assert fraud_res.registry_backend == "mlflow"
    assert fraud_res.challenger_registered is True

    # Verify lineage persisted in MLflow
    ro_registry = MlflowModelRegistry(
        tracking_uri=tracking_uri,
        experiment_name="test_e2e_fti",
        artifact_cache_dir=cache_dir,
    )
    registered_credit = ro_registry.get_champion("credit_risk_batch")
    assert registered_credit is not None
    assert registered_credit.feature_schema_hash != ""
    assert registered_credit.dataset_sha256 == credit_res.dataset_sha256
    assert registered_credit.feature_view_version == "v1"

    ro_store = FeastFeatureStore(
        repo_path=repo_path,
        data_dir=data_dir,
        apply_on_init=False,
        read_only=True,
    )

    # 3. Batch credit inference via read-only Feast + MLflow
    credit_summary = run_domain_batch_inference(
        store_type="batch",
        domain="credit",
        config_path=CONFIGS_DIR / "credit_risk.yaml",
        repo_path=repo_path,
        data_dir=data_dir,
        output_dir=preds_root / "credit_risk_batch",
        model_resolution="champion",
        feature_store=ro_store,
        model_registry=ro_registry,
    )
    assert credit_summary["ai_system_class"] == "batch"
    assert (preds_root / "credit_risk_batch" / "portfolio_summary.json").is_file()
    credit_df = pd.read_parquet(Path(str(credit_summary["latest_predictions_path"])))
    validate_batch_credit_risk_outputs(credit_df)
    credit_logs = [
        json.loads(line)
        for line in Path(str(credit_summary["prediction_log_path"]))
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    _validate_prediction_log_rows(
        credit_logs,
        expected_class="batch",
        expected_model="credit_risk_batch",
        expected_version=1,
    )

    # 4. Real-time FastAPI fraud inference via read-only Feast online + MLflow
    online_sink_dir = preds_root / "online"
    app = create_app(
        feature_store=ro_store,
        model_registry=ro_registry,
        settings=InferenceSettings(
            feast_repo_path=repo_path,
            feast_data_dir=data_dir,
            mlflow_tracking_uri=tracking_uri,
            mlflow_experiment_name="test_e2e_fti",
            mlflow_artifact_cache_dir=cache_dir,
            model_resolution_mode="champion_or_latest",
            credit_risk_config_path=CONFIGS_DIR / "credit_risk.yaml",
            prediction_output_dir=preds_root / "api_batch",
            online_sink_dir=online_sink_dir,
            preload_models=True,
        ),
        metrics=InferenceMetrics(registry=CollectorRegistry()),
    )
    with TestClient(app) as client:
        samples = client.get("/models/fraud_online/sample-entities?limit=2").json()["samples"]
        resp = client.post("/predict", json={"entities": samples})
        assert resp.status_code == 200
        body = resp.json()
        assert body["model_name"] == "fraud_online"
        assert body["feature_source"] == "feast_online"
        assert body["ai_system_class"] == "real-time"

    online_rows = [
        json.loads(line)
        for line in (online_sink_dir / "fraud_online" / "predictions.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    _validate_prediction_log_rows(
        online_rows,
        expected_class="real-time",
        expected_model="fraud_online",
        expected_version=1,
    )


def test_e2e_backfill_idempotency_schema_drift_fail_fast_and_rollback(tmp_path: Path) -> None:
    """Verify idempotent backfill, schema drift guard, empty-store fail-fast, and alias rollback."""
    # Empty store fail-fast
    empty_store = InMemoryFeatureStore()
    empty_registry = InMemoryModelRegistry()
    empty_train = run_training(
        repo_path=REPO_ROOT / "feature_repo",
        artifact_dir=tmp_path / "empty_models",
        config_path=CONFIGS_DIR / "credit_risk.yaml",
        feature_store=empty_store,
        model_registry=empty_registry,
    )
    assert empty_train.rows_used == 0
    assert empty_train.challenger_registered is False

    with pytest.raises(RuntimeError, match="No registered version found"):
        run_domain_batch_inference(
            store_type="batch",
            domain="credit",
            config_path=CONFIGS_DIR / "credit_risk.yaml",
            output_dir=tmp_path / "empty_preds",
            feature_store=empty_store,
            model_registry=empty_registry,
        )

    # Idempotent backfill over identical timezone-aware window
    store = InMemoryFeatureStore()
    pipeline = FeaturePipeline(feature_store=store)
    sim = BankingEventSimulator(SimulatorConfig(num_customers=120, backfill_days=90, seed=42))
    end_time = datetime(2026, 2, 1, 0, 0, tzinfo=UTC)
    batch = sim.generate_backfill(end_time=end_time)
    start_time = end_time - timedelta(days=90)

    first = pipeline.run_batch(batch, mode="backfill", start_time=start_time, end_time=end_time)
    second = pipeline.run_batch(batch, mode="backfill", start_time=start_time, end_time=end_time)
    for group in ("customer_profiles", "card_window_aggs", "credit_applications"):
        assert first.receipts[group].total_rows == second.receipts[group].total_rows

    # Schema drift fail-fast
    with pytest.raises(SchemaMismatchError):
        store.write_feature_group(
            "customer_profiles",
            batch.customer_profiles,
            schema_hash="0" * len(CUSTOMER_PROFILES_CONTRACT.schema_hash()),
        )

    # Champion promotion v1 -> v2 and rollback to v1 reflected via FastAPI /reload-models
    registry = InMemoryModelRegistry()
    relaxed_gate = CreditRiskGateConfig(
        min_roc_auc=0.0,
        min_default_recall=0.0,
        max_brier_score=1.0,
        min_cohort_recall=0.0,
        max_cohort_recall_gap=1.0,
        tie_tolerance=1.0,
    )
    v1 = run_training(
        repo_path=REPO_ROOT / "feature_repo",
        artifact_dir=tmp_path / "models",
        config_path=CONFIGS_DIR / "fraud_online.yaml",
        gate_config=relaxed_gate,
        num_boost_round=40,
        feature_store=store,
        model_registry=registry,
    )
    v2 = run_training(
        repo_path=REPO_ROOT / "feature_repo",
        artifact_dir=tmp_path / "models",
        config_path=CONFIGS_DIR / "fraud_online.yaml",
        gate_config=relaxed_gate,
        num_boost_round=40,
        feature_store=store,
        model_registry=registry,
    )
    assert v1.promoted is True and v1.champion_version == 1
    assert v2.promoted is True and v2.champion_version == 2 and v2.previous_version == 1

    app = create_app(
        feature_store=store,
        model_registry=registry,
        settings=InferenceSettings(
            feast_repo_path=REPO_ROOT / "feature_repo",
            credit_risk_config_path=CONFIGS_DIR / "credit_risk.yaml",
            prediction_output_dir=tmp_path / "api_batch",
            online_sink_dir=tmp_path / "online_sink",
            model_resolution_mode="champion",
            preload_models=True,
        ),
        metrics=InferenceMetrics(registry=CollectorRegistry()),
    )
    with TestClient(app) as client:
        samples = client.get("/models/fraud_online/sample-entities?limit=1").json()["samples"]
        assert client.post("/predict", json={"entities": samples}).json()["model_version"] == 2

        rollback = registry.rollback_to_previous("fraud_online")
        assert rollback["ok"] is True
        assert rollback["champion_version"] == 1

        reload_resp = client.post("/reload-models?model_name=fraud_online")
        assert reload_resp.status_code == 200
        assert reload_resp.json()["reloaded"]["fraud_online"] == 1
        assert client.post("/predict", json={"entities": samples}).json()["model_version"] == 1
