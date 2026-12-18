"""TDD tests for ONNX-only Batch Inference (Credit Risk + Domain-Oriented Batch Pipeline)."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest

from fti_pipelines.inference.batch import credit_risk_scorer as scorer_mod
from fti_pipelines.inference.batch import pipeline as batch_pipeline_mod
from fti_pipelines.inference.batch.credit_risk_scorer import (
    CreditRiskBatchScorer,
    assign_risk_band,
    load_credit_risk_config,
)
from fti_pipelines.inference.batch.pipeline import run_domain_batch_inference
from fti_pipelines.shared.adapters import (
    FeastFeatureStore,
    InMemoryFeatureStore,
    InMemoryModelRegistry,
    MlflowModelRegistry,
)
from fti_pipelines.shared.core.contracts import (
    BATCH_CREDIT_RISK_OUTPUT_COLUMNS,
    RISK_BAND_VALUES,
)
from fti_pipelines.shared.core.validation import validate_batch_credit_risk_outputs
from fti_pipelines.shared.ports.feature_store import SchemaMismatchError

from .onnx_fixtures import populate_feature_store, register_synthetic_model

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIG_PATH = _REPO_ROOT / "configs" / "credit_risk.yaml"


def test_load_credit_risk_config_and_risk_bands() -> None:
    cfg = load_credit_risk_config(_CONFIG_PATH)
    assert cfg.model_name == "credit_risk_batch"
    assert cfg.feature_view_name == "credit_applications"
    assert cfg.feature_view_version == "v1"
    assert cfg.decision_threshold == pytest.approx(0.5)
    assert assign_risk_band(0.10) == "low"
    assert assign_risk_band(0.45) == "medium"
    assert assign_risk_band(0.85) == "high"


def test_batch_credit_risk_scorer_end_to_end_and_prediction_logs(tmp_path: Path) -> None:
    store = InMemoryFeatureStore()
    apps = populate_feature_store(store)
    registry = InMemoryModelRegistry()
    register_synthetic_model(
        store,
        registry,
        tmp_path / "models",
        store_type="batch",
        domain="credit",
        promote=True,
    )

    cfg = load_credit_risk_config(_CONFIG_PATH, output_dir_override=tmp_path / "predictions")
    scorer = CreditRiskBatchScorer(
        feature_store=store,
        model_registry=registry,
        config=cfg,
        clock=lambda: datetime(2026, 6, 1, 12, 0, tzinfo=UTC),
    )
    result = scorer.score()

    assert result.rows_scored == len(apps)
    assert result.model_name == "credit_risk_batch"
    assert result.model_version == 1
    assert result.ai_system_class == "batch"
    assert set(result.risk_band_counts.keys()) == set(RISK_BAND_VALUES)
    assert Path(result.predictions_path).is_file()
    assert Path(result.latest_predictions_path).is_file()
    assert Path(result.summary_path).is_file()
    assert Path(result.report_path).is_file()
    assert Path(result.prediction_log_path).is_file()

    scored_df = pd.read_parquet(result.latest_predictions_path)
    assert tuple(scored_df.columns) == BATCH_CREDIT_RISK_OUTPUT_COLUMNS
    validate_batch_credit_risk_outputs(scored_df)

    summary = json.loads(Path(result.summary_path).read_text(encoding="utf-8"))
    assert summary["rows_scored"] == len(apps)
    assert summary["ai_system_class"] == "batch"

    log_lines = [
        json.loads(line)
        for line in Path(result.prediction_log_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(log_lines) == len(apps)
    assert log_lines[0]["ai_system_class"] == "batch"
    assert log_lines[0]["model_name"] == "credit_risk_batch"
    assert log_lines[0]["model_version"] == 1
    assert log_lines[0]["feature_group"] == "credit_applications"
    assert log_lines[0]["metadata"]["feature_source"] == "feast_offline"


def test_domain_batch_pipeline_for_fraud_and_churn(tmp_path: Path) -> None:
    store = InMemoryFeatureStore()
    populate_feature_store(store, num_customers=25, num_apps=40)
    registry = InMemoryModelRegistry()

    for domain in ("fraud", "churn"):
        register_synthetic_model(
            store,
            registry,
            tmp_path / "models",
            store_type="batch",
            domain=domain,
            promote=False,
        )
        res = run_domain_batch_inference(
            store_type="batch",
            domain=domain,
            output_dir=tmp_path / "predictions" / domain,
            model_resolution="latest",
            feature_store=store,
            model_registry=registry,
        )
        assert res["store_type"] == "batch"
        assert res["domain"] == domain
        assert res["ai_system_class"] == "batch"
        assert res["rows_scored"] == 25
        assert Path(str(res["latest_predictions_path"])).is_file()
        assert Path(str(res["summary_path"])).is_file()
        log_path = Path(str(res["prediction_log_path"]))
        assert log_path.is_file()
        logs = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
        assert len(logs) == 25
        assert logs[0]["ai_system_class"] == "batch"


def test_batch_scorer_rejects_missing_champion_or_schema_mismatch(tmp_path: Path) -> None:
    store = InMemoryFeatureStore()
    populate_feature_store(store)
    registry = InMemoryModelRegistry()

    cfg = load_credit_risk_config(_CONFIG_PATH, output_dir_override=tmp_path / "predictions")
    scorer = CreditRiskBatchScorer(feature_store=store, model_registry=registry, config=cfg)
    with pytest.raises(RuntimeError, match="No @champion registered"):
        scorer.score()

    register_synthetic_model(
        store, registry, tmp_path / "models", store_type="batch", domain="credit"
    )

    empty_store = InMemoryFeatureStore()
    bad_scorer = CreditRiskBatchScorer(
        feature_store=empty_store,
        model_registry=registry,
        config=cfg,
    )
    with pytest.raises(SchemaMismatchError):
        bad_scorer.score()

    # Also rejects schema mismatch in domain batch pipeline
    register_synthetic_model(
        store, registry, tmp_path / "models", store_type="batch", domain="churn", promote=False
    )
    with pytest.raises(SchemaMismatchError):
        run_domain_batch_inference(
            store_type="batch",
            domain="churn",
            output_dir=tmp_path / "predictions" / "churn",
            model_resolution="latest",
            feature_store=empty_store,
            model_registry=registry,
        )

    # Rejects real-time domain in batch pipeline
    with pytest.raises(ValueError, match="not batch inference"):
        run_domain_batch_inference(
            store_type="real_time",
            domain="fraud",
            output_dir=tmp_path / "predictions" / "fraud_rt",
            feature_store=store,
            model_registry=registry,
        )

    # Rejects mismatched model feature_schema_hash in non-credit batch pipeline
    bad_registry = InMemoryModelRegistry()
    good_model = register_synthetic_model(
        store,
        bad_registry,
        tmp_path / "bad_hash_models",
        store_type="batch",
        domain="fraud",
        promote=False,
    )
    drifted_registry = InMemoryModelRegistry()
    drifted_registry.register_challenger(replace(good_model, version=0, feature_schema_hash="bad"))
    with pytest.raises(SchemaMismatchError, match="feature_schema_hash mismatch"):
        run_domain_batch_inference(
            store_type="batch",
            domain="fraud",
            output_dir=tmp_path / "predictions" / "fraud_bad",
            model_resolution="latest",
            feature_store=store,
            model_registry=drifted_registry,
        )


def test_batch_cli_entrypoints_execute_with_feast_and_mlflow(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo_path = tmp_path / "feature_repo"
    data_dir = tmp_path / "feast_data"
    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').resolve()}"

    rw_store = FeastFeatureStore(repo_path=repo_path, data_dir=data_dir)
    apps = populate_feature_store(rw_store, num_customers=15, num_apps=20, seed=31)
    rw_registry = MlflowModelRegistry(tracking_uri=tracking_uri, experiment_name="cli_batch_test")
    register_synthetic_model(
        rw_store,
        rw_registry,
        tmp_path / "models",
        store_type="batch",
        domain="credit",
        promote=True,
        run_id_suffix="credit",
    )
    register_synthetic_model(
        rw_store,
        rw_registry,
        tmp_path / "models",
        store_type="batch",
        domain="churn",
        promote=True,
        run_id_suffix="churn",
    )

    credit_exit = scorer_mod.main(
        [
            "--config",
            str(_CONFIG_PATH),
            "--repo-path",
            str(repo_path),
            "--data-dir",
            str(data_dir),
            "--output-dir",
            str(tmp_path / "cli_credit_out"),
            "--mlflow-tracking-uri",
            tracking_uri,
            "--mlflow-experiment",
            "cli_batch_test",
            "--model-resolution",
            "champion",
        ]
    )
    assert credit_exit == 0
    credit_payload = json.loads(capsys.readouterr().out)
    assert credit_payload["rows_scored"] == len(apps)
    assert credit_payload["ai_system_class"] == "batch"

    churn_exit = batch_pipeline_mod.main(
        [
            "--store-type",
            "batch",
            "--domain",
            "churn",
            "--repo-path",
            str(repo_path),
            "--data-dir",
            str(data_dir),
            "--output-dir",
            str(tmp_path / "cli_churn_out"),
            "--mlflow-tracking-uri",
            tracking_uri,
            "--mlflow-experiment",
            "cli_batch_test",
        ]
    )
    assert churn_exit == 0
    churn_payload = json.loads(capsys.readouterr().out)
    assert churn_payload["domain"] == "churn"
    assert churn_payload["rows_scored"] == 15

    # Invalid domain exits non-zero cleanly
    err_exit = batch_pipeline_mod.main(
        [
            "--store-type",
            "real_time",
            "--domain",
            "fraud",
            "--repo-path",
            str(repo_path),
            "--data-dir",
            str(data_dir),
        ]
    )
    assert err_exit == 1
