"""TDD tests for FastAPI Inference Service, Online Store, Prediction Sink, and Metrics."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
from prometheus_client import CollectorRegistry

from fti_pipelines.inference.api.app import InferenceSettings, create_app
from fti_pipelines.inference.api.metrics import InferenceMetrics
from fti_pipelines.shared.adapters import InMemoryFeatureStore, InMemoryModelRegistry

from .onnx_fixtures import populate_feature_store, register_synthetic_model

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIG_PATH = _REPO_ROOT / "configs" / "credit_risk.yaml"


def _build_test_client(
    tmp_path: Path,
) -> tuple[TestClient, Path, InMemoryFeatureStore, InMemoryModelRegistry]:
    store = InMemoryFeatureStore()
    populate_feature_store(store, num_customers=30, num_apps=60, seed=23)
    registry = InMemoryModelRegistry()
    register_synthetic_model(
        store,
        registry,
        tmp_path / "models",
        store_type="batch",
        domain="credit",
        promote=True,
    )
    register_synthetic_model(
        store,
        registry,
        tmp_path / "models",
        store_type="real_time",
        domain="fraud",
        promote=False,
    )

    online_sink_dir = tmp_path / "online_sink"
    settings = InferenceSettings(
        credit_risk_config_path=_CONFIG_PATH,
        prediction_output_dir=tmp_path / "predictions",
        online_sink_dir=online_sink_dir,
        model_resolution_mode="latest",
        preload_models=True,
    )
    metrics = InferenceMetrics(registry=CollectorRegistry())
    app = create_app(
        feature_store=store,
        model_registry=registry,
        settings=settings,
        metrics=metrics,
    )
    return TestClient(app), online_sink_dir, store, registry


def test_health_ready_models_and_reload_routes(tmp_path: Path) -> None:
    client, _, store, registry = _build_test_client(tmp_path)
    with client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"
        assert health.json()["ai_system_class"] == "real-time"
        assert health.headers.get("x-content-type-options") == "nosniff"
        assert health.headers.get("x-frame-options") == "DENY"
        assert health.headers.get("cache-control") == "no-store"
        assert health.headers.get("cross-origin-resource-policy") == "same-origin"

        # Untrusted model_name must never be reflected into Prometheus /metrics labels.
        xss_probe = "<script>alert(1);</script>"
        for reload_path in ("/reload-models", "/models/reload"):
            bad_reload = client.post(reload_path, params={"model_name": xss_probe})
            assert bad_reload.status_code == 422
        metrics_resp = client.get("/metrics")
        assert metrics_resp.status_code == 200
        assert "<script>" not in metrics_resp.text

        ready = client.get("/ready")
        assert ready.status_code == 200
        ready_body = ready.json()
        assert ready_body["ready"] is True
        assert ready_body["models_loaded"] == 2

        models_resp = client.get("/models")
        assert models_resp.status_code == 200
        models = {m["model_name"]: m for m in models_resp.json()["models"]}
        assert models["credit_risk_batch"]["loaded"] is True
        assert models["fraud_online"]["loaded"] is True

        # Canonical /reload-models endpoint + /models/reload alias
        reload_resp = client.post("/reload-models")
        assert reload_resp.status_code == 200
        assert reload_resp.json()["reloaded"]["credit_risk_batch"] == 1
        assert reload_resp.json()["reloaded"]["fraud_online"] == 1

        # Register v2 of fraud_online and hot-reload via /models/reload
        register_synthetic_model(
            store,
            registry,
            tmp_path / "models",
            store_type="real_time",
            domain="fraud",
            promote=True,
            weight_value=0.35,
            run_id_suffix="v2",
        )
        alias_reload = client.post("/models/reload?model_name=fraud_online")
        assert alias_reload.status_code == 200
        assert alias_reload.json()["reloaded"]["fraud_online"] == 2

        metrics_after_reload = client.get("/metrics").text
        loaded_lines = [
            line
            for line in metrics_after_reload.splitlines()
            if line.startswith("inference_model_loaded_version{")
            and 'model_name="fraud_online"' in line
        ]
        assert len(loaded_lines) == 1
        assert "run_id=\"synthetic-fraud_online-run-v2\"" in loaded_lines[0]


def test_predict_offline_online_sink_and_prometheus_metrics(tmp_path: Path) -> None:
    client, online_sink_dir, _, _ = _build_test_client(tmp_path)
    with client:
        # 1. Batch domain via /predict/{model_name} uses offline store
        samples = client.get("/models/credit_risk_batch/sample-entities?limit=3").json()["samples"]
        pred_resp = client.post(
            "/predict/credit_risk_batch",
            json={"entities": samples, "decision_threshold": 0.5},
        )
        assert pred_resp.status_code == 200
        body = pred_resp.json()
        assert body["feature_source"] == "feast_offline"
        assert body["ai_system_class"] == "batch"
        assert len(body["predictions"]) == 3

        # 2. Real-time domain (`fraud_online`) via canonical /predict uses online store
        fraud_samples = client.get("/models/fraud_online/sample-entities?limit=2").json()["samples"]
        online_resp = client.post(
            "/predict",
            json={"entities": fraud_samples},
        )
        assert online_resp.status_code == 200
        online_body = online_resp.json()
        assert online_body["model_name"] == "fraud_online"
        assert online_body["feature_source"] == "feast_online"
        assert online_body["ai_system_class"] == "real-time"
        assert len(online_body["predictions"]) == 2

        # 3. Verify JsonlPredictionSink persisted PredictionLog JSONL records
        sink_file = online_sink_dir / "fraud_online" / "predictions.jsonl"
        assert sink_file.is_file()
        sink_lines = [
            json.loads(line) for line in sink_file.read_text(encoding="utf-8").splitlines()
        ]
        assert len(sink_lines) == 2
        assert sink_lines[0]["model_name"] == "fraud_online"
        assert sink_lines[0]["ai_system_class"] == "real-time"
        assert sink_lines[0]["feature_group"] == "card_window_aggs"
        assert sink_lines[0]["metadata"]["feature_source"] == "feast_online"

        # 4. Trigger batch scoring via API
        batch_resp = client.post("/predict/batch/credit-risk", json={})
        assert batch_resp.status_code == 200
        assert batch_resp.json()["rows_scored"] == 60

        # 5. Verify Prometheus Golden Signals + ML + Sink metrics
        metrics_text = client.get("/metrics").text
        assert "inference_http_requests_total" in metrics_text
        assert 'status_class="2xx"' in metrics_text
        assert "inference_predictions_total" in metrics_text
        assert "inference_stage_duration_seconds" in metrics_text
        assert "inference_prediction_sink_records_total" in metrics_text
        assert "inference_batch_runs_total" in metrics_text


def test_predict_inline_features_and_validation_errors(tmp_path: Path) -> None:
    client, _, _, _ = _build_test_client(tmp_path)
    with client:
        inline_resp = client.post(
            "/predict",
            json={
                "features": [
                    {
                        "age_years": 35,
                        "income_annual": 75000.0,
                        "employment_years": 6.0,
                        "home_ownership": "RENT",
                        "tenure_months": 24,
                        "num_active_cards": 2,
                        "tx_amount_mavg_7d": 120.0,
                        "tx_amount_mstd_7d": 25.0,
                        "tx_count_24h": 2,
                        "tx_count_7d": 10,
                        "loc_delta_mavg_7d": 1.5,
                    }
                ]
            },
        )
        assert inline_resp.status_code == 200
        inline_body = inline_resp.json()
        assert inline_body["feature_source"] == "inline"
        assert len(inline_body["predictions"]) == 1

        # feature_overrides with inline features is rejected
        assert (
            client.post(
                "/predict",
                json={
                    "features": [{"age_years": 35}],
                    "feature_overrides": [{"age_years": 40}],
                },
            ).status_code
            == 422
        )

        # feature_overrides with entities supports overrides and rejects unknown columns
        fraud_samples = client.get("/models/fraud_online/sample-entities?limit=1").json()["samples"]
        override_ok = client.post(
            "/predict",
            json={
                "entities": fraud_samples,
                "feature_overrides": [{"tx_amount_mavg_7d": 500.0}],
            },
        )
        assert override_ok.status_code == 200
        assert (
            client.post(
                "/predict",
                json={
                    "entities": fraud_samples,
                    "feature_overrides": [{"does_not_exist": 1.0}],
                },
            ).status_code
            == 422
        )

        assert client.post("/predict/credit_risk_batch", json={}).status_code == 422
        assert client.post("/predict", json={}).status_code == 422
        assert (
            client.post(
                "/predict/credit_risk_batch",
                json={
                    "entities": [{"customer_id": "CUST-0001"}],
                    "low_risk_max": 0.7,
                    "medium_risk_max": 0.5,
                },
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/predict/nonexistent_model",
                json={"entities": [{"customer_id": "CUST-0001"}]},
            ).status_code
            == 404
        )
        assert (
            client.post(
                "/predict/foo' OR name LIKE '%",
                json={"entities": [{"customer_id": "CUST-0001"}]},
            ).status_code
            == 422
        )
