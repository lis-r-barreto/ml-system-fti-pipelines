"""TDD unit tests for inference domains, PredictionSink, FeatureConsumer, and ModelLoader."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest

from fti_pipelines.inference.domains import (
    INFERENCE_DOMAIN_REGISTRY,
    list_inference_domain_specs,
    resolve_inference_domain_by_model,
    resolve_inference_domain_spec,
)
from fti_pipelines.inference.feature_consumer import FeatureConsumer
from fti_pipelines.inference.model_loader import (
    ModelLoader,
    extract_positive_probabilities,
    list_known_domain_models,
)
from fti_pipelines.inference.prediction_sink import JsonlPredictionSink, PredictionSink
from fti_pipelines.shared.adapters import InMemoryFeatureStore, InMemoryModelRegistry
from fti_pipelines.shared.core.inference import PredictionLog

from .onnx_fixtures import populate_feature_store, register_synthetic_model


def test_inference_domain_registry_covers_all_four_domains_with_ai_system_classes() -> None:
    specs = list_inference_domain_specs()
    assert len(specs) == 4
    assert len(INFERENCE_DOMAIN_REGISTRY) == 4

    credit = resolve_inference_domain_spec("batch", "credit")
    assert credit.model_name == "credit_risk_batch"
    assert credit.serving_mode == "batch"
    assert credit.ai_system_class == "batch"
    assert credit.entity_keys == ("application_id", "customer_id")

    fraud_batch = resolve_inference_domain_spec("batch", "fraud")
    assert fraud_batch.model_name == "fraud_batch"
    assert fraud_batch.ai_system_class == "batch"

    churn = resolve_inference_domain_spec("batch", "churn")
    assert churn.model_name == "churn_batch"
    assert churn.ai_system_class == "batch"

    fraud_online = resolve_inference_domain_spec("real_time", "fraud")
    assert fraud_online.model_name == "fraud_online"
    assert fraud_online.serving_mode == "online"
    assert fraud_online.ai_system_class == "real-time"

    assert resolve_inference_domain_by_model("fraud_online") == fraud_online
    assert set(list_known_domain_models().keys()) == {
        "credit_risk_batch",
        "fraud_batch",
        "churn_batch",
        "fraud_online",
    }

    with pytest.raises(KeyError):
        resolve_inference_domain_by_model("unknown_model")


def test_jsonl_prediction_sink_writes_and_reads_prediction_logs(tmp_path: Path) -> None:
    sink = JsonlPredictionSink(tmp_path / "sink")
    assert isinstance(sink, PredictionSink)
    assert sink.write_logs("fraud_online", []) == 0
    assert sink.read_logs("fraud_online") == []

    logs = [
        PredictionLog(
            entity_key="4000000000000001",
            prediction=1,
            model_name="fraud_online",
            model_version=2,
            ai_system_class="real-time",
            feature_group="card_window_aggs",
            timestamp=datetime(2026, 6, 1, 12, 0, tzinfo=UTC),
            feature_view_version="v1",
            run_id="run-123",
            probability=0.87,
            risk_band="high",
            metadata={"feature_source": "feast_online"},
        )
    ]
    written = sink.write_logs("fraud_online", logs)
    assert written == 1

    rows = sink.read_logs("fraud_online")
    assert len(rows) == 1
    assert rows[0]["entity_key"] == "4000000000000001"
    assert rows[0]["ai_system_class"] == "real-time"
    assert rows[0]["model_version"] == 2
    assert rows[0]["metadata"]["feature_source"] == "feast_online"


def test_feature_consumer_routes_online_and_offline_and_enriches_keys() -> None:
    store = InMemoryFeatureStore()
    populate_feature_store(store, num_customers=10, num_apps=15, seed=7)
    consumer = FeatureConsumer(store)

    status = consumer.feature_store_status()
    assert status["ready"] is True

    # Real-time fraud enriches missing customer_id from card_window_aggs and uses online store
    online_df, online_src = consumer.fetch_features_for_entities(
        "fraud_online",
        [{"cc_num": "4000000000000000"}],
        feature_overrides=[{"tx_amount_mavg_7d": 999.5}],
    )
    assert online_src == "feast_online"
    assert len(online_df) == 1
    assert online_df.loc[0, "customer_id"] == "CUST-0000"
    assert float(online_df["tx_amount_mavg_7d"].iloc[0]) == pytest.approx(999.5)

    # Nullable override on integer column and unknown override validation
    none_override_df, _ = consumer.fetch_features_for_entities(
        "fraud_online",
        [{"cc_num": "4000000000000000"}],
        feature_overrides=[{"tx_count_24h": None}],
    )
    assert np.isnan(float(none_override_df["tx_count_24h"].iloc[0]))

    with pytest.raises(ValueError, match="Unknown feature_override column"):
        consumer.fetch_features_for_entities(
            "fraud_online",
            [{"cc_num": "4000000000000000"}],
            feature_overrides=[{"nonexistent_col": 1.0}],
        )

    # Batch credit enriches missing customer_id and uses offline store without labels
    offline_df, offline_src = consumer.fetch_features_for_entities(
        "credit_risk_batch",
        [{"application_id": "APP-00000"}],
    )
    assert offline_src == "feast_offline"
    assert len(offline_df) == 1
    assert "default_label" not in offline_df.columns

    samples = consumer.sample_entities("fraud_online", limit=3)
    assert len(samples) == 3
    assert {"cc_num", "customer_id", "event_timestamp"}.issubset(samples[0].keys())


def test_model_loader_caches_hot_reloads_and_scores_probabilities(tmp_path: Path) -> None:
    store = InMemoryFeatureStore()
    populate_feature_store(store, num_customers=10, num_apps=15, seed=11)
    registry = InMemoryModelRegistry()

    register_synthetic_model(
        store,
        registry,
        tmp_path / "models",
        store_type="real_time",
        domain="fraud",
        promote=True,
        weight_value=0.15,
        run_id_suffix="v1",
    )

    loader = ModelLoader(registry, resolution_mode="champion")
    bundle_v1 = loader.get_model("fraud_online")
    assert bundle_v1.version == 1
    assert bundle_v1.status == "champion"
    assert loader.get_model("fraud_online") is bundle_v1

    consumer = FeatureConsumer(store)
    features_df, _ = consumer.fetch_features_for_entities(
        "fraud_online",
        [{"cc_num": "4000000000000000"}],
    )
    probs = loader.predict_probabilities(bundle_v1, features_df)
    assert probs.shape == (1,)
    assert 0.0 <= float(probs[0]) <= 1.0

    # Register & promote v2, then hot-reload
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
    reloaded = loader.reload("fraud_online")
    assert reloaded["fraud_online"].version == 2
    assert loader.get_model("fraud_online").version == 2

    # ZipMap list[dict] and 2D array probability extraction
    zipmap_probs = extract_positive_probabilities(
        [np.array([0, 1]), [{0: 0.8, 1: 0.2}, {0: 0.3, 1: 0.7}]],
        expected_rows=2,
    )
    assert np.allclose(zipmap_probs, [0.2, 0.7])


def test_model_loader_and_jsonl_sink_thread_safety(tmp_path: Path) -> None:
    store = InMemoryFeatureStore()
    populate_feature_store(store, num_customers=10, num_apps=15, seed=13)
    registry = InMemoryModelRegistry()
    register_synthetic_model(
        store,
        registry,
        tmp_path / "models",
        store_type="real_time",
        domain="fraud",
        promote=True,
    )
    loader = ModelLoader(registry, resolution_mode="champion")
    sink = JsonlPredictionSink(tmp_path / "concurrent_sink")
    consumer = FeatureConsumer(store)
    features_df, _ = consumer.fetch_features_for_entities(
        "fraud_online",
        [{"cc_num": "4000000000000000"}],
    )

    def _worker(worker_idx: int) -> int:
        bundle = loader.get_model("fraud_online")
        prob = float(loader.predict_probabilities(bundle, features_df)[0])
        log = PredictionLog(
            entity_key=f"400000000000{worker_idx:04d}",
            prediction=1 if prob >= 0.5 else 0,
            model_name=bundle.model_name,
            model_version=bundle.version,
            ai_system_class="real-time",
            feature_group=bundle.feature_view_name,
            timestamp=datetime(2026, 6, 1, 12, 0, tzinfo=UTC),
            probability=prob,
            risk_band="low",
        )
        return sink.write_logs("fraud_online", [log])

    with ThreadPoolExecutor(max_workers=6) as pool:
        written_counts = list(pool.map(_worker, range(24)))
    assert sum(written_counts) == 24
    assert len(sink.read_logs("fraud_online")) == 24
