from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any, Mapping
import pytest

from fti_pipelines.feature_pipeline.connector import FeaturePipelineConnector, RawRecord
from fti_pipelines.feature_store.models import (
    ContractViolationError,
    FeatureGroupSchema,
    FeatureRecord,
)
from fti_pipelines.feature_store.store import FeatureStore
from fti_pipelines.inference_pipeline.connector import (
    InferencePipelineConnector,
    PredictionLogStore,
)
from fti_pipelines.model_registry.registry import ModelRegistry, ModelVersion
from fti_pipelines.training_pipeline.connector import (
    TrainedModelResult,
    TrainingPipelineConnector,
)


def _transform_user_events(raw_records: list[RawRecord]) -> list[FeatureRecord]:
    return [
        FeatureRecord(
            entity_key=r.entity_key,
            event_timestamp=r.event_timestamp,
            features={
                "event_count": int(r.payload["clicks"]),
                "avg_session_minutes": float(r.payload["minutes"]),
            },
        )
        for r in raw_records
    ]


def _train_threshold_model(
    records: list[FeatureRecord],
    labels: list[float | int],
    hyperparameters: Mapping[str, Any],
) -> TrainedModelResult:
    threshold = float(hyperparameters.get("threshold", 10.0))
    preds = [1 if float(r.features["event_count"]) >= threshold else 0 for r in records]
    accuracy = sum(int(p == y) for p, y in zip(preds, labels)) / len(labels)
    return TrainedModelResult(
        artifact={"threshold": threshold},
        metrics={"accuracy": accuracy},
    )


def _score_threshold_model(
    model: ModelVersion,
    records: list[FeatureRecord],
    _context: Mapping[str, Any],
) -> list[int]:
    threshold = float(model.artifact["threshold"])
    return [1 if float(r.features["event_count"]) >= threshold else 0 for r in records]


def test_full_fti_end_to_end_data_flow() -> None:
    """Verify Feature -> FeatureStore -> Training -> ModelRegistry -> Inference -> Predictions."""
    store = FeatureStore()
    registry = ModelRegistry()
    log_store = PredictionLogStore()

    schema = FeatureGroupSchema(
        name="user_engagement",
        version=1,
        feature_types={"event_count": int, "avg_session_minutes": float},
    )
    store.register_schema(schema)

    t1 = datetime(2026, 3, 1, 9, 0, tzinfo=UTC)
    t2 = t1 + timedelta(hours=1)
    t3 = t2 + timedelta(hours=1)

    # 1. Feature Pipeline -> Feature Store (online + offline)
    feature_pipeline = FeaturePipelineConnector(
        feature_store=store,
        schema=schema,
        transform=_transform_user_events,
    )
    ingest_summary = feature_pipeline.run(
        [
            RawRecord(entity_key="u1", event_timestamp=t1, payload={"clicks": 4, "minutes": 8.0}),
            RawRecord(entity_key="u2", event_timestamp=t2, payload={"clicks": 16, "minutes": 24.0}),
            RawRecord(entity_key="u3", event_timestamp=t3, payload={"clicks": 12, "minutes": 18.0}),
        ],
        mode="production",
    )
    assert ingest_summary.online_written == 3
    assert ingest_summary.offline_written == 3
    assert len(store.offline.read("user_engagement")) == 3
    assert set(store.online.read("user_engagement", ["u1", "u2", "u3"])) == {"u1", "u2", "u3"}

    # 2. Training Pipeline (reads offline store) -> Model Registry (writes versioned model)
    training_pipeline = TrainingPipelineConnector(
        feature_store=store,
        model_registry=registry,
        feature_schema=schema,
        model_name="engagement_classifier",
        trainer=_train_threshold_model,
    )
    v1 = training_pipeline.run(
        start_time=t1,
        end_time=t3,
        labels={("u1", t1): 0, ("u2", t2): 1, ("u3", t3): 1},
        hyperparameters={"threshold": 10.0},
    )
    assert v1.version == 1
    assert v1.metrics["accuracy"] == 1.0
    assert v1.lineage.feature_group == "user_engagement"
    assert registry.get_model("engagement_classifier") == v1

    # 3. Inference Pipeline (reads online store + model registry) -> Predictions + Logs
    inference_pipeline = InferencePipelineConnector(
        feature_store=store,
        model_registry=registry,
        model_name="engagement_classifier",
        ai_system_class="real-time",
        predictor=_score_threshold_model,
        prediction_log_store=log_store,
    )
    result = inference_pipeline.run(entity_keys=["u1", "u2", "u3"])

    assert result.ai_system_class == "real-time"
    assert result.model_version == 1
    assert [(p.entity_key, p.value, p.model_version) for p in result.predictions] == [
        ("u1", 0, 1),
        ("u2", 1, 1),
        ("u3", 1, 1),
    ]
    logs = log_store.read(model_name="engagement_classifier")
    assert len(logs) == 3
    assert all(log.model_version == 1 and log.ai_system_class == "real-time" for log in logs)


def test_backfill_retrain_and_batch_vs_online_inference_flow() -> None:
    """Verify backfill, model version lifecycle, and batch inference over offline store."""
    store = FeatureStore()
    registry = ModelRegistry()
    schema = FeatureGroupSchema(
        name="user_engagement",
        version=1,
        feature_types={"event_count": int, "avg_session_minutes": float},
    )
    store.register_schema(schema)

    t1 = datetime(2026, 3, 2, 10, 0, tzinfo=UTC)
    t2 = t1 + timedelta(hours=1)

    feature_pipeline = FeaturePipelineConnector(
        feature_store=store,
        schema=schema,
        transform=_transform_user_events,
    )
    feature_pipeline.run(
        [
            RawRecord(entity_key="u1", event_timestamp=t1, payload={"clicks": 5, "minutes": 10.0}),
            RawRecord(entity_key="u2", event_timestamp=t2, payload={"clicks": 15, "minutes": 20.0}),
        ],
        mode="production",
    )

    training_pipeline = TrainingPipelineConnector(
        feature_store=store,
        model_registry=registry,
        feature_schema=schema,
        model_name="engagement_classifier",
        trainer=_train_threshold_model,
    )
    training_pipeline.run(
        start_time=t1,
        end_time=t2,
        labels={("u1", t1): 0, ("u2", t2): 1},
        hyperparameters={"threshold": 10.0},
    )

    # Backfill u1 with updated clicks and retrain as v2 with higher threshold
    feature_pipeline.run(
        [
            RawRecord(entity_key="u1", event_timestamp=t1, payload={"clicks": 12, "minutes": 14.0}),
            RawRecord(entity_key="u2", event_timestamp=t2, payload={"clicks": 25, "minutes": 30.0}),
        ],
        mode="backfill",
        start_time=t1,
        end_time=t2,
    )
    v2 = training_pipeline.run(
        start_time=t1,
        end_time=t2,
        labels={("u1", t1): 0, ("u2", t2): 1},
        hyperparameters={"threshold": 20.0},
    )
    assert v2.version == 2
    assert v2.metrics["accuracy"] == 1.0

    # Batch inference reads offline store with latest model (v2)
    batch_inference = InferencePipelineConnector(
        feature_store=store,
        model_registry=registry,
        model_name="engagement_classifier",
        ai_system_class="batch",
        predictor=_score_threshold_model,
    )
    batch_result = batch_inference.run(start_time=t1, end_time=t2)
    assert batch_result.model_version == 2
    assert [(p.entity_key, p.value) for p in batch_result.predictions] == [("u1", 0), ("u2", 1)]

    # Online inference pinned to v1 sees backfilled u1 features (clicks=12 >= 10 -> 1)
    pinned_v1 = InferencePipelineConnector(
        feature_store=store,
        model_registry=registry,
        model_name="engagement_classifier",
        model_version=1,
        ai_system_class="real-time",
        predictor=_score_threshold_model,
    )
    v1_result = pinned_v1.run(entity_keys=["u1", "u2"])
    assert v1_result.model_version == 1
    assert [(p.entity_key, p.value) for p in v1_result.predictions] == [("u1", 1), ("u2", 1)]


def test_fti_boundaries_fail_fast_when_upstream_artifacts_are_missing() -> None:
    """Verify training and inference fail fast when upstream stores are empty."""
    store = FeatureStore()
    registry = ModelRegistry()
    schema = FeatureGroupSchema(
        name="user_engagement",
        version=1,
        feature_types={"event_count": int, "avg_session_minutes": float},
    )
    store.register_schema(schema)

    t1 = datetime(2026, 3, 3, 10, 0, tzinfo=UTC)
    training_pipeline = TrainingPipelineConnector(
        feature_store=store,
        model_registry=registry,
        feature_schema=schema,
        model_name="engagement_classifier",
        trainer=_train_threshold_model,
    )
    with pytest.raises(ContractViolationError):
        training_pipeline.run(start_time=t1, end_time=t1, labels={})

    inference_pipeline = InferencePipelineConnector(
        feature_store=store,
        model_registry=registry,
        model_name="engagement_classifier",
        ai_system_class="real-time",
        predictor=_score_threshold_model,
    )
    with pytest.raises(ContractViolationError):
        inference_pipeline.run(entity_keys=["u1"])
