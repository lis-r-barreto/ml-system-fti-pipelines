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
from fti_pipelines.model_registry.registry import ModelRegistry
from fti_pipelines.training_pipeline.connector import (
    TrainedModelResult,
    TrainingPipelineConnector,
)


def _setup_feature_store() -> tuple[FeatureStore, FeatureGroupSchema, list[datetime]]:
    store = FeatureStore()
    schema = FeatureGroupSchema(
        name="user_activity",
        version=1,
        feature_types={"event_count": int, "avg_session_minutes": float},
    )
    store.register_schema(schema)
    connector = FeaturePipelineConnector(
        feature_store=store,
        schema=schema,
        transform=lambda raw: [
            FeatureRecord(
                entity_key=r.entity_key,
                event_timestamp=r.event_timestamp,
                features={
                    "event_count": int(r.payload["clicks"]),
                    "avg_session_minutes": float(r.payload["minutes"]),
                },
            )
            for r in raw
        ],
    )
    t1 = datetime(2026, 2, 1, 10, 0, tzinfo=UTC)
    t2 = t1 + timedelta(hours=1)
    connector.run(
        [
            RawRecord(entity_key="u1", event_timestamp=t1, payload={"clicks": 5, "minutes": 10.0}),
            RawRecord(entity_key="u2", event_timestamp=t2, payload={"clicks": 15, "minutes": 30.0}),
        ],
        mode="production",
    )
    return store, schema, [t1, t2]


def _dummy_trainer(
    records: list[FeatureRecord],
    labels: list[float | int],
    hyperparameters: Mapping[str, Any],
) -> TrainedModelResult:
    threshold = float(hyperparameters.get("threshold", 10.0))
    preds = [1 if float(r.features["event_count"]) >= threshold else 0 for r in records]
    accuracy = sum(int(p == y) for p, y in zip(preds, labels)) / len(labels)
    return TrainedModelResult(
        artifact={"threshold": threshold, "feature_names": ["event_count", "avg_session_minutes"]},
        metrics={"accuracy": accuracy},
    )


def test_training_reads_offline_store_and_registers_versioned_model_with_metrics() -> None:
    store, schema, (t1, t2) = _setup_feature_store()
    registry = ModelRegistry()
    trainer = TrainingPipelineConnector(
        feature_store=store,
        model_registry=registry,
        feature_schema=schema,
        model_name="churn_classifier",
        trainer=_dummy_trainer,
    )

    labels: dict[tuple[str, datetime], float | int] = {
        ("u1", t1): 0,
        ("u2", t2): 1,
    }
    v1 = trainer.run(
        start_time=t1,
        end_time=t2,
        labels=labels,
        hyperparameters={"threshold": 10},
    )

    assert v1.model_name == "churn_classifier"
    assert v1.version == 1
    assert v1.metrics["accuracy"] == 1.0
    assert v1.input_schema == schema
    assert v1.lineage.feature_group == "user_activity"
    assert v1.lineage.feature_group_version == 1
    assert v1.artifact == {"threshold": 10.0, "feature_names": ["event_count", "avg_session_minutes"]}

    fetched = registry.get_model("churn_classifier")
    assert fetched == v1


def test_retraining_creates_immutable_incremented_versions() -> None:
    store, schema, (t1, t2) = _setup_feature_store()
    registry = ModelRegistry()
    trainer = TrainingPipelineConnector(
        feature_store=store,
        model_registry=registry,
        feature_schema=schema,
        model_name="churn_classifier",
        trainer=_dummy_trainer,
    )

    labels: dict[tuple[str, datetime], float | int] = {
        ("u1", t1): 0,
        ("u2", t2): 1,
    }
    v1 = trainer.run(start_time=t1, end_time=t2, labels=labels, hyperparameters={"threshold": 10})
    v2 = trainer.run(start_time=t1, end_time=t2, labels=labels, hyperparameters={"threshold": 20})

    assert v1.version == 1
    assert v2.version == 2
    assert registry.get_model("churn_classifier", version=1).metrics["accuracy"] == 1.0
    assert registry.get_model("churn_classifier", version=2).metrics["accuracy"] == 0.5
    assert registry.get_model("churn_classifier") == v2
    assert [m.version for m in registry.list_versions("churn_classifier")] == [1, 2]


def test_training_fails_fast_on_empty_window_missing_labels_or_empty_metrics() -> None:
    store, schema, (t1, t2) = _setup_feature_store()
    registry = ModelRegistry()
    trainer = TrainingPipelineConnector(
        feature_store=store,
        model_registry=registry,
        feature_schema=schema,
        model_name="churn_classifier",
        trainer=_dummy_trainer,
    )

    # Empty time window
    with pytest.raises(ContractViolationError):
        trainer.run(
            start_time=t2 + timedelta(days=1),
            end_time=t2 + timedelta(days=2),
            labels={},
        )

    # Missing label for u2
    with pytest.raises(ContractViolationError):
        trainer.run(start_time=t1, end_time=t2, labels={("u1", t1): 0})

    # Naive start_time
    with pytest.raises(ContractViolationError):
        trainer.run(
            start_time=datetime(2026, 2, 1, 0, 0),
            end_time=t2,
            labels={("u1", t1): 0, ("u2", t2): 1},
        )

    # Empty metrics from trainer
    bad_trainer = TrainingPipelineConnector(
        feature_store=store,
        model_registry=registry,
        feature_schema=schema,
        model_name="churn_classifier",
        trainer=lambda _r, _l, _h: TrainedModelResult(artifact={"ok": True}, metrics={}),
    )
    with pytest.raises(ContractViolationError):
        bad_trainer.run(start_time=t1, end_time=t2, labels={("u1", t1): 0, ("u2", t2): 1})

    assert registry.list_versions("churn_classifier") == []
