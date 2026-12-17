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
    AISystemClass,
    InferencePipelineConnector,
    PredictionLogStore,
)
from fti_pipelines.model_registry.registry import ModelRegistry, ModelVersion
from fti_pipelines.training_pipeline.connector import (
    TrainedModelResult,
    TrainingPipelineConnector,
)


def _setup_store_and_registry() -> tuple[FeatureStore, ModelRegistry, FeatureGroupSchema, list[datetime]]:
    store = FeatureStore()
    schema = FeatureGroupSchema(
        name="user_activity",
        version=1,
        feature_types={"event_count": int, "avg_session_minutes": float},
    )
    store.register_schema(schema)
    feature_connector = FeaturePipelineConnector(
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
    feature_connector.run(
        [
            RawRecord(entity_key="u1", event_timestamp=t1, payload={"clicks": 5, "minutes": 10.0}),
            RawRecord(entity_key="u2", event_timestamp=t2, payload={"clicks": 15, "minutes": 30.0}),
        ],
        mode="production",
    )

    registry = ModelRegistry()

    def _trainer(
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

    training_connector = TrainingPipelineConnector(
        feature_store=store,
        model_registry=registry,
        feature_schema=schema,
        model_name="churn_classifier",
        trainer=_trainer,
    )
    training_connector.run(
        start_time=t1,
        end_time=t2,
        labels={("u1", t1): 0, ("u2", t2): 1},
        hyperparameters={"threshold": 10.0},
    )
    return store, registry, schema, [t1, t2]


def _dummy_predictor(
    model: ModelVersion,
    records: list[FeatureRecord],
    _context: Mapping[str, Any],
) -> list[int]:
    threshold = float(model.artifact["threshold"])
    return [1 if float(r.features["event_count"]) >= threshold else 0 for r in records]


def test_inference_reads_online_store_and_model_registry_and_writes_prediction_logs() -> None:
    store, registry, _schema, _times = _setup_store_and_registry()
    log_store = PredictionLogStore()
    connector = InferencePipelineConnector(
        feature_store=store,
        model_registry=registry,
        model_name="churn_classifier",
        ai_system_class="real-time",
        predictor=_dummy_predictor,
        prediction_log_store=log_store,
    )

    result = connector.run(entity_keys=["u1", "u2"])

    assert result.ai_system_class == "real-time"
    assert result.model_name == "churn_classifier"
    assert result.model_version == 1
    assert [(p.entity_key, p.value, p.model_version) for p in result.predictions] == [
        ("u1", 0, 1),
        ("u2", 1, 1),
    ]

    logs = log_store.read(model_name="churn_classifier")
    assert len(logs) == 2
    assert logs[0].entity_key == "u1"
    assert logs[0].prediction == 0
    assert logs[0].model_version == 1
    assert logs[0].ai_system_class == "real-time"
    assert logs[0].feature_group == "user_activity"
    assert logs[0].feature_group_version == 1
    assert logs[1].entity_key == "u2"
    assert logs[1].prediction == 1


@pytest.mark.parametrize(
    "system_class",
    ["real-time", "agentic", "batch", "stream"],
)
def test_inference_supports_all_four_ai_system_classes(system_class: AISystemClass) -> None:
    store, registry, _schema, (t1, t2) = _setup_store_and_registry()
    log_store = PredictionLogStore()
    connector = InferencePipelineConnector(
        feature_store=store,
        model_registry=registry,
        model_name="churn_classifier",
        ai_system_class=system_class,
        predictor=_dummy_predictor,
        prediction_log_store=log_store,
    )

    if system_class == "batch":
        result = connector.run(start_time=t1, end_time=t2)
    else:
        result = connector.run(entity_keys=["u1"])

    assert result.ai_system_class == system_class
    assert len(result.predictions) >= 1
    assert all(log.ai_system_class == system_class for log in log_store.read())


def test_inference_pins_explicit_model_version_and_fails_on_invalid_inputs() -> None:
    store, registry, schema, (t1, t2) = _setup_store_and_registry()
    # Register v2 with higher threshold so u2 predicts 0 instead of 1
    v1 = registry.get_model("churn_classifier", version=1)
    registry.register_model(
        "churn_classifier",
        artifact={"threshold": 20.0},
        metrics={"accuracy": 0.5},
        input_schema=schema,
        lineage=v1.lineage,
    )

    pinned = InferencePipelineConnector(
        feature_store=store,
        model_registry=registry,
        model_name="churn_classifier",
        model_version=1,
        ai_system_class="real-time",
        predictor=_dummy_predictor,
    )
    res_v1 = pinned.run(entity_keys=["u2"])
    assert res_v1.model_version == 1
    assert res_v1.predictions[0].value == 1

    latest = InferencePipelineConnector(
        feature_store=store,
        model_registry=registry,
        model_name="churn_classifier",
        ai_system_class="stream",
        predictor=_dummy_predictor,
    )
    res_v2 = latest.run(entity_keys=["u2"])
    assert res_v2.model_version == 2
    assert res_v2.predictions[0].value == 0

    # Missing entity key in online store
    with pytest.raises(ContractViolationError):
        latest.run(entity_keys=["unknown_user"])

    # Invalid AI system class
    with pytest.raises(ContractViolationError):
        InferencePipelineConnector(
            feature_store=store,
            model_registry=registry,
            model_name="churn_classifier",
            ai_system_class="invalid-class",  # type: ignore[arg-type]
            predictor=_dummy_predictor,
        )

    # Batch without time window or entity keys
    batch_connector = InferencePipelineConnector(
        feature_store=store,
        model_registry=registry,
        model_name="churn_classifier",
        ai_system_class="batch",
        predictor=_dummy_predictor,
    )
    with pytest.raises(ContractViolationError):
        batch_connector.run()

    # Non-batch with empty entity_keys
    with pytest.raises(ContractViolationError):
        latest.run(entity_keys=[])
