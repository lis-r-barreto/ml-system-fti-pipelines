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
from fti_pipelines.inference_pipeline import (
    AISystemClass,
    InferencePipelineConnector,
    PredictionLogStore,
    get_ai_system_class_profile,
)
from fti_pipelines.model_registry.registry import ModelRegistry, ModelVersion
from fti_pipelines.training_pipeline.connector import (
    TrainedModelResult,
    TrainingPipelineConnector,
)


def _setup_pipeline_dependencies() -> tuple[FeatureStore, ModelRegistry, datetime, datetime]:
    store = FeatureStore()
    schema = FeatureGroupSchema(
        name="user_activity",
        version=1,
        feature_types={"event_count": int},
    )
    store.register_schema(schema)
    t1 = datetime(2026, 4, 1, 10, 0, tzinfo=UTC)
    t2 = t1 + timedelta(hours=1)
    FeaturePipelineConnector(
        feature_store=store,
        schema=schema,
        transform=lambda raw: [
            FeatureRecord(
                entity_key=r.entity_key,
                event_timestamp=r.event_timestamp,
                features={"event_count": int(r.payload["clicks"])},
            )
            for r in raw
        ],
    ).run(
        [
            RawRecord(entity_key="u1", event_timestamp=t1, payload={"clicks": 5}),
            RawRecord(entity_key="u2", event_timestamp=t2, payload={"clicks": 15}),
        ],
        mode="production",
    )

    registry = ModelRegistry()
    TrainingPipelineConnector(
        feature_store=store,
        model_registry=registry,
        feature_schema=schema,
        model_name="activity_model",
        trainer=lambda _records, _labels, _params: TrainedModelResult(
            artifact={"threshold": 10},
            metrics={"accuracy": 1.0},
        ),
    ).run(start_time=t1, end_time=t2, labels={("u1", t1): 0, ("u2", t2): 1})
    return store, registry, t1, t2


def _predict(
    model: ModelVersion,
    records: list[FeatureRecord],
    _ctx: Mapping[str, Any],
) -> list[int]:
    threshold = int(model.artifact["threshold"])
    return [1 if int(r.features["event_count"]) >= threshold else 0 for r in records]


@pytest.mark.parametrize(
    ("system_class", "expected_tier"),
    [
        ("real-time", "online"),
        ("agentic", "online"),
        ("batch", "offline"),
        ("stream", "online"),
    ],
)
def test_ai_system_class_profile_matches_feature_store_tier(
    system_class: AISystemClass,
    expected_tier: str,
) -> None:
    profile = get_ai_system_class_profile(system_class)
    assert profile.ai_system_class == system_class
    assert profile.feature_store_tier == expected_tier

    store, registry, t1, t2 = _setup_pipeline_dependencies()
    log_store = PredictionLogStore()
    connector = InferencePipelineConnector(
        feature_store=store,
        model_registry=registry,
        model_name="activity_model",
        ai_system_class=system_class,
        predictor=_predict,
        prediction_log_store=log_store,
    )

    if profile.feature_store_tier == "offline":
        result = connector.run(start_time=t1, end_time=t2)
    else:
        result = connector.run(entity_keys=["u1", "u2"])

    assert result.ai_system_class == system_class
    assert len(result.prediction_logs) == 2
    assert all(log.ai_system_class == system_class for log in log_store.read())


def test_invalid_ai_system_class_profile_raises_contract_violation() -> None:
    with pytest.raises(ContractViolationError):
        get_ai_system_class_profile("unknown")
