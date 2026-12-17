from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Mapping

from fti_pipelines.feature_store.models import (
    ContractViolationError,
    FeatureGroupSchema,
    FeatureRecord,
    ensure_tz_aware,
)
from fti_pipelines.feature_store.store import FeatureStore
from fti_pipelines.model_registry.registry import (
    ModelLineage,
    ModelRegistry,
    ModelVersion,
)


@dataclass(frozen=True)
class TrainedModelResult:
    """Output produced by a model training function before registry persistence."""

    artifact: Any
    metrics: Mapping[str, float]


TrainerFn = Callable[
    [list[FeatureRecord], list[float | int], Mapping[str, Any]],
    TrainedModelResult,
]


class TrainingPipelineConnector:
    """Reads features from the offline Feature Store, trains a model, and registers it."""

    def __init__(
        self,
        *,
        feature_store: FeatureStore,
        model_registry: ModelRegistry,
        feature_schema: FeatureGroupSchema,
        model_name: str,
        trainer: TrainerFn,
    ) -> None:
        self._feature_store = feature_store
        self._model_registry = model_registry
        self._feature_schema = feature_schema
        self._model_name = model_name
        self._trainer = trainer

    def run(
        self,
        *,
        start_time: datetime,
        end_time: datetime,
        labels: Mapping[tuple[str, datetime], float | int],
        hyperparameters: Mapping[str, Any] | None = None,
    ) -> ModelVersion:
        """Read offline features, train model, and register a new ModelVersion with metrics."""
        ensure_tz_aware(start_time, "start_time")
        ensure_tz_aware(end_time, "end_time")
        if start_time > end_time:
            raise ContractViolationError("Training window requires start_time <= end_time")

        records = self._feature_store.offline.read(
            self._feature_schema.name,
            start_time=start_time,
            end_time=end_time,
        )
        if not records:
            raise ContractViolationError(
                f"No offline feature records found for '{self._feature_schema.name}' in window"
            )

        self._feature_store.validate(self._feature_schema.name, records)

        target_labels: list[float | int] = []
        for record in records:
            key = (record.entity_key, record.event_timestamp)
            if key not in labels:
                raise ContractViolationError(
                    f"Missing target label for entity '{record.entity_key}' at {record.event_timestamp.isoformat()}"
                )
            target_labels.append(labels[key])

        params = dict(hyperparameters) if hyperparameters is not None else {}
        trained = self._trainer(records, target_labels, params)

        lineage = ModelLineage(
            feature_group=self._feature_schema.name,
            feature_group_version=self._feature_schema.version,
            start_time=start_time,
            end_time=end_time,
            hyperparameters=params,
        )
        return self._model_registry.register_model(
            self._model_name,
            artifact=trained.artifact,
            metrics=trained.metrics,
            input_schema=self._feature_schema,
            lineage=lineage,
        )
