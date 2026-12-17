from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Mapping

from fti_pipelines.feature_store.models import (
    ContractViolationError,
    FeatureGroupSchema,
    ensure_tz_aware,
)


@dataclass(frozen=True)
class ModelLineage:
    """Lineage metadata linking a model version back to its offline Feature Store training data."""

    feature_group: str
    feature_group_version: int
    start_time: datetime
    end_time: datetime
    hyperparameters: Mapping[str, Any]


@dataclass(frozen=True)
class ModelVersion:
    """Immutable registered model version stored in the Model Registry."""

    model_name: str
    version: int
    artifact: Any
    metrics: Mapping[str, float]
    input_schema: FeatureGroupSchema
    lineage: ModelLineage
    created_at: datetime


class ModelRegistry:
    """Versioned storage for trained models, evaluation metrics, and lineage metadata."""

    def __init__(self) -> None:
        self._models: dict[str, list[ModelVersion]] = defaultdict(list)

    def register_model(
        self,
        model_name: str,
        *,
        artifact: Any,
        metrics: Mapping[str, float],
        input_schema: FeatureGroupSchema,
        lineage: ModelLineage,
    ) -> ModelVersion:
        """Register an immutable new model version with metrics and lineage."""
        if not model_name.strip():
            raise ContractViolationError("model_name must be non-empty")
        if artifact is None:
            raise ContractViolationError("model artifact must not be None")
        if not metrics:
            raise ContractViolationError("metrics must be non-empty when registering a model")
        ensure_tz_aware(lineage.start_time, "lineage.start_time")
        ensure_tz_aware(lineage.end_time, "lineage.end_time")
        if lineage.start_time > lineage.end_time:
            raise ContractViolationError("lineage.start_time must be <= lineage.end_time")

        versions = self._models[model_name]
        next_version = len(versions) + 1
        entry = ModelVersion(
            model_name=model_name,
            version=next_version,
            artifact=artifact,
            metrics=dict(metrics),
            input_schema=input_schema,
            lineage=lineage,
            created_at=datetime.now(UTC),
        )
        versions.append(entry)
        return entry

    def get_model(self, model_name: str, *, version: int | None = None) -> ModelVersion:
        """Retrieve a specific model version, or the latest version when version is None."""
        versions = self._models.get(model_name)
        if not versions:
            raise ContractViolationError(f"Model '{model_name}' not found in ModelRegistry")
        if version is None:
            return versions[-1]
        if version < 1 or version > len(versions):
            raise ContractViolationError(
                f"Model '{model_name}' version {version} not found in ModelRegistry"
            )
        return versions[version - 1]

    def list_versions(self, model_name: str) -> list[ModelVersion]:
        """List all registered versions for a model in ascending order."""
        return list(self._models.get(model_name, []))
