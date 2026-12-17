from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Callable, Literal, Mapping, Sequence

from fti_pipelines.feature_store.models import (
    ContractViolationError,
    FeatureRecord,
    ensure_tz_aware,
)
from fti_pipelines.feature_store.store import FeatureStore
from fti_pipelines.model_registry.registry import ModelRegistry, ModelVersion

AISystemClass = Literal["real-time", "agentic", "batch", "stream"]
VALID_AI_SYSTEM_CLASSES: frozenset[str] = frozenset(
    {"real-time", "agentic", "batch", "stream"}
)
FeatureStoreTier = Literal["online", "offline"]


@dataclass(frozen=True)
class AISystemClassProfile:
    """Design profile describing how an AI system class maps to Feature Store tiers."""

    ai_system_class: AISystemClass
    feature_store_tier: FeatureStoreTier
    execution_pattern: str


AI_SYSTEM_CLASS_PROFILES: dict[AISystemClass, AISystemClassProfile] = {
    "real-time": AISystemClassProfile(
        ai_system_class="real-time",
        feature_store_tier="online",
        execution_pattern="Synchronous request-response scoring",
    ),
    "agentic": AISystemClassProfile(
        ai_system_class="agentic",
        feature_store_tier="online",
        execution_pattern="Autonomous tool/LLM-driven scoring",
    ),
    "batch": AISystemClassProfile(
        ai_system_class="batch",
        feature_store_tier="offline",
        execution_pattern="Scheduled windowed batch scoring",
    ),
    "stream": AISystemClassProfile(
        ai_system_class="stream",
        feature_store_tier="online",
        execution_pattern="Continuous event-driven scoring",
    ),
}


def get_ai_system_class_profile(ai_system_class: str) -> AISystemClassProfile:
    """Return the design profile for a valid AI system class, raising ContractViolationError otherwise."""
    if ai_system_class not in AI_SYSTEM_CLASS_PROFILES:
        raise ContractViolationError(
            f"Invalid ai_system_class '{ai_system_class}'; expected one of {sorted(VALID_AI_SYSTEM_CLASSES)}"
        )
    return AI_SYSTEM_CLASS_PROFILES[ai_system_class]

PredictionValue = int | float | str | bool


@dataclass(frozen=True)
class PredictionRecord:
    """Typed prediction output produced by the Inference Pipeline."""

    entity_key: str
    value: PredictionValue
    model_name: str
    model_version: int


@dataclass(frozen=True)
class PredictionLog:
    """Structured prediction log linking a prediction to its model version and AI system class."""

    entity_key: str
    prediction: PredictionValue
    model_name: str
    model_version: int
    ai_system_class: AISystemClass
    feature_group: str
    feature_group_version: int
    timestamp: datetime


class PredictionLogStore:
    """Append-only store for structured Inference Pipeline prediction logs."""

    def __init__(self) -> None:
        self._logs: list[PredictionLog] = []

    def write(self, logs: Sequence[PredictionLog]) -> int:
        """Append prediction logs and return the count written."""
        self._logs.extend(logs)
        return len(logs)

    def read(self, *, model_name: str | None = None) -> list[PredictionLog]:
        """Read recorded prediction logs, optionally filtered by model name."""
        if model_name is None:
            return list(self._logs)
        return [log for log in self._logs if log.model_name == model_name]


@dataclass(frozen=True)
class InferenceResult:
    """Complete output of an Inference Pipeline run."""

    ai_system_class: AISystemClass
    model_name: str
    model_version: int
    predictions: list[PredictionRecord]
    prediction_logs: list[PredictionLog]


PredictorFn = Callable[
    [ModelVersion, list[FeatureRecord], Mapping[str, Any]],
    Sequence[PredictionValue],
]


class InferencePipelineConnector:
    """Reads precomputed features from the Feature Store and a versioned model from the Model Registry."""

    def __init__(
        self,
        *,
        feature_store: FeatureStore,
        model_registry: ModelRegistry,
        model_name: str,
        ai_system_class: AISystemClass,
        predictor: PredictorFn,
        model_version: int | None = None,
        prediction_log_store: PredictionLogStore | None = None,
    ) -> None:
        if not model_name.strip():
            raise ContractViolationError("model_name must be non-empty")
        if ai_system_class not in VALID_AI_SYSTEM_CLASSES:
            raise ContractViolationError(
                f"Invalid ai_system_class '{ai_system_class}'; expected one of {sorted(VALID_AI_SYSTEM_CLASSES)}"
            )
        self._feature_store = feature_store
        self._model_registry = model_registry
        self._model_name = model_name
        self._model_version = model_version
        self._ai_system_class: AISystemClass = ai_system_class
        self._predictor = predictor
        self._prediction_log_store = prediction_log_store or PredictionLogStore()

    @property
    def ai_system_class(self) -> AISystemClass:
        """Return the declared AI system class for this inference pipeline."""
        return self._ai_system_class

    @property
    def prediction_log_store(self) -> PredictionLogStore:
        """Return the prediction log store used by this connector."""
        return self._prediction_log_store

    def run(
        self,
        *,
        entity_keys: Sequence[str] | None = None,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> InferenceResult:
        """Fetch features and registered model, score predictions, and write prediction logs."""
        model = self._model_registry.get_model(
            self._model_name, version=self._model_version
        )
        records = self._load_features(
            model,
            entity_keys=entity_keys,
            start_time=start_time,
            end_time=end_time,
        )
        for record in records:
            model.input_schema.validate(record)

        ctx = dict(context) if context is not None else {}
        raw_predictions = list(self._predictor(model, records, ctx))
        if len(raw_predictions) != len(records):
            raise ContractViolationError(
                f"Predictor returned {len(raw_predictions)} predictions for {len(records)} feature records"
            )

        now = datetime.now(UTC)
        predictions: list[PredictionRecord] = []
        logs: list[PredictionLog] = []
        for record, value in zip(records, raw_predictions):
            predictions.append(
                PredictionRecord(
                    entity_key=record.entity_key,
                    value=value,
                    model_name=model.model_name,
                    model_version=model.version,
                )
            )
            logs.append(
                PredictionLog(
                    entity_key=record.entity_key,
                    prediction=value,
                    model_name=model.model_name,
                    model_version=model.version,
                    ai_system_class=self._ai_system_class,
                    feature_group=model.input_schema.name,
                    feature_group_version=model.input_schema.version,
                    timestamp=now,
                )
            )

        self._prediction_log_store.write(logs)
        return InferenceResult(
            ai_system_class=self._ai_system_class,
            model_name=model.model_name,
            model_version=model.version,
            predictions=predictions,
            prediction_logs=logs,
        )

    def _load_features(
        self,
        model: ModelVersion,
        *,
        entity_keys: Sequence[str] | None,
        start_time: datetime | None,
        end_time: datetime | None,
    ) -> list[FeatureRecord]:
        feature_group = model.input_schema.name
        if self._ai_system_class == "batch" and (
            start_time is not None or end_time is not None
        ):
            if start_time is None or end_time is None:
                raise ContractViolationError(
                    "Batch inference time window requires both start_time and end_time"
                )
            ensure_tz_aware(start_time, "start_time")
            ensure_tz_aware(end_time, "end_time")
            if start_time > end_time:
                raise ContractViolationError(
                    "Batch inference window requires start_time <= end_time"
                )
            records = self._feature_store.offline.read(
                feature_group, start_time=start_time, end_time=end_time
            )
            if not records:
                raise ContractViolationError(
                    f"No offline feature records found for '{feature_group}' in batch window"
                )
            return records

        if not entity_keys:
            raise ContractViolationError(
                "entity_keys must be non-empty for online inference"
            )
        by_key = self._feature_store.online.read(feature_group, entity_keys)
        missing = [key for key in entity_keys if key not in by_key]
        if missing:
            raise ContractViolationError(
                f"Missing online feature records for entity_keys={missing}"
            )
        return [by_key[key] for key in entity_keys]
