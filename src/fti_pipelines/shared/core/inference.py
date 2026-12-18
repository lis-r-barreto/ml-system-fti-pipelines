"""Shared AI System Class profiles and structured PredictionLog audit contracts."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from types import MappingProxyType
from typing import Any, Literal, cast

AISystemClass = Literal["real-time", "agentic", "batch", "stream"]
VALID_AI_SYSTEM_CLASSES: frozenset[str] = frozenset(
    {"real-time", "agentic", "batch", "stream"}
)
FeatureStoreTier = Literal["online", "offline"]
PredictionValue = int | float | str | bool


class InferenceContractError(ValueError):
    """Raised when an AI system class or PredictionLog audit payload violates contract rules."""


@dataclass(frozen=True)
class AISystemClassProfile:
    """Design profile describing how an AI system class maps to Feature Store tiers."""

    ai_system_class: AISystemClass
    feature_store_tier: FeatureStoreTier
    execution_pattern: str


AI_SYSTEM_CLASS_PROFILES: Mapping[AISystemClass, AISystemClassProfile] = MappingProxyType(
    {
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
)


def validate_ai_system_class(value: str) -> AISystemClass:
    """Validate and narrow `value` to an allowed `AISystemClass` literal."""
    if value not in VALID_AI_SYSTEM_CLASSES:
        raise InferenceContractError(
            f"Invalid ai_system_class {value!r}; "
            f"expected one of {sorted(VALID_AI_SYSTEM_CLASSES)}"
        )
    return cast(AISystemClass, value)


def get_ai_system_class_profile(ai_system_class: str) -> AISystemClassProfile:
    """Return the tier and execution profile for a valid `AISystemClass`."""
    validated = validate_ai_system_class(ai_system_class)
    return AI_SYSTEM_CLASS_PROFILES[validated]


def _require_non_empty(value: str, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise InferenceContractError(f"{field_name} must be a non-empty string")


@dataclass(frozen=True)
class PredictionLog:
    """Structured audit record emitted by Inference Pipelines for every prediction."""

    entity_key: str
    prediction: PredictionValue
    model_name: str
    model_version: int
    ai_system_class: AISystemClass
    feature_group: str
    timestamp: datetime
    feature_view_version: str | None = None
    run_id: str | None = None
    probability: float | None = None
    risk_band: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        _require_non_empty(self.entity_key, "entity_key")
        _require_non_empty(self.model_name, "model_name")
        _require_non_empty(self.feature_group, "feature_group")

        if (
            not isinstance(self.model_version, int)
            or isinstance(self.model_version, bool)
            or self.model_version <= 0
        ):
            raise InferenceContractError("model_version must be a positive integer")

        if isinstance(self.prediction, float) and not math.isfinite(self.prediction):
            raise InferenceContractError("prediction must be a finite float")
        if isinstance(self.prediction, str) and not self.prediction.strip():
            raise InferenceContractError("prediction must be non-empty when string")

        validate_ai_system_class(self.ai_system_class)

        if self.timestamp.tzinfo is None or self.timestamp.utcoffset() is None:
            raise InferenceContractError("timestamp must be timezone-aware")

        if self.feature_view_version is not None:
            _require_non_empty(self.feature_view_version, "feature_view_version")
        if self.run_id is not None:
            _require_non_empty(self.run_id, "run_id")

        if self.probability is not None:
            if isinstance(self.probability, bool) or not math.isfinite(self.probability):
                raise InferenceContractError("probability must be a finite float")
            if not 0.0 <= self.probability <= 1.0:
                raise InferenceContractError("probability must be within [0.0, 1.0]")

        if self.risk_band is not None:
            _require_non_empty(self.risk_band, "risk_band")

        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-ready dictionary representation of this PredictionLog."""
        return {
            "entity_key": self.entity_key,
            "prediction": self.prediction,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "ai_system_class": self.ai_system_class,
            "feature_group": self.feature_group,
            "timestamp": self.timestamp.isoformat(),
            "feature_view_version": self.feature_view_version,
            "run_id": self.run_id,
            "probability": self.probability,
            "risk_band": self.risk_band,
            "metadata": dict(self.metadata),
        }
