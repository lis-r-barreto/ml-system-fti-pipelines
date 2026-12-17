from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Mapping

FeatureValue = int | float | str | bool


class ContractViolationError(ValueError):
    """Raised when pipeline inputs or outputs violate a data-flow contract."""


def ensure_tz_aware(dt: datetime, label: str) -> None:
    """Ensure a datetime is timezone-aware, raising ContractViolationError otherwise."""
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ContractViolationError(f"{label} must be timezone-aware")


@dataclass(frozen=True)
class FeatureRecord:
    """A single computed feature row keyed by entity and event timestamp."""

    entity_key: str
    event_timestamp: datetime
    features: Mapping[str, FeatureValue]


@dataclass(frozen=True)
class FeatureGroupSchema:
    """Versioned schema contract for a feature group in the Feature Store."""

    name: str
    version: int
    feature_types: Mapping[str, type[FeatureValue]]

    def validate(self, record: FeatureRecord) -> None:
        """Validate a FeatureRecord against this schema, raising ContractViolationError on mismatch."""
        if not record.entity_key.strip():
            raise ContractViolationError("FeatureRecord.entity_key must be non-empty")
        ensure_tz_aware(record.event_timestamp, "FeatureRecord.event_timestamp")

        expected_keys = set(self.feature_types)
        actual_keys = set(record.features)
        if actual_keys != expected_keys:
            missing = sorted(expected_keys - actual_keys)
            extra = sorted(actual_keys - expected_keys)
            raise ContractViolationError(
                f"Feature schema mismatch for '{self.name}': missing={missing}, extra={extra}"
            )

        for field_name, expected_type in self.feature_types.items():
            value = record.features[field_name]
            if expected_type is int and isinstance(value, bool):
                raise ContractViolationError(
                    f"Feature '{field_name}' expected int, got bool"
                )
            if not isinstance(value, expected_type):
                raise ContractViolationError(
                    f"Feature '{field_name}' expected {expected_type.__name__}, got {type(value).__name__}"
                )
