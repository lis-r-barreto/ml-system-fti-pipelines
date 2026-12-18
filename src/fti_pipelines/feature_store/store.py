from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from typing import Literal, Sequence

from fti_pipelines.feature_store.models import (
    ContractViolationError,
    FeatureGroupSchema,
    FeatureRecord,
    ensure_tz_aware,
)

IngestionMode = Literal["production", "backfill"]


class OnlineStore:
    """Row-oriented, low-latency Feature Store tier for inference pipelines and agents."""

    def __init__(self) -> None:
        self._groups: dict[str, dict[str, FeatureRecord]] = defaultdict(dict)

    def write(self, feature_group: str, records: Sequence[FeatureRecord]) -> int:
        """Upsert latest feature records per entity_key."""
        group = self._groups[feature_group]
        written = 0
        for record in records:
            existing = group.get(record.entity_key)
            if existing is None or record.event_timestamp >= existing.event_timestamp:
                group[record.entity_key] = record
                written += 1
        return written

    def read(self, feature_group: str, entity_keys: Sequence[str]) -> dict[str, FeatureRecord]:
        """Fetch latest feature records by entity key."""
        group = self._groups.get(feature_group, {})
        return {key: group[key] for key in entity_keys if key in group}


class OfflineStore:
    """Columnar-style historical Feature Store tier for training and batch inference."""

    def __init__(self) -> None:
        self._groups: dict[str, dict[tuple[str, datetime], FeatureRecord]] = defaultdict(dict)

    def write(
        self,
        feature_group: str,
        records: Sequence[FeatureRecord],
        *,
        mode: IngestionMode = "production",
        start_time: datetime | None = None,
        end_time: datetime | None = None,
    ) -> int:
        """Write historical feature records, replacing window records idempotently in backfill mode."""
        group = self._groups[feature_group]
        if mode == "backfill":
            if start_time is None or end_time is None:
                raise ContractViolationError("Backfill mode requires start_time and end_time")
            ensure_tz_aware(start_time, "start_time")
            ensure_tz_aware(end_time, "end_time")
            if start_time > end_time:
                raise ContractViolationError("Backfill mode requires start_time <= end_time")
            keys_to_remove = [
                key
                for key, existing in group.items()
                if start_time <= existing.event_timestamp <= end_time
            ]
            for key in keys_to_remove:
                del group[key]

        for record in records:
            group[(record.entity_key, record.event_timestamp)] = record
        return len(records)

    def read(
        self,
        feature_group: str,
        *,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
    ) -> list[FeatureRecord]:
        """Read historical feature records in chronological order, optionally bounded by time."""
        records = list(self._groups.get(feature_group, {}).values())
        if start_time is not None:
            ensure_tz_aware(start_time, "start_time")
            records = [r for r in records if r.event_timestamp >= start_time]
        if end_time is not None:
            ensure_tz_aware(end_time, "end_time")
            records = [r for r in records if r.event_timestamp <= end_time]
        return sorted(records, key=lambda r: (r.event_timestamp, r.entity_key))


class FeatureStore:
    """Shared Feature Store composing online and offline tiers with schema enforcement."""

    def __init__(
        self,
        *,
        online: OnlineStore | None = None,
        offline: OfflineStore | None = None,
    ) -> None:
        self.online = online or OnlineStore()
        self.offline = offline or OfflineStore()
        self._schemas: dict[str, FeatureGroupSchema] = {}

    def register_schema(self, schema: FeatureGroupSchema) -> None:
        """Register or update the schema for a feature group."""
        self._schemas[schema.name] = schema

    def validate(self, feature_group: str, records: Sequence[FeatureRecord]) -> None:
        """Validate all records against the registered feature group schema."""
        schema = self._schemas.get(feature_group)
        if schema is None:
            raise ContractViolationError(f"Unregistered feature group: '{feature_group}'")
        for record in records:
            schema.validate(record)
