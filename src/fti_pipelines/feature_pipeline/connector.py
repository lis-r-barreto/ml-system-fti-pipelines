from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Mapping, Sequence

from fti_pipelines.feature_store.models import (
    ContractViolationError,
    FeatureGroupSchema,
    FeatureRecord,
    ensure_tz_aware,
)
from fti_pipelines.feature_store.store import FeatureStore, IngestionMode


@dataclass(frozen=True)
class RawRecord:
    """Raw input record consumed by the Feature Pipeline."""

    entity_key: str
    event_timestamp: datetime
    payload: Mapping[str, Any]


@dataclass(frozen=True)
class FeaturePipelineResult:
    """Summary of a Feature Pipeline ingestion run."""

    mode: IngestionMode
    records_processed: int
    offline_written: int
    online_written: int


class FeaturePipelineConnector:
    """Computes reusable features from raw data and writes to both online and offline Feature Store tiers."""

    def __init__(
        self,
        *,
        feature_store: FeatureStore,
        schema: FeatureGroupSchema,
        transform: Callable[[list[RawRecord]], list[FeatureRecord]],
    ) -> None:
        self._feature_store = feature_store
        self._schema = schema
        self._transform = transform

    def run(
        self,
        raw_records: Sequence[RawRecord],
        *,
        mode: IngestionMode = "production",
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        sync_online: bool = True,
    ) -> FeaturePipelineResult:
        """Validate raw inputs, compute features, validate schema, and write to Feature Store tiers."""
        validated_raw = self._validate_inputs(
            raw_records, mode=mode, start_time=start_time, end_time=end_time
        )
        computed = self._transform(validated_raw)
        self._feature_store.validate(self._schema.name, computed)

        offline_written = self._feature_store.offline.write(
            self._schema.name,
            computed,
            mode=mode,
            start_time=start_time,
            end_time=end_time,
        )
        online_written = (
            self._feature_store.online.write(self._schema.name, computed)
            if (mode == "production" or sync_online)
            else 0
        )
        return FeaturePipelineResult(
            mode=mode,
            records_processed=len(computed),
            offline_written=offline_written,
            online_written=online_written,
        )

    @staticmethod
    def _validate_inputs(
        raw_records: Sequence[RawRecord],
        *,
        mode: IngestionMode,
        start_time: datetime | None,
        end_time: datetime | None,
    ) -> list[RawRecord]:
        if mode == "backfill":
            if start_time is None or end_time is None:
                raise ContractViolationError(
                    "Backfill mode requires start_time and end_time with start_time <= end_time"
                )
            ensure_tz_aware(start_time, "start_time")
            ensure_tz_aware(end_time, "end_time")
            if start_time > end_time:
                raise ContractViolationError(
                    "Backfill mode requires start_time and end_time with start_time <= end_time"
                )

        validated: list[RawRecord] = []
        for record in raw_records:
            if not record.entity_key.strip():
                raise ContractViolationError("RawRecord.entity_key must be non-empty")
            ensure_tz_aware(record.event_timestamp, "RawRecord.event_timestamp")
            if mode == "backfill" and start_time is not None and end_time is not None:
                if not (start_time <= record.event_timestamp <= end_time):
                    continue
            validated.append(record)
        return validated
