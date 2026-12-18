"""FeatureStore port Protocol, receipts, and schema-compatibility errors."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal, Protocol, runtime_checkable

import pandas as pd

from fti_pipelines.shared.core.contracts import FeatureGroupName

IngestionMode = Literal["production", "backfill"]


def to_utc_timestamp(dt: datetime) -> pd.Timestamp:
    """Convert a timezone-aware datetime to a UTC pandas Timestamp."""
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(f"Timestamp filter must be timezone-aware, got {dt!r}.")
    return pd.Timestamp(dt.astimezone(UTC))


def validate_backfill_window(
    mode: str,
    start_time: datetime | None,
    end_time: datetime | None,
) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    """Validate `mode` and optional timezone-aware `[start_time, end_time]` backfill bounds."""
    if mode == "production":
        if start_time is not None or end_time is not None:
            raise ValueError("start_time and end_time are only supported when mode='backfill'.")
        return None
    if mode != "backfill":
        raise ValueError(
            f"Unsupported ingestion mode {mode!r}; expected 'production' or 'backfill'."
        )
    if start_time is None or end_time is None:
        raise ValueError("Backfill mode requires timezone-aware start_time and end_time.")
    start_ts = to_utc_timestamp(start_time)
    end_ts = to_utc_timestamp(end_time)
    if start_ts > end_ts:
        raise ValueError("Backfill mode requires start_time <= end_time.")
    return start_ts, end_ts


class SchemaMismatchError(ValueError):
    """Raised when a Feature Store write violates a registered Feature Group schema hash."""


@dataclass(frozen=True)
class WriteReceipt:
    """Confirmation metadata returned by FeatureStore.write_feature_group."""

    group_name: FeatureGroupName
    rows_written: int
    total_rows: int
    schema_hash: str


@runtime_checkable
class FeatureStore(Protocol):
    """Stateful Feature Store port decoupling Feature Pipeline from Training/Inference."""

    def write_feature_group(
        self,
        group_name: FeatureGroupName,
        df: pd.DataFrame,
        *,
        schema_hash: str,
        mode: IngestionMode = "production",
        start_time: datetime | None = None,
        end_time: datetime | None = None,
    ) -> WriteReceipt:
        """Write unencoded feature rows for `group_name`, enforcing `schema_hash` and `mode`."""
        ...

    def read_feature_group(
        self,
        group_name: FeatureGroupName,
        *,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
    ) -> pd.DataFrame:
        """Read unencoded rows from `group_name`, optionally bounded by UTC timestamps."""
        ...

    def get_historical_features(
        self,
        entity_df: pd.DataFrame,
        feature_groups: Sequence[FeatureGroupName],
        *,
        exclude_labels: bool = False,
    ) -> pd.DataFrame:
        """Perform a point-in-time backward join across `feature_groups` for `entity_df`."""
        ...

    def get_online_features(
        self,
        entity_rows: Sequence[Mapping[str, Any]],
        feature_groups: Sequence[FeatureGroupName],
        *,
        exclude_labels: bool = True,
    ) -> pd.DataFrame:
        """Fetch latest materialized online features for `entity_rows` with low latency."""
        ...

    def get_schema_hash(self, group_name: FeatureGroupName) -> str | None:
        """Return the active schema_hash for `group_name`, or None if never written."""
        ...
