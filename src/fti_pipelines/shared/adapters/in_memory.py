"""In-memory FeatureStore adapter for offline tests and local runs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from fti_pipelines.shared.adapters._common import (
    assert_timestamps_in_window,
    filter_by_time_bounds,
    normalize_entity_frame,
    prepare_write_frame,
    replace_time_window,
    resolve_join_key,
    select_feature_columns,
    verify_schema_hash,
)
from fti_pipelines.shared.core.contracts import (
    EVENT_TIMESTAMP_COL,
    FEATURE_GROUP_CONTRACTS,
    FeatureGroupName,
)
from fti_pipelines.shared.ports.feature_store import (
    IngestionMode,
    WriteReceipt,
    validate_backfill_window,
)


class InMemoryFeatureStore:
    """Thread-unsafe in-memory implementation of the FeatureStore Protocol."""

    def __init__(self) -> None:
        self._tables: dict[FeatureGroupName, pd.DataFrame] = {}
        self._schema_hashes: dict[FeatureGroupName, str] = {}

    def get_schema_hash(self, group_name: FeatureGroupName) -> str | None:
        """Return the registered schema_hash for `group_name`, or None if unwritten."""
        return self._schema_hashes.get(group_name)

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
        """Validate columns, window bounds, and schema_hash, then persist defensive copies."""
        window = validate_backfill_window(mode, start_time, end_time)
        ordered = prepare_write_frame(group_name, df)
        contract = FEATURE_GROUP_CONTRACTS[group_name]
        if window is not None:
            assert_timestamps_in_window(
                ordered,
                contract.timestamp_col,
                start_ts=window[0],
                end_ts=window[1],
                group_name=group_name,
            )

        existing_hash = self._schema_hashes.get(group_name)
        verify_schema_hash(group_name, existing_hash, schema_hash)

        if existing_hash is None:
            self._schema_hashes[group_name] = schema_hash
            self._tables[group_name] = ordered.reset_index(drop=True)
        elif window is not None:
            self._tables[group_name] = replace_time_window(
                self._tables[group_name],
                ordered,
                contract.timestamp_col,
                start_ts=window[0],
                end_ts=window[1],
            )
        else:
            self._tables[group_name] = pd.concat(
                [self._tables[group_name], ordered], ignore_index=True
            )

        return WriteReceipt(
            group_name=group_name,
            rows_written=len(ordered),
            total_rows=len(self._tables[group_name]),
            schema_hash=schema_hash,
        )

    def read_feature_group(
        self,
        group_name: FeatureGroupName,
        *,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
    ) -> pd.DataFrame:
        """Return a defensive copy of `group_name`, optionally filtered by UTC time bounds."""
        contract = FEATURE_GROUP_CONTRACTS[group_name]
        table = self._tables.get(group_name)
        if table is None:
            return contract.empty_frame()

        return filter_by_time_bounds(
            table,
            contract.timestamp_col,
            start_time=start_time,
            end_time=end_time,
        )

    def get_historical_features(
        self,
        entity_df: pd.DataFrame,
        feature_groups: Sequence[FeatureGroupName],
        *,
        exclude_labels: bool = False,
    ) -> pd.DataFrame:
        """Perform leak-free backward point-in-time joins preserving `entity_df` row order."""
        result = normalize_entity_frame(entity_df)
        result["_entity_row_order"] = np.arange(len(result), dtype=np.int64)

        for group_name in feature_groups:
            contract = FEATURE_GROUP_CONTRACTS[group_name]
            join_key = resolve_join_key(result.columns, contract)
            feature_table = self.read_feature_group(group_name)

            feature_cols = select_feature_columns(
                contract,
                result.columns,
                exclude_labels=exclude_labels,
            )
            if not feature_cols:
                continue

            right_cols = [join_key, EVENT_TIMESTAMP_COL, *feature_cols]
            right = feature_table.loc[:, right_cols].sort_values(
                [EVENT_TIMESTAMP_COL, join_key], kind="mergesort"
            )
            left = result.sort_values([EVENT_TIMESTAMP_COL, join_key], kind="mergesort")

            result = pd.merge_asof(
                left,
                right,
                on=EVENT_TIMESTAMP_COL,
                by=join_key,
                direction="backward",
                allow_exact_matches=True,
            )

        result = result.sort_values("_entity_row_order", kind="mergesort").drop(
            columns=["_entity_row_order"]
        )
        return result.reset_index(drop=True)

    def get_online_features(
        self,
        entity_rows: Sequence[Mapping[str, Any]],
        feature_groups: Sequence[FeatureGroupName],
        *,
        exclude_labels: bool = True,
    ) -> pd.DataFrame:
        """Return latest feature values per entity key from in-memory tables."""
        if not entity_rows:
            return pd.DataFrame()
        base = pd.DataFrame([dict(row) for row in entity_rows])
        result = base.copy()
        for group_name in feature_groups:
            contract = FEATURE_GROUP_CONTRACTS[group_name]
            join_key = resolve_join_key(result.columns, contract)
            feature_cols = select_feature_columns(
                contract,
                result.columns,
                exclude_labels=exclude_labels,
            )
            if not feature_cols:
                continue
            table = self.read_feature_group(group_name)
            if table.empty:
                for col in feature_cols:
                    result[col] = np.nan
                continue
            latest = (
                table.sort_values(EVENT_TIMESTAMP_COL, kind="mergesort")
                .drop_duplicates(subset=[join_key], keep="last")
                .loc[:, [join_key, *feature_cols]]
            )
            result = result.merge(latest, on=join_key, how="left", sort=False)
        return result.reset_index(drop=True)
