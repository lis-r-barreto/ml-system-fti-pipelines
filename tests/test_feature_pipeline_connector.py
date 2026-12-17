from __future__ import annotations

from datetime import UTC, datetime, timedelta
import pytest

from fti_pipelines.feature_pipeline.connector import (
    FeaturePipelineConnector,
    RawRecord,
)
from fti_pipelines.feature_store.models import (
    ContractViolationError,
    FeatureGroupSchema,
    FeatureRecord,
)
from fti_pipelines.feature_store.store import FeatureStore


def _make_schema() -> FeatureGroupSchema:
    return FeatureGroupSchema(
        name="user_activity",
        version=1,
        feature_types={
            "event_count": int,
            "avg_session_minutes": float,
        },
    )


def _compute_features(raw_records: list[RawRecord]) -> list[FeatureRecord]:
    return [
        FeatureRecord(
            entity_key=r.entity_key,
            event_timestamp=r.event_timestamp,
            features={
                "event_count": int(r.payload["clicks"]) + int(r.payload["views"]),
                "avg_session_minutes": float(r.payload["total_minutes"]) / max(1, int(r.payload["sessions"])),
            },
        )
        for r in raw_records
    ]


def test_production_ingestion_writes_to_both_online_and_offline_stores() -> None:
    store = FeatureStore()
    schema = _make_schema()
    store.register_schema(schema)
    connector = FeaturePipelineConnector(
        feature_store=store,
        schema=schema,
        transform=_compute_features,
    )

    t1 = datetime(2026, 1, 10, 12, 0, tzinfo=UTC)
    t2 = t1 + timedelta(hours=1)
    raw = [
        RawRecord(entity_key="user-1", event_timestamp=t1, payload={"clicks": 3, "views": 7, "total_minutes": 30, "sessions": 2}),
        RawRecord(entity_key="user-2", event_timestamp=t2, payload={"clicks": 1, "views": 4, "total_minutes": 10, "sessions": 1}),
    ]

    result = connector.run(raw, mode="production")

    assert result.mode == "production"
    assert result.records_processed == 2
    assert result.online_written == 2
    assert result.offline_written == 2

    online = store.online.read("user_activity", ["user-1", "user-2"])
    assert online["user-1"].features["event_count"] == 10
    assert online["user-1"].features["avg_session_minutes"] == 15.0
    assert online["user-2"].features["event_count"] == 5

    offline = store.offline.read("user_activity")
    assert len(offline) == 2
    assert [r.entity_key for r in offline] == ["user-1", "user-2"]


def test_online_store_keeps_latest_record_per_entity_while_offline_retains_history() -> None:
    store = FeatureStore()
    schema = _make_schema()
    store.register_schema(schema)
    connector = FeaturePipelineConnector(
        feature_store=store,
        schema=schema,
        transform=_compute_features,
    )

    t1 = datetime(2026, 1, 10, 10, 0, tzinfo=UTC)
    t2 = datetime(2026, 1, 10, 14, 0, tzinfo=UTC)

    connector.run(
        [RawRecord(entity_key="user-1", event_timestamp=t1, payload={"clicks": 1, "views": 1, "total_minutes": 5, "sessions": 1})],
        mode="production",
    )
    connector.run(
        [RawRecord(entity_key="user-1", event_timestamp=t2, payload={"clicks": 4, "views": 6, "total_minutes": 20, "sessions": 2})],
        mode="production",
    )

    online = store.online.read("user_activity", ["user-1"])
    assert online["user-1"].event_timestamp == t2
    assert online["user-1"].features["event_count"] == 10

    offline = store.offline.read("user_activity")
    assert len(offline) == 2
    assert [r.event_timestamp for r in offline] == [t1, t2]


def test_backfill_is_idempotent_within_window_and_updates_online_and_offline() -> None:
    store = FeatureStore()
    schema = _make_schema()
    store.register_schema(schema)
    connector = FeaturePipelineConnector(
        feature_store=store,
        schema=schema,
        transform=_compute_features,
    )

    t_before = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    t_win_start = datetime(2026, 1, 5, 0, 0, tzinfo=UTC)
    t_win_mid = datetime(2026, 1, 6, 0, 0, tzinfo=UTC)
    t_win_end = datetime(2026, 1, 7, 0, 0, tzinfo=UTC)

    connector.run(
        [RawRecord(entity_key="user-1", event_timestamp=t_before, payload={"clicks": 1, "views": 0, "total_minutes": 5, "sessions": 1})],
        mode="production",
    )

    backfill_raw = [
        RawRecord(entity_key="user-1", event_timestamp=t_win_mid, payload={"clicks": 2, "views": 3, "total_minutes": 15, "sessions": 1}),
    ]
    connector.run(backfill_raw, mode="backfill", start_time=t_win_start, end_time=t_win_end)
    # Re-run backfill for the same window with updated values; must not duplicate
    updated_backfill_raw = [
        RawRecord(entity_key="user-1", event_timestamp=t_win_mid, payload={"clicks": 5, "views": 5, "total_minutes": 30, "sessions": 1}),
    ]
    result = connector.run(updated_backfill_raw, mode="backfill", start_time=t_win_start, end_time=t_win_end)

    assert result.mode == "backfill"
    assert result.offline_written == 1
    assert result.online_written == 1

    offline = store.offline.read("user_activity")
    assert len(offline) == 2
    assert offline[0].event_timestamp == t_before
    assert offline[1].event_timestamp == t_win_mid
    assert offline[1].features["event_count"] == 10

    online = store.online.read("user_activity", ["user-1"])
    assert online["user-1"].event_timestamp == t_win_mid
    assert online["user-1"].features["event_count"] == 10


def test_fails_fast_on_invalid_input_or_schema_mismatch_without_partial_writes() -> None:
    store = FeatureStore()
    schema = _make_schema()
    store.register_schema(schema)

    def bad_transform(raw_records: list[RawRecord]) -> list[FeatureRecord]:
        return [
            FeatureRecord(
                entity_key=r.entity_key,
                event_timestamp=r.event_timestamp,
                features={"event_count": "not-an-int", "avg_session_minutes": 1.0},
            )
            for r in raw_records
        ]

    connector = FeaturePipelineConnector(
        feature_store=store,
        schema=schema,
        transform=bad_transform,
    )

    t1 = datetime(2026, 1, 10, 12, 0, tzinfo=UTC)
    with pytest.raises(ContractViolationError):
        connector.run(
            [RawRecord(entity_key="", event_timestamp=t1, payload={})],
            mode="production",
        )

    with pytest.raises(ContractViolationError):
        connector.run(
            [RawRecord(entity_key="user-1", event_timestamp=t1, payload={})],
            mode="production",
        )

    assert store.offline.read("user_activity") == []
    assert store.online.read("user_activity", ["user-1"]) == {}


def test_backfill_requires_valid_time_window() -> None:
    store = FeatureStore()
    schema = _make_schema()
    store.register_schema(schema)
    connector = FeaturePipelineConnector(
        feature_store=store,
        schema=schema,
        transform=_compute_features,
    )

    t1 = datetime(2026, 1, 10, 12, 0, tzinfo=UTC)
    with pytest.raises(ContractViolationError):
        connector.run(
            [RawRecord(entity_key="user-1", event_timestamp=t1, payload={"clicks": 1, "views": 1, "total_minutes": 5, "sessions": 1})],
            mode="backfill",
        )

    with pytest.raises(ContractViolationError):
        connector.run(
            [RawRecord(entity_key="user-1", event_timestamp=t1, payload={"clicks": 1, "views": 1, "total_minutes": 5, "sessions": 1})],
            mode="backfill",
            start_time=datetime(2026, 1, 10, 0, 0),
            end_time=datetime(2026, 1, 11, 0, 0, tzinfo=UTC),
        )


def test_backfill_can_skip_online_sync_and_rejects_bool_for_int() -> None:
    store = FeatureStore()
    schema = _make_schema()
    store.register_schema(schema)
    connector = FeaturePipelineConnector(
        feature_store=store,
        schema=schema,
        transform=_compute_features,
    )

    t1 = datetime(2026, 1, 10, 12, 0, tzinfo=UTC)
    result = connector.run(
        [RawRecord(entity_key="user-1", event_timestamp=t1, payload={"clicks": 2, "views": 3, "total_minutes": 10, "sessions": 1})],
        mode="backfill",
        start_time=t1 - timedelta(hours=1),
        end_time=t1 + timedelta(hours=1),
        sync_online=False,
    )
    assert result.offline_written == 1
    assert result.online_written == 0
    assert store.online.read("user_activity", ["user-1"]) == {}

    with pytest.raises(ContractViolationError):
        schema.validate(
            FeatureRecord(
                entity_key="user-1",
                event_timestamp=t1,
                features={"event_count": True, "avg_session_minutes": 1.0},
            )
        )
