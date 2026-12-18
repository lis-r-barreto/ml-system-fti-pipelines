"""Tier 1 and integration tests for Feature Pipeline (F), dual-mode backfill, and CLI."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from fti_pipelines.feature.pipeline import (
    FeaturePipeline,
    FeaturePipelineEvent,
    _build_arg_parser,
    main,
    run_feature_ingestion,
)
from fti_pipelines.feature.simulator import BankingEventSimulator, SimulatorConfig
from fti_pipelines.shared.adapters.feast_store import FeastFeatureStore
from fti_pipelines.shared.adapters.in_memory import InMemoryFeatureStore
from fti_pipelines.shared.core.contracts import (
    CREDIT_APPLICATIONS_CONTRACT,
    CUSTOMER_PROFILES_CONTRACT,
    FEATURE_GROUP_CONTRACTS,
    RawBankingBatch,
)
from fti_pipelines.shared.core.validation import SchemaValidationError
from fti_pipelines.shared.ports.feature_store import SchemaMismatchError


def test_feature_pipeline_backfill_persists_unencoded_features_stats_and_event() -> None:
    store = InMemoryFeatureStore()
    emitted: list[FeaturePipelineEvent] = []
    fixed_clock = datetime(2026, 1, 1, 0, 5, tzinfo=UTC)
    pipeline = FeaturePipeline(
        feature_store=store,
        event_sink=emitted.append,
        clock=lambda: fixed_clock,
    )

    sim = BankingEventSimulator(SimulatorConfig(num_customers=30, backfill_days=90, seed=42))
    backfill = sim.generate_backfill(end_time=datetime(2026, 1, 1, 0, 0, tzinfo=UTC))

    result = pipeline.run_batch(backfill)

    assert result.batch_id == backfill.batch_id
    assert result.drift_detected is False
    assert len(result.events) == 1
    assert result.events[0].event_type == "new_features_ready"
    assert result.events[0].emitted_at == fixed_clock
    assert len(emitted) == 1
    serialized = json.dumps(emitted[0].to_dict())
    assert "new_features_ready" in serialized

    for group_name, contract in FEATURE_GROUP_CONTRACTS.items():
        expected_hash = contract.schema_hash()
        assert store.get_schema_hash(group_name) == expected_hash
        assert result.receipts[group_name].schema_hash == expected_hash
        assert result.group_stats[group_name].schema_hash == expected_hash
        stored = store.read_feature_group(group_name)
        assert not stored.empty
        assert tuple(stored.columns) == contract.all_columns()

    stored_profiles = store.read_feature_group("customer_profiles")
    assert set(stored_profiles["home_ownership"]).issubset({"RENT", "MORTGAGE", "OWN", "OTHER"})


def test_feature_pipeline_fails_fast_without_writing_any_rows_on_invalid_batch() -> None:
    store = InMemoryFeatureStore()
    emitted: list[FeaturePipelineEvent] = []
    pipeline = FeaturePipeline(feature_store=store, event_sink=emitted.append)

    sim = BankingEventSimulator(SimulatorConfig(num_customers=15, backfill_days=10, seed=7))
    batch = sim.generate_backfill(end_time=datetime(2026, 1, 1, 0, 0, tzinfo=UTC))

    corrupt_apps = batch.credit_applications.copy()
    corrupt_apps.loc[0, "dti_ratio"] = -0.50
    corrupt_batch = RawBankingBatch(
        customer_profiles=batch.customer_profiles,
        card_events=batch.card_events,
        credit_applications=corrupt_apps,
        batch_id="bad-batch",
    )

    with pytest.raises(SchemaValidationError) as exc_info:
        pipeline.run_batch(corrupt_batch)

    assert exc_info.value.dataset_name == "credit_applications"
    assert len(emitted) == 0
    for group_name in FEATURE_GROUP_CONTRACTS:
        assert store.get_schema_hash(group_name) is None
        assert store.read_feature_group(group_name).empty


def test_feature_pipeline_blocks_mismatched_schema_hash_before_writing_any_group() -> None:
    store = InMemoryFeatureStore()
    # Pre-register an incompatible schema hash on the last group via public API
    store.write_feature_group(
        "credit_applications",
        CREDIT_APPLICATIONS_CONTRACT.empty_frame(),
        schema_hash="0" * 64,
    )

    emitted: list[FeaturePipelineEvent] = []
    pipeline = FeaturePipeline(feature_store=store, event_sink=emitted.append)
    sim = BankingEventSimulator(SimulatorConfig(num_customers=10, backfill_days=5, seed=3))
    batch = sim.generate_backfill(end_time=datetime(2026, 1, 1, 0, 0, tzinfo=UTC))

    with pytest.raises(SchemaMismatchError, match="credit_applications"):
        pipeline.run_batch(batch)

    assert len(emitted) == 0
    assert store.get_schema_hash("customer_profiles") is None
    assert store.get_schema_hash("card_window_aggs") is None
    assert store.read_feature_group("customer_profiles").empty
    assert store.read_feature_group("card_window_aggs").empty


def test_feature_pipeline_dual_mode_backfill_is_idempotent_across_memory_and_feast(
    tmp_path: Path,
) -> None:
    in_memory = InMemoryFeatureStore()
    feast_store = FeastFeatureStore(tmp_path / "feast_repo")

    t0 = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)
    t1 = datetime(2026, 1, 3, 0, 0, tzinfo=UTC)
    t2 = datetime(2026, 1, 5, 0, 0, tzinfo=UTC)
    t3 = datetime(2026, 1, 7, 0, 0, tzinfo=UTC)

    def _make_batch(
        *,
        batch_id: str,
        income_val: float,
        amount_mid: float,
        include_pre_and_post: bool = True,
    ) -> RawBankingBatch:
        profile_rows: list[tuple[str, datetime, float]] = [
            ("CUST-1", t1, income_val),
        ]
        event_rows: list[tuple[str, str, str, datetime, float]] = [
            ("EVT-1", "CARD-1", "CUST-1", t1, amount_mid),
            ("EVT-2", "CARD-1", "CUST-1", t2, 250.0),
        ]
        app_rows: list[tuple[str, str, datetime, float]] = [
            ("APP-1", "CUST-1", t1, 10000.0),
            ("APP-2", "CUST-1", t2, 15000.0),
        ]
        if include_pre_and_post:
            profile_rows.insert(0, ("CUST-1", t0, 50000.0))
            event_rows.insert(0, ("EVT-0", "CARD-1", "CUST-1", t0, 100.0))
            event_rows.append(("EVT-3", "CARD-1", "CUST-1", t3, 9999.0))
            app_rows.insert(0, ("APP-0", "CUST-1", t0, 5000.0))
            app_rows.append(("APP-3", "CUST-1", t3, 30000.0))

        profiles_df = pd.DataFrame(
            {
                "customer_id": [r[0] for r in profile_rows],
                "event_timestamp": pd.to_datetime([r[1] for r in profile_rows], utc=True).astype(
                    "datetime64[ns, UTC]"
                ),
                "age_years": np.full(len(profile_rows), 35, dtype=np.int64),
                "income_annual": np.array([r[2] for r in profile_rows], dtype=np.float64),
                "employment_years": np.full(len(profile_rows), 5.0, dtype=np.float64),
                "home_ownership": ["MORTGAGE"] * len(profile_rows),
                "tenure_months": np.full(len(profile_rows), 36, dtype=np.int64),
                "num_active_cards": np.full(len(profile_rows), 1, dtype=np.int64),
            }
        ).loc[:, list(CUSTOMER_PROFILES_CONTRACT.all_columns())]

        events_df = pd.DataFrame(
            {
                "event_id": [r[0] for r in event_rows],
                "cc_num": [r[1] for r in event_rows],
                "customer_id": [r[2] for r in event_rows],
                "event_timestamp": pd.to_datetime([r[3] for r in event_rows], utc=True).astype(
                    "datetime64[ns, UTC]"
                ),
                "amount": np.array([r[4] for r in event_rows], dtype=np.float64),
                "latitude": np.full(len(event_rows), 40.7, dtype=np.float64),
                "longitude": np.full(len(event_rows), -74.0, dtype=np.float64),
            }
        )

        apps_df = pd.DataFrame(
            {
                "application_id": [r[0] for r in app_rows],
                "customer_id": [r[1] for r in app_rows],
                "event_timestamp": pd.to_datetime([r[2] for r in app_rows], utc=True).astype(
                    "datetime64[ns, UTC]"
                ),
                "loan_amount": np.array([r[3] for r in app_rows], dtype=np.float64),
                "loan_term_months": np.full(len(app_rows), 36, dtype=np.int64),
                "dti_ratio": np.full(len(app_rows), 0.25, dtype=np.float64),
                "existing_delinquencies": np.zeros(len(app_rows), dtype=np.int64),
                "utilization_ratio": np.full(len(app_rows), 0.30, dtype=np.float64),
                "pub_rec_flag": np.zeros(len(app_rows), dtype=np.int64),
                "default_label": np.zeros(len(app_rows), dtype=np.int64),
            }
        ).loc[:, list(CREDIT_APPLICATIONS_CONTRACT.all_columns())]

        return RawBankingBatch(
            customer_profiles=profiles_df,
            card_events=events_df,
            credit_applications=apps_df,
            batch_id=batch_id,
        )

    initial_batch = _make_batch(batch_id="prod-initial", income_val=70000.0, amount_mid=200.0)
    corrected_window_batch = _make_batch(
        batch_id="backfill-corrected", income_val=110000.0, amount_mid=500.0
    )

    for store in (in_memory, feast_store):
        pipeline = FeaturePipeline(feature_store=store)
        pipeline.run_batch(initial_batch, mode="production", sync_online=True)
        initial_online = store.get_online_features(
            [{"customer_id": "CUST-1"}],
            ["customer_profiles"],
        )
        assert float(initial_online.loc[0, "income_annual"]) == pytest.approx(70000.0)

        # Reject naive/missing backfill bounds fail-fast
        with pytest.raises(ValueError, match="timezone-aware"):
            pipeline.run_batch(
                corrected_window_batch,
                mode="backfill",
                start_time=datetime(2026, 1, 3, 0, 0),
                end_time=t2,
            )

        res1 = pipeline.run_batch(
            corrected_window_batch,
            mode="backfill",
            start_time=t1,
            end_time=t2,
            sync_online=True,
        )
        res2 = pipeline.run_batch(
            corrected_window_batch,
            mode="backfill",
            start_time=t1,
            end_time=t2,
            sync_online=True,
        )

        # Total row counts stay identical on repeated backfill runs; out-of-window rows preserved
        assert res1.receipts["customer_profiles"].total_rows == 2  # t0 + t1
        assert res2.receipts["customer_profiles"].total_rows == 2
        assert res1.receipts["card_window_aggs"].total_rows == 4  # t0, t1, t2, t3
        assert res2.receipts["card_window_aggs"].total_rows == 4
        assert res1.receipts["credit_applications"].total_rows == 4
        assert res2.receipts["credit_applications"].total_rows == 4

        # Causal history from < start_time (EVT-0 = 100.0) feeds into EVT-1,
        # and EVT-2 sees EVT-0 (100.0) + corrected EVT-1 (500.0) -> mavg = 300.0;
        # EVT-3 (> end_time) was excluded from backfill window and preserved untouched.
        aggs = store.read_feature_group("card_window_aggs").sort_values("event_timestamp")
        assert aggs["tx_count_7d"].tolist() == [0, 1, 2, 3]
        assert aggs["tx_amount_mavg_7d"].tolist()[1] == pytest.approx(100.0)
        assert aggs["tx_amount_mavg_7d"].tolist()[2] == pytest.approx(300.0)

        # Online features reflect the backfilled income_annual (110000.0)
        online = store.get_online_features([{"customer_id": "CUST-1"}], ["customer_profiles"])
        assert float(online.loc[0, "income_annual"]) == pytest.approx(110000.0)


def test_feature_pipeline_emits_drift_event_on_simulate_drift_and_stays_quiet_on_nominal() -> None:
    store = InMemoryFeatureStore()
    emitted: list[FeaturePipelineEvent] = []
    pipeline = FeaturePipeline(feature_store=store, event_sink=emitted.append)

    sim = BankingEventSimulator(
        SimulatorConfig(
            num_customers=60,
            backfill_days=30,
            avg_applications_per_day=30.0,
            seed=42,
        )
    )
    t0 = datetime(2026, 2, 1, 0, 0, tzinfo=UTC)
    backfill = sim.generate_backfill(end_time=t0)
    ref_result = pipeline.run_batch(backfill)

    nominal_inc = sim.generate_incremental_batch(
        start_time=t0, window_hours=24, simulate_drift=False, batch_seq=1
    )
    nominal_result = pipeline.run_batch(
        nominal_inc,
        history_card_events=backfill.card_events,
        reference_stats=ref_result.group_stats,
    )
    assert nominal_result.drift_detected is False
    assert [e.event_type for e in nominal_result.events] == ["new_features_ready"]

    drifted_inc = sim.generate_incremental_batch(
        start_time=t0, window_hours=24, simulate_drift=True, batch_seq=2
    )
    drifted_result = pipeline.run_batch(
        drifted_inc,
        history_card_events=backfill.card_events,
        reference_stats=ref_result.group_stats,
    )
    assert drifted_result.drift_detected is True
    assert [e.event_type for e in drifted_result.events] == [
        "new_features_ready",
        "drift_detected",
    ]
    drift_event = drifted_result.events[1]
    assert "credit_applications.dti_ratio" in drift_event.drifted_features
    assert len(emitted) == 4


def test_feature_pipeline_cli_data_source_env_resolution_and_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("FEATURE_DATA_SOURCE", raising=False)
    assert _build_arg_parser().parse_args([]).data_source == "auto"

    monkeypatch.setenv("FEATURE_DATA_SOURCE", "simulator")
    assert _build_arg_parser().parse_args([]).data_source == "simulator"
    assert _build_arg_parser().parse_args(["--data-source", "csv"]).data_source == "csv"

    monkeypatch.setenv("FEATURE_DATA_SOURCE", "")
    assert _build_arg_parser().parse_args([]).data_source == "auto"

    for bad_source in ("invalid_source", "SIMULATOR", " simulator "):
        monkeypatch.setenv("FEATURE_DATA_SOURCE", bad_source)
        with pytest.raises(SystemExit) as parse_exc:
            _build_arg_parser().parse_args([])
        assert parse_exc.value.code == 2

    monkeypatch.setenv("FEATURE_DATA_SOURCE", "bogus")
    assert _build_arg_parser().parse_args(["--data-source", "simulator"]).data_source == "simulator"

    recorded: dict[str, object] = {}

    def _fake_ingestion(**kwargs: object) -> object:
        recorded.update(kwargs)

        class _DummySummary:
            def to_dict(self) -> dict[str, object]:
                return {"data_source": kwargs["data_source"]}

        return _DummySummary()

    monkeypatch.setattr("fti_pipelines.feature.pipeline.run_feature_ingestion", _fake_ingestion)
    exit_code = main(["--repo-path", "feature_repo", "--data-source", "simulator"])
    assert exit_code == 0
    assert recorded["data_source"] == "simulator"


def test_run_feature_ingestion_feast_nominal_drift_and_idempotent_backfill(
    tmp_path: Path,
) -> None:
    repo_path = Path(__file__).resolve().parents[2] / "feature_repo"

    nominal_data_dir = tmp_path / "feast_nominal"
    first_backfill = run_feature_ingestion(
        repo_path=repo_path,
        data_dir=nominal_data_dir,
        data_source="simulator",
        num_customers=15,
        backfill_days=14,
        incremental_batches=0,
        simulate_drift=False,
    )
    second_backfill = run_feature_ingestion(
        repo_path=repo_path,
        data_dir=nominal_data_dir,
        data_source="simulator",
        num_customers=15,
        backfill_days=14,
        incremental_batches=0,
        simulate_drift=False,
    )
    assert first_backfill.data_source == "simulator"
    assert first_backfill.drift_detected is False
    assert first_backfill.total_rows == second_backfill.total_rows

    drift_data_dir = tmp_path / "feast_drift"
    drift_ingestion = run_feature_ingestion(
        repo_path=repo_path,
        data_dir=drift_data_dir,
        data_source="simulator",
        num_customers=20,
        backfill_days=14,
        incremental_batches=1,
        simulate_drift=True,
    )
    assert drift_ingestion.data_source == "simulator"
    assert drift_ingestion.drift_detected is True


def test_run_feature_ingestion_rejects_invalid_args_and_supports_injections(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def _fail_if_called(*args: object, **kwargs: object) -> object:
        raise AssertionError("Should fail fast before touching Feast or simulator")

    monkeypatch.setattr(
        "fti_pipelines.shared.adapters.feast_store.FeastFeatureStore", _fail_if_called
    )
    monkeypatch.setattr(
        "fti_pipelines.feature.simulator.BankingEventSimulator", _fail_if_called
    )

    invalid_source: Any = "invalid"
    with pytest.raises(ValueError, match="data_source"):
        run_feature_ingestion(
            repo_path=tmp_path / "feature_repo",
            data_dir=tmp_path / "feast_data",
            data_source=invalid_source,
        )

    store = InMemoryFeatureStore()
    pipeline = FeaturePipeline(feature_store=store)
    with pytest.raises(ValueError, match="either feature_store or feature_pipeline"):
        run_feature_ingestion(
            repo_path=tmp_path / "feature_repo",
            data_dir=tmp_path / "feast_data",
            data_source="simulator",
            feature_store=store,
            feature_pipeline=pipeline,
        )


def test_run_feature_ingestion_uses_injected_store_and_pipeline(tmp_path: Path) -> None:
    store = InMemoryFeatureStore()
    summary = run_feature_ingestion(
        repo_path=tmp_path / "feature_repo",
        data_dir=tmp_path / "feast_data",
        data_source="simulator",
        num_customers=20,
        backfill_days=10,
        incremental_batches=1,
        feature_store=store,
    )
    assert summary.batches_run == 2
    for group_name, contract in FEATURE_GROUP_CONTRACTS.items():
        assert summary.rows_written[group_name] > 0
        assert store.get_schema_hash(group_name) == contract.schema_hash()

    store2 = InMemoryFeatureStore()
    emitted: list[FeaturePipelineEvent] = []
    pipeline2 = FeaturePipeline(feature_store=store2, event_sink=emitted.append)
    summary2 = run_feature_ingestion(
        repo_path=tmp_path / "feature_repo",
        data_dir=tmp_path / "feast_data2",
        data_source="simulator",
        num_customers=20,
        backfill_days=10,
        incremental_batches=0,
        feature_pipeline=pipeline2,
    )
    assert summary2.batches_run == 1
    assert [event.event_type for event in emitted] == ["new_features_ready"]
    assert not store2.read_feature_group("credit_applications").empty
