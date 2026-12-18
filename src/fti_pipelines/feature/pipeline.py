"""Feature Pipeline (F): Pandera validation, causal aggregations, stats, drift & backfill."""

from __future__ import annotations

import argparse
import json
import logging
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import MappingProxyType
from typing import Literal

import numpy as np
import pandas as pd

from fti_pipelines.feature.causal_aggs import compute_card_window_aggs
from fti_pipelines.shared.core.contracts import (
    EVENT_TIMESTAMP_COL,
    FEATURE_GROUP_CONTRACTS,
    FeatureGroupName,
    RawBankingBatch,
)
from fti_pipelines.shared.core.validation import (
    validate_card_events,
    validate_card_window_aggs,
    validate_raw_batch,
)
from fti_pipelines.shared.domains import (
    VALID_DOMAINS,
    VALID_STORE_TYPES,
    FeatureDomain,
    FeatureStoreType,
    resolve_domain_spec,
)
from fti_pipelines.shared.ports.feature_store import (
    FeatureStore,
    IngestionMode,
    SchemaMismatchError,
    WriteReceipt,
    validate_backfill_window,
)

_LOGGER = logging.getLogger(__name__)
_STD_FLOOR = 1e-6

DriftMetric = Literal["standardized_mean_shift", "total_variation_distance"]
PipelineEventType = Literal["new_features_ready", "drift_detected"]


@dataclass(frozen=True)
class NumericFeatureStats:
    """Summary distribution statistics for a numeric feature column."""

    count: int
    mean: float
    std: float
    min: float
    p50: float
    p95: float
    max: float


@dataclass(frozen=True)
class CategoricalFeatureStats:
    """Normalized category distribution for a string feature column."""

    count: int
    proportions: Mapping[str, float]


@dataclass(frozen=True)
class FeatureGroupStats:
    """Upstream feature distribution statistics emitted per Feature Group."""

    group_name: FeatureGroupName
    schema_hash: str
    row_count: int
    numeric: Mapping[str, NumericFeatureStats]
    categorical: Mapping[str, CategoricalFeatureStats]


@dataclass(frozen=True)
class FeatureDriftFinding:
    """Single upstream feature drift finding exceeding configured threshold."""

    group_name: FeatureGroupName
    feature_name: str
    metric: DriftMetric
    score: float
    threshold: float


@dataclass(frozen=True)
class FeaturePipelineEvent:
    """Structured event emitted by FeaturePipeline after batch ingestion."""

    event_type: PipelineEventType
    batch_id: str
    emitted_at: datetime
    schema_hashes: Mapping[FeatureGroupName, str]
    rows_written: Mapping[FeatureGroupName, int]
    drifted_features: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        """Serialize event into a JSON-compatible dictionary."""
        return {
            "event_type": self.event_type,
            "batch_id": self.batch_id,
            "emitted_at": self.emitted_at.astimezone(UTC).isoformat(),
            "schema_hashes": dict(self.schema_hashes),
            "rows_written": dict(self.rows_written),
            "drifted_features": list(self.drifted_features),
        }


@dataclass(frozen=True)
class FeaturePipelineResult:
    """End-to-end execution result of a FeaturePipeline.run_batch call."""

    batch_id: str
    receipts: Mapping[FeatureGroupName, WriteReceipt]
    group_stats: Mapping[FeatureGroupName, FeatureGroupStats]
    drift_findings: tuple[FeatureDriftFinding, ...]
    drift_detected: bool
    events: tuple[FeaturePipelineEvent, ...]


def compute_group_stats(
    group_name: FeatureGroupName,
    df: pd.DataFrame,
    *,
    schema_hash: str,
) -> FeatureGroupStats:
    """Compute upstream numeric and categorical distribution statistics for a Feature Group."""
    contract = FEATURE_GROUP_CONTRACTS[group_name]
    numeric_stats: dict[str, NumericFeatureStats] = {}
    categorical_stats: dict[str, CategoricalFeatureStats] = {}

    for col_spec in contract.feature_columns:
        if col_spec.dtype in {"int64", "float64"}:
            values = df[col_spec.name].to_numpy(dtype=np.float64, copy=False)
            if len(values) == 0:
                numeric_stats[col_spec.name] = NumericFeatureStats(
                    count=0,
                    mean=0.0,
                    std=0.0,
                    min=0.0,
                    p50=0.0,
                    p95=0.0,
                    max=0.0,
                )
            else:
                numeric_stats[col_spec.name] = NumericFeatureStats(
                    count=len(values),
                    mean=float(np.mean(values)),
                    std=float(np.std(values, ddof=0)),
                    min=float(np.min(values)),
                    p50=float(np.percentile(values, 50.0)),
                    p95=float(np.percentile(values, 95.0)),
                    max=float(np.max(values)),
                )
        else:
            counts = df[col_spec.name].astype(str).value_counts(normalize=True)
            proportions = {str(key): float(val) for key, val in counts.items()}
            categorical_stats[col_spec.name] = CategoricalFeatureStats(
                count=len(df),
                proportions=MappingProxyType(proportions),
            )

    return FeatureGroupStats(
        group_name=group_name,
        schema_hash=schema_hash,
        row_count=len(df),
        numeric=MappingProxyType(numeric_stats),
        categorical=MappingProxyType(categorical_stats),
    )


def detect_upstream_drift(
    current_stats: Mapping[FeatureGroupName, FeatureGroupStats],
    reference_stats: Mapping[FeatureGroupName, FeatureGroupStats],
    *,
    numeric_z_threshold: float = 0.75,
    categorical_tvd_threshold: float = 0.15,
) -> tuple[FeatureDriftFinding, ...]:
    """Compare current batch stats against reference stats and return drift findings."""
    findings: list[FeatureDriftFinding] = []

    for group_name, cur_group in current_stats.items():
        ref_group = reference_stats.get(group_name)
        if ref_group is None:
            continue

        for feat_name, cur_num in cur_group.numeric.items():
            ref_num = ref_group.numeric.get(feat_name)
            if ref_num is None or cur_num.count == 0 or ref_num.count == 0:
                continue
            score = abs(cur_num.mean - ref_num.mean) / max(ref_num.std, _STD_FLOOR)
            if score >= numeric_z_threshold:
                findings.append(
                    FeatureDriftFinding(
                        group_name=group_name,
                        feature_name=feat_name,
                        metric="standardized_mean_shift",
                        score=float(score),
                        threshold=numeric_z_threshold,
                    )
                )

        for feat_name, cur_cat in cur_group.categorical.items():
            ref_cat = ref_group.categorical.get(feat_name)
            if ref_cat is None or cur_cat.count == 0 or ref_cat.count == 0:
                continue
            all_keys = set(cur_cat.proportions.keys()) | set(ref_cat.proportions.keys())
            tvd = 0.5 * sum(
                abs(cur_cat.proportions.get(key, 0.0) - ref_cat.proportions.get(key, 0.0))
                for key in all_keys
            )
            if tvd >= categorical_tvd_threshold:
                findings.append(
                    FeatureDriftFinding(
                        group_name=group_name,
                        feature_name=feat_name,
                        metric="total_variation_distance",
                        score=float(tvd),
                        threshold=categorical_tvd_threshold,
                    )
                )

    return tuple(findings)


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _filter_window_rows(
    df: pd.DataFrame,
    *,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
) -> pd.DataFrame:
    mask = (df[EVENT_TIMESTAMP_COL] >= start_ts) & (df[EVENT_TIMESTAMP_COL] <= end_ts)
    return df.loc[mask].reset_index(drop=True)


def _batch_time_bounds(batch: RawBankingBatch) -> tuple[datetime, datetime]:
    mins: list[pd.Timestamp] = []
    maxs: list[pd.Timestamp] = []
    for frame in (batch.customer_profiles, batch.card_events, batch.credit_applications):
        if not frame.empty:
            ts_series = pd.to_datetime(frame[EVENT_TIMESTAMP_COL], utc=True)
            mins.append(pd.Timestamp(ts_series.min()).tz_convert("UTC"))
            maxs.append(pd.Timestamp(ts_series.max()).tz_convert("UTC"))
    if not mins:
        now = _utc_now()
        return now, now
    return min(mins).to_pydatetime(), max(maxs).to_pydatetime()


class FeaturePipeline:
    """Feature Pipeline (F) orchestrating validation, causal aggregation, persistence, and drift."""

    def __init__(
        self,
        feature_store: FeatureStore,
        *,
        numeric_z_threshold: float = 0.75,
        categorical_tvd_threshold: float = 0.15,
        event_sink: Callable[[FeaturePipelineEvent], None] | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._feature_store = feature_store
        self._numeric_z_threshold = numeric_z_threshold
        self._categorical_tvd_threshold = categorical_tvd_threshold
        self._event_sink = event_sink
        self._clock = clock or _utc_now

    @property
    def feature_store(self) -> FeatureStore:
        """Return the underlying FeatureStore port adapter."""
        return self._feature_store

    def _emit_event(self, event: FeaturePipelineEvent) -> None:
        _LOGGER.info("%s", json.dumps(event.to_dict(), sort_keys=True))
        if self._event_sink is not None:
            self._event_sink(event)

    def _preflight_schema_hashes(
        self,
        schema_hashes: Mapping[FeatureGroupName, str],
    ) -> None:
        for group_name, expected_hash in schema_hashes.items():
            existing_hash = self._feature_store.get_schema_hash(group_name)
            if existing_hash is not None and existing_hash != expected_hash:
                raise SchemaMismatchError(
                    f"Schema hash mismatch for '{group_name}': "
                    f"expected '{existing_hash}', got '{expected_hash}'."
                )

    def _sync_online_if_supported(
        self,
        group_frames: Mapping[FeatureGroupName, pd.DataFrame],
        *,
        window: tuple[pd.Timestamp, pd.Timestamp] | None,
    ) -> None:
        materialize_fn = getattr(self._feature_store, "materialize", None)
        if not callable(materialize_fn):
            return
        if window is not None:
            mat_start = window[0].to_pydatetime()
            mat_end = window[1].to_pydatetime()
        else:
            mins: list[pd.Timestamp] = []
            maxs: list[pd.Timestamp] = []
            for frame in group_frames.values():
                if not frame.empty:
                    ts = pd.to_datetime(frame[EVENT_TIMESTAMP_COL], utc=True)
                    mins.append(pd.Timestamp(ts.min()).tz_convert("UTC"))
                    maxs.append(pd.Timestamp(ts.max()).tz_convert("UTC"))
            if not mins:
                return
            mat_start = min(mins).to_pydatetime()
            mat_end = max(maxs).to_pydatetime()
        materialize_fn(mat_start, mat_end)

    def run_batch(
        self,
        raw_batch: RawBankingBatch,
        *,
        history_card_events: pd.DataFrame | None = None,
        reference_stats: Mapping[FeatureGroupName, FeatureGroupStats] | None = None,
        mode: IngestionMode = "production",
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        sync_online: bool = False,
    ) -> FeaturePipelineResult:
        """Validate batch fail-fast, compute causal aggs, persist groups, and emit events."""
        window = validate_backfill_window(mode, start_time, end_time)
        validated = validate_raw_batch(raw_batch)
        validated_history = (
            validate_card_events(history_card_events)
            if history_card_events is not None and not history_card_events.empty
            else None
        )

        effective_history: pd.DataFrame | None
        if window is not None:
            start_ts, end_ts = window
            card_ts = validated.card_events[EVENT_TIMESTAMP_COL]
            pre_window_events = validated.card_events.loc[card_ts < start_ts]
            target_card_events = validated.card_events.loc[
                (card_ts >= start_ts) & (card_ts <= end_ts)
            ].reset_index(drop=True)
            if not pre_window_events.empty:
                effective_history = (
                    pd.concat([validated_history, pre_window_events], ignore_index=True)
                    if validated_history is not None
                    else pre_window_events.reset_index(drop=True)
                )
            else:
                effective_history = validated_history
            target_profiles = _filter_window_rows(
                validated.customer_profiles, start_ts=start_ts, end_ts=end_ts
            )
            target_apps = _filter_window_rows(
                validated.credit_applications, start_ts=start_ts, end_ts=end_ts
            )
        else:
            effective_history = validated_history
            target_card_events = validated.card_events
            target_profiles = validated.customer_profiles
            target_apps = validated.credit_applications

        raw_aggs = compute_card_window_aggs(
            target_card_events,
            history_events=effective_history,
        )
        card_window_aggs = validate_card_window_aggs(raw_aggs)

        group_frames: dict[FeatureGroupName, pd.DataFrame] = {
            "customer_profiles": target_profiles,
            "card_window_aggs": card_window_aggs,
            "credit_applications": target_apps,
        }
        schema_hashes: dict[FeatureGroupName, str] = {
            group_name: FEATURE_GROUP_CONTRACTS[group_name].schema_hash()
            for group_name in group_frames
        }
        self._preflight_schema_hashes(schema_hashes)

        receipts: dict[FeatureGroupName, WriteReceipt] = {}
        stats: dict[FeatureGroupName, FeatureGroupStats] = {}
        rows_written: dict[FeatureGroupName, int] = {}

        for group_name, frame in group_frames.items():
            schema_hash = schema_hashes[group_name]
            receipt = self._feature_store.write_feature_group(
                group_name,
                frame,
                schema_hash=schema_hash,
                mode=mode,
                start_time=start_time,
                end_time=end_time,
            )
            receipts[group_name] = receipt
            rows_written[group_name] = receipt.rows_written
            stats[group_name] = compute_group_stats(
                group_name,
                frame,
                schema_hash=schema_hash,
            )

        if sync_online:
            self._sync_online_if_supported(group_frames, window=window)

        findings: tuple[FeatureDriftFinding, ...] = ()
        if reference_stats is not None:
            findings = detect_upstream_drift(
                stats,
                reference_stats,
                numeric_z_threshold=self._numeric_z_threshold,
                categorical_tvd_threshold=self._categorical_tvd_threshold,
            )

        emitted_at = self._clock()
        frozen_hashes = MappingProxyType(schema_hashes)
        frozen_rows = MappingProxyType(rows_written)

        events: list[FeaturePipelineEvent] = [
            FeaturePipelineEvent(
                event_type="new_features_ready",
                batch_id=validated.batch_id,
                emitted_at=emitted_at,
                schema_hashes=frozen_hashes,
                rows_written=frozen_rows,
                drifted_features=(),
            )
        ]
        if findings:
            events.append(
                FeaturePipelineEvent(
                    event_type="drift_detected",
                    batch_id=validated.batch_id,
                    emitted_at=emitted_at,
                    schema_hashes=frozen_hashes,
                    rows_written=frozen_rows,
                    drifted_features=tuple(
                        f"{finding.group_name}.{finding.feature_name}" for finding in findings
                    ),
                )
            )

        for event in events:
            self._emit_event(event)

        return FeaturePipelineResult(
            batch_id=validated.batch_id,
            receipts=MappingProxyType(receipts),
            group_stats=MappingProxyType(stats),
            drift_findings=findings,
            drift_detected=bool(findings),
            events=tuple(events),
        )


@dataclass(frozen=True)
class FeatureIngestionSummary:
    """Typed execution summary emitted by `run_feature_ingestion` and the CLI."""

    repo_path: str
    data_dir: str
    data_source: str
    batches_run: int
    drift_detected: bool
    rows_written: Mapping[FeatureGroupName, int]
    total_rows: Mapping[FeatureGroupName, int]
    schema_hashes: Mapping[FeatureGroupName, str]
    store_type: FeatureStoreType = "batch"
    domain: FeatureDomain = "credit"
    online_materialized: bool = False

    def to_dict(self) -> dict[str, object]:
        """Serialize ingestion summary to a JSON-compatible dictionary."""
        return {
            "store_type": self.store_type,
            "domain": self.domain,
            "online_materialized": self.online_materialized,
            "repo_path": self.repo_path,
            "data_dir": self.data_dir,
            "data_source": self.data_source,
            "batches_run": self.batches_run,
            "drift_detected": self.drift_detected,
            "rows_written": dict(self.rows_written),
            "total_rows": dict(self.total_rows),
            "schema_hashes": dict(self.schema_hashes),
        }


_VALID_DATA_SOURCES: tuple[str, ...] = ("auto", "csv", "simulator")


class _FeatureArgParser(argparse.ArgumentParser):
    """ArgumentParser resolving FEATURE_DATA_SOURCE strictly when --data-source is omitted."""

    def parse_args(  # type: ignore[override]
        self,
        args: Sequence[str] | None = None,
        namespace: argparse.Namespace | None = None,
    ) -> argparse.Namespace:
        parsed = super().parse_args(args=args, namespace=namespace)
        if parsed.data_source is None:
            env_source = os.environ.get("FEATURE_DATA_SOURCE")
            resolved = "auto" if env_source is None or env_source == "" else env_source
            if resolved not in _VALID_DATA_SOURCES:
                self.error(
                    f"argument --data-source: invalid FEATURE_DATA_SOURCE value: {resolved!r} "
                    f"(choose from {', '.join(_VALID_DATA_SOURCES)})"
                )
            parsed.data_source = resolved
        return parsed


def run_feature_ingestion(
    *,
    repo_path: str | Path,
    data_dir: str | Path | None = None,
    data_source: Literal["auto", "csv", "simulator"] = "auto",
    raw_dir: str | Path | None = None,
    num_customers: int = 120,
    backfill_days: int = 90,
    seed: int = 42,
    incremental_batches: int = 1,
    simulate_drift: bool = False,
    store_type: FeatureStoreType = "batch",
    domain: FeatureDomain = "credit",
    feature_store: FeatureStore | None = None,
    feature_pipeline: FeaturePipeline | None = None,
) -> FeatureIngestionSummary:
    """Run deterministic backfill and incremental feature ingestion into the Feature Store.

    The Feast-backed FeatureStore and FeaturePipeline are constructed by default.
    Orchestration and tests may inject either a FeatureStore or a fully configured
    FeaturePipeline instead.
    """
    domain_spec = resolve_domain_spec(store_type, domain)
    if data_source not in _VALID_DATA_SOURCES:
        raise ValueError(
            f"Invalid data_source {data_source!r}; expected one of {_VALID_DATA_SOURCES}."
        )
    if incremental_batches < 0:
        raise ValueError("incremental_batches must be >= 0.")
    if feature_store is not None and feature_pipeline is not None:
        raise ValueError("Provide either feature_store or feature_pipeline, not both.")

    from fti_pipelines.feature.csv_loader import (
        generate_incremental_from_backfill,
        has_tutorial_csvs,
        load_tutorial_csv_backfill,
    )
    from fti_pipelines.feature.simulator import BankingEventSimulator, SimulatorConfig

    resolved_raw_dir = Path(raw_dir) if raw_dir is not None else Path("data/raw")
    resolved_source: Literal["csv", "simulator"]
    if data_source == "auto":
        resolved_source = "csv" if has_tutorial_csvs(resolved_raw_dir) else "simulator"
    else:
        resolved_source = data_source

    resolved_repo_path = str(repo_path)
    resolved_data_dir = str(data_dir) if data_dir is not None else ""
    if feature_pipeline is not None:
        pipeline = feature_pipeline
    elif feature_store is not None:
        pipeline = FeaturePipeline(feature_store=feature_store)
    else:
        from fti_pipelines.shared.adapters.feast_store import FeastFeatureStore

        feast_store = FeastFeatureStore(repo_path=repo_path, data_dir=data_dir)
        pipeline = FeaturePipeline(feature_store=feast_store)
        resolved_repo_path = str(feast_store.repo_path)
        resolved_data_dir = str(feast_store.data_dir)

    if resolved_source == "csv":
        backfill = load_tutorial_csv_backfill(resolved_raw_dir)
        simulator: BankingEventSimulator | None = None
    else:
        simulator = BankingEventSimulator(
            SimulatorConfig(
                num_customers=num_customers,
                backfill_days=backfill_days,
                seed=seed,
            )
        )
        end_time = datetime(2026, 2, 1, 0, 0, tzinfo=UTC)
        backfill = simulator.generate_backfill(end_time=end_time)

    backfill_start, backfill_end = _batch_time_bounds(backfill)
    backfill_result = pipeline.run_batch(
        backfill,
        mode="backfill",
        start_time=backfill_start,
        end_time=backfill_end,
    )

    rows_written: dict[FeatureGroupName, int] = {
        group_name: receipt.rows_written for group_name, receipt in backfill_result.receipts.items()
    }
    latest_result = backfill_result
    history_events = backfill.card_events
    latest_batch = backfill
    any_drift = backfill_result.drift_detected

    for seq in range(1, incremental_batches + 1):
        apply_drift = simulate_drift and seq == incremental_batches
        if simulator is None:
            inc_batch = generate_incremental_from_backfill(
                latest_batch,
                window_hours=24,
                simulate_drift=apply_drift,
                batch_seq=seq,
                seed=seed,
            )
        else:
            inc_start = datetime(2026, 2, 1, 0, 0, tzinfo=UTC) + timedelta(hours=24 * (seq - 1))
            inc_batch = simulator.generate_incremental_batch(
                start_time=inc_start,
                window_hours=24,
                simulate_drift=apply_drift,
                batch_seq=seq,
            )
        latest_result = pipeline.run_batch(
            inc_batch,
            history_card_events=history_events,
            reference_stats=backfill_result.group_stats,
            mode="production",
        )
        history_events = pd.concat([history_events, inc_batch.card_events], ignore_index=True)
        latest_batch = inc_batch
        any_drift = any_drift or latest_result.drift_detected
        for group_name, receipt in latest_result.receipts.items():
            rows_written[group_name] += receipt.rows_written

    total_rows = {
        group_name: receipt.total_rows for group_name, receipt in latest_result.receipts.items()
    }
    schema_hashes = {
        group_name: receipt.schema_hash for group_name, receipt in latest_result.receipts.items()
    }
    online_materialized = False
    active_store = pipeline.feature_store
    materialize_fn = getattr(active_store, "materialize", None)
    if domain_spec.online_enabled and callable(materialize_fn):
        mat_end = datetime.now(tz=UTC)
        mat_start = datetime(2020, 1, 1, tzinfo=UTC)
        materialize_fn(mat_start, mat_end, feature_views=domain_spec.feature_groups)
        online_materialized = True

    return FeatureIngestionSummary(
        repo_path=resolved_repo_path,
        data_dir=resolved_data_dir,
        data_source=resolved_source,
        batches_run=1 + incremental_batches,
        drift_detected=any_drift,
        rows_written=MappingProxyType(rows_written),
        total_rows=MappingProxyType(total_rows),
        schema_hashes=MappingProxyType(schema_hashes),
        store_type=domain_spec.store_type,
        domain=domain_spec.domain,
        online_materialized=online_materialized,
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = _FeatureArgParser(
        description="Run FTI Feature Pipeline ingestion into Feast Offline Parquet."
    )
    parser.add_argument(
        "--repo-path",
        default=os.environ.get("FEAST_REPO_PATH", "feature_repo"),
        help="Path to the Feast repository directory.",
    )
    parser.add_argument(
        "--data-dir",
        default=os.environ.get("FEAST_DATA_DIR"),
        help="Optional directory for Offline Parquet files and Feast registry.",
    )
    parser.add_argument(
        "--data-source",
        choices=_VALID_DATA_SOURCES,
        default=None,
        help="Backfill source: tutorial CSVs, synthetic simulator, or auto-detect.",
    )
    parser.add_argument(
        "--raw-dir",
        default=os.environ.get("RAW_DATA_DIR", "data/raw"),
        help="Directory containing downloaded Hopsworks Tutorial CSV files.",
    )
    parser.add_argument(
        "--store-type",
        choices=VALID_STORE_TYPES,
        default=os.environ.get("FEATURE_STORE_TYPE") or "batch",
        help="Feature store execution mode: batch (offline) or real_time (online materialized).",
    )
    parser.add_argument(
        "--domain",
        choices=VALID_DOMAINS,
        default=os.environ.get("FEATURE_DOMAIN") or "credit",
        help="Financial domain: credit, fraud, or churn.",
    )
    parser.add_argument("--num-customers", type=int, default=120)
    parser.add_argument("--backfill-days", type=int, default=90)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--incremental-batches", type=int, default=1)
    parser.add_argument("--simulate-drift", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for containerized and local Feature Pipeline ingestion."""
    args = _build_arg_parser().parse_args(argv)
    summary = run_feature_ingestion(
        repo_path=args.repo_path,
        data_dir=args.data_dir,
        data_source=args.data_source,
        raw_dir=args.raw_dir,
        num_customers=args.num_customers,
        backfill_days=args.backfill_days,
        seed=args.seed,
        incremental_batches=args.incremental_batches,
        simulate_drift=args.simulate_drift,
        store_type=args.store_type,
        domain=args.domain,
    )
    print(json.dumps(summary.to_dict(), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
