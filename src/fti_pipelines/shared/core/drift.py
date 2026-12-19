"""Data drift verification gate combining Pandera schema validation and Evidently AI."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

import numpy as np
import pandas as pd

from fti_pipelines.shared.core.contracts import (
    FEATURE_GROUP_CONTRACTS,
    FeatureGroupName,
)
from fti_pipelines.shared.core.validation import (
    validate_card_window_aggs,
    validate_credit_applications,
    validate_customer_profiles,
)

_VALIDATORS: Mapping[FeatureGroupName, Callable[[pd.DataFrame], pd.DataFrame]] = {
    "customer_profiles": validate_customer_profiles,
    "card_window_aggs": validate_card_window_aggs,
    "credit_applications": validate_credit_applications,
}


@dataclass(frozen=True)
class DriftGateConfig:
    """Configuration thresholds for Pandera + Evidently feature drift verification."""

    max_drifted_share: float = 0.5
    p_value_threshold: float = 0.05
    numeric_z_shift_threshold: float = 1.0
    categorical_tvd_threshold: float = 0.25
    require_evidently: bool = False


@dataclass(frozen=True)
class ColumnDriftResult:
    """Drift assessment result for a single validated feature column."""

    column: str
    method: str
    score: float
    threshold: float
    drifted: bool

    def to_dict(self) -> dict[str, object]:
        """Serialize column drift result into a JSON-compatible dictionary."""
        return {
            "column": self.column,
            "method": self.method,
            "score": self.score,
            "threshold": self.threshold,
            "drifted": self.drifted,
        }


@dataclass(frozen=True)
class DataDriftReport:
    """Aggregated outcome of schema validation and drift detection for a Feature Group."""

    feature_group: FeatureGroupName
    passed: bool
    dataset_drift_detected: bool
    drifted_columns_count: int
    drifted_share: float
    checked_columns: tuple[str, ...]
    column_results: tuple[ColumnDriftResult, ...]
    backend: Literal["evidently", "statistical_fallback"]

    def to_dict(self) -> dict[str, object]:
        """Serialize drift report into a JSON-compatible dictionary."""
        return {
            "feature_group": self.feature_group,
            "passed": self.passed,
            "dataset_drift_detected": self.dataset_drift_detected,
            "drifted_columns_count": self.drifted_columns_count,
            "drifted_share": self.drifted_share,
            "checked_columns": list(self.checked_columns),
            "column_results": [c.to_dict() for c in self.column_results],
            "backend": self.backend,
        }


def _select_feature_columns(feature_group: FeatureGroupName) -> tuple[str, ...]:
    contract = FEATURE_GROUP_CONTRACTS[feature_group]
    labels = set(contract.label_columns)
    return tuple(col.name for col in contract.feature_columns if col.name not in labels)


def _evaluate_with_evidently(
    reference_features: pd.DataFrame,
    current_features: pd.DataFrame,
    *,
    feature_group: FeatureGroupName,
    feature_columns: tuple[str, ...],
    config: DriftGateConfig,
) -> DataDriftReport | None:
    try:
        from evidently import Report
        from evidently.presets import DataDriftPreset
    except ImportError:
        if config.require_evidently:
            raise RuntimeError(
                "evidently is required for drift gating but not installed."
            ) from None
        return None

    report = Report([DataDriftPreset(drift_share=config.max_drifted_share)])
    snapshot = report.run(current_features, reference_features)
    raw_dict: dict[str, Any] = snapshot.dict()

    col_results: list[ColumnDriftResult] = []
    drifted_count: int | None = None
    drifted_share: float | None = None

    for metric in raw_dict.get("metrics", []):
        cfg = metric.get("config", {})
        metric_type = str(cfg.get("type", ""))
        value = metric.get("value")
        if metric_type.endswith("DriftedColumnsCount") and isinstance(value, dict):
            drifted_count = round(float(value.get("count", 0.0)))
            drifted_share = float(value.get("share", 0.0))
        elif metric_type.endswith("ValueDrift"):
            col_name = str(cfg.get("column", ""))
            method = str(cfg.get("method", "unknown"))
            threshold = float(cfg.get("threshold", config.p_value_threshold))
            score = float(value) if value is not None else 0.0
            is_drifted = score < threshold if "p_value" in method.lower() else score >= threshold
            col_results.append(
                ColumnDriftResult(
                    column=col_name,
                    method=method,
                    score=score,
                    threshold=threshold,
                    drifted=is_drifted,
                )
            )

    if drifted_count is None:
        drifted_count = sum(1 for item in col_results if item.drifted)
    if drifted_share is None:
        drifted_share = (
            float(drifted_count) / float(len(feature_columns)) if feature_columns else 0.0
        )

    dataset_drift = drifted_share > config.max_drifted_share or (
        len(feature_columns) > 0 and drifted_share >= config.max_drifted_share and drifted_count > 0
        if config.max_drifted_share == 0.0
        else drifted_share > config.max_drifted_share
    )
    return DataDriftReport(
        feature_group=feature_group,
        passed=not dataset_drift,
        dataset_drift_detected=dataset_drift,
        drifted_columns_count=drifted_count,
        drifted_share=drifted_share,
        checked_columns=feature_columns,
        column_results=tuple(col_results),
        backend="evidently",
    )


def _evaluate_with_fallback(
    reference_features: pd.DataFrame,
    current_features: pd.DataFrame,
    *,
    feature_group: FeatureGroupName,
    feature_columns: tuple[str, ...],
    config: DriftGateConfig,
) -> DataDriftReport:
    col_results: list[ColumnDriftResult] = []
    for col in feature_columns:
        ref_col = reference_features[col]
        cur_col = current_features[col]
        if pd.api.types.is_numeric_dtype(ref_col) and pd.api.types.is_numeric_dtype(cur_col):
            ref_vals = ref_col.to_numpy(dtype=np.float64, copy=False)
            cur_vals = cur_col.to_numpy(dtype=np.float64, copy=False)
            ref_std = float(np.std(ref_vals)) or 1e-6
            z_shift = abs(float(np.mean(cur_vals)) - float(np.mean(ref_vals))) / ref_std
            col_results.append(
                ColumnDriftResult(
                    column=col,
                    method="standardized_mean_shift",
                    score=z_shift,
                    threshold=config.numeric_z_shift_threshold,
                    drifted=z_shift > config.numeric_z_shift_threshold,
                )
            )
        else:
            ref_dist = ref_col.astype(str).value_counts(normalize=True)
            cur_dist = cur_col.astype(str).value_counts(normalize=True)
            keys = set(ref_dist.index) | set(cur_dist.index)
            tvd = 0.5 * sum(
                abs(float(cur_dist.get(k, 0.0)) - float(ref_dist.get(k, 0.0))) for k in keys
            )
            col_results.append(
                ColumnDriftResult(
                    column=col,
                    method="total_variation_distance",
                    score=tvd,
                    threshold=config.categorical_tvd_threshold,
                    drifted=tvd > config.categorical_tvd_threshold,
                )
            )

    drifted_count = sum(1 for item in col_results if item.drifted)
    drifted_share = float(drifted_count) / float(len(feature_columns)) if feature_columns else 0.0
    dataset_drift = drifted_share > config.max_drifted_share
    return DataDriftReport(
        feature_group=feature_group,
        passed=not dataset_drift,
        dataset_drift_detected=dataset_drift,
        drifted_columns_count=drifted_count,
        drifted_share=drifted_share,
        checked_columns=feature_columns,
        column_results=tuple(col_results),
        backend="statistical_fallback",
    )


def evaluate_feature_drift(
    feature_group: FeatureGroupName,
    *,
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    config: DriftGateConfig | None = None,
) -> DataDriftReport:
    """Validate both splits with Pandera and detect feature drift via Evidently AI."""
    if feature_group not in _VALIDATORS:
        raise ValueError(f"Unsupported feature group for drift check: {feature_group!r}")
    cfg = config or DriftGateConfig()
    validator = _VALIDATORS[feature_group]
    validated_ref = validator(reference_df)
    validated_cur = validator(current_df)

    feature_columns = _select_feature_columns(feature_group)
    ref_features = validated_ref.loc[:, list(feature_columns)].copy()
    cur_features = validated_cur.loc[:, list(feature_columns)].copy()

    evidently_report = _evaluate_with_evidently(
        ref_features,
        cur_features,
        feature_group=feature_group,
        feature_columns=feature_columns,
        config=cfg,
    )
    if evidently_report is not None:
        return evidently_report
    return _evaluate_with_fallback(
        ref_features,
        cur_features,
        feature_group=feature_group,
        feature_columns=feature_columns,
        config=cfg,
    )


def _synthetic_batches(
    feature_group: FeatureGroupName,
    *,
    seed: int,
    shifted: bool,
    n_rows: int = 200,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base_ts = datetime(2026, 1, 1, tzinfo=UTC)
    ts_col = pd.Series([base_ts] * n_rows, dtype="datetime64[ns, UTC]")

    if feature_group == "customer_profiles":
        return pd.DataFrame(
            {
                "customer_id": [f"CUST-{seed}-{i:04d}" for i in range(n_rows)],
                "event_timestamp": ts_col,
                "age_years": np.clip(
                    rng.integers(22, 60, size=n_rows) + (30 if shifted else 0), 18, 120
                ).astype(np.int64),
                "income_annual": np.clip(
                    rng.normal(280_000.0 if shifted else 70_000.0, 9_000.0, size=n_rows),
                    10_000.0,
                    500_000.0,
                ).astype(np.float64),
                "employment_years": np.clip(
                    rng.normal(32.0 if shifted else 10.0, 3.0, size=n_rows), 0.0, 80.0
                ).astype(np.float64),
                "home_ownership": rng.choice(
                    ("RENT",) if shifted else ("RENT", "MORTGAGE", "OWN", "OTHER"),
                    size=n_rows,
                ).astype(str),
                "tenure_months": (
                    rng.integers(6, 120, size=n_rows) + (180 if shifted else 0)
                ).astype(np.int64),
                "num_active_cards": (
                    rng.integers(1, 5, size=n_rows) + (6 if shifted else 0)
                ).astype(np.int64),
            }
        )

    if feature_group == "card_window_aggs":
        tx_24h = (rng.integers(0, 5, size=n_rows) + (25 if shifted else 0)).astype(np.int64)
        tx_7d = (tx_24h + rng.integers(1, 15, size=n_rows) + (60 if shifted else 0)).astype(
            np.int64
        )
        return pd.DataFrame(
            {
                "cc_num": [f"CC-{seed}-{i:04d}" for i in range(n_rows)],
                "customer_id": [f"CUST-{seed}-{i:04d}" for i in range(n_rows)],
                "event_timestamp": ts_col,
                "tx_amount_mavg_7d": np.clip(
                    rng.normal(950.0 if shifted else 150.0, 25.0, size=n_rows), 1.0, 5_000.0
                ).astype(np.float64),
                "tx_amount_mstd_7d": np.clip(
                    rng.normal(240.0 if shifted else 30.0, 8.0, size=n_rows), 0.0, 1_000.0
                ).astype(np.float64),
                "tx_count_24h": tx_24h,
                "tx_count_7d": tx_7d,
                "loc_delta_mavg_7d": np.clip(
                    rng.normal(120.0 if shifted else 5.0, 2.0, size=n_rows), 0.0, 1_000.0
                ).astype(np.float64),
            }
        )

    return pd.DataFrame(
        {
            "application_id": [f"APP-{seed}-{i:04d}" for i in range(n_rows)],
            "customer_id": [f"CUST-{seed}-{i:04d}" for i in range(n_rows)],
            "event_timestamp": ts_col,
            "loan_amount": np.clip(
                rng.normal(750_000.0 if shifted else 220_000.0, 30_000.0, size=n_rows),
                10_000.0,
                2_000_000.0,
            ).astype(np.float64),
            "loan_term_months": rng.choice(
                (120,) if shifted else (12, 24, 36, 60), size=n_rows
            ).astype(np.int64),
            "dti_ratio": np.clip(
                rng.normal(0.92 if shifted else 0.32, 0.05, size=n_rows), 0.01, 2.0
            ).astype(np.float64),
            "existing_delinquencies": (
                rng.integers(0, 3, size=n_rows) + (6 if shifted else 0)
            ).astype(np.int64),
            "utilization_ratio": np.clip(
                rng.normal(0.95 if shifted else 0.35, 0.05, size=n_rows), 0.01, 2.0
            ).astype(np.float64),
            "pub_rec_flag": rng.choice((1,) if shifted else (0, 1), size=n_rows).astype(np.int64),
            "default_label": rng.choice((0, 1), size=n_rows).astype(np.int64),
        }
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Pandera + Evidently AI feature drift gate verification."
    )
    parser.add_argument(
        "--require-evidently",
        action="store_true",
        help="Fail when evidently is unavailable.",
    )
    parser.add_argument(
        "--max-drifted-share",
        type=float,
        default=0.5,
        help="Maximum allowed fraction of drifted feature columns before failing.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint verifying nominal and drifted batches across all Feature Groups."""
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    cfg = DriftGateConfig(
        max_drifted_share=float(args.max_drifted_share),
        require_evidently=bool(args.require_evidently),
    )

    groups: tuple[FeatureGroupName, ...] = (
        "customer_profiles",
        "card_window_aggs",
        "credit_applications",
    )
    summaries: dict[str, dict[str, object]] = {}
    all_ok = True
    backend_used = "evidently"

    for idx, group in enumerate(groups):
        ref_df = _synthetic_batches(group, seed=100 + idx * 10, shifted=False)
        nom_df = _synthetic_batches(group, seed=101 + idx * 10, shifted=False)
        shift_df = _synthetic_batches(group, seed=102 + idx * 10, shifted=True)

        nominal_report = evaluate_feature_drift(
            group, reference_df=ref_df, current_df=nom_df, config=cfg
        )
        shifted_report = evaluate_feature_drift(
            group, reference_df=ref_df, current_df=shift_df, config=cfg
        )
        backend_used = nominal_report.backend
        group_ok = nominal_report.passed and shifted_report.dataset_drift_detected
        all_ok = all_ok and group_ok
        summaries[group] = {
            "nominal_passed": nominal_report.passed,
            "nominal_drifted_share": nominal_report.drifted_share,
            "drift_detected_on_shifted": shifted_report.dataset_drift_detected,
            "shifted_drifted_share": shifted_report.drifted_share,
        }

    output = {
        "passed": all_ok,
        "backend": backend_used,
        "feature_groups": summaries,
    }
    print(json.dumps(output, sort_keys=True))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
