"""Tests for Pandera + Evidently AI data drift verification gate."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import numpy as np
import pandas as pd
import pytest

from fti_pipelines.shared.core.drift import (
    DriftGateConfig,
    evaluate_feature_drift,
)
from fti_pipelines.shared.core.drift import main as drift_main
from fti_pipelines.shared.core.validation import SchemaValidationError


def _make_customer_profiles(
    *,
    seed: int,
    n_rows: int = 200,
    income_mean: float = 70_000.0,
    home_choices: tuple[str, ...] = ("RENT", "MORTGAGE", "OWN", "OTHER"),
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base_ts = datetime(2026, 1, 1, tzinfo=UTC)
    return pd.DataFrame(
        {
            "customer_id": [f"CUST-{seed}-{i:04d}" for i in range(n_rows)],
            "event_timestamp": pd.Series([base_ts] * n_rows, dtype="datetime64[ns, UTC]"),
            "age_years": rng.integers(22, 60, size=n_rows, dtype=np.int64),
            "income_annual": np.clip(
                rng.normal(income_mean, 8_000.0, size=n_rows), 10_000.0, 500_000.0
            ).astype(np.float64),
            "employment_years": np.clip(
                rng.normal(10.0, 4.0, size=n_rows), 0.0, 45.0
            ).astype(np.float64),
            "home_ownership": rng.choice(home_choices, size=n_rows).astype(str),
            "tenure_months": rng.integers(6, 120, size=n_rows, dtype=np.int64),
            "num_active_cards": rng.integers(1, 5, size=n_rows, dtype=np.int64),
        }
    )


def test_evaluate_feature_drift_validates_schema_with_pandera() -> None:
    ref = _make_customer_profiles(seed=1, n_rows=80)
    bad_cur = _make_customer_profiles(seed=2, n_rows=80)
    bad_cur["income_annual"] = -100.0

    with pytest.raises(SchemaValidationError, match="customer_profiles"):
        evaluate_feature_drift(
            "customer_profiles",
            reference_df=ref,
            current_df=bad_cur,
            config=DriftGateConfig(require_evidently=True),
        )


def test_evaluate_feature_drift_passes_similar_distributions_with_evidently() -> None:
    ref = _make_customer_profiles(seed=10, n_rows=200)
    cur = _make_customer_profiles(seed=11, n_rows=200)

    report = evaluate_feature_drift(
        "customer_profiles",
        reference_df=ref,
        current_df=cur,
        config=DriftGateConfig(max_drifted_share=0.5, require_evidently=True),
    )

    assert report.passed is True
    assert report.dataset_drift_detected is False
    assert report.backend == "evidently"
    assert report.feature_group == "customer_profiles"
    assert report.drifted_share <= 0.5
    assert len(report.column_results) == 6


def test_evaluate_feature_drift_detects_severe_distribution_shift() -> None:
    ref = _make_customer_profiles(seed=20, n_rows=200)
    drifted = _make_customer_profiles(
        seed=21,
        n_rows=200,
        income_mean=320_000.0,
        home_choices=("RENT",),
    )
    drifted["age_years"] = drifted["age_years"] + 30
    drifted["tenure_months"] = drifted["tenure_months"] + 150

    report = evaluate_feature_drift(
        "customer_profiles",
        reference_df=ref,
        current_df=drifted,
        config=DriftGateConfig(max_drifted_share=0.5, require_evidently=True),
    )

    assert report.passed is False
    assert report.dataset_drift_detected is True
    assert report.backend == "evidently"
    assert report.drifted_share > 0.5
    drifted_cols = {col.column for col in report.column_results if col.drifted}
    assert {"income_annual", "home_ownership", "age_years"}.issubset(drifted_cols)


def test_drift_cli_verifies_nominal_and_drifted_batches(
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = drift_main(["--require-evidently", "--max-drifted-share", "0.5"])
    assert exit_code == 0

    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is True
    assert payload["backend"] == "evidently"
    assert set(payload["feature_groups"].keys()) == {
        "customer_profiles",
        "card_window_aggs",
        "credit_applications",
    }
    for group_summary in payload["feature_groups"].values():
        assert group_summary["nominal_passed"] is True
        assert group_summary["drift_detected_on_shifted"] is True


def test_statistical_fallback_drift_detection() -> None:
    from fti_pipelines.shared.core.drift import _evaluate_with_fallback

    cols = ("age_years", "income_annual", "home_ownership")
    ref = _make_customer_profiles(seed=30, n_rows=100).loc[:, list(cols)]
    cur_ok = _make_customer_profiles(seed=31, n_rows=100).loc[:, list(cols)]
    cur_bad = _make_customer_profiles(
        seed=32, n_rows=100, income_mean=300_000.0, home_choices=("RENT",)
    ).loc[:, list(cols)]
    cur_bad["age_years"] = cur_bad["age_years"] + 30

    ok_report = _evaluate_with_fallback(
        ref,
        cur_ok,
        feature_group="customer_profiles",
        feature_columns=cols,
        config=DriftGateConfig(max_drifted_share=0.5),
    )
    assert ok_report.passed is True
    assert ok_report.backend == "statistical_fallback"

    bad_report = _evaluate_with_fallback(
        ref,
        cur_bad,
        feature_group="customer_profiles",
        feature_columns=cols,
        config=DriftGateConfig(max_drifted_share=0.5),
    )
    assert bad_report.passed is False
    assert bad_report.dataset_drift_detected is True
