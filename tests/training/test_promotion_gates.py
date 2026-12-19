"""Tier 1 tests for pre-training value-skew checks and Model Promotion Gates."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fti_pipelines.shared.ports.model_registry import RegisteredModel
from fti_pipelines.training.gates import (
    CreditRiskGateConfig,
    ValueSkewConfig,
    assign_income_tier,
    check_value_skew,
    evaluate_credit_risk_gate,
)


def _balanced_split_df(n: int = 80, *, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    half = n // 2
    incomes = np.concatenate(
        [
            rng.uniform(25_000, 48_000, size=half // 2),
            rng.uniform(52_000, 95_000, size=half - half // 2),
            rng.uniform(105_000, 150_000, size=n - half),
        ]
    )
    rng.shuffle(incomes)
    homes = np.resize(["RENT", "MORTGAGE", "OWN", "OTHER"], n)
    # Offset every 4-row cycle by 1 so each home_ownership cohort gets both 0 and 1 labels.
    targets = ((np.arange(n) + (np.arange(n) // 4)) % 2).astype(np.int64)
    return pd.DataFrame(
        {
            "customer_id": [f"cust-{i}" for i in range(n)],
            "income_annual": incomes,
            "loan_amount": rng.normal(250_000, 30_000, size=n),
            "home_ownership": homes,
            "default_label": targets,
        }
    )


def _perfect_probs(y_true: np.ndarray) -> np.ndarray:
    return np.where(y_true == 1, 0.92, 0.08).astype(np.float64)


def _dummy_registered_model(metrics: dict[str, float]) -> RegisteredModel:
    return RegisteredModel(
        model_name="credit_risk_batch",
        version=1,
        status="champion",
        run_id="champ-run-1",
        created_at="2026-01-01T00:00:00+00:00",
        feature_view_name="credit_applications",
        feature_view_version="v1",
        feature_schema_hash="abc123",
        dataset_sha256="def456",
        native_model_path="artifacts/model.txt",
        onnx_model_path="artifacts/model.onnx",
        preprocessor_path="artifacts/preprocessor.joblib",
        metrics=metrics,
    )


def test_assign_income_tier_buckets_canonical_ranges() -> None:
    series = pd.Series([20_000.0, 50_000.0, 99_999.0, 100_000.0, None, "bad"])
    tiers = assign_income_tier(series)
    assert list(tiers) == ["low", "medium", "medium", "high", "unknown", "unknown"]


def test_check_value_skew_passes_on_clean_splits() -> None:
    train_df = _balanced_split_df(80, seed=1)
    holdout_df = _balanced_split_df(40, seed=2)
    report = check_value_skew(train_df, holdout_df, target_column="default_label")
    assert report.passed is True
    assert report.findings == ()
    assert set(report.checked_columns) == {"income_annual", "loan_amount", "home_ownership"}


def test_check_value_skew_detects_split_size_and_single_class_target() -> None:
    small_train = _balanced_split_df(6)
    holdout = _balanced_split_df(30)
    report_small = check_value_skew(small_train, holdout)
    assert report_small.passed is False
    assert any(f.metric == "train_rows" for f in report_small.findings)

    train_ok = _balanced_split_df(30)
    holdout_single_class = _balanced_split_df(30)
    holdout_single_class["default_label"] = 0
    report_cls = check_value_skew(train_ok, holdout_single_class)
    assert report_cls.passed is False
    assert any(f.metric == "holdout_classes" for f in report_cls.findings)


def test_check_value_skew_detects_null_rate_inf_zshift_and_categorical_tvd() -> None:
    train_df = _balanced_split_df(50, seed=3)

    # 1. Null rate breach
    null_holdout = _balanced_split_df(40, seed=4)
    null_holdout.loc[:30, "loan_amount"] = np.nan
    null_report = check_value_skew(train_df, null_holdout)
    assert null_report.passed is False
    assert any(
        f.metric == "holdout_null_rate" and f.column == "loan_amount"
        for f in null_report.findings
    )

    # 2. +/-Inf detection
    inf_holdout = _balanced_split_df(40, seed=5)
    inf_holdout.loc[0, "loan_amount"] = np.inf
    inf_report = check_value_skew(train_df, inf_holdout)
    assert inf_report.passed is False
    assert any(f.metric == "inf_count" and f.column == "loan_amount" for f in inf_report.findings)

    # 3. Numeric z-shift
    shifted_holdout = _balanced_split_df(40, seed=6)
    shifted_holdout["loan_amount"] = shifted_holdout["loan_amount"] + 1_000_000.0
    z_report = check_value_skew(train_df, shifted_holdout)
    assert z_report.passed is False
    assert any(
        f.metric == "standardized_mean_shift" and f.column == "loan_amount"
        for f in z_report.findings
    )

    # 4. Categorical TVD
    tvd_holdout = _balanced_split_df(40, seed=7)
    tvd_holdout["home_ownership"] = "MORTGAGE"
    tvd_report = check_value_skew(
        train_df, tvd_holdout, config=ValueSkewConfig(max_categorical_tvd=0.30)
    )
    assert tvd_report.passed is False
    assert any(
        f.metric == "total_variation_distance" and f.column == "home_ownership"
        for f in tvd_report.findings
    )

    # 5. Nullable pandas extension dtypes with pd.NA should not crash
    nullable_holdout = _balanced_split_df(40, seed=8)
    nullable_holdout["loan_amount"] = pd.array(
        nullable_holdout["loan_amount"].tolist(), dtype="Float64"
    )
    nullable_holdout.loc[0, "loan_amount"] = pd.NA
    nullable_report = check_value_skew(train_df, nullable_holdout)
    assert nullable_report.passed is True


def test_evaluate_credit_risk_gate_passes_when_all_checks_succeed() -> None:
    holdout_df = _balanced_split_df(80, seed=10)
    y_true = holdout_df["default_label"].to_numpy(dtype=np.int64)
    y_prob = _perfect_probs(y_true)

    result = evaluate_credit_risk_gate(
        holdout_df=holdout_df,
        y_true=y_true,
        y_prob=y_prob,
        onnx_max_abs_diff=1e-7,
        convergence_passed=True,
        nan_inf_passed=True,
        value_skew_passed=True,
        serving_smoke_passed=True,
    )
    assert result.passed is True
    assert result.reasons == ()
    assert result.roc_auc == pytest.approx(1.0)
    assert result.default_recall == pytest.approx(1.0)
    assert result.brier_score < 0.05
    assert result.parity_passed is True
    assert result.fairness_passed is True
    assert result.champion_comparison_passed is True
    assert len(result.cohort_slices) > 0


@pytest.mark.parametrize(
    ("override_kwargs", "expected_reason_fragment"),
    [
        ({"onnx_max_abs_diff": 1e-3}, "ONNX parity diff"),
        ({"onnx_max_abs_diff": None}, "ONNX parity diff"),
        ({"convergence_passed": False}, "training loss did not decrease"),
        ({"nan_inf_passed": False}, "NaN or Inf detected"),
        ({"value_skew_passed": False}, "value-skew gate failed"),
        ({"serving_smoke_passed": False}, "serving smoke check failed"),
    ],
)
def test_evaluate_credit_risk_gate_blocks_on_operational_gate_failures(
    override_kwargs: dict[str, object],
    expected_reason_fragment: str,
) -> None:
    holdout_df = _balanced_split_df(80, seed=12)
    y_true = holdout_df["default_label"].to_numpy(dtype=np.int64)
    y_prob = _perfect_probs(y_true)

    params: dict[str, object] = {
        "holdout_df": holdout_df,
        "y_true": y_true,
        "y_prob": y_prob,
        "onnx_max_abs_diff": 1e-7,
        "convergence_passed": True,
        "nan_inf_passed": True,
        "value_skew_passed": True,
        "serving_smoke_passed": True,
    }
    params.update(override_kwargs)
    result = evaluate_credit_risk_gate(**params)  # type: ignore[arg-type]
    assert result.passed is False
    assert any(expected_reason_fragment in reason for reason in result.reasons)


def test_evaluate_credit_risk_gate_blocks_quality_fairness_and_champion_regressions() -> None:
    holdout_df = _balanced_split_df(80, seed=13)
    y_true = holdout_df["default_label"].to_numpy(dtype=np.int64)

    # Low quality metrics (inverted / uncertain probs)
    weak_probs = np.where(y_true == 1, 0.35, 0.65).astype(np.float64)
    weak_res = evaluate_credit_risk_gate(
        holdout_df=holdout_df,
        y_true=y_true,
        y_prob=weak_probs,
        onnx_max_abs_diff=1e-7,
        convergence_passed=True,
        nan_inf_passed=True,
        value_skew_passed=True,
        serving_smoke_passed=True,
    )
    assert weak_res.passed is False
    assert any("roc_auc" in r for r in weak_res.reasons)
    assert any("default_recall" in r for r in weak_res.reasons)
    assert any("brier" in r for r in weak_res.reasons)

    # Cohort fairness breach: depress predictions for RENT cohort
    unfair_probs = _perfect_probs(y_true).copy()
    rent_mask = (holdout_df["home_ownership"] == "RENT").to_numpy()
    unfair_probs[rent_mask & (y_true == 1)] = 0.1
    fair_res = evaluate_credit_risk_gate(
        holdout_df=holdout_df,
        y_true=y_true,
        y_prob=unfair_probs,
        onnx_max_abs_diff=1e-7,
        convergence_passed=True,
        nan_inf_passed=True,
        value_skew_passed=True,
        serving_smoke_passed=True,
        config=CreditRiskGateConfig(min_roc_auc=0.70, min_default_recall=0.50),
    )
    assert fair_res.passed is False
    assert fair_res.fairness_passed is False
    assert any("cohort home_ownership" in r for r in fair_res.reasons)

    # Missing fairness column
    no_income_df = holdout_df.drop(columns=["income_annual"])
    missing_col_res = evaluate_credit_risk_gate(
        holdout_df=no_income_df,
        y_true=y_true,
        y_prob=_perfect_probs(y_true),
        onnx_max_abs_diff=1e-7,
        convergence_passed=True,
        nan_inf_passed=True,
        value_skew_passed=True,
        serving_smoke_passed=True,
    )
    assert missing_col_res.passed is False
    assert any(
        "missing required fairness dimension 'income_tier'" in r
        for r in missing_col_res.reasons
    )

    # Champion-vs-Challenger regression blocked, while tie within tolerance passes
    stronger_champion = _dummy_registered_model(
        {
            "roc_auc": 0.99,
            "default_recall": 1.0,
            "min_cohort_recall": 1.0,
            "max_cohort_recall_gap": 0.0,
        }
    )
    slightly_lower_probs = np.where(y_true == 1, 0.85, 0.15).astype(np.float64)
    # Corrupt one positive/negative pair to drop AUC slightly below 0.985
    pos_idx = int(np.flatnonzero(y_true == 1)[0])
    neg_idx = int(np.flatnonzero(y_true == 0)[0])
    slightly_lower_probs[pos_idx] = 0.05
    slightly_lower_probs[neg_idx] = 0.95
    regressed_res = evaluate_credit_risk_gate(
        holdout_df=holdout_df,
        y_true=y_true,
        y_prob=slightly_lower_probs,
        onnx_max_abs_diff=1e-7,
        convergence_passed=True,
        nan_inf_passed=True,
        value_skew_passed=True,
        serving_smoke_passed=True,
        current_champion=stronger_champion,
    )
    assert regressed_res.passed is False
    assert regressed_res.champion_comparison_passed is False
    assert any("challenger" in r for r in regressed_res.reasons)

    # Tie within tie_tolerance passes
    tie_champion = _dummy_registered_model(
        {
            "roc_auc": 1.003,
            "default_recall": 1.0,
            "min_cohort_recall": 1.0,
            "max_cohort_recall_gap": 0.0,
        }
    )
    tie_res = evaluate_credit_risk_gate(
        holdout_df=holdout_df,
        y_true=y_true,
        y_prob=_perfect_probs(y_true),
        onnx_max_abs_diff=1e-7,
        convergence_passed=True,
        nan_inf_passed=True,
        value_skew_passed=True,
        serving_smoke_passed=True,
        current_champion=tie_champion,
    )
    assert tie_res.passed is True
    assert tie_res.champion_comparison_passed is True

    # Empty or mismatched holdout inputs fail fairness instead of silently passing
    empty_res = evaluate_credit_risk_gate(
        holdout_df=holdout_df.iloc[:0],
        y_true=np.array([], dtype=np.int64),
        y_prob=np.array([], dtype=np.float64),
        onnx_max_abs_diff=1e-7,
        convergence_passed=True,
        nan_inf_passed=True,
        value_skew_passed=True,
        serving_smoke_passed=True,
    )
    assert empty_res.passed is False
    assert empty_res.fairness_passed is False

    mismatch_res = evaluate_credit_risk_gate(
        holdout_df=holdout_df,
        y_true=y_true,
        y_prob=_perfect_probs(y_true)[:-1],
        onnx_max_abs_diff=1e-7,
        convergence_passed=True,
        nan_inf_passed=True,
        value_skew_passed=True,
        serving_smoke_passed=True,
    )
    assert mismatch_res.passed is False
