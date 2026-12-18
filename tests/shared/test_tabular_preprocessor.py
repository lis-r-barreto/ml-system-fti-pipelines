"""Tests for unified TabularPreprocessor: training-split fit, parity, and serialization."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from fti_pipelines.shared.core.preprocessor import (
    DEFAULT_EXCLUDED_COLUMNS,
    PreprocessorBundle,
    TabularPreprocessor,
)


def _sample_training_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "application_id": ["app-1", "app-2", "app-3", "app-4", "app-5"],
            "customer_id": ["cust-1", "cust-2", "cust-3", "cust-4", "cust-5"],
            "cc_num": [
                "4000000000000001",
                "4000000000000002",
                "4000000000000003",
                "4000000000000004",
                "4000000000000005",
            ],
            "event_timestamp": pd.to_datetime(
                ["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04", "2026-01-05"],
                utc=True,
            ),
            "loan_amount": [450000.0, 320000.0, 240000.0, 180000.0, 300000.0],
            "loan_term_months": [36, 24, 36, 36, 60],
            "dti_ratio": [0.2, 0.5, 0.3, 0.4, 0.6],
            "home_ownership": ["RENT", "MORTGAGE", "RENT", "OWN", "RENT"],
            "default_label": [0, 1, 0, 1, 0],
        }
    )


def test_unfitted_state_and_errors() -> None:
    preprocessor = TabularPreprocessor()
    assert preprocessor.is_fitted is False
    assert preprocessor.feature_names == ()
    assert preprocessor.input_columns == ()
    assert preprocessor.target_column == ""
    assert preprocessor.fitted_at == ""
    assert preprocessor.bundle is None

    df = _sample_training_df()
    with pytest.raises(RuntimeError, match="not fitted"):
        preprocessor.transform(df)
    with pytest.raises(RuntimeError, match="not fitted"):
        preprocessor.transform_features(df)
    with pytest.raises(RuntimeError, match="not fitted"):
        preprocessor.save(Path("unused.joblib"))


def test_fit_and_transform_roundtrip() -> None:
    df = _sample_training_df()
    preprocessor = TabularPreprocessor()
    X_train, y_train = preprocessor.fit_transform(df)

    assert preprocessor.is_fitted is True
    assert preprocessor.target_column == "default_label"
    assert preprocessor.fitted_at
    assert preprocessor.bundle is not None
    assert X_train.shape[0] == len(df)
    assert X_train.dtype == np.float32
    assert y_train.tolist() == [0, 1, 0, 1, 0]
    assert len(preprocessor.feature_names) == X_train.shape[1]
    assert DEFAULT_EXCLUDED_COLUMNS == (
        "application_id",
        "customer_id",
        "cc_num",
        "tx_id",
        "event_timestamp",
    )
    assert not any(
        excluded in name
        for name in preprocessor.feature_names
        for excluded in DEFAULT_EXCLUDED_COLUMNS
    )


def test_fit_only_on_training_split_and_handles_unseen_categories() -> None:
    train_df = pd.DataFrame(
        {
            "loan_amount": [100000.0, 200000.0, 300000.0],
            "loan_term_months": [36, 36, 36],
            "dti_ratio": [0.2, 0.3, 0.4],
            "home_ownership": ["RENT", "RENT", "MORTGAGE"],
            "default_label": [0, 0, 1],
        }
    )
    holdout_df = pd.DataFrame(
        {
            "loan_amount": [1000000.0],
            "loan_term_months": [360],
            "dti_ratio": [0.9],
            "home_ownership": ["UNSEEN_CATEGORY"],
            "default_label": [1],
        }
    )

    preprocessor = TabularPreprocessor()
    preprocessor.fit(train_df)
    X_train, _ = preprocessor.transform(train_df)
    X_holdout, y_holdout = preprocessor.transform(holdout_df)

    assert X_holdout.dtype == np.float32
    assert X_train.shape[1] == X_holdout.shape[1]
    assert y_holdout.tolist() == [1]
    assert np.isfinite(X_holdout).all()


def test_fit_imputes_missing_values_and_validates_inputs() -> None:
    train_df = pd.DataFrame(
        {
            "application_id": ["app-1", "app-2", "app-3"],
            "customer_id": ["cust-1", "cust-2", "cust-3"],
            "tx_id": ["tx-1", "tx-2", "tx-3"],
            "event_timestamp": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-03"], utc=True),
            "loan_amount": [100000.0, np.nan, 300000.0],
            "home_ownership": ["RENT", None, "OWN"],
            "default_label": [0, 1, 0],
        }
    )
    preprocessor = TabularPreprocessor()
    X_train, _ = preprocessor.fit_transform(train_df)
    assert np.isfinite(X_train).all()

    with pytest.raises(ValueError, match="empty DataFrame"):
        TabularPreprocessor().fit(train_df.iloc[0:0])

    with pytest.raises(ValueError, match="target_column"):
        TabularPreprocessor().fit(train_df.drop(columns=["default_label"]))

    only_meta = train_df[["application_id", "customer_id", "event_timestamp", "default_label"]]
    with pytest.raises(ValueError, match="no feature columns"):
        TabularPreprocessor().fit(only_meta)

    with pytest.raises(ValueError, match="missing required feature columns"):
        preprocessor.transform_features(train_df.drop(columns=["loan_amount"]))

    with pytest.raises(ValueError, match="target_column"):
        preprocessor.transform(train_df.drop(columns=["default_label"]))


def test_save_load_roundtrip_and_all_null_categorical_inference_parity(tmp_path: Path) -> None:
    train_df = _sample_training_df()
    preprocessor = TabularPreprocessor()
    preprocessor.fit(train_df)

    saved_path = tmp_path / "artifacts" / "preprocessor.joblib"
    preprocessor.save(saved_path)
    loaded = TabularPreprocessor.load(saved_path)

    unlabelled = train_df.drop(columns=["default_label"]).copy()
    X_train_caller = preprocessor.transform_features(unlabelled)
    X_infer_caller = loaded.transform_features(unlabelled)
    assert X_infer_caller.dtype == np.float32
    assert np.array_equal(X_train_caller, X_infer_caller)

    # All-null categorical batch causes pandas to infer float64 dtype for home_ownership;
    # the preprocessor must still prepare categorical nulls cleanly using fitted metadata.
    all_null_cat_batch = pd.DataFrame(
        {
            "loan_amount": [250000.0, np.nan],
            "loan_term_months": [36, 48],
            "dti_ratio": [0.35, 0.45],
            "home_ownership": [np.nan, np.nan],
        }
    )
    X_null_train = preprocessor.transform_features(all_null_cat_batch)
    X_null_infer = loaded.transform_features(all_null_cat_batch)
    assert np.isfinite(X_null_infer).all()
    assert np.array_equal(X_null_train, X_null_infer)


def test_load_legacy_format_v2_dict_without_column_type_lists(tmp_path: Path) -> None:
    train_df = _sample_training_df()
    preprocessor = TabularPreprocessor()
    bundle = preprocessor.fit(train_df)

    legacy_path = tmp_path / "legacy_preprocessor.joblib"
    legacy_payload = {
        "format_version": 2,
        "transformer": bundle.transformer,
        "input_columns": bundle.input_columns,
        "feature_names": bundle.feature_names,
        "target_column": bundle.target_column,
        "fitted_at": bundle.fitted_at,
    }
    joblib.dump(legacy_payload, legacy_path)

    loaded = TabularPreprocessor.load(legacy_path)
    assert loaded.is_fitted is True
    assert loaded.input_columns == bundle.input_columns
    assert loaded.feature_names == bundle.feature_names
    assert isinstance(loaded.bundle, PreprocessorBundle)

    unlabelled = train_df.drop(columns=["default_label"])
    assert np.array_equal(
        preprocessor.transform_features(unlabelled),
        loaded.transform_features(unlabelled),
    )


def test_shared_package_does_not_eagerly_import_sklearn_or_joblib() -> None:
    code = (
        "import sys; "
        "import fti_pipelines.shared; "
        "import fti_pipelines.shared.core; "
        "assert 'sklearn' not in sys.modules; "
        "assert 'joblib' not in sys.modules"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
