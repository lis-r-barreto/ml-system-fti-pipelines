"""Unified train-split-only TabularPreprocessor shared across Training and Inference."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DEFAULT_EXCLUDED_COLUMNS: tuple[str, ...] = (
    "application_id",
    "customer_id",
    "cc_num",
    "tx_id",
    "event_timestamp",
)


@dataclass(frozen=True)
class PreprocessorBundle:
    """Fitted transformers and feature metadata for deterministic training and serving."""

    transformer: ColumnTransformer
    input_columns: tuple[str, ...]
    feature_names: tuple[str, ...]
    target_column: str
    fitted_at: str
    numeric_columns: tuple[str, ...] = ()
    categorical_columns: tuple[str, ...] = ()


class TabularPreprocessor:
    """Column-aware preprocessor fit strictly on training data to prevent training-serving skew."""

    def __init__(self) -> None:
        self._fitted: PreprocessorBundle | None = None

    @property
    def is_fitted(self) -> bool:
        """Return whether the preprocessor has been fit or loaded."""
        return self._fitted is not None

    @property
    def bundle(self) -> PreprocessorBundle | None:
        """Return the fitted `PreprocessorBundle`, or `None` when unfitted."""
        return self._fitted

    @property
    def feature_names(self) -> tuple[str, ...]:
        """Return encoded output feature names after fitting."""
        return self._fitted.feature_names if self._fitted is not None else ()

    @property
    def input_columns(self) -> tuple[str, ...]:
        """Return expected unencoded input feature column names."""
        return self._fitted.input_columns if self._fitted is not None else ()

    @property
    def target_column(self) -> str:
        """Return the target column name used during fitting."""
        return self._fitted.target_column if self._fitted is not None else ""

    @property
    def fitted_at(self) -> str:
        """Return the UTC ISO-8601 timestamp recorded when fitted."""
        return self._fitted.fitted_at if self._fitted is not None else ""

    def fit(
        self,
        df: pd.DataFrame,
        target_column: str = "default_label",
        exclude_columns: Sequence[str] = DEFAULT_EXCLUDED_COLUMNS,
    ) -> PreprocessorBundle:
        """Fit the preprocessor on a training DataFrame (unencoded features)."""
        if df.empty:
            raise ValueError("cannot fit preprocessor on an empty DataFrame")
        if target_column not in df.columns:
            raise ValueError(f"target_column '{target_column}' not in DataFrame")

        excluded = set(exclude_columns) | {target_column}
        feature_cols = [
            column
            for column in df.columns
            if column not in excluded and not pd.api.types.is_datetime64_any_dtype(df[column])
        ]
        if not feature_cols:
            raise ValueError("no feature columns after excluding target and metadata columns")

        numeric_cols = [
            column for column in feature_cols if pd.api.types.is_numeric_dtype(df[column])
        ]
        categorical_cols = [
            column for column in feature_cols if not pd.api.types.is_numeric_dtype(df[column])
        ]

        transformers: list[tuple[str, object, list[str]]] = []
        if numeric_cols:
            numeric_pipe = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]
            )
            transformers.append(("num", numeric_pipe, numeric_cols))
        if categorical_cols:
            categorical_pipe = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]
            )
            transformers.append(("cat", categorical_pipe, categorical_cols))

        ct = ColumnTransformer(
            transformers=transformers,
            remainder="drop",
            verbose_feature_names_out=False,
        )
        prepared = self._prepare_inputs(df, feature_cols, categorical_cols)
        ct.fit(prepared)

        bundle = PreprocessorBundle(
            transformer=ct,
            input_columns=tuple(feature_cols),
            feature_names=tuple(str(name) for name in ct.get_feature_names_out()),
            target_column=target_column,
            fitted_at=pd.Timestamp.now(tz="UTC").isoformat(),
            numeric_columns=tuple(numeric_cols),
            categorical_columns=tuple(categorical_cols),
        )
        self._fitted = bundle
        return bundle

    def transform_features(self, df: pd.DataFrame) -> npt.NDArray[np.float32]:
        """Transform unencoded feature columns into a deterministic float32 numpy matrix."""
        bundle = self._fitted
        if bundle is None:
            raise RuntimeError("preprocessor not fitted; call fit() first")

        missing = [col for col in bundle.input_columns if col not in df.columns]
        if missing:
            raise ValueError(f"missing required feature columns: {missing}")

        if bundle.numeric_columns or bundle.categorical_columns:
            categorical_cols: Sequence[str] = bundle.categorical_columns
        else:
            categorical_cols = [
                col for col in bundle.input_columns if not pd.api.types.is_numeric_dtype(df[col])
            ]

        prepared = self._prepare_inputs(df, list(bundle.input_columns), categorical_cols)
        transformed = bundle.transformer.transform(prepared)
        return np.asarray(transformed, dtype=np.float32)

    def transform(self, df: pd.DataFrame) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
        """Transform features and extract the integer target array."""
        bundle = self._fitted
        if bundle is None:
            raise RuntimeError("preprocessor not fitted; call fit() first")
        if bundle.target_column not in df.columns:
            raise ValueError(f"target_column '{bundle.target_column}' not in DataFrame")

        target = df[bundle.target_column].to_numpy(dtype=np.int64)
        features = self.transform_features(df)
        return features, target

    def fit_transform(
        self,
        df: pd.DataFrame,
        target_column: str = "default_label",
        exclude_columns: Sequence[str] = DEFAULT_EXCLUDED_COLUMNS,
    ) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.int64]]:
        """Fit on `df` and return transformed `(X, y)` arrays."""
        self.fit(df, target_column, exclude_columns=exclude_columns)
        return self.transform(df)

    def save(self, path: str | Path) -> None:
        """Persist the fitted preprocessor bundle to `path` via joblib."""
        if self._fitted is None:
            raise RuntimeError("nothing to save: preprocessor not fitted")
        target_path = Path(path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "format_version": 3,
            "transformer": self._fitted.transformer,
            "input_columns": tuple(self._fitted.input_columns),
            "feature_names": tuple(self._fitted.feature_names),
            "target_column": self._fitted.target_column,
            "fitted_at": self._fitted.fitted_at,
            "numeric_columns": tuple(self._fitted.numeric_columns),
            "categorical_columns": tuple(self._fitted.categorical_columns),
        }
        joblib.dump(payload, target_path)

    @classmethod
    def load(cls, path: str | Path) -> TabularPreprocessor:
        """Load a serialized preprocessor bundle (v2/v3 dicts or bundle objects)."""
        loaded = joblib.load(Path(path))
        if isinstance(loaded, dict):
            bundle = PreprocessorBundle(
                transformer=loaded["transformer"],
                input_columns=tuple(loaded["input_columns"]),
                feature_names=tuple(loaded["feature_names"]),
                target_column=str(loaded.get("target_column", "")),
                fitted_at=str(loaded.get("fitted_at", "")),
                numeric_columns=tuple(loaded.get("numeric_columns") or ()),
                categorical_columns=tuple(loaded.get("categorical_columns") or ()),
            )
        elif isinstance(loaded, PreprocessorBundle):
            bundle = loaded
        else:
            bundle = PreprocessorBundle(
                transformer=loaded.transformer,
                input_columns=tuple(loaded.input_columns),
                feature_names=tuple(loaded.feature_names),
                target_column=str(getattr(loaded, "target_column", "")),
                fitted_at=str(getattr(loaded, "fitted_at", "")),
                numeric_columns=tuple(getattr(loaded, "numeric_columns", None) or ()),
                categorical_columns=tuple(getattr(loaded, "categorical_columns", None) or ()),
            )
        instance = cls()
        instance._fitted = bundle
        return instance

    @staticmethod
    def _prepare_inputs(
        df: pd.DataFrame,
        feature_cols: Sequence[str],
        categorical_cols: Sequence[str],
    ) -> pd.DataFrame:
        prepared = df.loc[:, list(feature_cols)].copy()
        for col in categorical_cols:
            prepared[col] = prepared[col].astype(object).where(prepared[col].notna(), np.nan)
        return prepared
