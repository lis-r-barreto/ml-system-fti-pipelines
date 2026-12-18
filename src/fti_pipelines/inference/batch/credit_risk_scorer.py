"""ONNX-only Batch Credit Risk Inference Pipeline (`AI System Class = batch`)."""

from __future__ import annotations

import argparse
import html
import json
import math
import os
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import onnxruntime as ort
import pandas as pd
import yaml

from fti_pipelines.inference.model_loader import extract_positive_probabilities
from fti_pipelines.inference.prediction_sink import JsonlPredictionSink, PredictionSink
from fti_pipelines.shared.core.contracts import (
    BATCH_CREDIT_RISK_OUTPUT_COLUMNS,
    EVENT_TIMESTAMP_COL,
    FEATURE_GROUP_CONTRACTS,
    RISK_BAND_VALUES,
    FeatureGroupName,
    compute_combined_schema_hash,
)
from fti_pipelines.shared.core.inference import AISystemClass, PredictionLog
from fti_pipelines.shared.core.preprocessor import TabularPreprocessor
from fti_pipelines.shared.core.validation import (
    SchemaValidationError,
    validate_batch_credit_risk_inputs,
    validate_batch_credit_risk_outputs,
)
from fti_pipelines.shared.ports.feature_store import FeatureStore, SchemaMismatchError
from fti_pipelines.shared.ports.model_registry import (
    ModelRegistry,
    RegisteredModel,
    ResolutionMode,
    resolve_model_artifact,
)

RiskBand = Literal["low", "medium", "high"]
ModelResolutionMode = ResolutionMode
_SPINE_COLUMNS: tuple[str, ...] = ("application_id", "customer_id", EVENT_TIMESTAMP_COL)
_DEFAULT_CONFIG_PATH = Path("configs/credit_risk.yaml")


@dataclass(frozen=True)
class BatchCreditRiskConfig:
    """Validated configuration for ONNX-only batch credit risk scoring."""

    model_name: str = "credit_risk_batch"
    feature_view_name: str = "credit_applications"
    feature_view_version: str = "v1"
    feature_groups: tuple[FeatureGroupName, ...] = (
        "customer_profiles",
        "card_window_aggs",
        "credit_applications",
    )
    decision_threshold: float = 0.5
    low_risk_max: float = 0.30
    medium_risk_max: float = 0.60
    output_dir: Path = Path("artifacts/predictions/credit_risk_batch")

    def __post_init__(self) -> None:
        if not self.model_name.strip():
            raise ValueError("model_name must be a non-empty string.")
        if not self.feature_view_name.strip():
            raise ValueError("feature_view_name must be a non-empty string.")
        if not self.feature_view_version.strip():
            raise ValueError("feature_view_version must be a non-empty string.")
        if not self.feature_groups:
            raise ValueError("feature_groups must contain at least one feature group.")
        for group in self.feature_groups:
            if group not in FEATURE_GROUP_CONTRACTS:
                raise ValueError(f"Unknown feature group: {group!r}.")
        if "credit_applications" not in self.feature_groups:
            raise ValueError("feature_groups must include 'credit_applications'.")

        if not math.isfinite(self.decision_threshold) or not (
            0.0 <= self.decision_threshold <= 1.0
        ):
            raise ValueError(
                f"decision_threshold must be within [0.0, 1.0], got {self.decision_threshold!r}."
            )
        if not (
            math.isfinite(self.low_risk_max)
            and math.isfinite(self.medium_risk_max)
            and 0.0 < self.low_risk_max < self.medium_risk_max < 1.0
        ):
            raise ValueError(
                "risk band thresholds must satisfy 0.0 < low_risk_max < medium_risk_max < 1.0, "
                f"got low_risk_max={self.low_risk_max!r}, medium_risk_max={self.medium_risk_max!r}."
            )

        normalized_output_dir = Path(self.output_dir)
        if not str(normalized_output_dir).strip():
            raise ValueError("output_dir must be a non-empty path.")
        object.__setattr__(self, "output_dir", normalized_output_dir)


def _require_mapping(value: object, context: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"Expected mapping for {context}, got {type(value).__name__}.")
    return cast(Mapping[str, Any], value)


def _require_non_empty_str(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Expected non-empty string for {field_name}, got {value!r}.")
    return value.strip()


def _require_float(value: object, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"Expected numeric value for {field_name}, got {value!r}.")
    return float(value)


def load_credit_risk_config(
    config_path: str | Path = _DEFAULT_CONFIG_PATH,
    *,
    output_dir_override: str | Path | None = None,
    model_name_override: str | None = None,
) -> BatchCreditRiskConfig:
    """Load and validate `BatchCreditRiskConfig` from a YAML config file."""
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Credit risk config file not found: {path}")

    raw_data = yaml.safe_load(path.read_text(encoding="utf-8"))
    root = _require_mapping(raw_data, str(path))

    model_name = (
        _require_non_empty_str(model_name_override, "model_name_override")
        if model_name_override is not None
        else _require_non_empty_str(root.get("model_name"), "model_name")
    )
    feature_view_name = _require_non_empty_str(root.get("feature_view_name"), "feature_view_name")
    feature_view_version = _require_non_empty_str(
        root.get("feature_view_version"), "feature_view_version"
    )

    raw_groups = root.get("feature_groups")
    if isinstance(raw_groups, str) or not isinstance(raw_groups, Sequence):
        raise ValueError("Expected sequence for feature_groups.")
    feature_groups_list: list[FeatureGroupName] = []
    for raw_group in raw_groups:
        group_str = _require_non_empty_str(raw_group, "feature_groups[]")
        if group_str not in FEATURE_GROUP_CONTRACTS:
            raise ValueError(f"Unknown feature group in config: {group_str!r}.")
        feature_groups_list.append(cast(FeatureGroupName, group_str))

    inference_cfg = _require_mapping(root.get("inference"), "inference")
    risk_bands_cfg = _require_mapping(inference_cfg.get("risk_bands"), "inference.risk_bands")

    decision_threshold = _require_float(
        inference_cfg.get("decision_threshold", 0.5),
        "inference.decision_threshold",
    )
    low_risk_max = _require_float(
        risk_bands_cfg.get("low_max", 0.30),
        "inference.risk_bands.low_max",
    )
    medium_risk_max = _require_float(
        risk_bands_cfg.get("medium_max", 0.60),
        "inference.risk_bands.medium_max",
    )

    if output_dir_override is not None:
        resolved_output_dir = Path(output_dir_override)
    else:
        resolved_output_dir = Path(
            _require_non_empty_str(inference_cfg.get("output_dir"), "inference.output_dir")
        )

    return BatchCreditRiskConfig(
        model_name=model_name,
        feature_view_name=feature_view_name,
        feature_view_version=feature_view_version,
        feature_groups=tuple(feature_groups_list),
        decision_threshold=decision_threshold,
        low_risk_max=low_risk_max,
        medium_risk_max=medium_risk_max,
        output_dir=resolved_output_dir,
    )


def assign_risk_band(
    probability: float,
    *,
    low_max: float = 0.30,
    medium_max: float = 0.60,
) -> RiskBand:
    """Map a calibrated probability in `[0.0, 1.0]` to a canonical risk band."""
    if not math.isfinite(probability) or not (0.0 <= probability <= 1.0):
        raise ValueError(f"probability must be finite and within [0.0, 1.0], got {probability!r}.")
    if not (
        math.isfinite(low_max) and math.isfinite(medium_max) and 0.0 < low_max < medium_max < 1.0
    ):
        raise ValueError(
            "risk band thresholds must satisfy 0.0 < low_risk_max < medium_risk_max < 1.0, "
            f"got low_max={low_max!r}, medium_max={medium_max!r}."
        )
    if probability < low_max:
        return "low"
    if probability < medium_max:
        return "medium"
    return "high"


@dataclass(frozen=True)
class BatchInferenceResult:
    """Structured metadata and output paths produced by `CreditRiskBatchScorer.score()`."""

    model_name: str
    model_version: int
    run_id: str
    feature_view_name: str
    feature_view_version: str
    feature_schema_hash: str
    rows_scored: int
    predicted_defaults: int
    default_rate: float
    mean_default_probability: float
    risk_band_counts: Mapping[str, int]
    scored_at: str
    predictions_path: str
    latest_predictions_path: str
    summary_path: str
    report_path: str
    prediction_log_path: str
    registry_backend: str = "in_memory"
    ai_system_class: AISystemClass = "batch"

    def to_dict(self) -> dict[str, object]:
        """Serialize inference metadata to a JSON-compatible dictionary."""
        return {
            "ai_system_class": self.ai_system_class,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "run_id": self.run_id,
            "feature_view_name": self.feature_view_name,
            "feature_view_version": self.feature_view_version,
            "feature_schema_hash": self.feature_schema_hash,
            "rows_scored": self.rows_scored,
            "predicted_defaults": self.predicted_defaults,
            "default_rate": self.default_rate,
            "mean_default_probability": self.mean_default_probability,
            "risk_band_counts": dict(self.risk_band_counts),
            "scored_at": self.scored_at,
            "predictions_path": self.predictions_path,
            "latest_predictions_path": self.latest_predictions_path,
            "summary_path": self.summary_path,
            "report_path": self.report_path,
            "prediction_log_path": self.prediction_log_path,
            "registry_backend": self.registry_backend,
        }


def atomic_write_bytes(target_path: Path, payload: bytes) -> None:
    """Atomically persist raw bytes to `target_path` using `os.replace`."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=target_path.parent,
        prefix=f".{target_path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_parquet(target_path: Path, df: pd.DataFrame) -> None:
    """Atomically persist a DataFrame as Parquet to `target_path`."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=target_path.parent,
        prefix=f".{target_path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        os.close(fd)
        df.to_parquet(tmp_path, index=False, engine="pyarrow")
        os.replace(tmp_path, target_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def verify_feature_store_schemas(
    feature_store: FeatureStore,
    feature_groups: Sequence[FeatureGroupName],
) -> None:
    """Verify every required feature group's persisted schema hash matches its contract."""
    for group in feature_groups:
        expected_group_hash = FEATURE_GROUP_CONTRACTS[group].schema_hash()
        actual_group_hash = feature_store.get_schema_hash(group)
        if actual_group_hash is None or actual_group_hash != expected_group_hash:
            raise SchemaMismatchError(
                f"FeatureStore schema hash mismatch for '{group}': "
                f"expected {expected_group_hash!r}, got {actual_group_hash!r}."
            )


def verify_model_lineage(
    *,
    feature_view_name: str,
    feature_view_version: str,
    feature_schema_hash: str,
    expected_view_name: str,
    expected_view_version: str | None = None,
    feature_groups: Sequence[FeatureGroupName],
) -> None:
    """Verify a resolved model's feature view and combined schema hash against contracts."""
    if feature_view_name != expected_view_name:
        raise ValueError(
            "Model feature_view_name mismatch: "
            f"expected {expected_view_name!r}, got {feature_view_name!r}."
        )
    if expected_view_version is not None and feature_view_version != expected_view_version:
        raise ValueError(
            "Model feature_view_version mismatch: "
            f"expected {expected_view_version!r}, got {feature_view_version!r}."
        )
    expected_combined_hash = compute_combined_schema_hash(
        [FEATURE_GROUP_CONTRACTS[group] for group in feature_groups]
    )
    if feature_schema_hash != expected_combined_hash:
        raise SchemaMismatchError(
            "Model feature_schema_hash mismatch: "
            f"expected {expected_combined_hash!r}, got {feature_schema_hash!r}."
        )


def resolve_batch_collaborators(
    *,
    repo_path: str | Path,
    data_dir: str | Path | None,
    mlflow_tracking_uri: str | None,
    mlflow_experiment: str,
    mlflow_environment: str,
    mlflow_artifact_cache_dir: str | Path | None,
    feature_store: FeatureStore | None,
    model_registry: ModelRegistry | None,
) -> tuple[FeatureStore, ModelRegistry]:
    """Build default read-only Feast/MLflow collaborators when not injected."""
    from fti_pipelines.shared.adapters import InMemoryModelRegistry

    resolved_store = feature_store
    if resolved_store is None:
        from fti_pipelines.shared.adapters import FeastFeatureStore

        resolved_store = FeastFeatureStore(repo_path=repo_path, data_dir=data_dir, read_only=True)

    resolved_registry = model_registry
    if resolved_registry is None:
        resolved_uri = (mlflow_tracking_uri or "").strip()
        if resolved_uri:
            from fti_pipelines.shared.adapters import MlflowModelRegistry

            resolved_registry = MlflowModelRegistry(
                tracking_uri=resolved_uri,
                experiment_name=mlflow_experiment,
                environment=mlflow_environment,
                artifact_cache_dir=mlflow_artifact_cache_dir,
            )
        else:
            resolved_registry = InMemoryModelRegistry()

    return resolved_store, resolved_registry


def _esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def _render_portfolio_report_html(
    *,
    summary: Mapping[str, Any],
    scored_df: pd.DataFrame,
) -> str:
    band_counts = cast(Mapping[str, int], summary["risk_band_counts"])
    rows_scored = int(summary["rows_scored"])

    band_rows_html = "\n".join(
        (
            "<tr>"
            f"<td>{_esc(band)}</td>"
            f"<td>{int(band_counts.get(band, 0))}</td>"
            f"<td>{(int(band_counts.get(band, 0)) / rows_scored * 100.0):.2f}%</td>"
            "</tr>"
        )
        for band in RISK_BAND_VALUES
    )

    top_risk = scored_df.sort_values(
        by=["default_probability", "application_id"],
        ascending=[False, True],
    ).head(20)
    top_rows_html = "\n".join(
        (
            "<tr>"
            f"<td>{_esc(row['application_id'])}</td>"
            f"<td>{_esc(row['customer_id'])}</td>"
            f"<td>{float(row['default_probability']):.4f}</td>"
            f"<td>{int(row['predicted_default'])}</td>"
            f"<td>{_esc(row['risk_band'])}</td>"
            "</tr>"
        )
        for _, row in top_risk.iterrows()
    )

    model_label = _esc(summary["model_name"])
    model_ver = int(summary["model_version"])
    pred_defaults = int(summary["predicted_defaults"])
    default_pct = f"{float(summary['default_rate']) * 100.0:.2f}%"
    mean_prob = f"{float(summary['mean_default_probability']):.4f}"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Credit Risk Batch Portfolio Report — {model_label} v{model_ver}</title>
  <style>
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      margin: 2rem; color: #1f2937; background: #f9fafb;
    }}
    h1, h2 {{ color: #111827; }}
    .meta {{
      background: #ffffff; border: 1px solid #e5e7eb; border-radius: 8px;
      padding: 1rem 1.25rem; margin-bottom: 1.5rem;
    }}
    .grid {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 1rem; margin-bottom: 1.5rem;
    }}
    .card {{
      background: #ffffff; border: 1px solid #e5e7eb; border-radius: 8px; padding: 1rem;
    }}
    .label {{ font-size: 0.85rem; color: #6b7280; }}
    .value {{ font-size: 1.4rem; font-weight: 600; margin-top: 0.25rem; }}
    table {{
      width: 100%; border-collapse: collapse; background: #ffffff;
      border: 1px solid #e5e7eb; margin-bottom: 1.5rem;
    }}
    th, td {{
      text-align: left; padding: 0.6rem 0.75rem;
      border-bottom: 1px solid #e5e7eb; font-size: 0.9rem;
    }}
    th {{ background: #f3f4f6; font-weight: 600; }}
  </style>
</head>
<body>
  <h1>Batch Credit Risk Portfolio Report</h1>
  <div class="meta">
    <div><strong>Model:</strong> {model_label} (version {model_ver})</div>
    <div><strong>Run ID:</strong> {_esc(summary["run_id"])}</div>
    <div><strong>Registry Backend:</strong> {_esc(summary["registry_backend"])}</div>
    <div>
      <strong>Feature View:</strong>
      {_esc(summary["feature_view_name"])} ({_esc(summary["feature_view_version"])})
    </div>
    <div><strong>Schema Hash:</strong> <code>{_esc(summary["feature_schema_hash"])}</code></div>
    <div><strong>Scored At (UTC):</strong> {_esc(summary["scored_at"])}</div>
  </div>
  <div class="grid">
    <div class="card">
      <div class="label">Rows Scored</div><div class="value">{rows_scored}</div>
    </div>
    <div class="card">
      <div class="label">Predicted Defaults</div><div class="value">{pred_defaults}</div>
    </div>
    <div class="card">
      <div class="label">Default Rate</div><div class="value">{default_pct}</div>
    </div>
    <div class="card">
      <div class="label">Mean Probability</div><div class="value">{mean_prob}</div>
    </div>
  </div>
  <h2>Risk Band Distribution</h2>
  <table>
    <thead><tr><th>Risk Band</th><th>Applications</th><th>Share</th></tr></thead>
    <tbody>
      {band_rows_html}
    </tbody>
  </table>
  <h2>Top Risk Applications (Sample)</h2>
  <table>
    <thead>
      <tr>
        <th>Application ID</th><th>Customer ID</th><th>Default Probability</th>
        <th>Predicted Default</th><th>Risk Band</th>
      </tr>
    </thead>
    <tbody>
      {top_rows_html}
    </tbody>
  </table>
</body>
</html>
"""


class CreditRiskBatchScorer:
    """ONNX-only batch credit risk scorer enforcing lineage, Pandera, and PredictionLogs."""

    def __init__(
        self,
        feature_store: FeatureStore,
        model_registry: ModelRegistry,
        *,
        config: BatchCreditRiskConfig | None = None,
        output_dir: str | Path | None = None,
        clock: Callable[[], datetime] | None = None,
        model_resolution: ModelResolutionMode = "champion",
        prediction_sink: PredictionSink | None = None,
    ) -> None:
        self.feature_store = feature_store
        self.model_registry = model_registry
        self.config = config or BatchCreditRiskConfig()
        self._output_dir = Path(output_dir) if output_dir is not None else self.config.output_dir
        self._clock = clock or (lambda: datetime.now(UTC))
        self._model_resolution: ModelResolutionMode = model_resolution
        self._prediction_sink = prediction_sink

    def _resolve_model(self) -> RegisteredModel:
        model = resolve_model_artifact(
            self.model_registry,
            self.config.model_name,
            resolution_mode=self._model_resolution,
        )
        if model is None:
            if self._model_resolution == "champion":
                raise RuntimeError(
                    f"No @champion registered for model {self.config.model_name!r}."
                )
            raise RuntimeError(
                f"No registered version found for model {self.config.model_name!r}."
            )
        return model

    def score(
        self,
        *,
        entity_df: pd.DataFrame | None = None,
        start_time: datetime | None = None,
        end_time: datetime | None = None,
        output_dir: str | Path | None = None,
    ) -> BatchInferenceResult:
        """Load model, verify schema & ONNX artifacts, score features, and emit outputs."""
        champion = self._resolve_model()

        onnx_path = Path(champion.onnx_model_path)
        if not onnx_path.is_file():
            raise FileNotFoundError(f"Champion ONNX artifact not found: {onnx_path}")
        preprocessor_path = Path(champion.preprocessor_path)
        if not preprocessor_path.is_file():
            raise FileNotFoundError(
                f"Champion preprocessor artifact not found: {preprocessor_path}"
            )

        verify_model_lineage(
            feature_view_name=champion.feature_view_name,
            feature_view_version=champion.feature_view_version,
            feature_schema_hash=champion.feature_schema_hash,
            expected_view_name=self.config.feature_view_name,
            expected_view_version=self.config.feature_view_version,
            feature_groups=self.config.feature_groups,
        )

        verify_feature_store_schemas(self.feature_store, self.config.feature_groups)

        source_df = (
            entity_df
            if entity_df is not None
            else self.feature_store.read_feature_group(
                "credit_applications",
                start_time=start_time,
                end_time=end_time,
            )
        )
        missing_spine_cols = [col for col in _SPINE_COLUMNS if col not in source_df.columns]
        if missing_spine_cols:
            raise ValueError(f"Scoring spine missing required columns: {missing_spine_cols}.")
        if source_df.empty:
            raise ValueError("Scoring spine is empty; no credit applications available to score.")

        spine = source_df.loc[:, list(_SPINE_COLUMNS)].drop_duplicates().reset_index(drop=True)
        ts_series = pd.to_datetime(spine[EVENT_TIMESTAMP_COL], utc=True)
        spine[EVENT_TIMESTAMP_COL] = ts_series.dt.as_unit("ns")

        joined = self.feature_store.get_historical_features(
            spine,
            self.config.feature_groups,
            exclude_labels=True,
        )
        if joined.empty:
            raise ValueError("Historical feature join returned an empty DataFrame.")

        validated_inputs = validate_batch_credit_risk_inputs(joined)

        preprocessor = TabularPreprocessor.load(preprocessor_path)
        features = preprocessor.transform_features(validated_inputs)
        session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        input_name = str(session.get_inputs()[0].name)
        raw_outputs = session.run(None, {input_name: features.astype(np.float32, copy=False)})
        probs = extract_positive_probabilities(raw_outputs, expected_rows=len(validated_inputs))

        scored_at_dt = self._clock().astimezone(UTC)
        predicted_default = (probs >= self.config.decision_threshold).astype(np.int64)
        risk_bands = [
            assign_risk_band(
                float(prob),
                low_max=self.config.low_risk_max,
                medium_max=self.config.medium_risk_max,
            )
            for prob in probs
        ]
        scored_at_index = pd.DatetimeIndex([scored_at_dt] * len(validated_inputs)).as_unit("ns")

        output_df = pd.DataFrame(
            {
                "application_id": validated_inputs["application_id"].astype(str),
                "customer_id": validated_inputs["customer_id"].astype(str),
                "default_probability": probs,
                "predicted_default": predicted_default,
                "risk_band": pd.Series(risk_bands, dtype=str),
                "model_version": np.full(len(validated_inputs), champion.version, dtype=np.int64),
                "feature_view_version": pd.Series(
                    [champion.feature_view_version] * len(validated_inputs),
                    dtype=str,
                ),
                "scored_at": pd.Series(scored_at_index),
            }
        ).loc[:, list(BATCH_CREDIT_RISK_OUTPUT_COLUMNS)]
        validated_outputs = validate_batch_credit_risk_outputs(output_df)

        resolved_output_dir = Path(output_dir) if output_dir is not None else self._output_dir
        stamp = scored_at_dt.strftime("%Y%m%dT%H%M%SZ")
        predictions_path = resolved_output_dir / f"predictions_v{champion.version}_{stamp}.parquet"
        latest_path = resolved_output_dir / "latest_predictions.parquet"
        summary_path = resolved_output_dir / "portfolio_summary.json"
        report_path = resolved_output_dir / "portfolio_report.html"

        sink = (
            self._prediction_sink
            if self._prediction_sink is not None
            else JsonlPredictionSink(
                resolved_output_dir,
                filename="prediction_logs.jsonl",
                partition_by_model=False,
            )
        )
        prediction_log_path = (
            sink.log_path(champion.model_name)
            if isinstance(sink, JsonlPredictionSink)
            else resolved_output_dir / "prediction_logs.jsonl"
        )

        rows_scored = len(validated_outputs)
        predicted_defaults = int(validated_outputs["predicted_default"].sum())
        default_rate = float(predicted_defaults / rows_scored)
        mean_prob = float(validated_outputs["default_probability"].mean())
        risk_band_counts: dict[str, int] = {
            band: int((validated_outputs["risk_band"] == band).sum()) for band in RISK_BAND_VALUES
        }
        registry_backend = str(getattr(self.model_registry, "backend_name", "unknown"))
        scored_at_iso = scored_at_dt.isoformat()

        summary_payload: dict[str, object] = {
            "ai_system_class": "batch",
            "model_name": champion.model_name,
            "model_version": int(champion.version),
            "run_id": champion.run_id,
            "registry_backend": registry_backend,
            "feature_view_name": champion.feature_view_name,
            "feature_view_version": champion.feature_view_version,
            "feature_schema_hash": champion.feature_schema_hash,
            "decision_threshold": self.config.decision_threshold,
            "risk_band_thresholds": {
                "low_max": self.config.low_risk_max,
                "medium_max": self.config.medium_risk_max,
            },
            "rows_scored": rows_scored,
            "predicted_defaults": predicted_defaults,
            "default_rate": default_rate,
            "mean_default_probability": mean_prob,
            "probability_quantiles": {
                "p50": float(np.quantile(probs, 0.50)),
                "p95": float(np.quantile(probs, 0.95)),
            },
            "risk_band_counts": risk_band_counts,
            "scored_at": scored_at_iso,
            "predictions_path": str(predictions_path),
            "latest_predictions_path": str(latest_path),
            "prediction_log_path": str(prediction_log_path),
        }

        atomic_write_parquet(predictions_path, validated_outputs)
        atomic_write_parquet(latest_path, validated_outputs)
        atomic_write_bytes(
            summary_path,
            (json.dumps(summary_payload, indent=2, sort_keys=True) + "\n").encode("utf-8"),
        )
        atomic_write_bytes(
            report_path,
            _render_portfolio_report_html(
                summary=summary_payload,
                scored_df=validated_outputs,
            ).encode("utf-8"),
        )

        logs = [
            PredictionLog(
                entity_key=str(row["application_id"]),
                prediction=int(row["predicted_default"]),
                model_name=champion.model_name,
                model_version=int(champion.version),
                ai_system_class="batch",
                feature_group=champion.feature_view_name,
                timestamp=scored_at_dt,
                feature_view_version=champion.feature_view_version or None,
                run_id=champion.run_id or None,
                probability=float(row["default_probability"]),
                risk_band=str(row["risk_band"]),
                metadata={
                    "customer_id": str(row["customer_id"]),
                    "feature_source": "feast_offline",
                },
            )
            for _, row in validated_outputs.iterrows()
        ]
        sink.write_logs(champion.model_name, logs)

        return BatchInferenceResult(
            model_name=champion.model_name,
            model_version=int(champion.version),
            run_id=champion.run_id,
            feature_view_name=champion.feature_view_name,
            feature_view_version=champion.feature_view_version,
            feature_schema_hash=champion.feature_schema_hash,
            rows_scored=rows_scored,
            predicted_defaults=predicted_defaults,
            default_rate=default_rate,
            mean_default_probability=mean_prob,
            risk_band_counts=risk_band_counts,
            scored_at=scored_at_iso,
            predictions_path=str(predictions_path),
            latest_predictions_path=str(latest_path),
            summary_path=str(summary_path),
            report_path=str(report_path),
            prediction_log_path=str(prediction_log_path),
            registry_backend=registry_backend,
        )


def run_batch_inference(
    *,
    config_path: str | Path = _DEFAULT_CONFIG_PATH,
    repo_path: str | Path = Path("feature_repo"),
    data_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    model_name: str | None = None,
    mlflow_tracking_uri: str | None = None,
    mlflow_experiment: str = "fti_pipelines",
    mlflow_environment: str = "local",
    mlflow_artifact_cache_dir: str | Path | None = None,
    model_resolution: ModelResolutionMode = "champion_or_latest",
    feature_store: FeatureStore | None = None,
    model_registry: ModelRegistry | None = None,
    prediction_sink: PredictionSink | None = None,
    entity_df: pd.DataFrame | None = None,
    clock: Callable[[], datetime] | None = None,
) -> BatchInferenceResult:
    """Run ONNX-only Batch Credit Risk Inference against `FeatureStore` and `ModelRegistry`."""
    config = load_credit_risk_config(
        config_path,
        output_dir_override=output_dir,
        model_name_override=model_name,
    )

    resolved_store, resolved_registry = resolve_batch_collaborators(
        repo_path=repo_path,
        data_dir=data_dir,
        mlflow_tracking_uri=mlflow_tracking_uri,
        mlflow_experiment=mlflow_experiment,
        mlflow_environment=mlflow_environment,
        mlflow_artifact_cache_dir=mlflow_artifact_cache_dir,
        feature_store=feature_store,
        model_registry=model_registry,
    )

    scorer = CreditRiskBatchScorer(
        feature_store=resolved_store,
        model_registry=resolved_registry,
        config=config,
        clock=clock,
        model_resolution=model_resolution,
        prediction_sink=prediction_sink,
    )
    return scorer.score(entity_df=entity_df)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run ONNX-Only Batch Credit Risk Inference (`AI System Class = batch`)."
    )
    parser.add_argument(
        "--config",
        default=os.environ.get("CREDIT_RISK_CONFIG_PATH", str(_DEFAULT_CONFIG_PATH)),
        help="Path to credit risk YAML configuration.",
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
        "--output-dir",
        default=os.environ.get("PREDICTION_OUTPUT_DIR") or os.environ.get("BATCH_OUTPUT_DIR"),
        help="Optional override directory for Parquet, summary JSON, and HTML outputs.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optional registered model name override (defaults to config.model_name).",
    )
    parser.add_argument(
        "--model-resolution",
        choices=["champion", "latest", "champion_or_latest"],
        default=os.environ.get("MODEL_RESOLUTION_MODE", "champion_or_latest"),
        help="Model version resolution strategy in Model Registry.",
    )
    parser.add_argument(
        "--mlflow-tracking-uri",
        default=os.environ.get("MLFLOW_TRACKING_URI"),
        help="Optional MLflow tracking URI; defaults to InMemoryModelRegistry when unset.",
    )
    parser.add_argument(
        "--mlflow-experiment",
        default=os.environ.get("MLFLOW_EXPERIMENT_NAME", "fti_pipelines"),
    )
    parser.add_argument(
        "--mlflow-environment",
        default=os.environ.get("MLFLOW_ENVIRONMENT", "local"),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for containerized and local Batch Credit Risk Inference runs."""
    args = _build_arg_parser().parse_args(argv)
    try:
        result = run_batch_inference(
            config_path=args.config,
            repo_path=args.repo_path,
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            model_name=args.model,
            mlflow_tracking_uri=args.mlflow_tracking_uri,
            mlflow_experiment=args.mlflow_experiment,
            mlflow_environment=args.mlflow_environment,
            model_resolution=cast(ModelResolutionMode, args.model_resolution),
        )
    except (
        FileNotFoundError,
        RuntimeError,
        SchemaMismatchError,
        SchemaValidationError,
        ValueError,
    ) as exc:
        print(f"Batch inference failed: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(result.to_dict(), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
