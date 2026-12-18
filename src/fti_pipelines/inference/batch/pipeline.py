"""Domain-oriented ONNX Batch Inference Pipeline supporting `(store_type, domain)`."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

from fti_pipelines.inference.batch.credit_risk_scorer import (
    ModelResolutionMode,
    assign_risk_band,
    atomic_write_bytes,
    atomic_write_parquet,
    resolve_batch_collaborators,
    run_batch_inference,
    verify_feature_store_schemas,
    verify_model_lineage,
)
from fti_pipelines.inference.domains import InferenceDomainSpec, resolve_inference_domain_spec
from fti_pipelines.inference.model_loader import ModelLoader
from fti_pipelines.inference.prediction_sink import JsonlPredictionSink, PredictionSink
from fti_pipelines.shared.core.contracts import EVENT_TIMESTAMP_COL, RISK_BAND_VALUES
from fti_pipelines.shared.core.inference import PredictionLog
from fti_pipelines.shared.ports.feature_store import FeatureStore
from fti_pipelines.shared.ports.model_registry import ModelRegistry


def run_domain_batch_inference(
    *,
    store_type: str = "batch",
    domain: str = "credit",
    config_path: str | Path = Path("configs/credit_risk.yaml"),
    repo_path: str | Path = Path("feature_repo"),
    data_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    mlflow_tracking_uri: str | None = None,
    mlflow_experiment: str = "fti_pipelines",
    mlflow_environment: str = "local",
    mlflow_artifact_cache_dir: str | Path | None = None,
    model_resolution: ModelResolutionMode = "champion_or_latest",
    feature_store: FeatureStore | None = None,
    model_registry: ModelRegistry | None = None,
    prediction_sink: PredictionSink | None = None,
) -> dict[str, object]:
    """Run batch ONNX scoring for any registered batch `(store_type, domain)` pair."""
    spec: InferenceDomainSpec = resolve_inference_domain_spec(store_type, domain)
    if spec.serving_mode != "batch" or spec.ai_system_class != "batch":
        raise ValueError(
            f"Domain {spec.store_type}/{spec.domain} ({spec.model_name}) is configured for "
            f"{spec.serving_mode!r} serving, not batch inference."
        )
    resolved_output_dir = Path(output_dir) if output_dir is not None else spec.output_dir

    if spec.store_type == "batch" and spec.domain == "credit":
        credit_result = run_batch_inference(
            config_path=config_path,
            repo_path=repo_path,
            data_dir=data_dir,
            output_dir=resolved_output_dir,
            model_name=spec.model_name,
            mlflow_tracking_uri=mlflow_tracking_uri,
            mlflow_experiment=mlflow_experiment,
            mlflow_environment=mlflow_environment,
            mlflow_artifact_cache_dir=mlflow_artifact_cache_dir,
            model_resolution=model_resolution,
            feature_store=feature_store,
            model_registry=model_registry,
            prediction_sink=prediction_sink,
        )
        payload = credit_result.to_dict()
        payload["store_type"] = spec.store_type
        payload["domain"] = spec.domain
        return payload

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

    verify_feature_store_schemas(resolved_store, spec.feature_groups)

    loader = ModelLoader(resolved_registry, resolution_mode=model_resolution)
    bundle = loader.get_model(spec.model_name)
    verify_model_lineage(
        feature_view_name=bundle.feature_view_name,
        feature_view_version=bundle.feature_view_version,
        feature_schema_hash=bundle.feature_schema_hash,
        expected_view_name=spec.feature_view_name,
        feature_groups=spec.feature_groups,
    )

    source_df = resolved_store.read_feature_group(spec.entity_group)
    if source_df.empty:
        raise ValueError(f"Feature group {spec.entity_group!r} is empty; nothing to score.")

    spine_cols = [*spec.entity_keys, EVENT_TIMESTAMP_COL]
    spine = source_df.loc[:, spine_cols].drop_duplicates().reset_index(drop=True)
    spine[EVENT_TIMESTAMP_COL] = pd.to_datetime(spine[EVENT_TIMESTAMP_COL], utc=True).dt.as_unit(
        "ns"
    )

    joined = resolved_store.get_historical_features(
        spine,
        spec.feature_groups,
        exclude_labels=True,
    )
    if joined.empty:
        raise ValueError(f"Historical feature join returned empty DataFrame for {spec.model_name}.")

    probs = loader.predict_probabilities(bundle, joined)
    scored_at_dt = datetime.now(UTC)
    predicted_class = (probs >= spec.decision_threshold).astype(np.int64)
    risk_bands = [
        assign_risk_band(
            float(p),
            low_max=spec.low_risk_max,
            medium_max=spec.medium_risk_max,
        )
        for p in probs
    ]

    out_cols: dict[str, object] = {k: joined[k].astype(str) for k in spec.entity_keys}
    out_cols.update(
        {
            "probability": probs,
            "predicted_class": predicted_class,
            "risk_band": pd.Series(risk_bands, dtype=str),
            "model_version": np.full(len(joined), bundle.version, dtype=np.int64),
            "scored_at": pd.Series(pd.DatetimeIndex([scored_at_dt] * len(joined)).as_unit("ns")),
        }
    )
    output_df = pd.DataFrame(out_cols)

    stamp = scored_at_dt.strftime("%Y%m%dT%H%M%SZ")
    predictions_path = resolved_output_dir / f"predictions_v{bundle.version}_{stamp}.parquet"
    latest_path = resolved_output_dir / "latest_predictions.parquet"
    summary_path = resolved_output_dir / "summary.json"

    sink = (
        prediction_sink
        if prediction_sink is not None
        else JsonlPredictionSink(
            resolved_output_dir,
            filename="prediction_logs.jsonl",
            partition_by_model=False,
        )
    )
    prediction_log_path = (
        sink.log_path(bundle.model_name)
        if isinstance(sink, JsonlPredictionSink)
        else resolved_output_dir / "prediction_logs.jsonl"
    )

    rows_scored = len(output_df)
    predicted_positives = int(predicted_class.sum())
    risk_band_counts = {
        band: int((output_df["risk_band"] == band).sum()) for band in RISK_BAND_VALUES
    }
    summary: dict[str, object] = {
        "ai_system_class": "batch",
        "store_type": spec.store_type,
        "domain": spec.domain,
        "model_name": bundle.model_name,
        "model_version": bundle.version,
        "run_id": bundle.run_id,
        "registry_backend": bundle.registry_backend,
        "rows_scored": rows_scored,
        "predicted_positives": predicted_positives,
        "positive_rate": float(predicted_positives / rows_scored),
        "mean_probability": float(probs.mean()),
        "risk_band_counts": risk_band_counts,
        "scored_at": scored_at_dt.isoformat(),
        "predictions_path": str(predictions_path),
        "latest_predictions_path": str(latest_path),
        "summary_path": str(summary_path),
        "prediction_log_path": str(prediction_log_path),
    }

    atomic_write_parquet(predictions_path, output_df)
    atomic_write_parquet(latest_path, output_df)
    atomic_write_bytes(
        summary_path,
        (json.dumps(summary, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )

    primary_key = spec.entity_keys[0]
    logs = [
        PredictionLog(
            entity_key=str(joined.at[idx, primary_key]),
            prediction=int(predicted_class[idx]),
            model_name=bundle.model_name,
            model_version=int(bundle.version),
            ai_system_class="batch",
            feature_group=bundle.feature_view_name or spec.feature_view_name,
            timestamp=scored_at_dt,
            feature_view_version=bundle.feature_view_version or None,
            run_id=bundle.run_id or None,
            probability=float(probs[idx]),
            risk_band=risk_bands[idx],
            metadata={
                **{k: str(joined.at[idx, k]) for k in spec.entity_keys[1:]},
                "feature_source": "feast_offline",
            },
        )
        for idx in range(len(joined))
    ]
    sink.write_logs(bundle.model_name, logs)
    return summary


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Domain-Oriented ONNX Batch Inference Pipeline."
    )
    parser.add_argument(
        "--store-type",
        default=os.environ.get("FEATURE_STORE_TYPE", "batch"),
        help="Feature store type ('batch' or 'real_time').",
    )
    parser.add_argument(
        "--domain",
        default=os.environ.get("FEATURE_DOMAIN", "credit"),
        help="Financial domain ('credit', 'fraud', 'churn').",
    )
    parser.add_argument(
        "--config",
        default=os.environ.get("CREDIT_RISK_CONFIG_PATH", "configs/credit_risk.yaml"),
    )
    parser.add_argument(
        "--repo-path",
        default=os.environ.get("FEAST_REPO_PATH", "feature_repo"),
    )
    parser.add_argument(
        "--data-dir",
        default=os.environ.get("FEAST_DATA_DIR"),
    )
    parser.add_argument(
        "--output-dir",
        default=os.environ.get("PREDICTION_OUTPUT_DIR"),
    )
    parser.add_argument(
        "--model-resolution",
        choices=["champion", "latest", "champion_or_latest"],
        default=os.environ.get("MODEL_RESOLUTION_MODE", "champion_or_latest"),
    )
    parser.add_argument(
        "--mlflow-tracking-uri",
        default=os.environ.get("MLFLOW_TRACKING_URI"),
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
    """CLI entrypoint for domain-oriented batch inference runs."""
    args = _build_arg_parser().parse_args(argv)
    try:
        result = run_domain_batch_inference(
            store_type=args.store_type,
            domain=args.domain,
            config_path=args.config,
            repo_path=args.repo_path,
            data_dir=args.data_dir,
            output_dir=args.output_dir,
            mlflow_tracking_uri=args.mlflow_tracking_uri,
            mlflow_experiment=args.mlflow_experiment,
            mlflow_environment=args.mlflow_environment,
            model_resolution=cast(ModelResolutionMode, args.model_resolution),
        )
    except Exception as exc:
        print(f"Domain batch inference failed: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
