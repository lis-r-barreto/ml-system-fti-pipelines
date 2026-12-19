"""Training Pipeline (T) for Financial FTI models: LightGBM -> ONNX & MLflow 3."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any, cast
from uuid import uuid4

import lightgbm as lgb
import numpy as np
import numpy.typing as npt
import onnxmltools
import onnxruntime as ort
import pandas as pd
from onnxmltools.convert.common.data_types import FloatTensorType

from fti_pipelines.shared.core.contracts import (
    EVENT_TIMESTAMP_COL,
    FEATURE_GROUP_CONTRACTS,
    compute_combined_schema_hash,
)
from fti_pipelines.shared.core.preprocessor import TabularPreprocessor
from fti_pipelines.shared.domains import FeatureDomain, FeatureStoreType
from fti_pipelines.shared.ports.feature_store import FeatureStore
from fti_pipelines.shared.ports.model_registry import (
    ModelRegistry,
    RegisteredModel,
    validate_model_name,
)
from fti_pipelines.training.artifact_security import (
    ArtifactSecurityConfig,
    ArtifactSecurityReport,
    scan_model_artifacts,
)
from fti_pipelines.training.config import load_training_config
from fti_pipelines.training.domains import TrainingDomainSpec, resolve_training_domain_spec
from fti_pipelines.training.gates import (
    CreditRiskGateConfig,
    CreditRiskGateResult,
    ValueSkewConfig,
    check_value_skew,
    evaluate_credit_risk_gate,
)


@dataclass(frozen=True)
class TrainingResult:
    """Outcome of a TrainingPipeline run."""

    model_name: str
    gate_passed: bool
    holdout_auc: float
    holdout_recall: float
    brier_score: float
    onnx_max_abs_diff: float | None
    parity_pass: bool | None
    champion_version: int | None
    previous_version: int | None
    challenger_registered: bool
    dataset_sha256: str
    promoted: bool
    challenger_version: int | None = None
    rows_used: int = 0
    convergence_passed: bool = False
    nan_inf_passed: bool = False
    value_skew_passed: bool = False
    fairness_passed: bool = False
    serving_smoke_passed: bool = False
    champion_comparison_passed: bool = False
    artifact_security_passed: bool = True
    gate_reasons: tuple[str, ...] = ()
    artifact_dir: str | None = None
    registry_backend: str = "in_memory"
    store_type: FeatureStoreType = "batch"
    domain: FeatureDomain = "credit"
    cloud_provider: str = "local"
    trigger_event: str = "local"
    workflow_run_id: str | None = None
    colab_gpu_type: str | None = None
    colab_session_name: str | None = None
    colab_runtime_id: str | None = None

    def to_dict(self) -> dict[str, object]:
        """Serialize training result into a JSON-compatible dictionary."""
        return {
            "model_name": self.model_name,
            "gate_passed": self.gate_passed,
            "holdout_auc": self.holdout_auc,
            "holdout_recall": self.holdout_recall,
            "brier_score": self.brier_score,
            "onnx_max_abs_diff": self.onnx_max_abs_diff,
            "parity_pass": self.parity_pass,
            "champion_version": self.champion_version,
            "previous_version": self.previous_version,
            "challenger_registered": self.challenger_registered,
            "challenger_version": self.challenger_version,
            "dataset_sha256": self.dataset_sha256,
            "promoted": self.promoted,
            "rows_used": self.rows_used,
            "convergence_passed": self.convergence_passed,
            "nan_inf_passed": self.nan_inf_passed,
            "value_skew_passed": self.value_skew_passed,
            "fairness_passed": self.fairness_passed,
            "serving_smoke_passed": self.serving_smoke_passed,
            "champion_comparison_passed": self.champion_comparison_passed,
            "artifact_security_passed": self.artifact_security_passed,
            "gate_reasons": list(self.gate_reasons),
            "artifact_dir": self.artifact_dir,
            "registry_backend": self.registry_backend,
            "store_type": self.store_type,
            "domain": self.domain,
            "cloud_provider": self.cloud_provider,
            "trigger_event": self.trigger_event,
            "workflow_run_id": self.workflow_run_id,
            "colab_gpu_type": self.colab_gpu_type,
            "colab_session_name": self.colab_session_name,
            "colab_runtime_id": self.colab_runtime_id,
        }


class TrainingPipeline:
    """Domain-oriented Training Pipeline (T) for Batch & Real-Time financial models."""

    def __init__(
        self,
        feature_store: FeatureStore,
        model_registry: ModelRegistry,
        model_name: str | None = None,
        *,
        store_type: FeatureStoreType = "batch",
        domain: FeatureDomain = "credit",
        feature_view_version: str = "v1",
        artifact_dir: str | Path | None = None,
        gate_config: CreditRiskGateConfig | None = None,
        value_skew_config: ValueSkewConfig | None = None,
        artifact_security_config: ArtifactSecurityConfig | None = None,
        artifact_scanner: Callable[[Sequence[str | Path]], ArtifactSecurityReport] | None = None,
        compute_backend: str = "cpu",
        executor: str = "local_python",
        pipeline_version: str = "v0.1.0",
        dvc_lock_path: str | Path | None = None,
        colab_gpu_type: str | None = None,
        colab_session_name: str | None = None,
        colab_runtime_id: str | None = None,
        cloud_metadata: Mapping[str, str] | None = None,
    ) -> None:
        self._domain_spec: TrainingDomainSpec = resolve_training_domain_spec(store_type, domain)
        self.feature_store = feature_store
        self.model_registry = model_registry
        self.store_type: FeatureStoreType = self._domain_spec.store_type
        self.domain: FeatureDomain = self._domain_spec.domain
        self.model_name = validate_model_name(model_name or self._domain_spec.model_name)
        self._feature_view_version = feature_view_version
        self._artifact_dir = Path(artifact_dir) if artifact_dir is not None else None
        self._gate_config = gate_config or CreditRiskGateConfig()
        self._value_skew_config = value_skew_config or ValueSkewConfig()
        self._artifact_security_config = artifact_security_config or ArtifactSecurityConfig()
        self._artifact_scanner = artifact_scanner
        self._compute_backend = compute_backend
        self._executor = executor
        self._pipeline_version = pipeline_version
        self._dvc_lock_path = Path(dvc_lock_path) if dvc_lock_path is not None else Path("dvc.lock")
        self._colab_gpu_type = colab_gpu_type
        self._colab_session_name = colab_session_name
        self._colab_runtime_id = colab_runtime_id
        self._cloud_metadata = (
            MappingProxyType(dict(cloud_metadata)) if cloud_metadata else MappingProxyType({})
        )
        self._cloud_provider = str(self._cloud_metadata.get("cloud_provider") or "local")
        self._trigger_event = str(self._cloud_metadata.get("trigger_event") or "local")
        self._workflow_run_id = self._cloud_metadata.get("workflow_run_id")
        self.preprocessor = TabularPreprocessor()
        self._native_model: lgb.LGBMClassifier | None = None
        self._onnx_session: ort.InferenceSession | None = None

    def train(
        self,
        *,
        test_size: float = 0.25,
        random_state: int = 42,
        num_boost_round: int = 100,
        auto_promote: bool = True,
    ) -> TrainingResult:
        """Execute point-in-time join, preprocessing, LightGBM training, ONNX export, and gating.

        When ``auto_promote`` is False the challenger is still registered and gated but
        promotion is left to the caller, so orchestration can own the alias transition.
        """
        if not (0.0 < test_size < 1.0):
            raise ValueError(f"test_size must be in (0, 1), got {test_size}.")
        if num_boost_round <= 0:
            raise ValueError(f"num_boost_round must be positive, got {num_boost_round}.")
        tracing_enabled = self._configure_mlflow_tracing()
        try:
            with self._trace_span(
                f"train:{self.model_name}",
                enabled=tracing_enabled,
                inputs={
                    "model_name": self.model_name,
                    "store_type": self.store_type,
                    "domain": self.domain,
                    "test_size": test_size,
                    "num_boost_round": num_boost_round,
                },
            ) as root_span:
                result = self._train_impl(
                    test_size=test_size,
                    random_state=random_state,
                    num_boost_round=num_boost_round,
                    auto_promote=auto_promote,
                    tracing_enabled=tracing_enabled,
                )
                if root_span is not None:
                    root_span.set_outputs(
                        {
                            "gate_passed": result.gate_passed,
                            "promoted": result.promoted,
                            "holdout_auc": result.holdout_auc,
                            "rows_used": result.rows_used,
                        }
                    )
                return result
        finally:
            if tracing_enabled:
                import mlflow

                mlflow.flush_trace_async_logging()

    def _train_impl(
        self,
        *,
        test_size: float,
        random_state: int,
        num_boost_round: int,
        auto_promote: bool,
        tracing_enabled: bool,
    ) -> TrainingResult:
        started_at = datetime.now(UTC).isoformat()
        target_col = self._domain_spec.target_column

        with self._trace_span(
            "feast_point_in_time_join",
            enabled=tracing_enabled,
            inputs={"feature_groups": list(self._domain_spec.feature_groups)},
        ) as join_span:
            entity_source = self.feature_store.read_feature_group(self._domain_spec.entity_group)
            if entity_source.empty:
                return self._empty_result()

            spine_cols = [*self._domain_spec.entity_keys, EVENT_TIMESTAMP_COL]
            entity_df = entity_source.loc[:, spine_cols].drop_duplicates().reset_index(drop=True)
            df = self.feature_store.get_historical_features(
                entity_df,
                self._domain_spec.feature_groups,
                exclude_labels=False,
            )
            if df.empty:
                return self._empty_result()
            df = self._ensure_domain_target(df, target_col=target_col, random_state=random_state)
            if target_col not in df.columns:
                return self._empty_result()
            if join_span is not None:
                join_span.set_outputs({"rows": len(df), "columns": len(df.columns)})

        df = df.sort_values(
            [EVENT_TIMESTAMP_COL, *self._domain_spec.entity_keys], kind="mergesort"
        ).reset_index(drop=True)
        cutoff = max(1, min(len(df) - 1, int(len(df) * (1.0 - test_size))))
        train_df = df.iloc[:cutoff].reset_index(drop=True)
        holdout_df = df.iloc[cutoff:].reset_index(drop=True)

        with self._trace_span(
            "value_skew_check",
            enabled=tracing_enabled,
            inputs={"train_rows": len(train_df), "holdout_rows": len(holdout_df)},
        ) as skew_span:
            skew_report = check_value_skew(
                train_df,
                holdout_df,
                target_column=target_col,
                config=self._value_skew_config,
            )
            if skew_span is not None:
                skew_span.set_outputs(
                    {"passed": skew_report.passed, "findings": len(skew_report.findings)}
                )
        dataset_sha = self._compute_dataset_sha256(df)
        run_id = self._build_run_id(dataset_sha)
        run_dir = self._resolve_run_dir(run_id)

        numeric_finite = not any(finding.metric == "inf_count" for finding in skew_report.findings)

        can_fit = False
        if not numeric_finite:
            nan_inf_passed = False
            convergence_passed = False
            max_abs_diff = None
            serving_smoke_passed = False
            onnx_bytes = b""
            y_holdout = (
                pd.to_numeric(holdout_df[target_col], errors="coerce")
                .fillna(-1)
                .to_numpy(dtype=np.int64)
            )
            holdout_probs = np.zeros(len(holdout_df), dtype=np.float64)
        else:
            self.preprocessor.fit(train_df, target_column=target_col)
            X_train, y_train = self.preprocessor.transform(train_df)
            X_holdout, y_holdout = self.preprocessor.transform(holdout_df)
            nan_inf_passed = bool(np.isfinite(X_train).all() and np.isfinite(X_holdout).all())
            can_fit = (
                nan_inf_passed
                and train_df[target_col].nunique() >= 2
                and holdout_df[target_col].nunique() >= 2
            )

            if not can_fit:
                convergence_passed = False
                max_abs_diff = None
                serving_smoke_passed = False
                onnx_bytes = b""
                holdout_probs = np.zeros(len(holdout_df), dtype=np.float64)
            else:
                with self._trace_span(
                    "lightgbm_train_and_onnx_export",
                    enabled=tracing_enabled,
                    inputs={"train_shape": list(X_train.shape), "num_boost_round": num_boost_round},
                ) as train_span:
                    convergence_passed, onnx_bytes, max_abs_diff, serving_smoke_passed = (
                        self._fit_and_export(
                            X_train=X_train,
                            y_train=y_train,
                            X_holdout=X_holdout,
                            y_holdout=y_holdout,
                            num_boost_round=num_boost_round,
                            random_state=random_state,
                        )
                    )
                    if train_span is not None:
                        train_span.set_outputs(
                            {
                                "convergence_passed": convergence_passed,
                                "onnx_max_abs_diff": max_abs_diff,
                                "serving_smoke_passed": serving_smoke_passed,
                            }
                        )
                holdout_probs = self._predict_native(X_holdout)
                nan_inf_passed = nan_inf_passed and bool(np.isfinite(holdout_probs).all())

        current_champion = self.model_registry.get_champion(self.model_name)
        with self._trace_span(
            "validation_gate",
            enabled=tracing_enabled,
            inputs={"has_champion": current_champion is not None},
        ) as gate_span:
            gate_result = evaluate_credit_risk_gate(
                holdout_df=holdout_df,
                y_true=y_holdout,
                y_prob=holdout_probs,
                onnx_max_abs_diff=max_abs_diff,
                convergence_passed=convergence_passed,
                nan_inf_passed=nan_inf_passed,
                value_skew_passed=skew_report.passed,
                serving_smoke_passed=serving_smoke_passed,
                current_champion=current_champion,
                config=self._gate_config,
            )
            if gate_span is not None:
                gate_span.set_outputs(
                    {
                        "passed": gate_result.passed,
                        "roc_auc": gate_result.roc_auc,
                        "reasons": list(gate_result.reasons),
                    }
                )

        if not can_fit or not onnx_bytes or not self.preprocessor.is_fitted:
            return self._build_training_result(
                gate_result=gate_result,
                dataset_sha=dataset_sha,
                rows_used=len(df),
                challenger_registered=False,
                challenger_version=None,
                champion_version=self._version_of(
                    self.model_registry.get_champion(self.model_name)
                ),
                previous_version=self._version_of(
                    self.model_registry.get_previous(self.model_name)
                ),
                promoted=False,
                artifact_dir=None,
            )

        native_path, onnx_path, preproc_path = self._persist_artifacts(run_dir, onnx_bytes)
        security_report = self._scan_artifacts([native_path, onnx_path, preproc_path])
        artifact_security_passed = security_report.passed
        if not artifact_security_passed:
            security_reasons = tuple(
                f"artifact security gate failed: [{f.scanner}:{f.severity}] {f.detail}"
                for f in security_report.findings
            ) or ("artifact security gate failed",)
            gate_result = replace(
                gate_result,
                passed=False,
                reasons=(*gate_result.reasons, *security_reasons),
            )

        report_path = self._persist_validation_report(
            run_dir=run_dir,
            run_id=run_id,
            dataset_sha=dataset_sha,
            rows_used=len(df),
            train_rows=len(train_df),
            holdout_rows=len(holdout_df),
            gate_result=gate_result,
            artifact_security_passed=artifact_security_passed,
        )

        if not artifact_security_passed:
            return self._build_training_result(
                gate_result=gate_result,
                dataset_sha=dataset_sha,
                rows_used=len(df),
                challenger_registered=False,
                challenger_version=None,
                champion_version=self._version_of(
                    self.model_registry.get_champion(self.model_name)
                ),
                previous_version=self._version_of(
                    self.model_registry.get_previous(self.model_name)
                ),
                promoted=False,
                artifact_dir=str(run_dir),
                artifact_security_passed=False,
            )

        ended_at = datetime.now(UTC).isoformat()
        candidate = self._build_registered_model(
            run_id=run_id,
            dataset_sha=dataset_sha,
            df=df,
            train_rows=len(train_df),
            holdout_rows=len(holdout_df),
            test_size=test_size,
            random_state=random_state,
            num_boost_round=num_boost_round,
            native_path=native_path,
            onnx_path=onnx_path,
            preproc_path=preproc_path,
            report_path=report_path,
            started_at=started_at,
            ended_at=ended_at,
            gate_result=gate_result,
            artifact_security_passed=artifact_security_passed,
        )
        registered_challenger = self.model_registry.register_challenger(candidate)

        promoted = False
        champion_version = self._version_of(self.model_registry.get_champion(self.model_name))
        previous_version = self._version_of(self.model_registry.get_previous(self.model_name))
        if gate_result.passed and auto_promote:
            promote_result = self.model_registry.promote_to_champion(
                model_name=self.model_name,
                challenger_version=registered_challenger.version,
                validation_passed=True,
                validation_summary=(
                    f"AUC={gate_result.roc_auc:.3f}, "
                    f"Recall={gate_result.default_recall:.3f}, "
                    f"Brier={gate_result.brier_score:.3f}, "
                    f"min_cohort_recall={gate_result.min_cohort_recall:.3f}, "
                    f"parity={gate_result.parity_passed}"
                ),
            )
            promoted = bool(promote_result.get("ok"))
            champion_version = self._as_int(promote_result.get("champion_version"))
            previous_version = self._as_int(promote_result.get("previous_version"))

        return self._build_training_result(
            gate_result=gate_result,
            dataset_sha=dataset_sha,
            rows_used=len(df),
            challenger_registered=True,
            challenger_version=registered_challenger.version,
            champion_version=champion_version,
            previous_version=previous_version,
            promoted=promoted,
            artifact_dir=str(run_dir),
        )

    def _fit_and_export(
        self,
        *,
        X_train: npt.NDArray[np.float32],
        y_train: npt.NDArray[np.int64],
        X_holdout: npt.NDArray[np.float32],
        y_holdout: npt.NDArray[np.int64],
        num_boost_round: int,
        random_state: int,
    ) -> tuple[bool, bytes, float | None, bool]:
        self._native_model = None
        self._onnx_session = None
        self._native_model = lgb.LGBMClassifier(
            objective="binary",
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=10,
            n_estimators=num_boost_round,
            class_weight="balanced",
            verbosity=-1,
            random_state=random_state,
        )
        evals_result: dict[str, dict[str, list[float]]] = {}
        self._native_model.fit(
            X_train,
            y_train,
            eval_X=cast(Any, (X_train, X_holdout)),
            eval_y=cast(Any, (y_train, y_holdout)),
            eval_names=["train", "holdout"],
            eval_metric="binary_logloss",
            callbacks=[
                lgb.record_evaluation(evals_result),
                lgb.early_stopping(stopping_rounds=20, verbose=False),
            ],
        )

        train_losses = evals_result.get("train", {}).get("binary_logloss", [])
        convergence_passed = bool(
            len(train_losses) >= 2
            and all(np.isfinite(loss) for loss in train_losses)
            and float(train_losses[-1]) < float(train_losses[0])
        )

        onnx_bytes, max_abs_diff = self._export_and_verify_onnx(X_holdout)
        serving_smoke_passed = self._run_serving_smoke_check(onnx_bytes, X_holdout)
        return convergence_passed, onnx_bytes, max_abs_diff, serving_smoke_passed

    def _export_and_verify_onnx(
        self, X_holdout: npt.NDArray[np.float32]
    ) -> tuple[bytes, float | None]:
        if self._native_model is None:
            return b"", None
        try:
            onnx_model = onnxmltools.convert_lightgbm(
                self._native_model,
                initial_types=[("input", FloatTensorType([None, X_holdout.shape[1]]))],
                zipmap=False,
            )
            for output in onnx_model.graph.output:
                dims = output.type.tensor_type.shape.dim
                if dims:
                    dims[0].ClearField("dim_value")
                    dims[0].dim_param = "N"
            onnx_bytes = bytes(onnx_model.SerializeToString())
            sess = ort.InferenceSession(onnx_bytes)
            self._onnx_session = sess
        except Exception:
            return b"", None

        native = self._predict_native(X_holdout)
        onnx = self._predict_onnx(X_holdout)
        max_abs_diff = float(np.max(np.abs(native - onnx)))
        return onnx_bytes, max_abs_diff

    def _run_serving_smoke_check(
        self, onnx_bytes: bytes, X_holdout: npt.NDArray[np.float32]
    ) -> bool:
        if not onnx_bytes or len(X_holdout) == 0:
            return False
        try:
            sample = X_holdout[: min(8, len(X_holdout))].astype(np.float32)
            sess = ort.InferenceSession(onnx_bytes)
            outputs = sess.run(None, {"input": sample})
            probs = self._extract_positive_proba(outputs, len(sample))
            return bool(
                probs.shape == (len(sample),)
                and np.isfinite(probs).all()
                and np.all((probs >= 0.0) & (probs <= 1.0))
            )
        except Exception:
            return False

    def _predict_native(self, X: npt.NDArray[np.float32]) -> npt.NDArray[np.float64]:
        if self._native_model is None:
            return np.zeros(len(X), dtype=np.float64)
        return np.asarray(self._native_model.predict_proba(X), dtype=np.float64)[:, 1]

    def _predict_onnx(self, X: npt.NDArray[np.float32]) -> npt.NDArray[np.float64]:
        if self._onnx_session is None:
            return np.zeros(len(X), dtype=np.float64)
        outputs = self._onnx_session.run(None, {"input": X.astype(np.float32)})
        return self._extract_positive_proba(outputs, len(X))

    @staticmethod
    def _extract_positive_proba(
        outputs: Sequence[Any], expected_rows: int
    ) -> npt.NDArray[np.float64]:
        if len(outputs) >= 2:
            second = outputs[1]
            if isinstance(second, list):
                return np.asarray([float(row.get(1, 0.0)) for row in second], dtype=np.float64)
            arr = np.asarray(second, dtype=np.float64)
            if arr.ndim == 2 and arr.shape[1] >= 2:
                return arr[:, 1]
        for out in outputs:
            arr = np.asarray(out, dtype=np.float64)
            if arr.ndim == 2 and arr.shape[1] >= 2:
                return arr[:, 1]
        return np.zeros(expected_rows, dtype=np.float64)

    def _resolve_run_dir(self, run_id: str) -> Path:
        base_dir = (
            self._artifact_dir
            if self._artifact_dir is not None
            else Path(tempfile.mkdtemp(prefix="fti_pipelines_models_"))
        )
        run_dir = base_dir / self.model_name / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir

    def _persist_artifacts(self, run_dir: Path, onnx_bytes: bytes) -> tuple[str, str, str]:
        native_path = run_dir / "model.txt"
        onnx_path = run_dir / "model.onnx"
        preproc_path = run_dir / "preprocessor.joblib"

        if self._native_model is not None:
            self._native_model.booster_.save_model(str(native_path))
        if onnx_bytes:
            onnx_path.write_bytes(onnx_bytes)
        if self.preprocessor.is_fitted:
            self.preprocessor.save(preproc_path)

        return str(native_path), str(onnx_path), str(preproc_path)

    def _scan_artifacts(self, artifact_paths: Sequence[str | Path]) -> ArtifactSecurityReport:
        if self._artifact_scanner is not None:
            return self._artifact_scanner(artifact_paths)
        return scan_model_artifacts(artifact_paths, config=self._artifact_security_config)

    def _persist_validation_report(
        self,
        *,
        run_dir: Path,
        run_id: str,
        dataset_sha: str,
        rows_used: int,
        train_rows: int,
        holdout_rows: int,
        gate_result: CreditRiskGateResult,
        artifact_security_passed: bool = True,
    ) -> str:
        report_path = run_dir / "validation_report.json"
        payload = {
            "model_name": self.model_name,
            "run_id": run_id,
            "store_type": self.store_type,
            "domain": self.domain,
            "target_column": self._domain_spec.target_column,
            "feature_groups": list(self._domain_spec.feature_groups),
            "tutorial_source": self._domain_spec.feature_spec.tutorial_source,
            "dataset_sha256": dataset_sha,
            "rows_used": rows_used,
            "train_rows": train_rows,
            "holdout_rows": holdout_rows,
            "gate_passed": gate_result.passed,
            "gate_reasons": list(gate_result.reasons),
            "flags": {
                "parity_passed": gate_result.parity_passed,
                "convergence_passed": gate_result.convergence_passed,
                "nan_inf_passed": gate_result.nan_inf_passed,
                "value_skew_passed": gate_result.value_skew_passed,
                "serving_smoke_passed": gate_result.serving_smoke_passed,
                "fairness_passed": gate_result.fairness_passed,
                "champion_comparison_passed": gate_result.champion_comparison_passed,
                "artifact_security_passed": artifact_security_passed,
            },
            "metrics": {
                "roc_auc": gate_result.roc_auc,
                "default_recall": gate_result.default_recall,
                "brier_score": gate_result.brier_score,
                "onnx_max_abs_diff": gate_result.onnx_max_abs_diff,
                "min_cohort_recall": gate_result.min_cohort_recall,
                "max_cohort_recall_gap": gate_result.max_cohort_recall_gap,
            },
            "cohort_slices": [
                {
                    "dimension": s.dimension,
                    "cohort": s.cohort,
                    "sample_count": s.sample_count,
                    "positive_count": s.positive_count,
                    "recall": s.recall,
                    "evaluated": s.evaluated,
                }
                for s in gate_result.cohort_slices
            ],
        }
        report_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8"
        )
        return str(report_path)

    def _build_registered_model(
        self,
        *,
        run_id: str,
        dataset_sha: str,
        df: pd.DataFrame,
        train_rows: int,
        holdout_rows: int,
        test_size: float,
        random_state: int,
        num_boost_round: int,
        native_path: str,
        onnx_path: str,
        preproc_path: str,
        report_path: str,
        started_at: str,
        ended_at: str,
        gate_result: CreditRiskGateResult,
        artifact_security_passed: bool = True,
    ) -> RegisteredModel:
        git_sha = self._resolve_git_sha()
        dvc_lock_hash = self._resolve_dvc_lock_hash(self._dvc_lock_path)
        schema_hash = compute_combined_schema_hash(
            [FEATURE_GROUP_CONTRACTS[group] for group in self._domain_spec.feature_groups]
        )
        gate_flags: dict[str, bool] = {
            "gate_passed": gate_result.passed,
            "parity_passed": gate_result.parity_passed,
            "convergence_passed": gate_result.convergence_passed,
            "nan_inf_passed": gate_result.nan_inf_passed,
            "value_skew_passed": gate_result.value_skew_passed,
            "serving_smoke_passed": gate_result.serving_smoke_passed,
            "fairness_passed": gate_result.fairness_passed,
            "champion_comparison_passed": gate_result.champion_comparison_passed,
            "artifact_security_passed": artifact_security_passed,
        }
        metrics: dict[str, float] = {
            "roc_auc": gate_result.roc_auc,
            "default_recall": gate_result.default_recall,
            "brier_score": gate_result.brier_score,
            "min_cohort_recall": gate_result.min_cohort_recall,
            "max_cohort_recall_gap": gate_result.max_cohort_recall_gap,
            "rows_used": float(len(df)),
        }
        if gate_result.onnx_max_abs_diff is not None:
            metrics["onnx_max_abs_diff"] = float(gate_result.onnx_max_abs_diff)
        for flag_name, flag_val in gate_flags.items():
            metrics[f"flag_{flag_name}"] = 1.0 if flag_val else 0.0
        for slice_metric in gate_result.cohort_slices:
            if slice_metric.evaluated and slice_metric.recall is not None:
                metrics[f"cohort_{slice_metric.dimension}_{slice_metric.cohort}_recall"] = (
                    slice_metric.recall
                )

        params: dict[str, str] = {
            "model_name": self.model_name,
            "store_type": self.store_type,
            "domain": self.domain,
            "target_column": self._domain_spec.target_column,
            "feature_view_name": self._domain_spec.feature_view_name,
            "feature_groups": ",".join(self._domain_spec.feature_groups),
            "test_size": str(test_size),
            "random_state": str(random_state),
            "num_boost_round": str(num_boost_round),
            "rows_used": str(len(df)),
            "train_rows": str(train_rows),
            "holdout_rows": str(holdout_rows),
            "encoded_feature_count": str(len(self.preprocessor.feature_names)),
            "gate_min_roc_auc": str(self._gate_config.min_roc_auc),
            "gate_min_default_recall": str(self._gate_config.min_default_recall),
            "gate_max_brier_score": str(self._gate_config.max_brier_score),
            "gate_max_cohort_recall_gap": str(self._gate_config.max_cohort_recall_gap),
        }
        model_description = (
            f"[{self.store_type.upper()} | {self.domain.upper()}] "
            f"{self._domain_spec.feature_spec.description} "
            f"(Target: `{self._domain_spec.target_column}`, "
            f"Reference: `{self._domain_spec.feature_spec.tutorial_source}`)"
        )
        return RegisteredModel(
            model_name=self.model_name,
            version=0,
            status="challenger",
            run_id=run_id,
            created_at=ended_at,
            feature_view_name=self._domain_spec.feature_view_name,
            feature_view_version=self._feature_view_version,
            feature_schema_hash=schema_hash,
            dataset_sha256=dataset_sha,
            native_model_path=native_path,
            onnx_model_path=onnx_path,
            preprocessor_path=preproc_path,
            git_sha=git_sha,
            dvc_lock_hash=dvc_lock_hash,
            pipeline_version=self._pipeline_version,
            compute_backend=self._compute_backend,
            executor=self._executor,
            timestamp_start=started_at,
            timestamp_end=ended_at,
            colab_gpu_type=self._colab_gpu_type,
            colab_session_name=self._colab_session_name,
            colab_runtime_id=self._colab_runtime_id,
            cloud_provider=self._cloud_provider,
            cloud_trigger_event=self._trigger_event,
            cloud_workflow_run_id=self._workflow_run_id,
            store_type=self.store_type,
            domain=self.domain,
            target_column=self._domain_spec.target_column,
            feature_groups=self._domain_spec.feature_groups,
            gate_passed=gate_result.passed,
            gate_reasons=gate_result.reasons,
            gate_flags=MappingProxyType(gate_flags),
            params=MappingProxyType(params),
            model_description=model_description,
            validation_report_path=report_path,
            native_model_obj=self._native_model,
            metrics=MappingProxyType(metrics),
        )

    def _configure_mlflow_tracing(self) -> bool:
        tracking_uri = getattr(self.model_registry, "tracking_uri", None)
        experiment_name = getattr(self.model_registry, "experiment_name", None)
        if not tracking_uri or not experiment_name or str(tracking_uri).startswith("sqlite:///"):
            return False
        import mlflow

        mlflow.set_tracking_uri(str(tracking_uri))
        mlflow.set_experiment(str(experiment_name))
        return True

    @staticmethod
    @contextlib.contextmanager
    def _trace_span(
        name: str,
        *,
        enabled: bool,
        inputs: dict[str, Any] | None = None,
    ) -> Iterator[Any]:
        if not enabled:
            yield None
            return
        import mlflow

        with mlflow.start_span(name=name) as span:
            if inputs is not None:
                span.set_inputs(inputs)
            yield span

    @staticmethod
    def _compute_dataset_sha256(df: pd.DataFrame) -> str:
        df_copy = df.copy()
        if EVENT_TIMESTAMP_COL in df_copy.columns:
            df_copy[EVENT_TIMESTAMP_COL] = pd.to_datetime(
                df_copy[EVENT_TIMESTAMP_COL], utc=True
            ).dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        payload = json.dumps(
            df_copy.to_dict(orient="records"),
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def _build_training_result(
        self,
        *,
        gate_result: CreditRiskGateResult,
        dataset_sha: str,
        rows_used: int,
        challenger_registered: bool,
        challenger_version: int | None,
        champion_version: int | None,
        previous_version: int | None,
        promoted: bool,
        artifact_dir: str | None,
        artifact_security_passed: bool = True,
    ) -> TrainingResult:
        return TrainingResult(
            model_name=self.model_name,
            gate_passed=gate_result.passed,
            holdout_auc=gate_result.roc_auc,
            holdout_recall=gate_result.default_recall,
            brier_score=gate_result.brier_score,
            onnx_max_abs_diff=gate_result.onnx_max_abs_diff,
            parity_pass=gate_result.parity_passed,
            champion_version=champion_version,
            previous_version=previous_version,
            challenger_registered=challenger_registered,
            challenger_version=challenger_version,
            dataset_sha256=dataset_sha,
            promoted=promoted,
            rows_used=rows_used,
            convergence_passed=gate_result.convergence_passed,
            nan_inf_passed=gate_result.nan_inf_passed,
            value_skew_passed=gate_result.value_skew_passed,
            fairness_passed=gate_result.fairness_passed,
            serving_smoke_passed=gate_result.serving_smoke_passed,
            champion_comparison_passed=gate_result.champion_comparison_passed,
            artifact_security_passed=artifact_security_passed,
            gate_reasons=gate_result.reasons,
            artifact_dir=artifact_dir,
            registry_backend=self._registry_backend_name(),
            store_type=self.store_type,
            domain=self.domain,
            cloud_provider=self._cloud_provider,
            trigger_event=self._trigger_event,
            workflow_run_id=self._workflow_run_id,
            colab_gpu_type=self._colab_gpu_type,
            colab_session_name=self._colab_session_name,
            colab_runtime_id=self._colab_runtime_id,
        )

    @staticmethod
    def _ensure_domain_target(
        df: pd.DataFrame, *, target_col: str, random_state: int
    ) -> pd.DataFrame:
        """Return DataFrame with `target_col`, deriving deterministic labels if absent."""
        if target_col in df.columns:
            return df
        result = df.copy()
        rng = np.random.default_rng(random_state)
        if target_col == "fraud_label":
            amt = result.get("tx_amount_mavg_7d", pd.Series(0.0, index=result.index)).to_numpy(
                dtype=np.float64
            )
            cnt = result.get("tx_count_24h", pd.Series(0.0, index=result.index)).to_numpy(
                dtype=np.float64
            )
            loc = result.get("loc_delta_mavg_7d", pd.Series(0.0, index=result.index)).to_numpy(
                dtype=np.float64
            )
            score = (
                (amt - np.nanmean(amt)) / (np.nanstd(amt) + 1e-6) * 0.9
                + (cnt - np.nanmean(cnt)) / (np.nanstd(cnt) + 1e-6) * 0.8
                + (loc - np.nanmean(loc)) / (np.nanstd(loc) + 1e-6) * 0.8
            )
            probs = 1.0 / (1.0 + np.exp(-score))
            result[target_col] = (rng.random(len(result)) < probs).astype(np.int64)
        elif target_col == "churn_label":
            tenure = result.get("tenure_months", pd.Series(0.0, index=result.index)).to_numpy(
                dtype=np.float64
            )
            cards = result.get("num_active_cards", pd.Series(0.0, index=result.index)).to_numpy(
                dtype=np.float64
            )
            tx7 = result.get("tx_count_7d", pd.Series(0.0, index=result.index)).to_numpy(
                dtype=np.float64
            )
            score = (
                -(tenure - np.nanmean(tenure)) / (np.nanstd(tenure) + 1e-6) * 0.9
                - (cards - np.nanmean(cards)) / (np.nanstd(cards) + 1e-6) * 0.7
                - (tx7 - np.nanmean(tx7)) / (np.nanstd(tx7) + 1e-6) * 0.8
            )
            probs = 1.0 / (1.0 + np.exp(-score))
            result[target_col] = (rng.random(len(result)) < probs).astype(np.int64)
        return result

    @staticmethod
    def _build_run_id(dataset_sha: str) -> str:
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        return f"{stamp}-{dataset_sha[:8]}-{uuid4().hex[:6]}"

    @staticmethod
    def _resolve_git_sha() -> str:
        env_sha = os.environ.get("GIT_SHA")
        if env_sha:
            return env_sha.strip()
        git_bin = shutil.which("git")
        if git_bin is None:
            return "unknown"
        try:
            return (
                subprocess.check_output(  # noqa: S603
                    [git_bin, "rev-parse", "HEAD"],
                    stderr=subprocess.DEVNULL,
                )
                .decode("utf-8")
                .strip()
            )
        except (OSError, subprocess.SubprocessError):
            return "unknown"

    @staticmethod
    def _resolve_dvc_lock_hash(dvc_lock_path: Path) -> str:
        if dvc_lock_path.exists():
            return hashlib.sha256(dvc_lock_path.read_bytes()).hexdigest()
        return os.environ.get("DVC_LOCK_HASH", "untracked")

    def _empty_result(self) -> TrainingResult:
        return TrainingResult(
            model_name=self.model_name,
            gate_passed=False,
            holdout_auc=0.0,
            holdout_recall=0.0,
            brier_score=1.0,
            onnx_max_abs_diff=None,
            parity_pass=None,
            champion_version=None,
            previous_version=None,
            challenger_registered=False,
            dataset_sha256="",
            promoted=False,
            registry_backend=self._registry_backend_name(),
            store_type=self.store_type,
            domain=self.domain,
            cloud_provider=self._cloud_provider,
            trigger_event=self._trigger_event,
            workflow_run_id=self._workflow_run_id,
            colab_gpu_type=self._colab_gpu_type,
            colab_session_name=self._colab_session_name,
            colab_runtime_id=self._colab_runtime_id,
        )

    def _registry_backend_name(self) -> str:
        return str(getattr(self.model_registry, "backend_name", "in_memory"))

    @staticmethod
    def _as_int(value: Any) -> int | None:
        return int(value) if isinstance(value, int) else None

    @staticmethod
    def _version_of(model: RegisteredModel | None) -> int | None:
        return model.version if model is not None else None


def run_training(
    *,
    repo_path: str | Path,
    data_dir: str | Path | None = None,
    artifact_dir: str | Path = "artifacts/models",
    model_name: str | None = None,
    store_type: FeatureStoreType | None = None,
    domain: FeatureDomain | None = None,
    config_path: str | Path | None = None,
    test_size: float | None = None,
    num_boost_round: int | None = None,
    seed: int | None = None,
    gate_config: CreditRiskGateConfig | None = None,
    value_skew_config: ValueSkewConfig | None = None,
    artifact_security_config: ArtifactSecurityConfig | None = None,
    artifact_scanner: Callable[[Sequence[str | Path]], ArtifactSecurityReport] | None = None,
    compute_backend: str = "cpu",
    executor: str = "local_python",
    mlflow_tracking_uri: str | None = None,
    mlflow_experiment: str = "fti_pipelines",
    mlflow_environment: str = "local",
    colab_gpu_type: str | None = None,
    colab_session_name: str | None = None,
    colab_runtime_id: str | None = None,
    cloud_metadata: Mapping[str, str] | None = None,
    feature_store: FeatureStore | None = None,
    model_registry: ModelRegistry | None = None,
) -> TrainingResult:
    """Run Training Pipeline against the configured FeatureStore and ModelRegistry.

    The Feast FeatureStore and MLflow/in-memory ModelRegistry are constructed by
    default. Orchestration and tests may inject either collaborator instead.
    """
    loaded_cfg = load_training_config(config_path) if config_path is not None else None
    resolved_store_type: FeatureStoreType = (
        store_type
        if store_type is not None
        else (loaded_cfg.store_type if loaded_cfg is not None else "batch")
    )
    resolved_domain: FeatureDomain = (
        domain
        if domain is not None
        else (loaded_cfg.domain if loaded_cfg is not None else "credit")
    )
    cfg_matches_target = (
        loaded_cfg is not None
        and loaded_cfg.store_type == resolved_store_type
        and loaded_cfg.domain == resolved_domain
    )
    resolved_model_name = (
        model_name
        if model_name is not None
        else (loaded_cfg.model_name if cfg_matches_target and loaded_cfg is not None else None)
    )
    resolved_fv_version = loaded_cfg.feature_view_version if loaded_cfg is not None else "v1"
    resolved_test_size = (
        test_size
        if test_size is not None
        else (loaded_cfg.test_size if loaded_cfg is not None else 0.25)
    )
    resolved_num_boost_round = (
        num_boost_round
        if num_boost_round is not None
        else (loaded_cfg.num_boost_round if loaded_cfg is not None else 100)
    )
    resolved_seed = (
        seed if seed is not None else (loaded_cfg.random_state if loaded_cfg is not None else 42)
    )
    resolved_gate_cfg = (
        gate_config
        if gate_config is not None
        else (loaded_cfg.gate_config if loaded_cfg is not None else None)
    )
    resolved_skew_cfg = (
        value_skew_config
        if value_skew_config is not None
        else (loaded_cfg.value_skew_config if loaded_cfg is not None else None)
    )

    store = feature_store
    if store is None:
        from fti_pipelines.shared.adapters.feast_store import FeastFeatureStore

        store = FeastFeatureStore(
            repo_path=repo_path,
            data_dir=data_dir,
            apply_on_init=False,
            read_only=True,
        )

    registry = model_registry
    if registry is None:
        resolved_uri = (mlflow_tracking_uri or "").strip()
        if resolved_uri:
            from fti_pipelines.shared.adapters.mlflow_registry import MlflowModelRegistry

            registry = MlflowModelRegistry(
                tracking_uri=resolved_uri,
                experiment_name=mlflow_experiment,
                environment=mlflow_environment,
                registry_uri=os.environ.get("MLFLOW_REGISTRY_URI") or None,
                artifact_cache_dir=os.environ.get("MLFLOW_ARTIFACT_CACHE_DIR") or None,
            )
        else:
            from fti_pipelines.shared.adapters.in_memory_model_registry import (
                InMemoryModelRegistry,
            )

            registry = InMemoryModelRegistry()

    pipeline = TrainingPipeline(
        feature_store=store,
        model_registry=registry,
        model_name=resolved_model_name,
        store_type=resolved_store_type,
        domain=resolved_domain,
        feature_view_version=resolved_fv_version,
        artifact_dir=artifact_dir,
        gate_config=resolved_gate_cfg,
        value_skew_config=resolved_skew_cfg,
        artifact_security_config=artifact_security_config,
        artifact_scanner=artifact_scanner,
        compute_backend=compute_backend,
        executor=executor,
        colab_gpu_type=colab_gpu_type,
        colab_session_name=colab_session_name,
        colab_runtime_id=colab_runtime_id,
        cloud_metadata=cloud_metadata,
    )
    return pipeline.train(
        test_size=resolved_test_size,
        random_state=resolved_seed,
        num_boost_round=resolved_num_boost_round,
    )


def _default_repo_path() -> str:
    env_repo = os.environ.get("FEAST_REPO_PATH")
    if env_repo:
        return env_repo
    return "feature_repo"


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Financial FTI Training Pipeline (LightGBM -> ONNX)."
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Optional YAML training config path (e.g. configs/credit_risk.yaml).",
    )
    parser.add_argument(
        "--repo-path",
        default=_default_repo_path(),
        help="Path to the Feast repository directory.",
    )
    parser.add_argument(
        "--data-dir",
        default=os.environ.get("FEAST_DATA_DIR"),
        help="Optional directory for Offline Parquet files and Feast registry.",
    )
    parser.add_argument(
        "--artifact-dir",
        default=os.environ.get("MODEL_ARTIFACT_DIR", "artifacts/models"),
        help="Directory for persisted native, ONNX, and preprocessor artifacts.",
    )
    parser.add_argument(
        "--store-type",
        default=None,
        choices=["batch", "real_time"],
        help="Feature store mode aligned with shared DomainSpec.",
    )
    parser.add_argument(
        "--domain",
        default=None,
        choices=["credit", "fraud", "churn"],
        help="Financial domain to train.",
    )
    parser.add_argument("--model", default=None)
    parser.add_argument("--test-size", type=float, default=None)
    parser.add_argument("--num-boost-round", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--compute-backend", default="cpu")
    parser.add_argument(
        "--executor",
        default=os.environ.get("TRAINING_EXECUTOR", "local_python"),
    )
    parser.add_argument(
        "--mlflow-tracking-uri",
        default=os.environ.get("MLFLOW_TRACKING_URI"),
        help="Optional MLflow tracking URI; falls back to InMemoryModelRegistry when unset.",
    )
    parser.add_argument(
        "--mlflow-experiment",
        default=os.environ.get("MLFLOW_EXPERIMENT_NAME", "fti_pipelines"),
    )
    parser.add_argument(
        "--mlflow-environment",
        default=os.environ.get("MLFLOW_ENVIRONMENT", "local"),
    )
    parser.add_argument(
        "--require-promotion",
        action="store_true",
        help="Exit with code 1 if the model validation gate blocks promotion.",
    )
    parser.add_argument(
        "--colab-gpu-type",
        default=None,
        help="Google Colab GPU type for headless cloud training (e.g. T4).",
    )
    parser.add_argument(
        "--colab-session-name",
        default=None,
        help="Google Colab runtime session name for headless cloud training.",
    )
    parser.add_argument(
        "--colab-runtime-id",
        default=None,
        help="Google Colab runtime id for headless cloud training.",
    )
    parser.add_argument(
        "--cloud-metadata-json",
        default=None,
        help="JSON cloud execution metadata for the training run.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for containerized and local Training Pipeline runs."""
    args = _build_arg_parser().parse_args(argv)
    resolved_store_type = (
        cast(FeatureStoreType, args.store_type)
        if args.store_type is not None
        else (
            None
            if args.config is not None
            else cast(FeatureStoreType, os.environ.get("FEATURE_STORE_TYPE", "batch"))
        )
    )
    resolved_domain = (
        cast(FeatureDomain, args.domain)
        if args.domain is not None
        else (
            None
            if args.config is not None
            else cast(FeatureDomain, os.environ.get("FEATURE_DOMAIN", "credit"))
        )
    )
    cloud_metadata: Mapping[str, str] | None = None
    if args.cloud_metadata_json:
        parsed_cloud = json.loads(args.cloud_metadata_json)
        if not isinstance(parsed_cloud, Mapping):
            raise ValueError("--cloud-metadata-json must decode to a JSON object.")
        cloud_metadata = {str(k): str(v) for k, v in parsed_cloud.items()}
    result = run_training(
        repo_path=args.repo_path,
        data_dir=args.data_dir,
        artifact_dir=args.artifact_dir,
        model_name=args.model,
        store_type=resolved_store_type,
        domain=resolved_domain,
        config_path=args.config,
        test_size=args.test_size,
        num_boost_round=args.num_boost_round,
        seed=args.seed,
        compute_backend=args.compute_backend,
        executor=args.executor,
        mlflow_tracking_uri=args.mlflow_tracking_uri,
        mlflow_experiment=args.mlflow_experiment,
        mlflow_environment=args.mlflow_environment,
        colab_gpu_type=args.colab_gpu_type,
        colab_session_name=args.colab_session_name,
        colab_runtime_id=args.colab_runtime_id,
        cloud_metadata=cloud_metadata,
    )
    print(json.dumps(result.to_dict(), sort_keys=True))
    if args.require_promotion and not result.promoted:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
