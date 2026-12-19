"""Thread-safe ONNX ModelLoader consuming the Shared ModelRegistry port."""

from __future__ import annotations

import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import onnxruntime as ort
import pandas as pd

from fti_pipelines.inference.domains import (
    InferenceDomainSpec,
    list_inference_domain_specs,
)
from fti_pipelines.shared.core.preprocessor import TabularPreprocessor
from fti_pipelines.shared.ports.model_registry import (
    ModelRegistry,
    ResolutionMode,
    resolve_model_artifact,
    validate_model_name,
)

_PROBABILITY_BOUNDS_TOLERANCE = 1e-5


def extract_positive_probabilities(
    outputs: Sequence[Any], expected_rows: int
) -> npt.NDArray[np.float64]:
    """Extract validated binary positive-class probabilities from ONNX Runtime outputs."""
    if len(outputs) < 2:
        raise RuntimeError(f"Expected at least 2 ONNX outputs, got {len(outputs)}.")

    raw_probs = outputs[1]
    if isinstance(raw_probs, list) and raw_probs and isinstance(raw_probs[0], Mapping):
        probs = np.array([float(row[1]) for row in raw_probs], dtype=np.float64)
    else:
        prob_matrix = np.asarray(raw_probs, dtype=np.float64)
        if prob_matrix.ndim != 2 or prob_matrix.shape[1] < 2:
            raise RuntimeError(
                f"Unexpected ONNX probability tensor shape {prob_matrix.shape}; expected (N, 2)."
            )
        probs = prob_matrix[:, 1]

    if probs.shape != (expected_rows,):
        raise RuntimeError(
            f"ONNX output length mismatch: expected {expected_rows}, got {probs.shape[0]}."
        )
    if not np.isfinite(probs).all():
        raise ValueError("ONNX model produced non-finite probabilities (NaN or Inf).")
    if not np.all(
        (probs >= -_PROBABILITY_BOUNDS_TOLERANCE) & (probs <= 1.0 + _PROBABILITY_BOUNDS_TOLERANCE)
    ):
        raise ValueError(
            "ONNX model produced probabilities outside [0.0, 1.0]: "
            f"min={float(probs.min())}, max={float(probs.max())}."
        )
    return np.clip(probs, 0.0, 1.0).astype(np.float64)


@dataclass(frozen=True)
class LoadedModelBundle:
    """In-memory ONNX Runtime session, shared `TabularPreprocessor`, and lineage metadata."""

    model_name: str
    version: int
    status: str
    run_id: str
    feature_view_name: str
    feature_view_version: str
    feature_schema_hash: str
    registry_backend: str
    loaded_at: str
    preprocessor: TabularPreprocessor
    session: ort.InferenceSession
    input_name: str
    metrics: dict[str, float]

    def metadata_dict(self) -> dict[str, object]:
        """Return JSON-serializable model lineage and serving metadata."""
        return {
            "model_name": self.model_name,
            "model_version": self.version,
            "status": self.status,
            "run_id": self.run_id,
            "feature_view_name": self.feature_view_name,
            "feature_view_version": self.feature_view_version,
            "feature_schema_hash": self.feature_schema_hash,
            "registry_backend": self.registry_backend,
            "loaded_at": self.loaded_at,
            "input_columns": list(self.preprocessor.input_columns),
            "metrics": dict(self.metrics),
        }


def list_known_domain_models() -> dict[str, InferenceDomainSpec]:
    """Return mapping of registered `model_name -> InferenceDomainSpec` across all 4 domains."""
    return {spec.model_name: spec for spec in list_inference_domain_specs()}


class ModelLoader:
    """Thread-safe cache that loads and hot-reloads ONNX models from `ModelRegistry`."""

    def __init__(
        self,
        model_registry: ModelRegistry,
        *,
        resolution_mode: ResolutionMode = "latest",
    ) -> None:
        self._registry = model_registry
        self._resolution_mode = resolution_mode
        self._cache: dict[str, LoadedModelBundle] = {}
        self._lock = threading.RLock()

    @property
    def resolution_mode(self) -> ResolutionMode:
        """Return the configured `ResolutionMode` strategy."""
        return self._resolution_mode

    @property
    def registry_backend(self) -> str:
        """Return the backend identifier reported by the underlying registry."""
        return str(getattr(self._registry, "backend_name", "unknown"))

    def get_model(
        self,
        model_name: str,
        *,
        force_reload: bool = False,
    ) -> LoadedModelBundle:
        """Return a cached ONNX `LoadedModelBundle`, loading from `ModelRegistry` if needed."""
        safe_name = validate_model_name(model_name)
        with self._lock:
            if not force_reload and safe_name in self._cache:
                return self._cache[safe_name]

            artifact = resolve_model_artifact(
                self._registry,
                safe_name,
                resolution_mode=self._resolution_mode,
            )
            if artifact is None:
                raise LookupError(
                    f"Model {safe_name!r} not found in registry "
                    f"(resolution_mode={self._resolution_mode!r})."
                )

            onnx_path = Path(artifact.onnx_model_path)
            if not onnx_path.is_file():
                raise FileNotFoundError(
                    f"ONNX artifact not found for {safe_name!r}: {onnx_path}"
                )
            preprocessor_path = Path(artifact.preprocessor_path)
            if not preprocessor_path.is_file():
                raise FileNotFoundError(
                    f"Preprocessor artifact not found for {safe_name!r}: {preprocessor_path}"
                )

            preprocessor = TabularPreprocessor.load(preprocessor_path)
            session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            input_name = str(session.get_inputs()[0].name)
            bundle = LoadedModelBundle(
                model_name=artifact.model_name,
                version=int(artifact.version),
                status=artifact.status,
                run_id=artifact.run_id,
                feature_view_name=artifact.feature_view_name,
                feature_view_version=artifact.feature_view_version,
                feature_schema_hash=artifact.feature_schema_hash,
                registry_backend=self.registry_backend,
                loaded_at=datetime.now(UTC).isoformat(),
                preprocessor=preprocessor,
                session=session,
                input_name=input_name,
                metrics={k: float(v) for k, v in artifact.metrics.items()},
            )
            self._cache[safe_name] = bundle
            return bundle

    def reload(self, model_name: str | None = None) -> dict[str, LoadedModelBundle]:
        """Reload one model or all known domain models from `ModelRegistry`."""
        with self._lock:
            targets = [model_name] if model_name is not None else list(list_known_domain_models())
            reloaded: dict[str, LoadedModelBundle] = {}
            for name in targets:
                try:
                    reloaded[name] = self.get_model(name, force_reload=True)
                except LookupError:
                    if model_name is not None:
                        raise
            return reloaded

    def list_loaded(self) -> dict[str, LoadedModelBundle]:
        """Return a snapshot of currently cached model bundles."""
        with self._lock:
            return dict(self._cache)

    def predict_probabilities(
        self,
        bundle: LoadedModelBundle,
        features_df: pd.DataFrame,
    ) -> npt.NDArray[np.float64]:
        """Transform unencoded features via `TabularPreprocessor` and run ONNX Runtime."""
        matrix = bundle.preprocessor.transform_features(features_df)
        raw_outputs = bundle.session.run(
            None,
            {bundle.input_name: matrix.astype(np.float32, copy=False)},
        )
        return extract_positive_probabilities(raw_outputs, expected_rows=len(features_df))
