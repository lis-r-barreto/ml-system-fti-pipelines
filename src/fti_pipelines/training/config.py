"""Domain training configuration loader (YAML -> typed dataclasses)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from fti_pipelines.shared.core.contracts import FeatureGroupName
from fti_pipelines.shared.domains import FeatureDomain, FeatureStoreType
from fti_pipelines.shared.ports.model_registry import validate_model_name
from fti_pipelines.training.domains import resolve_training_domain_spec
from fti_pipelines.training.gates import CreditRiskGateConfig, ValueSkewConfig

_TOP_LEVEL_KEYS = frozenset(
    {
        "model_name",
        "store_type",
        "domain",
        "feature_view_name",
        "feature_view_version",
        "feature_groups",
        "training",
        "validation_gate",
        "value_skew",
        "inference",
    }
)
_TRAINING_KEYS = frozenset({"test_size", "random_state", "num_boost_round"})
_GATE_KEYS = frozenset(
    {
        "min_roc_auc",
        "min_default_recall",
        "max_brier_score",
        "max_onnx_diff",
        "decision_threshold",
        "min_slice_samples",
        "min_cohort_recall",
        "max_cohort_recall_gap",
        "tie_tolerance",
    }
)
_SKEW_KEYS = frozenset(
    {"max_null_rate", "max_numeric_z_shift", "max_categorical_tvd", "min_rows_per_split"}
)


@dataclass(frozen=True)
class TrainingConfig:
    """Typed domain training configuration loaded from YAML."""

    model_name: str
    store_type: FeatureStoreType
    domain: FeatureDomain
    feature_view_name: str
    feature_view_version: str
    feature_groups: tuple[FeatureGroupName, ...]
    test_size: float
    random_state: int
    num_boost_round: int
    gate_config: CreditRiskGateConfig
    value_skew_config: ValueSkewConfig


def _require_mapping(
    value: object, *, label: str, allowed_keys: frozenset[str] | None = None
) -> Mapping[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"Expected {label} to be a YAML mapping.")
    if allowed_keys is not None:
        unknown = sorted(set(value.keys()) - allowed_keys)
        if unknown:
            raise ValueError(f"Unknown keys in {label}: {unknown}.")
    return value


def _build_gate_config(raw_gate: Mapping[str, Any]) -> CreditRiskGateConfig:
    defaults = CreditRiskGateConfig()
    return CreditRiskGateConfig(
        min_roc_auc=float(raw_gate.get("min_roc_auc", defaults.min_roc_auc)),
        min_default_recall=float(
            raw_gate.get("min_default_recall", defaults.min_default_recall)
        ),
        max_brier_score=float(raw_gate.get("max_brier_score", defaults.max_brier_score)),
        max_onnx_diff=float(raw_gate.get("max_onnx_diff", defaults.max_onnx_diff)),
        decision_threshold=float(
            raw_gate.get("decision_threshold", defaults.decision_threshold)
        ),
        min_slice_samples=int(raw_gate.get("min_slice_samples", defaults.min_slice_samples)),
        min_cohort_recall=float(raw_gate.get("min_cohort_recall", defaults.min_cohort_recall)),
        max_cohort_recall_gap=float(
            raw_gate.get("max_cohort_recall_gap", defaults.max_cohort_recall_gap)
        ),
        tie_tolerance=float(raw_gate.get("tie_tolerance", defaults.tie_tolerance)),
    )


def _build_value_skew_config(raw_skew: Mapping[str, Any]) -> ValueSkewConfig:
    defaults = ValueSkewConfig()
    return ValueSkewConfig(
        max_null_rate=float(raw_skew.get("max_null_rate", defaults.max_null_rate)),
        max_numeric_z_shift=float(
            raw_skew.get("max_numeric_z_shift", defaults.max_numeric_z_shift)
        ),
        max_categorical_tvd=float(
            raw_skew.get("max_categorical_tvd", defaults.max_categorical_tvd)
        ),
        min_rows_per_split=int(raw_skew.get("min_rows_per_split", defaults.min_rows_per_split)),
    )


def load_training_config(path: str | Path) -> TrainingConfig:
    """Load and validate a domain YAML training configuration file."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Training config file not found: {cfg_path}")

    loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(loaded, Mapping):
        raise ValueError(f"Training config at '{cfg_path}' must be a YAML mapping.")
    _require_mapping(loaded, label="training config", allowed_keys=_TOP_LEVEL_KEYS)

    raw_store_type = str(loaded.get("store_type", "batch"))
    raw_domain = str(loaded.get("domain", "credit"))
    spec = resolve_training_domain_spec(raw_store_type, raw_domain)

    model_name = validate_model_name(str(loaded.get("model_name") or spec.model_name).strip())
    feature_view_name = str(loaded.get("feature_view_name") or spec.feature_view_name).strip()
    if feature_view_name != spec.feature_view_name:
        raise ValueError(
            f"feature_view_name {feature_view_name!r} does not match registered domain "
            f"feature view {spec.feature_view_name!r} for {spec.store_type}/{spec.domain}."
        )
    feature_view_version = str(loaded.get("feature_view_version") or "v1").strip()
    if not feature_view_version:
        raise ValueError("feature_view_version cannot be empty.")

    raw_groups = loaded.get("feature_groups")
    if raw_groups is None:
        feature_groups = spec.feature_groups
    else:
        if not isinstance(raw_groups, list):
            raise ValueError("feature_groups must be a list of feature group names.")
        parsed_groups = tuple(str(item) for item in raw_groups)
        if parsed_groups != spec.feature_groups:
            raise ValueError(
                f"feature_groups {parsed_groups!r} do not match registered domain "
                f"groups {spec.feature_groups!r} for {spec.store_type}/{spec.domain}."
            )
        feature_groups = spec.feature_groups

    training_section = _require_mapping(
        loaded.get("training"), label="training", allowed_keys=_TRAINING_KEYS
    )
    test_size = float(training_section.get("test_size", 0.25))
    if not (0.0 < test_size < 1.0):
        raise ValueError(f"test_size must be in (0, 1), got {test_size}.")
    random_state = int(training_section.get("random_state", 42))
    num_boost_round = int(training_section.get("num_boost_round", 100))
    if num_boost_round <= 0:
        raise ValueError(f"num_boost_round must be positive, got {num_boost_round}.")

    gate_section = _require_mapping(
        loaded.get("validation_gate"), label="validation_gate", allowed_keys=_GATE_KEYS
    )
    skew_section = _require_mapping(
        loaded.get("value_skew"), label="value_skew", allowed_keys=_SKEW_KEYS
    )

    return TrainingConfig(
        model_name=model_name,
        store_type=spec.store_type,
        domain=spec.domain,
        feature_view_name=feature_view_name,
        feature_view_version=feature_view_version,
        feature_groups=feature_groups,
        test_size=test_size,
        random_state=random_state,
        num_boost_round=num_boost_round,
        gate_config=_build_gate_config(gate_section),
        value_skew_config=_build_value_skew_config(skew_section),
    )
