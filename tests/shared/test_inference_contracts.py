"""Tests for shared AI System Class profiles and PredictionLog contracts."""

from __future__ import annotations

import math
import subprocess
import sys
from datetime import UTC, datetime
from types import MappingProxyType

import pytest

from fti_pipelines.shared.core.inference import (
    AI_SYSTEM_CLASS_PROFILES,
    VALID_AI_SYSTEM_CLASSES,
    AISystemClass,
    InferenceContractError,
    PredictionLog,
    get_ai_system_class_profile,
    validate_ai_system_class,
)


@pytest.mark.parametrize(
    ("system_class", "expected_tier"),
    [
        ("real-time", "online"),
        ("agentic", "online"),
        ("batch", "offline"),
        ("stream", "online"),
    ],
)
def test_ai_system_class_profiles_and_validation(
    system_class: AISystemClass,
    expected_tier: str,
) -> None:
    assert frozenset({"real-time", "agentic", "batch", "stream"}) == VALID_AI_SYSTEM_CLASSES
    assert validate_ai_system_class(system_class) == system_class
    profile = get_ai_system_class_profile(system_class)
    assert profile == AI_SYSTEM_CLASS_PROFILES[system_class]
    assert profile.ai_system_class == system_class
    assert profile.feature_store_tier == expected_tier
    assert profile.execution_pattern


@pytest.mark.parametrize("invalid_class", ["unknown", "", "  ", "realtime", "BATCH"])
def test_invalid_ai_system_class_raises_inference_contract_error(invalid_class: str) -> None:
    with pytest.raises(InferenceContractError):
        validate_ai_system_class(invalid_class)
    with pytest.raises(InferenceContractError):
        get_ai_system_class_profile(invalid_class)


def test_prediction_log_valid_construction_immutability_and_serialization() -> None:
    ts = datetime(2026, 5, 1, 12, 30, tzinfo=UTC)
    source_meta = {"request_id": "req-42", "latency_ms": 4.2}
    log = PredictionLog(
        entity_key="cust-001",
        prediction=1,
        model_name="fraud_online",
        model_version=3,
        ai_system_class="real-time",
        feature_group="card_window_aggs",
        timestamp=ts,
        feature_view_version="v2",
        run_id="run-abc",
        probability=0.87,
        risk_band="high",
        metadata=source_meta,
    )

    source_meta["request_id"] = "mutated"
    assert isinstance(log.metadata, MappingProxyType)
    assert log.metadata["request_id"] == "req-42"

    serialized = log.to_dict()
    assert serialized == {
        "entity_key": "cust-001",
        "prediction": 1,
        "model_name": "fraud_online",
        "model_version": 3,
        "ai_system_class": "real-time",
        "feature_group": "card_window_aggs",
        "timestamp": ts.isoformat(),
        "feature_view_version": "v2",
        "run_id": "run-abc",
        "probability": 0.87,
        "risk_band": "high",
        "metadata": {"request_id": "req-42", "latency_ms": 4.2},
    }


def test_prediction_log_accepts_minimal_required_fields() -> None:
    ts = datetime(2026, 5, 1, 12, 30, tzinfo=UTC)
    log = PredictionLog(
        entity_key="app-123",
        prediction=0.14,
        model_name="credit_risk_batch",
        model_version=1,
        ai_system_class="batch",
        feature_group="credit_applications",
        timestamp=ts,
    )
    assert log.feature_view_version is None
    assert log.run_id is None
    assert log.probability is None
    assert log.risk_band is None
    assert dict(log.metadata) == {}


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"entity_key": ""}, "entity_key"),
        ({"entity_key": "   "}, "entity_key"),
        ({"model_name": ""}, "model_name"),
        ({"model_name": "  "}, "model_name"),
        ({"feature_group": ""}, "feature_group"),
        ({"feature_group": "\t"}, "feature_group"),
        ({"model_version": 0}, "model_version"),
        ({"model_version": -1}, "model_version"),
        ({"model_version": True}, "model_version"),
        ({"model_version": 1.5}, "model_version"),
        ({"prediction": math.nan}, "prediction"),
        ({"prediction": math.inf}, "prediction"),
        ({"prediction": -math.inf}, "prediction"),
        ({"prediction": "  "}, "prediction"),
        ({"ai_system_class": "invalid"}, "ai_system_class"),
        ({"timestamp": datetime(2026, 5, 1, 12, 30)}, "timestamp"),
        ({"feature_view_version": ""}, "feature_view_version"),
        ({"run_id": "   "}, "run_id"),
        ({"probability": -0.01}, "probability"),
        ({"probability": 1.01}, "probability"),
        ({"probability": math.nan}, "probability"),
        ({"probability": math.inf}, "probability"),
        ({"risk_band": ""}, "risk_band"),
        ({"risk_band": "   "}, "risk_band"),
    ],
)
def test_prediction_log_rejects_invalid_audit_fields(
    overrides: dict[str, object],
    match: str,
) -> None:
    valid_kwargs: dict[str, object] = {
        "entity_key": "cust-001",
        "prediction": 1,
        "model_name": "fraud_online",
        "model_version": 1,
        "ai_system_class": "real-time",
        "feature_group": "card_window_aggs",
        "timestamp": datetime(2026, 5, 1, 12, 30, tzinfo=UTC),
    }
    valid_kwargs.update(overrides)
    with pytest.raises(InferenceContractError, match=match):
        PredictionLog(**valid_kwargs)  # type: ignore[arg-type]


def test_inference_contracts_module_does_not_import_heavy_ml_deps() -> None:
    code = (
        "import sys; "
        "import fti_pipelines.shared.core.inference; "
        "assert 'mlflow' not in sys.modules; "
        "assert 'sklearn' not in sys.modules"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
