"""Tests for ML model artifact security scanning (ModelScan + Fickling + TrainingPipeline)."""

from __future__ import annotations

import json
import os
import pickle
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fti_pipelines.shared.adapters.in_memory import InMemoryFeatureStore
from fti_pipelines.shared.adapters.in_memory_model_registry import InMemoryModelRegistry
from fti_pipelines.shared.core.contracts import (
    CARD_WINDOW_AGGS_CONTRACT,
    CREDIT_APPLICATIONS_CONTRACT,
    CUSTOMER_PROFILES_CONTRACT,
)
from fti_pipelines.shared.core.preprocessor import TabularPreprocessor
from fti_pipelines.training.artifact_security import (
    ArtifactSecurityConfig,
    ArtifactSecurityFinding,
    ArtifactSecurityReport,
    scan_model_artifacts,
)
from fti_pipelines.training.artifact_security import main as artifact_security_main
from fti_pipelines.training.pipeline import TrainingPipeline


class _MaliciousPayload:
    """Test-only class producing a dangerous pickle payload without executing on dump."""

    def __reduce__(self) -> tuple[object, tuple[str]]:
        return (os.system, ("echo benign-security-test",))


def _populate_in_memory_credit_store(num_customers: int = 120) -> InMemoryFeatureStore:
    store = InMemoryFeatureStore()
    rng = np.random.default_rng(7)
    base_time = datetime(2026, 1, 1, tzinfo=UTC)

    home = np.resize(["RENT", "MORTGAGE", "OWN", "OTHER"], num_customers)
    income = np.resize([35_000.0, 72_000.0, 125_000.0], num_customers) + rng.normal(
        0, 2_000.0, size=num_customers
    )
    income = np.clip(income, 22_000.0, 180_000.0)
    profiles = pd.DataFrame(
        {
            "customer_id": [f"cust-{i}" for i in range(num_customers)],
            "event_timestamp": base_time,
            "age_years": rng.integers(22, 60, size=num_customers),
            "income_annual": income,
            "employment_years": rng.integers(0, 30, size=num_customers).astype(float),
            "home_ownership": home,
            "tenure_months": rng.integers(1, 120, size=num_customers),
            "num_active_cards": rng.integers(1, 5, size=num_customers),
        }
    )
    aggs = pd.DataFrame(
        {
            "cc_num": [f"card-{i}" for i in range(num_customers)],
            "customer_id": [f"cust-{i}" for i in range(num_customers)],
            "event_timestamp": base_time,
            "tx_amount_mavg_7d": rng.uniform(50.0, 500.0, size=num_customers),
            "tx_amount_mstd_7d": rng.uniform(5.0, 100.0, size=num_customers),
            "tx_count_24h": rng.integers(0, 10, size=num_customers),
            "tx_count_7d": rng.integers(1, 50, size=num_customers),
            "loc_delta_mavg_7d": rng.uniform(0.0, 20.0, size=num_customers),
        }
    )
    app_count = num_customers * 2
    cust_indices = np.arange(app_count) % num_customers
    dti_ratios = rng.uniform(0.10, 0.70, size=app_count)
    delinq = rng.integers(0, 5, size=app_count)
    logit = (
        3.5 * (dti_ratios - 0.40)
        + 0.9 * (delinq - 2.0)
        + (65_000.0 - income[cust_indices]) / 45_000.0
    )
    apps = pd.DataFrame(
        {
            "application_id": [f"app-{i:04d}" for i in range(app_count)],
            "customer_id": [f"cust-{idx}" for idx in cust_indices],
            "event_timestamp": [
                base_time + timedelta(hours=int(i * 4 + 24)) for i in range(app_count)
            ],
            "loan_amount": rng.normal(300_000, 120_000, size=app_count).clip(50_000, 800_000),
            "loan_term_months": rng.choice([12, 24, 36, 60], size=app_count),
            "dti_ratio": dti_ratios,
            "existing_delinquencies": delinq,
            "utilization_ratio": rng.uniform(0.05, 0.95, size=app_count),
            "pub_rec_flag": rng.integers(0, 2, size=app_count),
            "default_label": (1.0 / (1.0 + np.exp(-logit)) >= 0.5).astype(int),
        }
    )
    store.write_feature_group(
        "customer_profiles", profiles, schema_hash=CUSTOMER_PROFILES_CONTRACT.schema_hash()
    )
    store.write_feature_group(
        "card_window_aggs", aggs, schema_hash=CARD_WINDOW_AGGS_CONTRACT.schema_hash()
    )
    store.write_feature_group(
        "credit_applications", apps, schema_hash=CREDIT_APPLICATIONS_CONTRACT.schema_hash()
    )
    return store


def test_scan_model_artifacts_passes_benign_real_artifacts(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "customer_id": ["c1", "c2", "c3", "c4"],
            "age_years": [25, 30, 40, 50],
            "income_annual": [50_000.0, 60_000.0, 70_000.0, 80_000.0],
            "home_ownership": ["RENT", "OWN", "MORTGAGE", "OTHER"],
            "default_label": [0, 1, 0, 1],
        }
    )
    preprocessor = TabularPreprocessor()
    preprocessor.fit(df, target_column="default_label")

    preproc_path = tmp_path / "preprocessor.joblib"
    preprocessor.save(preproc_path)
    native_path = tmp_path / "model.txt"
    native_path.write_text("tree\nversion=v4\n", encoding="utf-8")

    report = scan_model_artifacts(
        [native_path, preproc_path],
        config=ArtifactSecurityConfig(require_scanners=True),
    )

    assert report.passed is True
    assert report.modelscan_executed is True
    assert report.fickling_executed is True
    assert report.findings == ()
    assert len(report.scanned_files) == 2


def test_scan_model_artifacts_rejects_malicious_pickle_payload(tmp_path: Path) -> None:
    evil_path = tmp_path / "evil.pkl"
    evil_path.write_bytes(pickle.dumps(_MaliciousPayload()))

    report = scan_model_artifacts(
        [evil_path],
        config=ArtifactSecurityConfig(require_scanners=True),
    )

    assert report.passed is False
    assert report.modelscan_executed is True
    assert report.fickling_executed is True
    scanners_triggered = {finding.scanner for finding in report.findings}
    assert "modelscan" in scanners_triggered
    assert "fickling" in scanners_triggered


def test_scan_model_artifacts_rejects_malicious_joblib_payload(tmp_path: Path) -> None:
    import joblib

    evil_joblib = tmp_path / "evil.joblib"
    joblib.dump(_MaliciousPayload(), evil_joblib, compress=3)

    report = scan_model_artifacts(
        [evil_joblib],
        config=ArtifactSecurityConfig(require_scanners=True),
    )

    assert report.passed is False
    assert len(report.findings) >= 1


def test_training_pipeline_blocks_registration_and_promotion_when_artifact_scan_fails(
    tmp_path: Path,
) -> None:
    store = _populate_in_memory_credit_store()
    registry = InMemoryModelRegistry()

    def _failing_scanner(_paths: object) -> ArtifactSecurityReport:
        return ArtifactSecurityReport(
            passed=False,
            scanned_files=("preprocessor.joblib",),
            findings=(
                ArtifactSecurityFinding(
                    scanner="modelscan",
                    path="preprocessor.joblib",
                    severity="CRITICAL",
                    detail="simulated unsafe pickle operator",
                ),
            ),
            modelscan_executed=True,
            fickling_executed=True,
        )

    pipeline = TrainingPipeline(
        feature_store=store,
        model_registry=registry,
        artifact_dir=tmp_path / "models",
        artifact_scanner=_failing_scanner,
    )
    result = pipeline.train(num_boost_round=30, random_state=42)

    assert result.gate_passed is False
    assert result.artifact_security_passed is False
    assert result.challenger_registered is False
    assert result.promoted is False
    assert registry.get_champion("credit_risk_batch") is None
    assert any("artifact security gate failed" in reason for reason in result.gate_reasons)


def test_artifact_security_cli_exit_codes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    clean_dir = tmp_path / "clean"
    clean_dir.mkdir()
    (clean_dir / "model.txt").write_text("tree\n", encoding="utf-8")

    assert (
        artifact_security_main(
            ["--artifact-dir", str(clean_dir), "--require-scanners"]
        )
        == 0
    )
    clean_payload = json.loads(capsys.readouterr().out)
    assert clean_payload["passed"] is True

    evil_dir = tmp_path / "evil"
    evil_dir.mkdir()
    (evil_dir / "bad.pkl").write_bytes(pickle.dumps(_MaliciousPayload()))

    assert (
        artifact_security_main(
            ["--artifact-dir", str(evil_dir), "--require-scanners"]
        )
        == 1
    )
    evil_payload = json.loads(capsys.readouterr().out)
    assert evil_payload["passed"] is False
    assert len(evil_payload["findings"]) >= 1


def test_artifact_security_cli_smoke_train_passes_with_real_scanners(
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = artifact_security_main(["--smoke-train", "--require-scanners"])
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["passed"] is True
    assert payload["modelscan_executed"] is True
    assert payload["fickling_executed"] is True
    assert len(payload["scanned_files"]) >= 3


def test_fickling_rejects_builtins_getattr_and_nested_compression(tmp_path: Path) -> None:
    import zlib

    class _BuiltinGadget:
        def __reduce__(self) -> tuple[object, tuple[object, str]]:
            return (getattr, ("x", "__class__"))

    gadget_path = tmp_path / "gadget.pkl"
    gadget_path.write_bytes(pickle.dumps(_BuiltinGadget()))
    gadget_report = scan_model_artifacts(
        [gadget_path], config=ArtifactSecurityConfig(require_scanners=True)
    )
    assert gadget_report.passed is False
    assert any(f.scanner == "fickling" for f in gadget_report.findings)

    # Double-compressed malicious payload is still peeled and caught.
    double_zlib = zlib.compress(zlib.compress(pickle.dumps(_MaliciousPayload())))
    double_path = tmp_path / "double.joblib"
    double_path.write_bytes(double_zlib)
    double_report = scan_model_artifacts(
        [double_path], config=ArtifactSecurityConfig(require_scanners=True)
    )
    assert double_report.passed is False

    # 4 compression layers exceed the nesting limit and fail closed.
    payload = pickle.dumps(_MaliciousPayload())
    for _ in range(4):
        payload = zlib.compress(payload)
    nested_path = tmp_path / "nested.joblib"
    nested_path.write_bytes(payload)
    nested_report = scan_model_artifacts(
        [nested_path], config=ArtifactSecurityConfig(require_scanners=True)
    )
    assert nested_report.passed is False
    assert any("nesting" in f.detail for f in nested_report.findings)


def test_pickletools_fallback_catches_malicious_payload(tmp_path: Path) -> None:
    from fti_pipelines.training.artifact_security import _run_pickletools_fallback

    # Benign real TabularPreprocessor joblib has zero false positives.
    df = pd.DataFrame(
        {
            "customer_id": ["c1", "c2", "c3", "c4"],
            "age_years": [25, 30, 40, 50],
            "income_annual": [50_000.0, 60_000.0, 70_000.0, 80_000.0],
            "home_ownership": ["RENT", "OWN", "MORTGAGE", "OTHER"],
            "default_label": [0, 1, 0, 1],
        }
    )
    preprocessor = TabularPreprocessor()
    preprocessor.fit(df, target_column="default_label")
    preproc_path = tmp_path / "preprocessor.joblib"
    preprocessor.save(preproc_path)
    assert (
        _run_pickletools_fallback(
            preproc_path.read_bytes(),
            display_path=str(preproc_path),
            config=ArtifactSecurityConfig(),
        )
        == []
    )

    evil_bytes = pickle.dumps(_MaliciousPayload())
    findings = _run_pickletools_fallback(
        evil_bytes,
        display_path=str(tmp_path / "evil.pkl"),
        config=ArtifactSecurityConfig(),
    )
    assert len(findings) >= 1
    assert all(f.scanner == "pickletools" for f in findings)
