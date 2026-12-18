"""Tier 1/2 tests for TrainingPipeline, ONNX export, lineage, alias lifecycle, and CLI."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import pytest

from fti_pipelines.shared.adapters.in_memory import InMemoryFeatureStore
from fti_pipelines.shared.adapters.in_memory_model_registry import InMemoryModelRegistry
from fti_pipelines.shared.core.contracts import (
    CARD_WINDOW_AGGS_CONTRACT,
    CREDIT_APPLICATIONS_CONTRACT,
    CUSTOMER_PROFILES_CONTRACT,
    compute_combined_schema_hash,
)
from fti_pipelines.shared.core.preprocessor import TabularPreprocessor
from fti_pipelines.shared.domains import FeatureDomain, FeatureStoreType
from fti_pipelines.training.domains import resolve_training_domain_spec
from fti_pipelines.training.gates import CreditRiskGateConfig, ValueSkewConfig
from fti_pipelines.training.pipeline import TrainingPipeline, run_training
from fti_pipelines.training.train_result import extract_result, find_json_line
from fti_pipelines.training.train_result import main as train_result_main

pytest.importorskip("lightgbm")

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _store_with_synthetic_credit(
    num_customers: int = 240,
    *,
    strong_signal: bool = True,
    inject_inf_in_holdout: bool = False,
) -> InMemoryFeatureStore:
    store = InMemoryFeatureStore()
    rng = np.random.default_rng(17)
    base_time = datetime(2026, 1, 1, tzinfo=UTC)

    home = np.resize(["RENT", "MORTGAGE", "OWN", "OTHER"], num_customers)
    income = np.resize([35_000.0, 72_000.0, 125_000.0], num_customers) + rng.normal(
        0, 2_500.0, size=num_customers
    )
    income = np.clip(income, 22_000.0, 180_000.0)
    profiles = pd.DataFrame(
        {
            "customer_id": [f"cust-{i}" for i in range(num_customers)],
            "event_timestamp": base_time,
            "age_years": rng.integers(22, 62, size=num_customers),
            "income_annual": income,
            "employment_years": rng.integers(0, 30, size=num_customers).astype(float),
            "home_ownership": home,
            "tenure_months": rng.integers(1, 120, size=num_customers),
            "num_active_cards": rng.integers(1, 5, size=num_customers),
        }
    )

    app_count = num_customers * 2
    cust_indices = np.arange(app_count) % num_customers
    incomes_for_apps = income[cust_indices]
    loan_amounts = rng.normal(300_000, 120_000, size=app_count).clip(50_000, 800_000)
    dti_ratios = rng.uniform(0.10, 0.70, size=app_count)
    delinq = rng.integers(0, 5, size=app_count)

    if strong_signal:
        logit = (
            3.5 * (dti_ratios - 0.40)
            + 0.9 * (delinq - 2.0)
            + (65_000.0 - incomes_for_apps) / 45_000.0
        )
        probs = 1.0 / (1.0 + np.exp(-logit))
        default_labels = (probs >= 0.5).astype(int)
    else:
        default_labels = rng.integers(0, 2, size=app_count)

    timestamps = [base_time + timedelta(hours=int(i * 4)) for i in range(app_count)]
    if inject_inf_in_holdout:
        loan_amounts = loan_amounts.astype(np.float64)
        loan_amounts[-1] = np.inf

    apps = pd.DataFrame(
        {
            "application_id": [f"app-{i:04d}" for i in range(app_count)],
            "customer_id": [f"cust-{idx}" for idx in cust_indices],
            "event_timestamp": timestamps,
            "loan_amount": loan_amounts,
            "loan_term_months": rng.choice([12, 24, 36, 60], size=app_count),
            "dti_ratio": dti_ratios,
            "existing_delinquencies": delinq,
            "utilization_ratio": rng.uniform(0.05, 0.90, size=app_count),
            "pub_rec_flag": rng.integers(0, 2, size=app_count),
            "default_label": default_labels,
        }
    )

    aggs = pd.DataFrame(
        {
            "cc_num": [f"400000000000{i:04d}" for i in range(num_customers)],
            "customer_id": [f"cust-{i}" for i in range(num_customers)],
            "event_timestamp": base_time,
            "tx_amount_mavg_7d": rng.uniform(50.0, 450.0, size=num_customers),
            "tx_amount_mstd_7d": rng.uniform(10.0, 90.0, size=num_customers),
            "tx_count_24h": rng.integers(0, 12, size=num_customers),
            "tx_count_7d": rng.integers(1, 30, size=num_customers),
            "loc_delta_mavg_7d": rng.uniform(0.0, 15.0, size=num_customers),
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


def test_training_pipeline_passes_gates_exports_onnx_persists_lineage_and_promotes(
    tmp_path: Path,
) -> None:
    store = _store_with_synthetic_credit(strong_signal=True)
    registry = InMemoryModelRegistry()
    pipeline = TrainingPipeline(
        store,
        registry,
        store_type="batch",
        domain="credit",
        artifact_dir=tmp_path / "artifacts",
    )

    result = pipeline.train(test_size=0.25, random_state=42, num_boost_round=80)

    assert result.model_name == "credit_risk_batch"
    assert result.gate_passed is True
    assert result.promoted is True
    assert result.challenger_registered is True
    assert result.challenger_version == 1
    assert result.champion_version == 1
    assert result.previous_version is None
    assert result.parity_pass is True
    assert result.onnx_max_abs_diff is not None and result.onnx_max_abs_diff < 1e-5
    assert result.convergence_passed is True
    assert result.nan_inf_passed is True
    assert result.value_skew_passed is True
    assert result.fairness_passed is True
    assert result.serving_smoke_passed is True
    assert result.champion_comparison_passed is True
    assert result.rows_used == 480

    champion = registry.get_champion("credit_risk_batch")
    assert champion is not None
    assert champion.version == 1
    assert champion.status == "champion"
    assert champion.feature_view_name == "credit_applications"
    assert champion.feature_view_version == "v1"
    expected_schema_hash = compute_combined_schema_hash(
        [
            CUSTOMER_PROFILES_CONTRACT,
            CARD_WINDOW_AGGS_CONTRACT,
            CREDIT_APPLICATIONS_CONTRACT,
        ]
    )
    assert champion.feature_schema_hash == expected_schema_hash
    assert champion.dataset_sha256 == result.dataset_sha256
    assert champion.gate_passed is True
    assert champion.gate_flags["parity_passed"] is True
    assert champion.gate_flags["fairness_passed"] is True
    assert Path(champion.native_model_path).is_file()
    assert Path(champion.onnx_model_path).is_file()
    assert Path(champion.preprocessor_path).is_file()
    assert champion.validation_report_path is not None
    assert Path(champion.validation_report_path).is_file()

    # Verify ONNX artifact + saved TabularPreprocessor work together for serving
    preproc = TabularPreprocessor.load(champion.preprocessor_path)
    sample = store.get_historical_features(
        store.read_feature_group("credit_applications")
        .loc[:, ["application_id", "customer_id", "event_timestamp"]]
        .head(5),
        ["customer_profiles", "card_window_aggs", "credit_applications"],
    )
    X_sample = preproc.transform_features(sample)
    sess = ort.InferenceSession(champion.onnx_model_path)
    outputs = sess.run(None, {"input": X_sample})
    probs = np.asarray(outputs[1], dtype=np.float64)[:, 1]
    assert probs.shape == (5,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))


def test_training_pipeline_rotates_champion_previous_and_supports_rollback(
    tmp_path: Path,
) -> None:
    store = _store_with_synthetic_credit(strong_signal=True)
    registry = InMemoryModelRegistry()
    pipeline = TrainingPipeline(
        store,
        registry,
        store_type="batch",
        domain="credit",
        artifact_dir=tmp_path / "artifacts",
    )

    first = pipeline.train(num_boost_round=60)
    assert first.promoted is True
    assert first.champion_version == 1

    second = pipeline.train(num_boost_round=70)
    assert second.promoted is True
    assert second.champion_version == 2
    assert second.previous_version == 1

    assert registry.get_champion("credit_risk_batch").version == 2  # type: ignore[union-attr]
    assert registry.get_previous("credit_risk_batch").version == 1  # type: ignore[union-attr]

    rb = registry.rollback_to_previous("credit_risk_batch")
    assert rb["ok"] is True
    assert rb["champion_version"] == 1
    assert rb["previous_version"] == 2


def test_training_pipeline_fits_preprocessor_strictly_on_training_split(
    tmp_path: Path,
) -> None:
    store_clean = _store_with_synthetic_credit(num_customers=120, strong_signal=True)
    store_mutated = _store_with_synthetic_credit(num_customers=120, strong_signal=True)

    # Corrupt only the latest 25% rows (holdout split) in store_mutated
    apps_mut = store_mutated.read_feature_group("credit_applications").sort_values(
        ["event_timestamp", "application_id", "customer_id"], kind="mergesort"
    )
    apps_mut = apps_mut.reset_index(drop=True)
    cutoff = int(len(apps_mut) * 0.75)
    apps_mut.loc[cutoff:, "loan_amount"] = apps_mut.loc[cutoff:, "loan_amount"] * 20.0
    start_ts = pd.Timestamp(apps_mut["event_timestamp"].min()).to_pydatetime()
    end_ts = pd.Timestamp(apps_mut["event_timestamp"].max()).to_pydatetime()
    store_mutated.write_feature_group(
        "credit_applications",
        apps_mut,
        schema_hash=CREDIT_APPLICATIONS_CONTRACT.schema_hash(),
        mode="backfill",
        start_time=start_ts,
        end_time=end_ts,
    )

    lenient_skew = ValueSkewConfig(max_numeric_z_shift=1_000.0)
    p1 = TrainingPipeline(
        store_clean,
        InMemoryModelRegistry(),
        artifact_dir=tmp_path / "a1",
        value_skew_config=lenient_skew,
    )
    p2 = TrainingPipeline(
        store_mutated,
        InMemoryModelRegistry(),
        artifact_dir=tmp_path / "a2",
        value_skew_config=lenient_skew,
    )
    p1.train(test_size=0.25, num_boost_round=30)
    p2.train(test_size=0.25, num_boost_round=30)

    assert p1.preprocessor.is_fitted and p2.preprocessor.is_fitted
    eval_df = store_clean.get_historical_features(
        store_clean.read_feature_group("credit_applications")
        .loc[:, ["application_id", "customer_id", "event_timestamp"]]
        .head(10),
        ["customer_profiles", "card_window_aggs", "credit_applications"],
    )
    np.testing.assert_allclose(
        p1.preprocessor.transform_features(eval_df),
        p2.preprocessor.transform_features(eval_df),
        rtol=0.0,
        atol=1e-6,
    )


def test_training_pipeline_blocks_promotion_when_gate_fails_or_auto_promote_false(
    tmp_path: Path,
) -> None:
    store = _store_with_synthetic_credit(strong_signal=True)
    registry = InMemoryModelRegistry()

    # First register a passing champion
    passing_pipeline = TrainingPipeline(
        store, registry, artifact_dir=tmp_path / "artifacts"
    )
    v1 = passing_pipeline.train(num_boost_round=60)
    assert v1.promoted is True

    # Next run with impossibly strict gate must block promotion and preserve v1 champion
    strict_pipeline = TrainingPipeline(
        store,
        registry,
        artifact_dir=tmp_path / "artifacts",
        gate_config=CreditRiskGateConfig(min_roc_auc=0.999999),
    )
    v2 = strict_pipeline.train(num_boost_round=60)
    assert v2.challenger_registered is True
    assert v2.challenger_version == 2
    assert v2.gate_passed is False
    assert v2.promoted is False
    assert len(v2.gate_reasons) >= 1
    assert registry.get_champion("credit_risk_batch").version == 1  # type: ignore[union-attr]
    assert registry.get_challenger("credit_risk_batch").version == 2  # type: ignore[union-attr]

    # auto_promote=False leaves passing challenger unpromoted
    manual_pipeline = TrainingPipeline(
        store, registry, artifact_dir=tmp_path / "artifacts"
    )
    v3 = manual_pipeline.train(num_boost_round=60, auto_promote=False)
    assert v3.gate_passed is True
    assert v3.challenger_registered is True
    assert v3.challenger_version == 3
    assert v3.promoted is False
    assert registry.get_champion("credit_risk_batch").version == 1  # type: ignore[union-attr]
    assert registry.get_challenger("credit_risk_batch").version == 3  # type: ignore[union-attr]


def test_training_pipeline_handles_empty_store_and_non_finite_values(
    tmp_path: Path,
) -> None:
    empty_res = TrainingPipeline(
        InMemoryFeatureStore(), InMemoryModelRegistry(), artifact_dir=tmp_path / "empty"
    ).train()
    assert empty_res.gate_passed is False
    assert empty_res.challenger_registered is False
    assert empty_res.promoted is False
    assert empty_res.rows_used == 0

    inf_store = _store_with_synthetic_credit(num_customers=120, inject_inf_in_holdout=True)
    inf_res = TrainingPipeline(
        inf_store, InMemoryModelRegistry(), artifact_dir=tmp_path / "inf"
    ).train(num_boost_round=20)
    assert inf_res.gate_passed is False
    assert inf_res.nan_inf_passed is False
    assert inf_res.value_skew_passed is False
    assert inf_res.challenger_registered is False
    assert inf_res.promoted is False


@pytest.mark.parametrize(
    ("store_type", "domain", "expected_model"),
    [
        ("batch", "credit", "credit_risk_batch"),
        ("batch", "fraud", "fraud_batch"),
        ("batch", "churn", "churn_batch"),
        ("real_time", "fraud", "fraud_online"),
    ],
)
def test_run_training_supports_all_four_domains_and_yaml_config(
    tmp_path: Path,
    store_type: FeatureStoreType,
    domain: FeatureDomain,
    expected_model: str,
) -> None:
    store = _store_with_synthetic_credit(num_customers=160)
    registry = InMemoryModelRegistry()
    spec = resolve_training_domain_spec(store_type, domain)
    config_file = {
        ("batch", "credit"): _REPO_ROOT / "configs" / "credit_risk.yaml",
        ("batch", "fraud"): _REPO_ROOT / "configs" / "fraud_batch.yaml",
        ("batch", "churn"): _REPO_ROOT / "configs" / "churn_batch.yaml",
        ("real_time", "fraud"): _REPO_ROOT / "configs" / "fraud_online.yaml",
    }[(store_type, domain)]

    result = run_training(
        repo_path=tmp_path / "feature_repo",
        data_dir=tmp_path / "feast_data",
        artifact_dir=tmp_path / "artifacts",
        store_type=store_type,
        domain=domain,
        config_path=config_file,
        feature_store=store,
        model_registry=registry,
    )
    assert result.model_name == expected_model
    assert result.store_type == spec.store_type
    assert result.domain == spec.domain
    assert result.challenger_registered is True
    assert result.rows_used > 0
    assert result.registry_backend == "in_memory"


def test_run_training_resolves_domain_from_config_and_guards_inputs(tmp_path: Path) -> None:
    store = _store_with_synthetic_credit(num_customers=120)
    registry = InMemoryModelRegistry()

    # Resolve store_type and domain solely from YAML config
    cfg_result = run_training(
        repo_path=tmp_path / "feature_repo",
        artifact_dir=tmp_path / "artifacts",
        config_path=_REPO_ROOT / "configs" / "fraud_online.yaml",
        feature_store=store,
        model_registry=registry,
    )
    assert cfg_result.model_name == "fraud_online"
    assert cfg_result.store_type == "real_time"
    assert cfg_result.domain == "fraud"

    # Overriding store_type alongside config_path does not keep stale model_name
    override_result = run_training(
        repo_path=tmp_path / "feature_repo",
        artifact_dir=tmp_path / "artifacts",
        store_type="batch",
        domain="fraud",
        config_path=_REPO_ROOT / "configs" / "fraud_online.yaml",
        feature_store=store,
        model_registry=registry,
    )
    assert override_result.model_name == "fraud_batch"

    # Distinct artifact directories across rapid consecutive runs
    assert cfg_result.artifact_dir != override_result.artifact_dir

    # Invalid model_name, test_size, and num_boost_round fail fast
    with pytest.raises(ValueError, match="Invalid model_name"):
        TrainingPipeline(store, registry, model_name="../bad/name")
    p = TrainingPipeline(store, registry, artifact_dir=tmp_path / "artifacts")
    with pytest.raises(ValueError, match="test_size"):
        p.train(test_size=1.2)
    with pytest.raises(ValueError, match="num_boost_round"):
        p.train(num_boost_round=0)


def test_train_result_extractor_parses_json_lines_and_strict_cli(tmp_path: Path) -> None:
    log_text = "INFO starting\n{\"model_name\": \"credit_risk_batch\", \"promoted\": true}\nDONE\n"
    found = find_json_line(log_text)
    assert found is not None
    assert json.loads(found)["promoted"] is True
    assert extract_result("no json here") == "no json here"

    log_file = tmp_path / "train.log"
    out_file = tmp_path / "out.json"
    log_file.write_text(log_text, encoding="utf-8")
    assert train_result_main(["--log", str(log_file), "--out", str(out_file), "--strict"]) == 0
    assert json.loads(out_file.read_text(encoding="utf-8"))["model_name"] == "credit_risk_batch"

    empty_log = tmp_path / "empty.log"
    empty_log.write_text("plain log\n", encoding="utf-8")
    assert train_result_main(["--log", str(empty_log), "--out", str(out_file), "--strict"]) == 1
