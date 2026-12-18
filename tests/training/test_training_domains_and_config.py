"""Tier 1 tests for TrainingDomainSpec registry and YAML domain configurations."""

from __future__ import annotations

from pathlib import Path

import pytest

from fti_pipelines.shared.domains import FeatureDomain, FeatureStoreType
from fti_pipelines.training.config import TrainingConfig, load_training_config
from fti_pipelines.training.domains import (
    TRAINING_DOMAIN_REGISTRY,
    list_training_domain_specs,
    resolve_training_domain_spec,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIGS_DIR = _REPO_ROOT / "configs"


def test_training_domain_registry_covers_all_four_cases() -> None:
    specs = list_training_domain_specs()
    assert len(specs) == 4
    assert len(TRAINING_DOMAIN_REGISTRY) == 4

    expected: dict[
        tuple[FeatureStoreType, FeatureDomain],
        tuple[str, str, str, tuple[str, ...], str],
    ] = {
        ("batch", "credit"): (
            "credit_risk_batch",
            "credit_applications",
            "credit_applications",
            ("application_id", "customer_id"),
            "default_label",
        ),
        ("batch", "fraud"): (
            "fraud_batch",
            "card_window_aggs",
            "card_window_aggs",
            ("cc_num", "customer_id"),
            "fraud_label",
        ),
        ("batch", "churn"): (
            "churn_batch",
            "customer_profiles",
            "customer_profiles",
            ("customer_id",),
            "churn_label",
        ),
        ("real_time", "fraud"): (
            "fraud_online",
            "card_window_aggs",
            "card_window_aggs",
            ("cc_num", "customer_id"),
            "fraud_label",
        ),
    }

    for (store_type, domain), (
        model_name,
        fv_name,
        entity_group,
        entity_keys,
        target_col,
    ) in expected.items():
        spec = resolve_training_domain_spec(store_type, domain)
        assert spec.store_type == store_type
        assert spec.domain == domain
        assert spec.model_name == model_name
        assert spec.feature_view_name == fv_name
        assert spec.entity_group == entity_group
        assert spec.entity_keys == entity_keys
        assert spec.target_column == target_col
        assert spec.feature_groups == spec.feature_spec.feature_groups


@pytest.mark.parametrize(
    ("store_type", "domain"),
    [
        ("streaming", "fraud"),
        ("batch", "crypto"),
        ("real_time", "credit"),
        ("real_time", "churn"),
    ],
)
def test_resolve_training_domain_spec_rejects_invalid_inputs(
    store_type: str, domain: str
) -> None:
    with pytest.raises(ValueError):
        resolve_training_domain_spec(store_type, domain)


@pytest.mark.parametrize(
    ("filename", "expected_model", "expected_store_type", "expected_domain"),
    [
        ("credit_risk.yaml", "credit_risk_batch", "batch", "credit"),
        ("fraud_batch.yaml", "fraud_batch", "batch", "fraud"),
        ("churn_batch.yaml", "churn_batch", "batch", "churn"),
        ("fraud_online.yaml", "fraud_online", "real_time", "fraud"),
    ],
)
def test_load_training_config_reads_all_domain_yaml_files(
    filename: str,
    expected_model: str,
    expected_store_type: FeatureStoreType,
    expected_domain: FeatureDomain,
) -> None:
    cfg_path = _CONFIGS_DIR / filename
    assert cfg_path.is_file(), f"Missing domain config: {cfg_path}"

    cfg = load_training_config(cfg_path)
    assert isinstance(cfg, TrainingConfig)
    assert cfg.model_name == expected_model
    assert cfg.store_type == expected_store_type
    assert cfg.domain == expected_domain
    assert cfg.feature_view_version == "v1"
    assert cfg.test_size == pytest.approx(0.25)
    assert cfg.random_state == 42
    assert cfg.num_boost_round == 100
    assert cfg.gate_config.min_roc_auc == pytest.approx(0.75)
    assert cfg.gate_config.min_default_recall == pytest.approx(0.65)
    assert cfg.gate_config.max_brier_score == pytest.approx(0.25)
    assert cfg.gate_config.max_onnx_diff == pytest.approx(1e-5)
    assert cfg.gate_config.min_cohort_recall == pytest.approx(0.50)
    assert cfg.gate_config.max_cohort_recall_gap == pytest.approx(0.25)
    assert cfg.gate_config.tie_tolerance == pytest.approx(0.005)
    assert cfg.value_skew_config.max_null_rate == pytest.approx(0.50)


def test_load_training_config_supports_overrides_and_rejects_malformed_yaml(
    tmp_path: Path,
) -> None:
    custom = tmp_path / "custom.yaml"
    custom.write_text(
        """
model_name: fraud_online
store_type: real_time
domain: fraud
feature_view_name: card_window_aggs
feature_view_version: v2
training:
  test_size: 0.2
  random_state: 99
  num_boost_round: 50
value_skew:
  max_null_rate: 0.10
  min_rows_per_split: 20
validation_gate:
  min_roc_auc: 0.82
  max_cohort_recall_gap: 0.15
""".strip(),
        encoding="utf-8",
    )
    cfg = load_training_config(custom)
    assert cfg.feature_view_version == "v2"
    assert cfg.test_size == pytest.approx(0.2)
    assert cfg.random_state == 99
    assert cfg.num_boost_round == 50
    assert cfg.value_skew_config.max_null_rate == pytest.approx(0.10)
    assert cfg.value_skew_config.min_rows_per_split == 20
    assert cfg.gate_config.min_roc_auc == pytest.approx(0.82)
    assert cfg.gate_config.max_cohort_recall_gap == pytest.approx(0.15)

    missing = tmp_path / "does_not_exist.yaml"
    with pytest.raises(FileNotFoundError):
        load_training_config(missing)

    malformed = tmp_path / "malformed.yaml"
    malformed.write_text("- not-a-mapping\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_training_config(malformed)

    bad_test_size = tmp_path / "bad_test_size.yaml"
    bad_test_size.write_text(
        "store_type: batch\ndomain: credit\ntraining:\n  test_size: 1.5\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="test_size"):
        load_training_config(bad_test_size)

    bad_groups = tmp_path / "bad_groups.yaml"
    bad_groups.write_text(
        "store_type: batch\ndomain: credit\nfeature_groups:\n  - customer_profiles\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="feature_groups"):
        load_training_config(bad_groups)

    bad_rounds = tmp_path / "bad_rounds.yaml"
    bad_rounds.write_text(
        "store_type: batch\ndomain: credit\ntraining:\n  num_boost_round: 0\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="num_boost_round"):
        load_training_config(bad_rounds)

    bad_fv = tmp_path / "bad_fv.yaml"
    bad_fv.write_text(
        "store_type: batch\ndomain: credit\nfeature_view_name: wrong_view\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="feature_view_name"):
        load_training_config(bad_fv)

    unknown_key = tmp_path / "unknown_key.yaml"
    unknown_key.write_text(
        "store_type: batch\ndomain: credit\nvalidation_gate:\n  min_roc_ac: 0.8\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unknown keys"):
        load_training_config(unknown_key)
