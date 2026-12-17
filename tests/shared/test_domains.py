"""Tier 1 tests for domain-oriented Financial Feature Store registry."""

from __future__ import annotations

import pytest

from fti_pipelines.shared.domains import (
    DOMAIN_REGISTRY,
    list_domain_specs,
    resolve_domain_spec,
)


def test_domain_registry_covers_batch_and_real_time_financial_cases() -> None:
    specs = list_domain_specs()
    keys = {(spec.store_type, spec.domain) for spec in specs}
    assert keys == {
        ("batch", "credit"),
        ("batch", "fraud"),
        ("batch", "churn"),
        ("real_time", "fraud"),
    }
    assert len(DOMAIN_REGISTRY) == len(specs)


def test_real_time_domains_enable_online_store_and_micro_batch_schedule() -> None:
    batch_credit = resolve_domain_spec("batch", "credit")
    assert batch_credit.online_enabled is False
    assert batch_credit.schedule == "@daily"
    assert "credit_applications" in batch_credit.feature_groups

    rt_fraud = resolve_domain_spec("real_time", "fraud")
    assert rt_fraud.online_enabled is True
    assert rt_fraud.schedule == "*/5 * * * *"
    assert rt_fraud.feature_groups == ("customer_profiles", "card_window_aggs")


def test_resolve_domain_spec_rejects_invalid_store_type_or_domain() -> None:
    with pytest.raises(ValueError, match="Unsupported store_type"):
        resolve_domain_spec("streaming", "fraud")

    with pytest.raises(ValueError, match="Unsupported domain"):
        resolve_domain_spec("batch", "crypto")

    with pytest.raises(ValueError, match="Unsupported combination"):
        resolve_domain_spec("real_time", "credit")
