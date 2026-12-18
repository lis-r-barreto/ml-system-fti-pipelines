"""Registry mapping (store_type, domain) to Financial Feature Store specifications."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

from fti_pipelines.shared.core.contracts import FeatureGroupName

FeatureStoreType = Literal["batch", "real_time"]
FeatureDomain = Literal["credit", "fraud", "churn"]

VALID_STORE_TYPES: tuple[FeatureStoreType, ...] = ("batch", "real_time")
VALID_DOMAINS: tuple[FeatureDomain, ...] = ("credit", "fraud", "churn")


@dataclass(frozen=True)
class DomainSpec:
    """Configuration for a (store_type, domain) financial feature pipeline."""

    store_type: FeatureStoreType
    domain: FeatureDomain
    feature_groups: tuple[FeatureGroupName, ...]
    online_enabled: bool
    schedule: str
    tutorial_source: str
    description: str


_SPECS: tuple[DomainSpec, ...] = (
    DomainSpec(
        store_type="batch",
        domain="credit",
        feature_groups=("customer_profiles", "card_window_aggs", "credit_applications"),
        online_enabled=False,
        schedule="@daily",
        tutorial_source="batch-ai-systems/credit_scores,loan_approval",
        description="Batch offline features for credit scoring and loan approval.",
    ),
    DomainSpec(
        store_type="batch",
        domain="fraud",
        feature_groups=("customer_profiles", "card_window_aggs"),
        online_enabled=False,
        schedule="@daily",
        tutorial_source="batch-ai-systems/fraud_batch",
        description="Batch offline features for retrospective card fraud detection.",
    ),
    DomainSpec(
        store_type="batch",
        domain="churn",
        feature_groups=("customer_profiles", "card_window_aggs"),
        online_enabled=False,
        schedule="@daily",
        tutorial_source="batch-ai-systems/churn",
        description="Batch offline features for customer churn prediction.",
    ),
    DomainSpec(
        store_type="real_time",
        domain="fraud",
        feature_groups=("customer_profiles", "card_window_aggs"),
        online_enabled=True,
        schedule="*/5 * * * *",
        tutorial_source="real-time-ai-systems/fraud_online",
        description="Scheduled 5-minute micro-batch online features for low-latency fraud scoring.",
    ),
)

DOMAIN_REGISTRY: Mapping[tuple[FeatureStoreType, FeatureDomain], DomainSpec] = MappingProxyType(
    {(spec.store_type, spec.domain): spec for spec in _SPECS}
)


def list_domain_specs() -> tuple[DomainSpec, ...]:
    """Return all registered (store_type, domain) feature pipeline specifications."""
    return _SPECS


def resolve_domain_spec(store_type: str, domain: str) -> DomainSpec:
    """Resolve and validate a (store_type, domain) pair against DOMAIN_REGISTRY."""
    normalized_type = store_type.strip().lower()
    normalized_domain = domain.strip().lower()
    if normalized_type not in VALID_STORE_TYPES:
        raise ValueError(
            f"Unsupported store_type {store_type!r}; expected one of {VALID_STORE_TYPES}."
        )
    if normalized_domain not in VALID_DOMAINS:
        raise ValueError(f"Unsupported domain {domain!r}; expected one of {VALID_DOMAINS}.")
    key = (normalized_type, normalized_domain)
    spec = DOMAIN_REGISTRY.get(key)
    if spec is None:
        supported = ", ".join(f"{st}/{dom}" for st, dom in DOMAIN_REGISTRY)
        raise ValueError(
            f"Unsupported combination store_type={normalized_type!r}, "
            f"domain={normalized_domain!r}. Supported: {supported}."
        )
    return spec
