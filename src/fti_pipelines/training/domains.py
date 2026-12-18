"""Registry mapping (store_type, domain) to TrainingDomainSpec."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from fti_pipelines.shared.core.contracts import FeatureGroupName
from fti_pipelines.shared.domains import (
    DomainSpec,
    FeatureDomain,
    FeatureStoreType,
    list_domain_specs,
    resolve_domain_spec,
)


@dataclass(frozen=True)
class TrainingDomainSpec:
    """Training configuration paired with a Shared Module DomainSpec."""

    feature_spec: DomainSpec
    model_name: str
    feature_view_name: str
    entity_group: FeatureGroupName
    entity_keys: tuple[str, ...]
    target_column: str

    @property
    def store_type(self) -> FeatureStoreType:
        """Return the storage tier (`batch` or `real_time`)."""
        return self.feature_spec.store_type

    @property
    def domain(self) -> FeatureDomain:
        """Return the financial domain (`credit`, `fraud`, or `churn`)."""
        return self.feature_spec.domain

    @property
    def feature_groups(self) -> tuple[FeatureGroupName, ...]:
        """Return the ordered feature groups consumed for this domain."""
        return self.feature_spec.feature_groups


_TRAINING_OVERRIDES: Mapping[
    tuple[FeatureStoreType, FeatureDomain],
    tuple[str, str, FeatureGroupName, tuple[str, ...], str],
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


def _build_training_registry() -> Mapping[
    tuple[FeatureStoreType, FeatureDomain], TrainingDomainSpec
]:
    specs: dict[tuple[FeatureStoreType, FeatureDomain], TrainingDomainSpec] = {}
    for feature_spec in list_domain_specs():
        key = (feature_spec.store_type, feature_spec.domain)
        model_name, fv_name, entity_group, entity_keys, target_col = _TRAINING_OVERRIDES[key]
        specs[key] = TrainingDomainSpec(
            feature_spec=feature_spec,
            model_name=model_name,
            feature_view_name=fv_name,
            entity_group=entity_group,
            entity_keys=entity_keys,
            target_column=target_col,
        )
    return MappingProxyType(specs)


TRAINING_DOMAIN_REGISTRY: Mapping[tuple[FeatureStoreType, FeatureDomain], TrainingDomainSpec] = (
    _build_training_registry()
)


def list_training_domain_specs() -> tuple[TrainingDomainSpec, ...]:
    """Return all registered (store_type, domain) training pipeline specifications."""
    return tuple(TRAINING_DOMAIN_REGISTRY.values())


def resolve_training_domain_spec(store_type: str, domain: str) -> TrainingDomainSpec:
    """Resolve and validate a (store_type, domain) pair against TRAINING_DOMAIN_REGISTRY."""
    feature_spec = resolve_domain_spec(store_type, domain)
    return TRAINING_DOMAIN_REGISTRY[(feature_spec.store_type, feature_spec.domain)]
