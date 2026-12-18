"""Hexagonal ports for FTI shared data layer."""

from __future__ import annotations

from fti_pipelines.shared.ports.feature_store import (
    FeatureStore,
    SchemaMismatchError,
    WriteReceipt,
)
from fti_pipelines.shared.ports.model_registry import (
    ModelAlias,
    ModelRegistry,
    RegisteredModel,
    ResolutionMode,
    resolve_model_artifact,
    validate_model_name,
    validate_rollback_compatibility,
)

__all__ = [
    "FeatureStore",
    "ModelAlias",
    "ModelRegistry",
    "RegisteredModel",
    "ResolutionMode",
    "SchemaMismatchError",
    "WriteReceipt",
    "resolve_model_artifact",
    "validate_model_name",
    "validate_rollback_compatibility",
]
