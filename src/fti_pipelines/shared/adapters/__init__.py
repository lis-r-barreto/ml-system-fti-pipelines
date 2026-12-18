"""Concrete adapters implementing stateful Feature Store and Model Registry ports."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from fti_pipelines.shared.adapters.feast_store import FeastFeatureStore
from fti_pipelines.shared.adapters.in_memory import InMemoryFeatureStore
from fti_pipelines.shared.adapters.in_memory_model_registry import InMemoryModelRegistry

if TYPE_CHECKING:
    from fti_pipelines.shared.adapters.mlflow_registry import MlflowModelRegistry

__all__ = [
    "FeastFeatureStore",
    "InMemoryFeatureStore",
    "InMemoryModelRegistry",
    "MlflowModelRegistry",
]


def __getattr__(name: str) -> Any:
    if name == "MlflowModelRegistry":
        from fti_pipelines.shared.adapters.mlflow_registry import MlflowModelRegistry

        return MlflowModelRegistry
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
