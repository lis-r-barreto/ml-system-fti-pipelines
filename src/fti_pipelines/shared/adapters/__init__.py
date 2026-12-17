"""Concrete adapters implementing stateful Feature Store ports."""

from __future__ import annotations

from fti_pipelines.shared.adapters.feast_store import FeastFeatureStore
from fti_pipelines.shared.adapters.in_memory import InMemoryFeatureStore

__all__ = [
    "FeastFeatureStore",
    "InMemoryFeatureStore",
]
