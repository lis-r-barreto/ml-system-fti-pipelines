"""Pydantic request and response schemas for the Financial Inference API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from fti_pipelines.inference.batch.credit_risk_scorer import (
    ModelResolutionMode,
    RiskBand,
)
from fti_pipelines.shared.core.inference import AISystemClass


class HealthResponse(BaseModel):
    """Liveness payload for `/health`."""

    status: Literal["ok"] = "ok"
    service: str = "fti-pipelines-inference"
    ai_system_class: AISystemClass = "real-time"
    version: str = "0.1.0"


class ReadyResponse(BaseModel):
    """Readiness payload reporting Feature Store and loaded model state."""

    ready: bool
    feature_store_ready: bool
    models_loaded: int
    registry_backend: str
    resolution_mode: str
    feature_groups: dict[str, str | None]


class ModelInfoResponse(BaseModel):
    """Registered domain model status and lineage metadata."""

    model_name: str
    store_type: str
    domain: str
    feature_groups: list[str]
    entity_keys: list[str]
    loaded: bool
    model_version: int | None = None
    status: str | None = None
    run_id: str | None = None
    feature_schema_hash: str | None = None
    loaded_at: str | None = None
    metrics: dict[str, float] = Field(default_factory=dict)


class ModelsListResponse(BaseModel):
    """Response payload for `GET /models`."""

    resolution_mode: str
    registry_backend: str
    models: list[ModelInfoResponse]


class ReloadResponse(BaseModel):
    """Response payload for `/reload-models` and `/models/reload`."""

    reloaded: dict[str, int]
    total_reloaded: int


class PredictRequest(BaseModel):
    """Score by entity keys (fetched from FeatureStore) or inline unencoded feature dicts."""

    model_name: str | None = Field(
        default=None,
        description="Optional registered model name (defaults to `fraud_online` on `/predict`).",
    )
    entities: list[dict[str, Any]] | None = Field(
        default=None,
        description="Entity records to resolve from FeatureStore (e.g. [{'cc_num': '...'}]).",
    )
    features: list[dict[str, Any]] | None = Field(
        default=None,
        description="Optional inline unencoded feature dicts bypassing FeatureStore lookup.",
    )
    feature_overrides: list[dict[str, Any]] | None = Field(
        default=None,
        description="Optional per-entity feature overrides applied after FeatureStore retrieval.",
    )
    decision_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    low_risk_max: float = Field(default=0.30, gt=0.0, lt=1.0)
    medium_risk_max: float = Field(default=0.60, gt=0.0, lt=1.0)


class PredictionItem(BaseModel):
    """Single scored entity prediction item."""

    entity: dict[str, Any]
    probability: float
    predicted_class: int
    risk_band: RiskBand


class PredictResponse(BaseModel):
    """Response payload for `/predict` and `/predict/{model_name}`."""

    model_name: str
    model_version: int
    model_status: str
    run_id: str
    ai_system_class: AISystemClass
    feature_source: Literal["feast_online", "feast_offline", "inline"]
    predictions: list[PredictionItem]
    latency_ms: float
    scored_at: str


class SampleEntitiesResponse(BaseModel):
    """Response payload for `GET /models/{model_name}/sample-entities`."""

    model_name: str
    entity_keys: list[str]
    samples: list[dict[str, Any]]


class BatchCreditRiskRequest(BaseModel):
    """Request payload for `POST /predict/batch/credit-risk`."""

    model_resolution: ModelResolutionMode | None = None
    decision_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
