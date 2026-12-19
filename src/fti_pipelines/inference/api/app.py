"""FastAPI Inference Service consuming FeatureStore and ModelRegistry ports."""

from __future__ import annotations

import logging
import os
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Any, Literal, cast

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request, Response
from starlette.routing import Match

from fti_pipelines.inference.api.metrics import InferenceMetrics
from fti_pipelines.inference.api.schemas import (
    BatchCreditRiskRequest,
    HealthResponse,
    ModelInfoResponse,
    ModelsListResponse,
    PredictionItem,
    PredictRequest,
    PredictResponse,
    ReadyResponse,
    ReloadResponse,
    SampleEntitiesResponse,
)
from fti_pipelines.inference.batch.credit_risk_scorer import (
    CreditRiskBatchScorer,
    ModelResolutionMode,
    assign_risk_band,
    load_credit_risk_config,
)
from fti_pipelines.inference.domains import InferenceDomainSpec
from fti_pipelines.inference.feature_consumer import (
    FeatureConsumer,
    FeatureRetrievalSource,
)
from fti_pipelines.inference.model_loader import (
    LoadedModelBundle,
    ModelLoader,
    list_known_domain_models,
)
from fti_pipelines.inference.prediction_sink import JsonlPredictionSink, PredictionSink
from fti_pipelines.shared.core.inference import AISystemClass, PredictionLog
from fti_pipelines.shared.ports.feature_store import FeatureStore
from fti_pipelines.shared.ports.model_registry import ModelRegistry, ResolutionMode

logger = logging.getLogger(__name__)


def _resolve_package_version() -> str:
    try:
        return package_version("ml-system-fti-pipelines")
    except PackageNotFoundError:
        return "0.1.0"


@dataclass(frozen=True)
class InferenceSettings:
    """Runtime configuration for the Inference API loaded from environment variables."""

    feast_repo_path: Path = Path("feature_repo")
    feast_data_dir: Path | None = None
    mlflow_tracking_uri: str | None = None
    mlflow_experiment_name: str = "fti_pipelines"
    mlflow_environment: str = "local"
    mlflow_artifact_cache_dir: Path | None = None
    model_resolution_mode: ResolutionMode = "latest"
    default_model_name: str = "fraud_online"
    credit_risk_config_path: Path = Path("configs/credit_risk.yaml")
    prediction_output_dir: Path = Path("artifacts/predictions/credit_risk_batch")
    online_sink_dir: Path = Path("artifacts/predictions/online")
    preload_models: bool = True

    @classmethod
    def from_env(cls) -> InferenceSettings:
        """Build `InferenceSettings` from process environment variables."""
        raw_mode = os.environ.get("MODEL_RESOLUTION_MODE", "latest").strip()
        if raw_mode not in {"latest", "champion", "champion_or_latest"}:
            raw_mode = "latest"
        raw_data_dir = os.environ.get("FEAST_DATA_DIR")
        raw_cache_dir = os.environ.get("MLFLOW_ARTIFACT_CACHE_DIR")
        raw_preload = os.environ.get("PRELOAD_MODELS", "true").strip().lower()
        return cls(
            feast_repo_path=Path(os.environ.get("FEAST_REPO_PATH", "feature_repo")),
            feast_data_dir=Path(raw_data_dir) if raw_data_dir else None,
            mlflow_tracking_uri=os.environ.get("MLFLOW_TRACKING_URI") or None,
            mlflow_experiment_name=os.environ.get("MLFLOW_EXPERIMENT_NAME", "fti_pipelines"),
            mlflow_environment=os.environ.get("MLFLOW_ENVIRONMENT", "local"),
            mlflow_artifact_cache_dir=Path(raw_cache_dir) if raw_cache_dir else None,
            model_resolution_mode=cast(ResolutionMode, raw_mode),
            default_model_name=os.environ.get("DEFAULT_MODEL_NAME", "fraud_online"),
            credit_risk_config_path=Path(
                os.environ.get("CREDIT_RISK_CONFIG_PATH", "configs/credit_risk.yaml")
            ),
            prediction_output_dir=Path(
                os.environ.get("PREDICTION_OUTPUT_DIR", "artifacts/predictions/credit_risk_batch")
            ),
            online_sink_dir=Path(
                os.environ.get("ONLINE_PREDICTION_SINK_DIR", "artifacts/predictions/online")
            ),
            preload_models=raw_preload not in {"0", "false", "no"},
        )


def _build_default_feature_store(settings: InferenceSettings) -> FeatureStore:
    from fti_pipelines.shared.adapters import FeastFeatureStore

    return FeastFeatureStore(
        repo_path=settings.feast_repo_path,
        data_dir=settings.feast_data_dir,
        read_only=True,
    )


def _build_default_model_registry(settings: InferenceSettings) -> ModelRegistry:
    from fti_pipelines.shared.adapters import InMemoryModelRegistry

    tracking_uri = (settings.mlflow_tracking_uri or "").strip()
    if tracking_uri:
        from fti_pipelines.shared.adapters import MlflowModelRegistry

        return MlflowModelRegistry(
            tracking_uri=tracking_uri,
            experiment_name=settings.mlflow_experiment_name,
            environment=settings.mlflow_environment,
            artifact_cache_dir=settings.mlflow_artifact_cache_dir,
        )
    return InMemoryModelRegistry()


def _record_loaded_model_gauge(
    metrics: InferenceMetrics,
    bundle: LoadedModelBundle,
    active_labels: dict[str, tuple[str, str, str]],
) -> None:
    new_labels = (bundle.model_name, bundle.status, bundle.run_id)
    prev_labels = active_labels.get(bundle.model_name)
    if prev_labels is not None and prev_labels != new_labels:
        with suppress(KeyError):
            metrics.model_loaded_version.remove(*prev_labels)
    active_labels[bundle.model_name] = new_labels
    metrics.model_loaded_version.labels(*new_labels).set(float(bundle.version))


def _route_label(request: Request) -> str:
    route = request.scope.get("route")
    path = getattr(route, "path", None)
    if path:
        return str(path)
    app = request.scope.get("app")
    routes = getattr(app, "routes", None)
    if routes:
        for candidate in routes:
            match, _ = candidate.matches(request.scope)
            if match == Match.FULL:
                candidate_path = getattr(candidate, "path", None)
                if candidate_path:
                    return str(candidate_path)
    return "__unmatched__"


def _resolve_prediction_context(
    consumer: FeatureConsumer,
    bundle: LoadedModelBundle,
) -> tuple[InferenceDomainSpec | None, AISystemClass, str]:
    try:
        spec = consumer.get_domain_spec(bundle.model_name)
    except KeyError:
        spec = None
    ai_class: AISystemClass = spec.ai_system_class if spec is not None else "real-time"
    feature_group = (
        bundle.feature_view_name
        or (spec.feature_view_name if spec is not None else "")
        or "inline_features"
    )
    return spec, ai_class, feature_group


def _build_prediction_logs(
    *,
    bundle: LoadedModelBundle,
    spec: InferenceDomainSpec | None,
    ai_class: AISystemClass,
    feature_group: str,
    feature_source: str,
    scored_at_dt: datetime,
    items: list[PredictionItem],
) -> list[PredictionLog]:
    primary_key = spec.entity_keys[0] if spec is not None else "row_index"
    logs: list[PredictionLog] = []
    for idx, item in enumerate(items):
        raw_key = item.entity.get(primary_key)
        entity_key = str(raw_key) if raw_key is not None and str(raw_key).strip() else f"row-{idx}"
        metadata: dict[str, Any] = {
            **item.entity,
            "feature_source": feature_source,
        }
        logs.append(
            PredictionLog(
                entity_key=entity_key,
                prediction=int(item.predicted_class),
                model_name=bundle.model_name,
                model_version=int(bundle.version),
                ai_system_class=ai_class,
                feature_group=feature_group,
                timestamp=scored_at_dt,
                feature_view_version=bundle.feature_view_version or None,
                run_id=bundle.run_id or None,
                probability=float(item.probability),
                risk_band=str(item.risk_band),
                metadata=metadata,
            )
        )
    return logs


def create_app(
    *,
    feature_store: FeatureStore | None = None,
    model_registry: ModelRegistry | None = None,
    settings: InferenceSettings | None = None,
    metrics: InferenceMetrics | None = None,
    prediction_sink: PredictionSink | None = None,
) -> FastAPI:
    """Build and configure the FastAPI Inference Service."""
    resolved_settings = settings or InferenceSettings.from_env()
    resolved_metrics = metrics or InferenceMetrics()
    app_version = _resolve_package_version()

    resolved_store = (
        feature_store
        if feature_store is not None
        else _build_default_feature_store(resolved_settings)
    )
    resolved_registry = (
        model_registry
        if model_registry is not None
        else _build_default_model_registry(resolved_settings)
    )
    consumer = FeatureConsumer(resolved_store)
    loader = ModelLoader(
        resolved_registry,
        resolution_mode=resolved_settings.model_resolution_mode,
    )
    resolved_sink: PredictionSink = (
        prediction_sink
        if prediction_sink is not None
        else JsonlPredictionSink(resolved_settings.online_sink_dir)
    )
    active_model_labels: dict[str, tuple[str, str, str]] = {}

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if resolved_settings.preload_models:
            try:
                loaded = loader.reload()
                for bundle in loaded.values():
                    _record_loaded_model_gauge(resolved_metrics, bundle, active_model_labels)
                logger.info("Preloaded %d model(s) from registry.", len(loaded))
            except Exception as exc:  # pragma: no cover - defensive startup log
                logger.warning("Model preload skipped due to error: %s", exc)
        yield

    app = FastAPI(
        title="Financial ML Inference API",
        description=(
            "ONNX Inference API consuming Shared FeatureStore and ModelRegistry ports "
            "with structured PredictionLog persistence and Prometheus/Grafana observability."
        ),
        version=app_version,
        lifespan=lifespan,
    )
    app.state.settings = resolved_settings
    app.state.feature_consumer = consumer
    app.state.model_loader = loader
    app.state.metrics = resolved_metrics
    app.state.prediction_sink = resolved_sink

    @app.middleware("http")
    async def prometheus_http_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        method = request.method
        in_progress_label = _route_label(request)
        resolved_metrics.http_requests_in_progress.labels(
            method=method,
            endpoint=in_progress_label,
        ).inc()
        start = time.perf_counter()
        status_code = "500"
        try:
            response = await call_next(request)
            response.headers.setdefault("X-Content-Type-Options", "nosniff")
            response.headers.setdefault("X-Frame-Options", "DENY")
            response.headers.setdefault("Cache-Control", "no-store")
            response.headers.setdefault("Cross-Origin-Resource-Policy", "same-origin")
            status_code = str(response.status_code)
            return response
        finally:
            elapsed = time.perf_counter() - start
            endpoint = _route_label(request)
            resolved_metrics.http_requests_in_progress.labels(
                method=method,
                endpoint=in_progress_label,
            ).dec()
            resolved_metrics.http_requests_total.labels(
                method=method,
                endpoint=endpoint,
                status_code=status_code,
            ).inc()
            status_class = (
                f"{status_code[0]}xx" if status_code and status_code[0].isdigit() else "unknown"
            )
            resolved_metrics.http_request_duration_seconds.labels(
                method=method,
                endpoint=endpoint,
                status_class=status_class,
            ).observe(elapsed)

    known_model_names = frozenset(list_known_domain_models().keys())

    def _safe_metric_model_label(model_name: str | None) -> str:
        if model_name is None:
            return "all"
        if model_name in known_model_names or model_name in active_model_labels:
            return model_name
        return "unknown"

    def _execute_reload(model_name: str | None) -> ReloadResponse:
        target_label = _safe_metric_model_label(model_name)
        try:
            reloaded = loader.reload(model_name=model_name)
        except ValueError as exc:
            resolved_metrics.model_reloads_total.labels(
                model_name="invalid", outcome="invalid"
            ).inc()
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except LookupError as exc:
            resolved_metrics.model_reloads_total.labels(
                model_name=target_label, outcome="not_found"
            ).inc()
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Model reload failed for %s", target_label)
            resolved_metrics.model_reloads_total.labels(
                model_name=target_label, outcome="error"
            ).inc()
            raise HTTPException(status_code=500, detail="Failed to reload model.") from exc

        for bundle in reloaded.values():
            _record_loaded_model_gauge(resolved_metrics, bundle, active_model_labels)
            resolved_metrics.model_reloads_total.labels(
                model_name=bundle.model_name, outcome="success"
            ).inc()

        return ReloadResponse(
            reloaded={name: bundle.version for name, bundle in reloaded.items()},
            total_reloaded=len(reloaded),
        )

    def _execute_predict(model_name: str, payload: PredictRequest) -> PredictResponse:
        total_start = time.perf_counter()
        if payload.low_risk_max >= payload.medium_risk_max:
            raise HTTPException(
                status_code=422,
                detail="low_risk_max must be strictly less than medium_risk_max.",
            )
        if not payload.entities and not payload.features:
            raise HTTPException(
                status_code=422,
                detail="Provide either 'entities' (FeatureStore lookup) or 'features' (inline).",
            )

        try:
            bundle = loader.get_model(model_name)
            _record_loaded_model_gauge(resolved_metrics, bundle, active_model_labels)
        except ValueError as exc:
            resolved_metrics.errors_total.labels(
                model_name="invalid", error_type="InvalidModelName"
            ).inc()
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except LookupError as exc:
            resolved_metrics.errors_total.labels(
                model_name=_safe_metric_model_label(model_name), error_type="ModelNotFound"
            ).inc()
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Failed to load model %s", _safe_metric_model_label(model_name))
            resolved_metrics.errors_total.labels(
                model_name=_safe_metric_model_label(model_name), error_type=type(exc).__name__
            ).inc()
            raise HTTPException(status_code=500, detail="Failed to load model.") from exc

        spec, ai_class, feature_group = _resolve_prediction_context(consumer, bundle)

        feature_start = time.perf_counter()
        feature_source: FeatureRetrievalSource | Literal["inline"]
        entity_echo: list[dict[str, Any]]
        try:
            if payload.entities:
                features_df, feature_source = consumer.fetch_features_for_entities(
                    model_name,
                    payload.entities,
                    feature_overrides=payload.feature_overrides,
                )
                if spec is None:
                    raise RuntimeError(f"Domain specification missing for model '{model_name}'.")
                entity_echo = [
                    {k: str(features_df.at[idx, k]) for k in spec.entity_keys if k in features_df}
                    for idx in range(len(features_df))
                ]
            else:
                if payload.feature_overrides is not None:
                    raise ValueError(
                        "feature_overrides is only supported with 'entities' lookup."
                    )
                if payload.features is None:
                    raise ValueError("Either 'entities' or 'features' must be provided.")
                feature_source = "inline"
                features_df = pd.DataFrame(payload.features)
                entity_echo = [{"row_index": idx} for idx in range(len(features_df))]
        except (KeyError, ValueError) as exc:
            resolved_metrics.errors_total.labels(
                model_name=model_name, error_type=type(exc).__name__
            ).inc()
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Feature retrieval failed for %s", model_name)
            resolved_metrics.errors_total.labels(
                model_name=model_name, error_type=type(exc).__name__
            ).inc()
            raise HTTPException(status_code=503, detail="Feature retrieval failed.") from exc
        feature_elapsed = time.perf_counter() - feature_start
        resolved_metrics.stage_duration_seconds.labels(
            model_name=model_name, stage="feature_fetch"
        ).observe(feature_elapsed)

        infer_start = time.perf_counter()
        try:
            probs = loader.predict_probabilities(bundle, features_df)
        except ValueError as exc:
            resolved_metrics.errors_total.labels(
                model_name=model_name, error_type=type(exc).__name__
            ).inc()
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("ONNX inference failed for %s", model_name)
            resolved_metrics.errors_total.labels(
                model_name=model_name, error_type=type(exc).__name__
            ).inc()
            raise HTTPException(status_code=500, detail="Inference execution failed.") from exc
        infer_elapsed = time.perf_counter() - infer_start
        resolved_metrics.stage_duration_seconds.labels(
            model_name=model_name, stage="onnx_inference"
        ).observe(infer_elapsed)

        items: list[PredictionItem] = []
        for idx, raw_prob in enumerate(probs):
            prob = float(raw_prob)
            pred_class = 1 if prob >= payload.decision_threshold else 0
            band = assign_risk_band(
                prob,
                low_max=payload.low_risk_max,
                medium_max=payload.medium_risk_max,
            )
            items.append(
                PredictionItem(
                    entity=entity_echo[idx],
                    probability=prob,
                    predicted_class=pred_class,
                    risk_band=band,
                )
            )
            resolved_metrics.predictions_total.labels(
                model_name=bundle.model_name,
                model_version=str(bundle.version),
                predicted_class=str(pred_class),
                risk_band=band,
            ).inc()
            resolved_metrics.prediction_probability.labels(model_name=bundle.model_name).observe(
                prob
            )

        scored_at_dt = datetime.now(UTC)
        scored_at_iso = scored_at_dt.isoformat()
        try:
            logs = _build_prediction_logs(
                bundle=bundle,
                spec=spec,
                ai_class=ai_class,
                feature_group=feature_group,
                feature_source=feature_source,
                scored_at_dt=scored_at_dt,
                items=items,
            )
            written = resolved_sink.write_logs(bundle.model_name, logs)
            resolved_metrics.prediction_sink_records_total.labels(
                model_name=bundle.model_name, outcome="success"
            ).inc(written)
        except Exception:
            logger.exception("Failed to write online predictions to sink for %s", bundle.model_name)
            resolved_metrics.prediction_sink_records_total.labels(
                model_name=bundle.model_name, outcome="error"
            ).inc(len(items))

        total_elapsed = time.perf_counter() - total_start
        resolved_metrics.stage_duration_seconds.labels(
            model_name=model_name, stage="total"
        ).observe(total_elapsed)

        return PredictResponse(
            model_name=bundle.model_name,
            model_version=bundle.version,
            model_status=bundle.status,
            run_id=bundle.run_id,
            ai_system_class=ai_class,
            feature_source=feature_source,
            predictions=items,
            latency_ms=round(total_elapsed * 1000.0, 3),
            scored_at=scored_at_iso,
        )

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        return HealthResponse(version=app_version)

    @app.get("/ready", response_model=ReadyResponse, tags=["system"])
    def ready() -> ReadyResponse:
        fs_status = consumer.feature_store_status()
        fs_ready = bool(fs_status["ready"])
        groups = cast(dict[str, str | None], fs_status["feature_groups"])
        loaded_count = len(loader.list_loaded())
        return ReadyResponse(
            ready=fs_ready,
            feature_store_ready=fs_ready,
            models_loaded=loaded_count,
            registry_backend=loader.registry_backend,
            resolution_mode=loader.resolution_mode,
            feature_groups=groups,
        )

    @app.get("/metrics", tags=["monitoring"])
    def prometheus_metrics() -> Response:
        payload, content_type = resolved_metrics.render_prometheus()
        return Response(content=payload, media_type=content_type)

    @app.get("/models", response_model=ModelsListResponse, tags=["models"])
    def list_models() -> ModelsListResponse:
        loaded = loader.list_loaded()
        items: list[ModelInfoResponse] = []
        for model_name, spec in list_known_domain_models().items():
            bundle = loaded.get(model_name)
            items.append(
                ModelInfoResponse(
                    model_name=model_name,
                    store_type=spec.store_type,
                    domain=spec.domain,
                    feature_groups=list(spec.feature_groups),
                    entity_keys=list(spec.entity_keys),
                    loaded=bundle is not None,
                    model_version=bundle.version if bundle else None,
                    status=bundle.status if bundle else None,
                    run_id=bundle.run_id if bundle else None,
                    feature_schema_hash=bundle.feature_schema_hash if bundle else None,
                    loaded_at=bundle.loaded_at if bundle else None,
                    metrics=dict(bundle.metrics) if bundle else {},
                )
            )
        return ModelsListResponse(
            resolution_mode=loader.resolution_mode,
            registry_backend=loader.registry_backend,
            models=items,
        )

    @app.post("/reload-models", response_model=ReloadResponse, tags=["models"])
    def reload_models_canonical(
        model_name: str | None = Query(default=None, description="Optional single model to reload"),
    ) -> ReloadResponse:
        return _execute_reload(model_name)

    @app.post("/models/reload", response_model=ReloadResponse, tags=["models"])
    def reload_models(
        model_name: str | None = Query(default=None, description="Optional single model to reload"),
    ) -> ReloadResponse:
        return _execute_reload(model_name)

    @app.get(
        "/models/{model_name}/sample-entities",
        response_model=SampleEntitiesResponse,
        tags=["models"],
    )
    def get_sample_entities(
        model_name: str,
        limit: int = Query(default=5, ge=1, le=50),
    ) -> SampleEntitiesResponse:
        try:
            spec = consumer.get_domain_spec(model_name)
            samples = consumer.sample_entities(model_name, limit=limit)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return SampleEntitiesResponse(
            model_name=model_name,
            entity_keys=list(spec.entity_keys),
            samples=samples,
        )

    @app.post("/predict/batch/credit-risk", tags=["inference"])
    def predict_batch_credit_risk(
        payload: BatchCreditRiskRequest | None = None,
    ) -> dict[str, object]:
        req = payload or BatchCreditRiskRequest()
        try:
            cfg = load_credit_risk_config(
                resolved_settings.credit_risk_config_path,
                output_dir_override=resolved_settings.prediction_output_dir,
            )
            if req.decision_threshold is not None:
                cfg = replace(cfg, decision_threshold=req.decision_threshold)
            resolution: ModelResolutionMode = (
                req.model_resolution
                if req.model_resolution is not None
                else resolved_settings.model_resolution_mode
            )
            scorer = CreditRiskBatchScorer(
                feature_store=resolved_store,
                model_registry=resolved_registry,
                config=cfg,
                model_resolution=resolution,
            )
            result = scorer.score()
        except (FileNotFoundError, RuntimeError, ValueError) as exc:
            resolved_metrics.batch_runs_total.labels(
                model_name="credit_risk_batch", outcome="error"
            ).inc()
            resolved_metrics.errors_total.labels(
                model_name="credit_risk_batch", error_type=type(exc).__name__
            ).inc()
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        resolved_metrics.batch_runs_total.labels(
            model_name=result.model_name, outcome="success"
        ).inc()
        resolved_metrics.batch_rows_scored.labels(model_name=result.model_name).set(
            float(result.rows_scored)
        )
        return result.to_dict()

    @app.post("/predict", response_model=PredictResponse, tags=["inference"])
    def predict_default(payload: PredictRequest) -> PredictResponse:
        target_model = payload.model_name or resolved_settings.default_model_name
        return _execute_predict(target_model, payload)

    @app.post("/predict/{model_name}", response_model=PredictResponse, tags=["inference"])
    def predict(model_name: str, payload: PredictRequest) -> PredictResponse:
        return _execute_predict(model_name, payload)

    return app


def get_app() -> FastAPI:
    """Factory entrypoint for uvicorn (`--factory fti_pipelines.inference.api.app:get_app`)."""
    return create_app()
