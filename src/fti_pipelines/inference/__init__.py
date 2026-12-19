"""Inference Pipeline module (Real-Time FastAPI/ONNX & Batch Scorer)."""

from fti_pipelines.inference.api.app import InferenceSettings, create_app, get_app
from fti_pipelines.inference.api.metrics import InferenceMetrics
from fti_pipelines.inference.batch.credit_risk_scorer import (
    BatchCreditRiskConfig,
    BatchInferenceResult,
    CreditRiskBatchScorer,
    assign_risk_band,
    load_credit_risk_config,
    run_batch_inference,
)
from fti_pipelines.inference.batch.pipeline import run_domain_batch_inference
from fti_pipelines.inference.domains import (
    INFERENCE_DOMAIN_REGISTRY,
    InferenceDomainSpec,
    ServingMode,
    list_inference_domain_specs,
    resolve_inference_domain_by_model,
    resolve_inference_domain_spec,
)
from fti_pipelines.inference.feature_consumer import FeatureConsumer, FeatureRetrievalSource
from fti_pipelines.inference.model_loader import (
    LoadedModelBundle,
    ModelLoader,
    extract_positive_probabilities,
    list_known_domain_models,
)
from fti_pipelines.inference.prediction_sink import (
    JsonlPredictionSink,
    OnlinePredictionSink,
    PredictionSink,
)

__all__ = [
    "INFERENCE_DOMAIN_REGISTRY",
    "BatchCreditRiskConfig",
    "BatchInferenceResult",
    "CreditRiskBatchScorer",
    "FeatureConsumer",
    "FeatureRetrievalSource",
    "InferenceDomainSpec",
    "InferenceMetrics",
    "InferenceSettings",
    "JsonlPredictionSink",
    "LoadedModelBundle",
    "ModelLoader",
    "OnlinePredictionSink",
    "PredictionSink",
    "ServingMode",
    "assign_risk_band",
    "create_app",
    "extract_positive_probabilities",
    "get_app",
    "list_inference_domain_specs",
    "list_known_domain_models",
    "load_credit_risk_config",
    "resolve_inference_domain_by_model",
    "resolve_inference_domain_spec",
    "run_batch_inference",
    "run_domain_batch_inference",
]
