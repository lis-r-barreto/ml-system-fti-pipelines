"""FastAPI Real-Time Inference Service package (`AI System Class = real-time`)."""

from fti_pipelines.inference.api.app import InferenceSettings, create_app, get_app
from fti_pipelines.inference.api.metrics import InferenceMetrics

__all__ = [
    "InferenceMetrics",
    "InferenceSettings",
    "create_app",
    "get_app",
]
