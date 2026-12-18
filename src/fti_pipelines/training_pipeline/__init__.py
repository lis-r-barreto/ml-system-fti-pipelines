"""Training Pipeline connector reading from offline Feature Store and writing to Model Registry."""

from fti_pipelines.training_pipeline.connector import (
    TrainedModelResult,
    TrainingPipelineConnector,
)

__all__ = [
    "TrainedModelResult",
    "TrainingPipelineConnector",
]
