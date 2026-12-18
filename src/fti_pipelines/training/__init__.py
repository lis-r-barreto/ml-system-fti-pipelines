"""Training Pipeline module (T): LightGBM-to-ONNX, promotion gates, and MLflow 3 lineage."""

from __future__ import annotations

from fti_pipelines.training.config import TrainingConfig, load_training_config
from fti_pipelines.training.domains import (
    TRAINING_DOMAIN_REGISTRY,
    TrainingDomainSpec,
    list_training_domain_specs,
    resolve_training_domain_spec,
)
from fti_pipelines.training.gates import (
    CohortSliceMetrics,
    CreditRiskGateConfig,
    CreditRiskGateResult,
    ValueSkewConfig,
    ValueSkewFinding,
    ValueSkewReport,
    assign_income_tier,
    check_value_skew,
    evaluate_credit_risk_gate,
)
from fti_pipelines.training.pipeline import TrainingPipeline, TrainingResult, main, run_training

__all__ = [
    "TRAINING_DOMAIN_REGISTRY",
    "CohortSliceMetrics",
    "CreditRiskGateConfig",
    "CreditRiskGateResult",
    "TrainingConfig",
    "TrainingDomainSpec",
    "TrainingPipeline",
    "TrainingResult",
    "ValueSkewConfig",
    "ValueSkewFinding",
    "ValueSkewReport",
    "assign_income_tier",
    "check_value_skew",
    "evaluate_credit_risk_gate",
    "list_training_domain_specs",
    "load_training_config",
    "main",
    "resolve_training_domain_spec",
    "run_training",
]
