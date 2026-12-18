"""Feature Pipeline module (F): causal aggregations, simulation, CSV loading, and ingestion."""

from __future__ import annotations

from fti_pipelines.feature.causal_aggs import (
    compute_card_window_aggs,
    compute_rolling_window_aggs,
    haversine_km,
)
from fti_pipelines.feature.csv_loader import (
    DEFAULT_TUTORIAL_CSV_URLS,
    TutorialCsvSources,
    download_tutorial_csvs,
    generate_incremental_from_backfill,
    has_tutorial_csvs,
    load_tutorial_csv_backfill,
)
from fti_pipelines.feature.pipeline import (
    CategoricalFeatureStats,
    DriftMetric,
    FeatureDriftFinding,
    FeatureGroupStats,
    FeatureIngestionSummary,
    FeaturePipeline,
    FeaturePipelineEvent,
    FeaturePipelineResult,
    NumericFeatureStats,
    PipelineEventType,
    compute_group_stats,
    detect_upstream_drift,
    run_feature_ingestion,
)
from fti_pipelines.feature.simulator import (
    BankingEventSimulator,
    CustomerIdentity,
    SimulatorConfig,
)

__all__ = [
    "DEFAULT_TUTORIAL_CSV_URLS",
    "BankingEventSimulator",
    "CategoricalFeatureStats",
    "CustomerIdentity",
    "DriftMetric",
    "FeatureDriftFinding",
    "FeatureGroupStats",
    "FeatureIngestionSummary",
    "FeaturePipeline",
    "FeaturePipelineEvent",
    "FeaturePipelineResult",
    "NumericFeatureStats",
    "PipelineEventType",
    "SimulatorConfig",
    "TutorialCsvSources",
    "compute_card_window_aggs",
    "compute_group_stats",
    "compute_rolling_window_aggs",
    "detect_upstream_drift",
    "download_tutorial_csvs",
    "generate_incremental_from_backfill",
    "has_tutorial_csvs",
    "haversine_km",
    "load_tutorial_csv_backfill",
    "run_feature_ingestion",
]
