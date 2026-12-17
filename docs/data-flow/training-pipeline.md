# Training Pipeline Data Flow

Defines the data flow boundaries, model lifecycle management, and input/output contracts for the **Training Pipeline** in the FTI (Feature/Training/Inference) architecture.

## Scope and Role

Per [GLOSSARY.md](../../GLOSSARY.md) and [ADR 0001](../adr/0001-fti-pipeline-architecture-decision.md), the **Training Pipeline** is an independent pipeline that reads historical feature data from the **Feature Store** (`offline store`), trains a model, and writes the **trained model version** (with metrics and assets) to the **Model Registry**.

### Boundary Rules

- **Reads from:** Feature Store (**offline store** tier only).
- **Writes to:** **Model Registry** (versioned model artifact, metrics, and metadata/assets).
- **Must NOT:**
  - Read raw data sources directly or duplicate feature computation (owned by the Feature Pipeline).
  - Read from the **online store** (reserved for low-latency inference and agents).
  - Serve predictions or write prediction logs (owned by the Inference Pipeline).
  - Persist models to hardcoded local/ad-hoc paths instead of registering versioned models in the Model Registry.

## Data Flow Diagram

```
Feature Store (Offline Store)
       │
       ▼  (Point-in-time feature dataset)
┌───────────────────┐
│ Training Pipeline │
└─────────┬─────────┘
          │
          ▼  (Versioned model + metrics + assets)
┌───────────────────┐
│  Model Registry   │
└───────────────────┘
```

## Model Lifecycle Management

All model training runs must participate in structured model lifecycle management through the **Model Registry**:

1. **Model Versioning**
   - Every training run produces an immutable, uniquely versioned model entry (e.g., semantic or monotonically increasing version `v1`, `v2`, ...) under a registered model name.
   - Model versions are never overwritten in place; retraining creates a new version.

2. **Metrics Tracking**
   - Each registered model version records quantitative evaluation metrics (e.g., accuracy, F1, RMSE, AUC, or domain-specific loss/metrics) computed on a held-out validation/test split.
   - Hyperparameters and training configuration are logged alongside metrics for reproducibility and comparison across versions.

3. **Lineage and Artifacts**
   - Each model version stores the serialized model artifact, expected input feature schema/signature, and lineage metadata linking back to the offline store feature group/version and training time window.
   - Downstream Inference Pipelines resolve models by registered name and version/stage from the Model Registry rather than hardcoded paths.

## Input/Output Contracts

### Input Contract (Offline Store)

| Field / Property | Requirement |
| --- | --- |
| **Source** | Feature Store — **offline store** (columnar historical feature storage) |
| **Payload** | Feature data / DataFrame joined with target labels for the training window |
| **Required columns** | Entity key(s), event timestamp, feature columns matching the registered feature schema, and target label column |
| **Point-in-time correctness** | Features must be retrieved as of the event timestamp to prevent data leakage |
| **Time window / split** | Explicit training and evaluation time bounds (`start_time`, `end_time`) |

### Output Contract (Model Registry)

| Field / Property | Requirement |
| --- | --- |
| **Destination** | **Model Registry** |
| **Model artifact** | Serialized, reproducible trained model artifact |
| **Model version** | Unique, immutable version identifier registered under the model name |
| **Metrics** | Tracked evaluation metrics dictionary (non-empty, comparable across versions) |
| **Input schema / signature** | Expected feature names and types required for inference validation |
| **Lineage metadata** | References to source feature group/version, training window, and training run parameters |

## Related

- [GLOSSARY.md](../../GLOSSARY.md): Canonical definitions for Training Pipeline, Feature Store (`offline store`), Model Registry, and FTI System.
- [ADR 0001](../adr/0001-fti-pipeline-architecture-decision.md): Full FTI decomposition decision.
- [ADR 0004](../adr/0004-training-pipeline-data-flow-boundaries.md): Training pipeline data flow boundary decision.
- [Feature Pipeline Data Flow](feature-pipeline.md): Upstream producer of offline store features.
- [SPEC-FTI-MIGRATION.md](../../SPEC-FTI-MIGRATION.md): User story #2, implementation decisions, and training pipeline testing decisions.
