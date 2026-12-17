# Inference Pipeline Data Flow

Defines the data flow boundaries, AI system class determination, and input/output contracts for the **Inference Pipeline** in the FTI (Feature/Training/Inference) architecture.

## Scope and Role

Per [GLOSSARY.md](../../GLOSSARY.md) and [ADR 0001](../adr/0001-fti-pipeline-architecture-decision.md), the **Inference Pipeline** is an independent pipeline that reads precomputed features from the **Feature Store** (`online store`) and a **trained model version** from the **Model Registry**, and outputs **predictions** and **prediction logs**.

### Boundary Rules

- **Reads from:**
  - Feature Store (**online store** for low-latency precomputed features; **vector index / vector store** for embedding lookups in agentic/retrieval workflows; **offline store** when running scheduled **batch** inference).
  - **Model Registry** (versioned trained model artifact and input feature schema/signature).
- **Writes to:** **Predictions** (to applications, end users, or an inference store) and **prediction logs** (for monitoring, auditing, and feedback).
- **Must NOT:**
  - Read raw data sources directly or recompute features inline (owned by the Feature Pipeline).
  - Train models or write model artifacts to the Model Registry (owned by the Training Pipeline).
  - Hardcode local/ad-hoc model file paths instead of resolving a registered model version from the Model Registry.

## Data Flow Diagram

```
Feature Store (Online Store) ──┐
                               ├──▶ ┌────────────────────┐ ──▶ Predictions
Model Registry (Model Version) ┘    │ Inference Pipeline │
                                    └─────────┬──────────┘
                                              │
                                              ▼
                                       Prediction Logs
```

## AI System Class Determination

Per [GLOSSARY.md](../../GLOSSARY.md) and [SPEC-FTI-MIGRATION.md](../../SPEC-FTI-MIGRATION.md), the **Inference Pipeline** execution model determines which of the four AI system classes the FTI System implements:

| AI System Class | Trigger / Execution Pattern | Feature Store Read Pattern | Prediction Output Target |
| --- | --- | --- | --- |
| **Real-time (interactive)** | Synchronous request in response to user/application input | **Online store** (low-latency row-oriented lookup by entity key) | Direct response payload to caller + prediction logs |
| **Agentic workflows** | Autonomous goal achievement using LLMs and tools | **Online store** and/or **vector index** (also referred to as **vector store**) | Agent actions/responses + prediction logs |
| **Batch** | Scheduled inference job over a bounded dataset | **Offline store** (columnar batch features) or precomputed feature batch | Predictions written to an inference store + prediction logs |
| **Stream processing** | Continuous event-driven inference without user input | **Online store** (low-latency lookup) paired with stream events | Downstream event stream/sink + prediction logs |

Every Inference Pipeline must explicitly declare its **AI system class** so stakeholders, latency SLAs, and Feature Store tier dependencies stay aligned.

## Input/Output Contracts

### Input Contract (Online Store + Model Registry)

| Field / Property | Requirement |
| --- | --- |
| **Feature source** | Feature Store — **online store** (or **offline store** for batch; **vector index** for embeddings) |
| **Model source** | **Model Registry** — registered model name and resolved version/stage |
| **Request / lookup key** | Entity key(s) (plus optional request-time context) used to fetch precomputed features |
| **Schema validation** | Retrieved feature DataFrame/vector must match the model's registered input schema/signature before scoring |

### Output Contract (Predictions + Prediction Logs)

| Field / Property | Requirement |
| --- | --- |
| **Predictions** | Typed prediction output matching the downstream consumer or inference store contract |
| **Prediction logs** | Structured log record containing prediction value(s), entity key(s), timestamp, and resolved **model version** |
| **AI system class** | Explicit classification (`real-time`, `agentic`, `batch`, or `stream`) declared by the pipeline |
| **Traceability** | Every prediction must be traceable to the exact registered model version used to produce it |

## Related

- [GLOSSARY.md](../../GLOSSARY.md): Canonical definitions for Inference Pipeline, Feature Store (`online store`, `offline store`, `vector index`), Model Registry, and AI System Classes.
- [ADR 0001](../adr/0001-fti-pipeline-architecture-decision.md): Full FTI decomposition decision.
- [ADR 0005](../adr/0005-inference-pipeline-data-flow-boundaries.md): Inference pipeline data flow boundary decision.
- [Feature Pipeline Data Flow](feature-pipeline.md): Upstream producer of Feature Store features.
- [Training Pipeline Data Flow](training-pipeline.md): Upstream producer of versioned models in the Model Registry.
- [SPEC-FTI-MIGRATION.md](../../SPEC-FTI-MIGRATION.md): User stories #3 and #6, implementation decisions, and inference pipeline testing decisions.
