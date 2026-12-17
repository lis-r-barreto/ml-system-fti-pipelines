# Feature Pipeline Data Flow

Defines the data flow boundaries, ingestion modes, and input/output contracts for the **Feature Pipeline** in the FTI (Feature/Training/Inference) architecture.

## Scope and Role

Per [GLOSSARY.md](../../GLOSSARY.md) and [ADR 0001](../adr/0001-fti-pipeline-architecture-decision.md), the **Feature Pipeline** is an independent pipeline that reads from raw data sources, computes reusable features, and writes them to the **Feature Store** (`online store` and `offline store`).

### Boundary Rules

- **Reads from:** Raw data sources only (external/upstream datasets, event streams, or batch raw tables).
- **Writes to:** Feature Store (`online store` and `offline store` tiers).
- **Must NOT:**
  - Train models or write to the **Model Registry** (owned by the Training Pipeline).
  - Serve predictions or write prediction logs (owned by the Inference Pipeline).
  - Compute features inline inside training or inference pipelines (features must be shared through the Feature Store).

## Data Flow Diagram

```
Raw Data Sources
       │
       ▼  (Backfill or Production Ingestion)
┌──────────────────┐
│ Feature Pipeline │
└──────┬─────┬─────┘
       │     │
       ▼     ▼
┌──────────┐ ┌───────────┐
│  Online  │ │  Offline  │   ← Feature Store
│  Store   │ │   Store   │
└──────────┘ └───────────┘
```

## Ingestion Modes

The Feature Pipeline supports two ingestion modes using the same feature computation logic so training and inference consume identical feature definitions:

1. **Backfill ingestion**
   - **Purpose:** Recompute historical features when feature logic, transformations, or schemas change, or when onboarding new historical time ranges.
   - **Input scope:** Bounded historical time window (`start_time`, `end_time`) over raw data sources.
   - **Output target:** Primarily populates the **offline store** (columnar store for training and batch inference) and optionally syncs latest feature values to the **online store**.
   - **Idempotency requirement:** Re-running a backfill for the same time window and feature version must overwrite or deduplicate cleanly without producing duplicate feature records.

2. **Production ingestion**
   - **Purpose:** Continuously or periodically ingest fresh raw data and materialize up-to-date features for live inference and ongoing training datasets.
   - **Input scope:** Incremental raw data (scheduled micro-batches or streaming events).
   - **Output target:** Writes to both the **online store** (row-oriented, low-latency access for inference pipelines and agents) and the **offline store** (columnar store for training models and batch inference).
   - **Freshness requirement:** Online store writes must keep feature values current within the target SLA for real-time/agentic/stream inference.

## Input/Output Contracts

### Input Contract (Raw Data Sources)

| Field / Property | Requirement |
| --- | --- |
| **Source** | Raw data sources (batch tables, files, or event streams) |
| **Schema** | Validated raw schema with required entity keys and event timestamps |
| **Time window / mode** | Explicit ingestion mode (`production` or `backfill`) with `start_time`/`end_time` for backfill |
| **Entity key(s)** | Non-null primary entity identifier(s) required for feature lookup and joining |
| **Event timestamp** | Valid timestamp used for point-in-time correctness and windowing |

### Output Contract (Feature Data / DataFrame)

| Field / Property | Requirement |
| --- | --- |
| **Payload** | Reusable feature data / DataFrame conforming to a versioned feature group schema |
| **Required columns** | Entity key(s), event timestamp, and computed feature columns |
| **Destination — Online store** | Latest feature values per entity key, row-oriented for low-latency lookup |
| **Destination — Offline store** | Historical feature records appended/upserted in columnar storage for point-in-time training reads |
| **Schema integrity** | Output DataFrame schema must match the registered feature schema before write; invalid records fail fast rather than corrupting the Feature Store |

## Related

- [GLOSSARY.md](../../GLOSSARY.md): Canonical definitions for Feature Pipeline, Feature Store (`online store`, `offline store`, `vector index`), Training Pipeline, and Inference Pipeline.
- [ADR 0001](../adr/0001-fti-pipeline-architecture-decision.md): Full FTI decomposition decision.
- [ADR 0003](../adr/0003-feature-pipeline-data-flow-boundaries.md): Feature pipeline data flow boundary decision.
- [SPEC-FTI-MIGRATION.md](../../SPEC-FTI-MIGRATION.md): User stories #1 and #7 and feature pipeline testing decisions.
