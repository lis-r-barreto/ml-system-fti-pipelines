# 0003-feature-pipeline-data-flow-boundaries.md

## Status: Accepted

## Context
Following [ADR 0001](0001-fti-pipeline-architecture-decision.md) (full FTI decomposition), the Feature Pipeline must be decoupled from the Training Pipeline and Inference Pipeline through the shared data layer. Without explicit data flow boundaries and input/output contracts, feature computation risks being duplicated in training or inference code, or bypassing the Feature Store's online and offline tiers.

## Decision Point
How to define the Feature Pipeline's read/write boundaries, ingestion modes, and input/output contracts across the Feature Store tiers.

## Alternatives Considered
1. **Strict dual-tier Feature Store boundary (raw data → Feature Pipeline → online store + offline store):** Feature Pipeline is the sole writer of computed features to both the online store and offline store, supporting both backfill and production ingestion with explicit DataFrame/schema contracts.
2. **Offline-only Feature Pipeline:** Write only to the offline store and require downstream pipelines to copy or recompute features for online inference. Increases latency and risks training/serving skew.
3. **Unbounded pipeline outputs:** Allow the Feature Pipeline to also write directly to the Model Registry or serve predictions. Violates FTI separation of concerns.

## Decision
**Adopt strict dual-tier Feature Store boundaries** as specified in [docs/data-flow/feature-pipeline.md](../data-flow/feature-pipeline.md):
- **Reads from:** Raw data sources only.
- **Writes to:** Feature Store (`online store` and `offline store` tiers) using a single reusable feature computation path.
- **Ingestion modes:** Supports both **backfill** (bounded historical recomputation) and **production** (incremental/scheduled or streaming) ingestion.
- **Contracts:** Enforces explicit input contracts (entity keys, event timestamps, validated raw schema) and output contracts (versioned feature DataFrame schema written to online and offline stores).

## Consequences
- **Positive:** Prevents training/serving skew, ensures feature reusability across Training and Inference Pipelines, and gives clear acceptance criteria for implementing the Feature Pipeline connector (#7).
- **Negative:** Requires maintaining idempotent writes for backfill and keeping online/offline store schemas synchronized.
- **Risk:** Mitigated by schema validation before writes and external behavior tests verifying both store tiers.

## Related
- [GLOSSARY.md](../../GLOSSARY.md): Domain terms definition
- [ADR 0001](0001-fti-pipeline-architecture-decision.md): Full FTI decomposition decision
- [docs/data-flow/feature-pipeline.md](../data-flow/feature-pipeline.md): Detailed data flow and input/output contracts
- [SPEC-FTI-MIGRATION.md](../../SPEC-FTI-MIGRATION.md): User stories #1 and #7
