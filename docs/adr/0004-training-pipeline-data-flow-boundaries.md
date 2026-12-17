# 0004-training-pipeline-data-flow-boundaries.md

## Status: Accepted

## Context
Following [ADR 0001](0001-fti-pipeline-architecture-decision.md) (full FTI decomposition), the Training Pipeline must be cleanly separated from feature engineering and inference serving. Without explicit boundaries, training code can drift into reading raw data directly, duplicating feature logic, or saving unversioned model files to hardcoded paths—breaking reproducibility and model lifecycle management.

## Decision Point
How to define the Training Pipeline's read/write boundaries, model lifecycle management requirements, and input/output contracts.

## Alternatives Considered
1. **Strict offline-store-to-model-registry boundary:** Training Pipeline reads only from the Feature Store's **offline store** and writes immutable, versioned model artifacts with tracked metrics and lineage to the **Model Registry**.
2. **Direct raw-data training:** Allow the Training Pipeline to read raw data and compute features inline. Causes feature duplication and training/serving skew.
3. **Filesystem / unversioned model outputs:** Save trained models to local or ad-hoc paths without a Model Registry. Loses version history, metric comparability, and safe promotion to inference.

## Decision
**Adopt strict offline-store-to-model-registry boundaries** as specified in [docs/data-flow/training-pipeline.md](../data-flow/training-pipeline.md):
- **Reads from:** Feature Store (**offline store** tier only) with point-in-time feature correctness.
- **Writes to:** **Model Registry** (immutable versioned model artifact, evaluation metrics, input feature schema, and lineage metadata).
- **Model lifecycle management:** Every training run creates a new version with tracked metrics and feature lineage; no hardcoded model paths.

## Consequences
- **Positive:** Guarantees feature reuse between training and inference, enforces reproducible model versioning and metrics tracking, and establishes clear contracts for implementing the Training Pipeline connector (#8).
- **Negative:** Requires Model Registry integration and point-in-time feature queries against the offline store before models can be promoted.
- **Risk:** Mitigated by enforcing input/output contracts and external behavior tests verifying model versioning, metrics tracking, and artifact persistence.

## Related
- [GLOSSARY.md](../../GLOSSARY.md): Domain terms definition
- [ADR 0001](0001-fti-pipeline-architecture-decision.md): Full FTI decomposition decision
- [ADR 0003](0003-feature-pipeline-data-flow-boundaries.md): Feature pipeline data flow boundaries
- [docs/data-flow/training-pipeline.md](../data-flow/training-pipeline.md): Detailed data flow and input/output contracts
- [SPEC-FTI-MIGRATION.md](../../SPEC-FTI-MIGRATION.md): User story #2 and implementation decisions
