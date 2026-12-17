# 0005-inference-pipeline-data-flow-boundaries.md

## Status: Accepted

## Context
Following [ADR 0001](0001-fti-pipeline-architecture-decision.md) (full FTI decomposition), the Inference Pipeline must be decoupled from feature computation and model training. Without explicit boundaries, inference services tend to recompute features inline (causing training/serving skew), load unversioned models from hardcoded paths, or omit prediction logs and AI system class declarations.

## Decision Point
How to define the Inference Pipeline's read/write boundaries, AI system class determination, and input/output contracts.

## Alternatives Considered
1. **Strict Feature-Store-and-Model-Registry boundary:** Inference Pipeline reads precomputed features from the Feature Store (`online store`, plus `vector index` / `offline store` where dictated by the AI system class) and versioned models from the Model Registry, writing predictions, prediction logs, and declaring its AI system class.
2. **Inline feature computation in inference:** Compute features from raw data at request time. Duplicates Feature Pipeline logic and introduces training/serving skew.
3. **Hardcoded model paths without prediction logs:** Load static model files directly and skip structured logging. Breaks model lifecycle management and prediction traceability.

## Decision
**Adopt strict Feature-Store-and-Model-Registry inference boundaries** as specified in [docs/data-flow/inference-pipeline.md](../data-flow/inference-pipeline.md):
- **Reads from:** Feature Store (**online store** for low-latency features; **vector index** or **offline store** as required by the AI system class) and **Model Registry** (versioned trained model and input signature).
- **Writes to:** **Predictions** and structured **prediction logs** (including the resolved model version).
- **AI system class determination:** The Inference Pipeline explicitly declares whether it implements `real-time`, `agentic`, `batch`, or `stream` processing.

## Consequences
- **Positive:** Eliminates training/serving skew, ensures every prediction is traceable to a registered model version, and clarifies SLA and infrastructure expectations via the declared AI system class for implementing the Inference Pipeline connector (#9).
- **Negative:** Requires low-latency access to the online store and Model Registry availability at startup or refresh time.
- **Risk:** Mitigated by schema/signature validation before scoring and external behavior tests verifying predictions, prediction logs, and AI system class determination.

## Related
- [GLOSSARY.md](../../GLOSSARY.md): Domain terms definition
- [ADR 0001](0001-fti-pipeline-architecture-decision.md): Full FTI decomposition decision
- [ADR 0003](0003-feature-pipeline-data-flow-boundaries.md): Feature pipeline data flow boundaries
- [ADR 0004](0004-training-pipeline-data-flow-boundaries.md): Training pipeline data flow boundaries
- [docs/data-flow/inference-pipeline.md](../data-flow/inference-pipeline.md): Detailed data flow, AI system classes, and input/output contracts
- [SPEC-FTI-MIGRATION.md](../../SPEC-FTI-MIGRATION.md): User stories #3 and #6 and implementation decisions
