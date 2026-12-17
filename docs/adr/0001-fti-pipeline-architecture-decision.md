# 0001-fti-pipeline-architecture-decision.md

## Status: Superseded by [ADR 0006](0006-modular-monolith-fti-migration-architecture.md)

## Context
We are migrating the existing ML pipelines in ml-system-pipelines to the FTI (Feature/Training/Inference) pipeline architecture as defined by Hopsworks. The current repositories (ml-system-feature-pipeline, ml-system-training-pipeline, ml-system-inference-pipeline) appear to already have FTI-style decomposition, but need to be formalized and connected via the shared data layer: the feature store (online store, offline store, and vector index / vector store) and the model registry.

## Decision Point
Whether to implement:
1. **Full FTI decomposition**: Three completely independent pipelines connecting via feature store and model registry
2. **Modular monolith**: Single codebase with modular FTI-style components but tighter integration
3. **Hybrid approach**: Some FTI elements with integrated components

## Considerations
Based on the user's requirements:
- **Target architecture**: Full FTI decomposition (user confirmed)
- **Current state**: Repositories already use FTI-style pipelines
- **Key business requirement**: Model lifecycle management (versioned models in registry)
- **Expected outcome**: Modularity, feature reusability, clear data flow boundaries

## Alternatives Considered
1. **Full FTI decomposition**: Maximum modularity, requires feature store and model registry infrastructure, enables team specialization
2. **Modular monolith**: Simpler deployment, less infrastructure overhead, but less clear separation of concerns
3. **No decomposition**: Maintain existing structure, but lose FTI benefits (feature reuse, model versioning, clear boundaries)

## Decision
**Choose full FTI decomposition** - This provides:
- Clear data flow boundaries between pipelines
- Feature reusability across training and inference
- Model lifecycle management via the model registry
- Support for all four AI system classes (real-time, agentic, batch, stream)
- Modular codebase that aligns with the team's goals

## Consequences
- **Positive**: Feature sharing, model versioning, clear ownership, scalability
- **Negative**: Requires feature store and model registry infrastructure, more initial setup complexity
- **Risk**: Mitigated by starting with the existing FTI-style pipelines and formalizing the connections

## Related
- GLOSSARY.md: Domain terms definition
- SPEC-FTI-MIGRATION.md: Migration specification and data-flow boundaries
- Decision supports the migration to feature/migrate-fti-pipelines branch
- [ADR 0006](0006-modular-monolith-fti-migration-architecture.md): Superseding decision adopting a modular monolith codebase with decoupled FTI runtimes
