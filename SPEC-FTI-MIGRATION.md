## Problem Statement

The ml-system-pipelines repositories contain ML pipelines that follow an FTI (Feature/Training/Inference)-style architecture, but lack formal documentation, clear data flow boundaries, and structured connections via the shared data layer (feature store and model registry). The team needs to migrate/ formalize these pipelines to ensure: consistent feature reusability across training and inference, proper model lifecycle management with versioning, and clear separation of concerns between the three pipeline types. Without this formalization, the team faces risks of duplicated feature computation, inconsistent model versions, and difficulty scaling or modifying individual pipeline components.

## Solution

Formalize the FTI pipeline architecture by: (1) creating a comprehensive GLOSSARY.md with domain terminology for all FTI concepts, (2) documenting architecture decisions via ADRs, (3) establishing clear data flow boundaries between feature, training, and inference pipelines, and (4) ensuring each pipeline type produces its expected primary output (feature data, trained models, predictions) connected through the shared data layer. The migration should preserve the existing FTI-style code structure while adding the missing documentation, boundaries, and integration points.

## User Stories

1. As a data engineer, I want clear definitions of feature pipeline inputs and outputs, so that I can compute and store features consistently across the system.
2. As a data scientist, I want training pipelines to read from the feature store's offline store and write trained models to the model registry, so that I have versioned models with tracked metrics for experimentation.
3. As an ML engineer, I want inference pipelines to read precomputed features from the online feature store and trained models from the model registry, so that I can generate predictions reliably in production.
4. As a team lead, I want an architecture decision record documenting the choice of full FTI decomposition, so that new team members understand the design rationale.
5. As a DevOps engineer, I want the feature store to have online (low-latency) and offline (columnar) stores clearly defined, so that I can deploy and manage the shared data layer infrastructure.
6. As a product owner, I want to know what AI system class (real-time, agentic, batch, stream) the system implements, so that I can align expectations with stakeholders.
7. As a researcher, I want feature pipelines to support both backfill and production data ingestion, so that I can recompute features when data schemas or logic change.
8. As a contributor, I want the GLOSSARY.md to be updated inline when new terms are resolved, so that the project vocabulary stays current.
9. As a system designer, I want clear data flow boundaries between all three pipeline types, so that I can modify one pipeline without unintended side effects on others.
10. As a release manager, I want to merge completed features from feature/migrate-fti-pipelines to develop following gitflow, so that releases follow the established workflow.

## Implementation Decisions

- **Full FTI decomposition**: Choose three independent pipelines (feature, training, inference) connecting via feature store and model registry over modular monolith or no decomposition, as documented in ADR 0001.
- **GLOSSARY-first approach**: Create and maintain GLOSSARY.md with inline updates as new terms are resolved, rather than batching documentation.
- **ADR for architecture decisions**: Create architecture decision records in docs/adr/ for significant decisions (cost to change, context surprise, real trade-offs), starting with the FTI decomposition choice.
- **Data flow boundaries**: Establish clear boundaries - training reads from offline feature store + writes to model registry; inference reads from online feature store + model registry; feature pipeline reads from raw data + writes to both feature store tiers.
- **AI system class determination**: The inference pipeline design determines whether the system is real-time, agentic, batch, or stream processing.
- **Gitflow workflow**: Use the initialized gitflow (main/develop/feature/migrate-fti-pipelines) for all pipeline changes, merging completed features to develop then to main for releases.
- **Preserve existing pipeline structure**: The ml-system-feature-pipeline, ml-system-training-pipeline, and ml-system-inference-pipeline repositories already have FTI-style code; the migration focuses on formalizing documentation, boundaries, and connections rather than rewriting pipeline logic.

## Testing Decisions

- **External behavior tests**: Tests should verify pipeline outputs (feature data quality, model versioning, prediction correctness) without testing internal implementation details.
- **Feature pipeline tests**: Validate that feature computation produces expected DataFrame schemas, handles backfill correctly, and writes to both online and offline feature store tiers.
- **Training pipeline tests**: Verify that models are trained from features, metrics are tracked and versioned in the model registry, and model artifacts are persisted correctly.
- **Inference pipeline tests**: Confirm that predictions are generated from features + model, prediction logs are written, and the correct AI system class is produced.
- **Integration tests**: Test the full data flow from feature pipeline → feature store → training pipeline → model registry → inference pipeline → predictions.
- **Existing prior art**: Look for existing tests in ml-system-feature-pipeline, ml-system-training-pipeline, and ml-system-inference-pipeline directories as patterns to follow.
- **GLOSSARY consistency**: Ensure all user story actors, pipeline terminology, and architecture terms are consistent with GLOSSARY.md definitions.

## Out of Scope

- Rewriting the core pipeline logic if the existing FTI-style code already functions correctly
- Infrastructure setup for the feature store and model registry (assumed to be available or handled separately)
- Changing the fundamental pipeline output types (feature data → training → model → inference → predictions)
- Non-FTI related improvements to the ml-system-pipelines repositories
- Setting up CI/CD pipelines or deployment infrastructure
- Modifying the gitflow branch structure beyond the initial main/develop/feature setup

## Further Notes

- The existing ml-system-pipelines repositories (feature-pipeline, training-pipeline, inference-pipeline) already implement FTI-style pipelines; this spec focuses on formalizing documentation, establishing clear boundaries, and ensuring proper connections via the shared data layer.
- GLOSSARY.md and ADRs should be living documents updated as the migration progresses and new terms/decision arise.
- The four AI system classes (real-time, agentic, batch, stream) are determined by the inference pipeline design - this should be clarified early in the implementation.
- Feature reusability is the primary benefit of the FTI decomposition - ensure features computed by the feature pipeline are genuinely shared across training and inference, not duplicated.
- Model lifecycle management (versioning in the registry) is the key business requirement - all model training and inference should go through the model registry, not hardcoded model paths.
- When merging from feature/migrate-fti-pipelines to develop, follow the gitflow workflow and ensure all user stories are implemented and tested before merge.
- The spec should be published to the project issue tracker with the `ready-for-agent` triage label once completed.