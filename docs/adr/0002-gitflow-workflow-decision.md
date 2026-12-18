# 0002-gitflow-workflow-decision.md

## Status: Proposed

## Context
The ml-system-fti-pipelines repository is being migrated to the FTI (Feature/Training/Inference) pipeline architecture. The repository needs a formalized gitflow branching model to ensure all pipeline changes follow a consistent workflow, with proper branch management for feature development, releases, and hotfixes.

## Decision Point
Whether to implement gitflow using the `git flow` extension or rely on branch naming conventions and manual processes.

## Considerations
Based on the user's requirements:
- **Target architecture**: Full FTI decomposition with connected pipelines via feature store and model registry
- **Current state**: Repository has no gitflow branch structure initially (only default branch)
- **Key business requirement**: Consistent branch management for multiple independent pipelines (feature, training, inference)
- **Expected outcome**: Predictable merge patterns, clear release process, support for hotfixes and releases
- **Team structure**: Multiple teams may work on different pipeline components simultaneously

## Alternatives Considered
1. **Full gitflow**: Using the `git flow` extension with main/develop/feature/release/hotfix branches. Provides strongest branching model but requires gitflow extension installation and configuration.
2. **Branch naming conventions only**: Relying on `feature/*`, `release/*`, `hotfix/*` naming with manual merge processes. Simpler but less formalized and harder to enforce.
3. **GitHubflow**: Single branch based development with feature branches merged directly to main. Simpler but lacks clear release management and versioning boundaries.

## Decision
**Choose full gitflow implementation** - This provides:
- Clear data flow boundaries between pipeline changes
- Feature branches off `develop`, releases off `develop`, hotfixes off `main`
- Manual merge enforcement (auto-merge disabled) for all promotion PRs
- Support for all four AI system classes (real-time, agentic, batch, stream) through proper release management
- Modular codebase that aligns with the team's goals of clear ownership and scalability

Consequences:
- **Positive**: Predictable merge patterns, clear release process, hotfix support, version management via tags
- **Negative**: Requires gitflow extension, developers must run setup script on fresh clones
- **Risk**: Mitigated by documented setup script (`scripts/setup-gitflow.sh`) and governance tests ensuring compliance

## Related
- GLOSSARY.md: Domain terms definition
- ADR 0001: FTI pipeline architecture decision
- scripts/setup-gitflow.sh: One-time setup script for gitflow configuration
- SPEC-FTI-MIGRATION.md: User stories and implementation decisions, particularly user story #10 about merging completed features from feature/migrate-fti-pipelines to develop following gitflow
