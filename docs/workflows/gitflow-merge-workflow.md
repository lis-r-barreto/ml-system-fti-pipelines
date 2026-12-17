# Gitflow Merge Workflow (`feature/migrate-fti-pipelines` → `develop`)

Per [ADR 0002](../adr/0002-gitflow-workflow-decision.md) and [SPEC-FTI-MIGRATION.md](../../SPEC-FTI-MIGRATION.md) (User Story #10), all FTI migration work is developed on `feature/migrate-fti-pipelines` and promoted to `develop` before releasing to `main`.

## Branch Roles

- `feature/migrate-fti-pipelines`: Active migration branch for all FTI documentation, connectors, and tests.
- `develop`: Integration branch holding completed, verified features ready for release preparation.
- `main`: Production trunk branch; receives releases from `develop` (or `release/*`) with version tags.

## Pre-Merge Checklist

Before merging `feature/migrate-fti-pipelines` into `develop`, verify:

1. All FTI user stories (#1–#10 in [SPEC-FTI-MIGRATION.md](../../SPEC-FTI-MIGRATION.md)) are implemented and verified.
2. [GLOSSARY.md](../../GLOSSARY.md) and [docs/adr/](../adr/) are up to date.
3. Gitflow branches and config are initialized (`scripts/setup-gitflow.sh`).
4. `scripts/verify-feature-merge.sh` passes (`mypy src tests` and `pytest` succeed with a clean tracked working tree).

## Merge & Release Steps

1. Run pre-merge verification:
   ```bash
   ./scripts/verify-feature-merge.sh
   ```
2. Merge `feature/migrate-fti-pipelines` into `develop` (preserving feature history with `--no-ff`):
   ```bash
   git checkout develop
   git merge --no-ff feature/migrate-fti-pipelines
   ```
   *(Alternatively, using the git-flow extension: `git flow feature finish migrate-fti-pipelines`.)*
3. Re-run `pytest` and `mypy src tests` on `develop` to confirm the merged state.
4. When `develop` is ready for production release (#14), promote to `main` via `git flow release` or `git checkout main && git merge --no-ff develop`.
