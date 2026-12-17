# 0006-modular-monolith-fti-migration-architecture.md

## Status: Accepted

## Context
`ml-system-fti-pipelines` (`v0.1.0`) currently contains an in-memory contract skeleton under `src/fti_pipelines/` alongside domain documentation and data-flow ADRs (`0001`–`0005`). Meanwhile, the actual production-style Financial ML System Platform pipelines (`credit`, `fraud`, `churn`) live across three separate Git repositories under `ml-system-pipelines/`:

- `ml-system-feature-pipeline` (`financial_feature_store`) — Feast feature store (offline Parquet + SQLite online store), Airflow ingestion DAGs, Pandera validation, SHA-256 `schema_hash` contracts, and causal rolling aggregations (`1d`, `7d`, `30d`).
- `ml-system-training-pipeline` (`financial_training_pipeline`) — LightGBM → ONNX training, MLflow 3 observability (runs, `LoggedModel`s, traces, `@challenger`/`@champion`/`@previous` aliases), automated quality/parity/value-skew/cohort-fairness gates, and JupyterLab validation notebooks.
- `ml-system-inference-pipeline` (`financial_inference_pipeline`) — FastAPI + ONNX Runtime (`fraud_online`), batch scoring (`credit_risk_scorer`), structured prediction sink, and Prometheus + Grafana observability.

Because the training and inference repositories depend directly on `financial_feature_store` via relative editable paths (`../ml-system-feature-pipeline`), Docker `additional_contexts`, external Docker volumes/networks, and duplicated helpers (such as `governance` and `TabularPreprocessor`), maintaining three separate repositories introduces cross-repo coupling friction without yielding real code isolation.

## Decision Point
How to migrate the real Financial ML System Platform pipelines from `ml-system-pipelines` into `ml-system-fti-pipelines` using a modular monolith architecture while preserving FTI runtime decoupling, data-flow boundaries, and Gitflow governance.

## Alternatives Considered
1. **Keep three separate repositories (status quo of ADR 0001)**: Preserves physical repo isolation, but keeps relative path dependencies, Docker `additional_contexts`, duplicated `TabularPreprocessor`/governance code, and split `mlflow` compose definitions.
2. **Full runtime + codebase monolith**: Consolidates code and merges Feature, Training, and Inference into a single runtime image/process. Simpler locally, but mixes incompatible dependency trees (Airflow, LightGBM, FastAPI) and violates FTI operational separation.
3. **Modular monolith codebase + decoupled FTI runtimes (chosen)**: Consolidates all three pipelines into `ml-system-fti-pipelines` under strict module boundaries while keeping independent containers/processes that communicate exclusively via Feast and MLflow.

## Decision
Supersede [ADR 0001](0001-fti-pipeline-architecture-decision.md)'s multi-repo topology while preserving [ADR 0002](0002-gitflow-workflow-decision.md)–[ADR 0005](0005-inference-pipeline-data-flow-boundaries.md):

1. **Modular monolith codebase + decoupled FTI runtimes**:
   - Consolidate all three pipelines into `ml-system-fti-pipelines` as the sole source of truth (archiving the three legacy `ml-system-pipelines` repositories as read-only).
   - Keep Feature (Airflow/Feast), Training (Trainer/MLflow), and Inference (FastAPI/Batch/Monitoring) as independent runtime processes/containers communicating exclusively through the Feature Store (Feast offline Parquet + SQLite online store) and Model Registry (MLflow).

2. **Replace the `v0.1.0` in-memory skeleton**:
   - Replace the pure-Python in-memory connectors in `src/fti_pipelines/` with the real hexagonal ports and adapters (`FeatureStore` / `FeastFeatureStore` / `InMemoryFeatureStore`, `ModelRegistry` / `MlflowModelRegistry` / `InMemoryModelRegistry`).
   - Retain valuable domain invariants from `v0.1.0`, including explicit `AISystemClass` classification (`real-time`, `agentic`, `batch`, `stream`), structured `PredictionLog` contracts, and explicit timezone-aware `backfill` semantics.

3. **Single modular Python package + strict import boundaries**:
   - Structure code as `src/fti_pipelines/{shared,feature,training,inference}` under a single `pyproject.toml` with isolated dependency extras (`[feature]`, `[train]`, `[serve]`, `[dev]`).
   - Enforce automatically (via `import-linter` / architectural pytest checks) that `feature`, `training`, and `inference` import only from `shared` (never from one another), and that `shared` never imports from any pipeline module.
   - Unify `TabularPreprocessor` and `governance` inside `fti_pipelines.shared` to eliminate cross-pipeline code duplication and prevent training-serving skew.

4. **Unified operational stack**:
   - Migrate `feature_repo/`, `dags/`, `docker/`, `configs/`, `monitoring/`, `notebooks/`, and unified `dvc.yaml`/`params.yaml` into this repository.
   - Orchestrate all services via a single root `docker-compose.yml` segmented by profiles (`feature`, `training`, `inference`, `monitoring`, `jupyter`) and a single shared `mlflow` service, eliminating external volume/network hacks and relative `additional_contexts`, paired with a unified `Makefile`.

5. **Clean vertical-slice migration via Gitflow**:
   - Migrate cleanly (without `git subtree`) on `feature/...` branches off `develop` (per [ADR 0002](0002-gitflow-workflow-decision.md)) in five vertical slices:
     1. `feature/migrate-shared-module`: `pyproject.toml` extras, `fti_pipelines.shared` (contracts, Pandera validation, domain registry, ports, Feast/MLflow/in-memory adapters, unified `TabularPreprocessor`, governance), `import-linter` boundary rules, and unit tests.
     2. `feature/migrate-feature-pipeline`: `fti_pipelines.feature`, `feature_repo/`, `dags/`, feature/Airflow Dockerfiles, and feature tests.
     3. `feature/migrate-training-pipeline`: `fti_pipelines.training`, `configs/`, `notebooks/`, train/Jupyter Dockerfiles, and training/gate/fairness tests.
     4. `feature/migrate-inference-pipeline`: `fti_pipelines.inference`, `monitoring/`, API/batch Dockerfiles, and API/batch/ONNX tests.
     5. `feature/unify-compose-and-e2e`: unified `docker-compose.yml` (profiles), unified `Makefile`, unified `dvc.yaml`/`params.yaml`, end-to-end verification, and removal of the superseded `v0.1.0` skeleton.

## Consequences
- **Positive**: Eliminates relative path coupling (`../ml-system-feature-pipeline`), Docker `additional_contexts`, duplicated `TabularPreprocessor`/governance logic, and split MLflow definitions while keeping FTI runtime boundaries and slim container extras intact.
- **Negative**: Requires strict enforcement of Python module boundaries (`import-linter` / architecture tests) and careful dependency extra management in `pyproject.toml` so pipeline images do not accidentally pull unrelated runtime dependencies.
- **Risk**: Mitigated by migrating in five independently testable vertical slices off `develop` and running automated boundary and end-to-end verification before retiring the legacy repositories.

## Related
- [GLOSSARY.md](../../GLOSSARY.md): Domain terms definition
- [ADR 0001](0001-fti-pipeline-architecture-decision.md): Superseded multi-repo FTI decomposition decision
- [ADR 0002](0002-gitflow-workflow-decision.md): Gitflow workflow decision
- [ADR 0003](0003-feature-pipeline-data-flow-boundaries.md): Feature pipeline data flow boundaries
- [ADR 0004](0004-training-pipeline-data-flow-boundaries.md): Training pipeline data flow boundaries
- [ADR 0005](0005-inference-pipeline-data-flow-boundaries.md): Inference pipeline data flow boundaries
- [SPEC-FTI-MIGRATION.md](../../SPEC-FTI-MIGRATION.md): Original migration specification
