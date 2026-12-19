# ml-system-fti-pipelines

[![CI](https://github.com/lis-r-barreto/ml-system-fti-pipelines/actions/workflows/ci.yml/badge.svg)](https://github.com/lis-r-barreto/ml-system-fti-pipelines/actions/workflows/ci.yml)
[![CodeQL](https://github.com/lis-r-barreto/ml-system-fti-pipelines/actions/workflows/codeql.yml/badge.svg)](https://github.com/lis-r-barreto/ml-system-fti-pipelines/actions/workflows/codeql.yml)
[![OpenSSF Scorecard Workflow](https://github.com/lis-r-barreto/ml-system-fti-pipelines/actions/workflows/scorecard.yml/badge.svg)](https://github.com/lis-r-barreto/ml-system-fti-pipelines/actions/workflows/scorecard.yml)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/lis-r-barreto/ml-system-fti-pipelines/badge)](https://scorecard.dev/viewer/?uri=github.com/lis-r-barreto/ml-system-fti-pipelines)
[![Security Policy](https://img.shields.io/badge/security-policy-blue.svg)](SECURITY.md)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)

Modular monolith implementation of the Financial ML System Platform (`credit`, `fraud`, and `churn`) built on the **FTI (Feature, Training, Inference)** architecture.

> **Documentation tracking policy:** Per repository hygiene rules (`tests/shared/test_repo_hygiene.py`), `README.md` and `SECURITY.md` are explicitly tracked in Git (`!README.md`, `!SECURITY.md`), while `docs/`, `GLOSSARY.md`, `SPEC-*.md`, local agent instructions, and all other `*.md` files remain ignored in `.gitignore` and kept local to your workspace.

## Architecture Overview

Per local architecture decision `docs/adr/0006-modular-monolith-fti-migration-architecture.md` (which supersedes `docs/adr/0001-fti-pipeline-architecture-decision.md` while preserving `docs/adr/0002–0005`), all three FTI pipelines live in a single modular Python package (`src/fti_pipelines/`) with automated import-boundary enforcement (`import-linter` and `tests/architecture/test_module_boundaries.py`), while executing as decoupled runtimes that communicate exclusively through the **Feature Store** and **Model Registry**:

```text
src/fti_pipelines/
├── shared/          # Canonical contracts, validation, domain registry, ports, adapters, governance
├── feature/         # Feature pipeline module (vertical slice #18)
├── training/        # Training pipeline module (vertical slice #19)
└── inference/       # Inference pipeline module (vertical slice #20)
```

- **Strict module boundaries:** `feature`, `training`, and `inference` may import only from `shared` (never from each other), and `shared` never imports from any pipeline module.
- **Retired `v0.1.0` skeleton:** The legacy `v0.1.0` in-memory skeleton (`feature_pipeline`, `feature_store`, `training_pipeline`, `model_registry`, `inference_pipeline`) was retired in slice #21; `tests/architecture/test_module_boundaries.py` enforces that only `shared`, `feature`, `training`, and `inference` exist under `src/fti_pipelines/`.

## Shared Module (`fti_pipelines.shared`)

- **Core contracts & validation (`fti_pipelines.shared.core`):**
  - `contracts.py`: Canonical Feature Group contracts (`customer_profiles`, `card_window_aggs`, `credit_applications`), `RawBankingBatch`, and deterministic SHA-256 `compute_schema_hash` / `compute_combined_schema_hash`.
  - `validation.py`: Fail-fast Pandera schemas and validators (`validate_raw_batch`, `validate_customer_profiles`, `validate_card_events`, `validate_credit_applications`, `validate_card_window_aggs`, `validate_batch_credit_risk_inputs`, `validate_batch_credit_risk_outputs`).
  - `drift.py`: Data drift gate combining Pandera schema validation with Evidently AI `DataDriftPreset` across canonical Feature Groups.
  - `inference.py`: Pure-stdlib `AISystemClass` (`"real-time"`, `"agentic"`, `"batch"`, `"stream"`), `AISystemClassProfile`, `validate_ai_system_class`, `get_ai_system_class_profile`, `PredictionLog`, and `InferenceContractError`.
  - `preprocessor.py`: Unified `TabularPreprocessor` (`PreprocessorBundle`) fit strictly on training splits and persisted with `joblib` so training and inference produce identical `float32` features without training-serving skew. (Imported directly, never eagerly from `shared/__init__.py`.)
- **Domain registry (`fti_pipelines.shared.domains.registry`):**
  - `(store_type, domain)` registry (`DOMAIN_REGISTRY`, `list_domain_specs`, `resolve_domain_spec`) covering `batch/credit`, `batch/fraud`, `batch/churn`, and `real_time/fraud`.
- **Hexagonal ports (`fti_pipelines.shared.ports`):**
  - `FeatureStore` (`WriteReceipt`, `SchemaMismatchError`).
  - `ModelRegistry` (`RegisteredModel`, `ModelAlias`, `ResolutionMode`, `validate_model_name`, `validate_rollback_compatibility`, `resolve_model_artifact`).
- **Storage adapters (`fti_pipelines.shared.adapters`):**
  - `FeastFeatureStore` (offline Parquet + online SQLite backed by `feature_repo/`) and `InMemoryFeatureStore`.
  - `InMemoryModelRegistry` and lazy-loaded `MlflowModelRegistry` (supporting `@challenger`, `@champion`, `@previous` aliases, full lineage tags/metrics/params, and artifact bundle restoration).
- **Governance (`fti_pipelines.shared.governance`):**
  - `fti-gitflow` CLI (`validate-branch`, `validate-commits`) enforcing Conventional Branches 1.0.0 and Conventional Commits 1.0.0.

## Installation & Isolated Dependency Extras

`pyproject.toml` defines isolated optional extras so each runtime container installs only the dependencies it needs:

| Extra | Purpose |
| --- | --- |
| `feature` | Feast, NumPy, Pandas, Pandera, PyArrow (`[feature]` stays disjoint from MLflow/LightGBM/FastAPI) |
| `train` | `feature` + LightGBM, MLflow, scikit-learn, joblib, `onnxmltools`, `skl2onnx`, ONNX Runtime, PyYAML |
| `serve` | `feature` + FastAPI, Uvicorn, MLflow, scikit-learn, joblib, ONNX Runtime, Pydantic, Prometheus client, PyYAML |
| `security` | Evidently AI, Fickling, ModelScan (artifact & drift security gates) |
| `dev` | Pytest, pytest-cov, Ruff, Mypy, `import-linter`, `httpx`, `pandas-stubs`, `pre-commit`, PyYAML |

Install all development and pipeline extras locally with `uv`:

```bash
uv sync --locked --extra feature --extra train --extra serve --extra dev --extra security
uv run pre-commit install
```

## Security & Supply-Chain Controls

See [SECURITY.md](SECURITY.md) for vulnerability reporting, supported versions, and branch protection details.

- **Reusable workflows (`workflow_call`):** `.github/workflows/ci.yml` delegates module test suites (`reusable-fti-module.yml`), ML security/drift gates (`reusable-ml-security.yml`), container/SBOM/signing supply-chain checks (`reusable-container-supply-chain.yml`), and ephemeral OWASP ZAP DAST scans (`reusable-api-dast.yml`) selectively via `dorny/paths-filter`.
- **Hardening baseline:** Every workflow enforces `permissions: {}` at top level, full 40-char commit SHA pinning, `persist-credentials: false`, explicit job `timeout-minutes`, and `actionlint` + `zizmor` auditing.
- **Public-visibility auto-activation:** While the repository is private, private-safe modes keep CI green (ephemeral offline Cosign SBOM sign/verify). Once flipped to public visibility, the workflows automatically enable StepSecurity Harden-Runner (`audit`), keyless Sigstore Cosign OIDC signing/verification, SLSA Level 3 build provenance (`actions/attest-build-provenance`), GitHub CodeQL (`python`, `actions`), and OpenSSF Scorecard SARIF publication.

## Local Verification & Governance

Every check enforced by CI (`.github/workflows/ci.yml`) runs locally before pushing a `feature/*` branch:

```bash
uv run ruff check src tests feature_repo
uv run mypy src/
uv run lint-imports
uv run pytest -q
uv run fti-gitflow validate-branch --branch "$(git symbolic-ref --short HEAD)"
```

When modifying `.github/workflows/`, run local `act` checks before pushing:

```bash
act push -W .github/workflows/ci.yml -P ubuntu-latest=catthehacker/ubuntu:act-latest --list
act push -W .github/workflows/pr-promotion.yml -P ubuntu-latest=catthehacker/ubuntu:act-latest --list
act push -W .github/workflows/codeql.yml -P ubuntu-latest=catthehacker/ubuntu:act-latest --list
act push -W .github/workflows/scorecard.yml -P ubuntu-latest=catthehacker/ubuntu:act-latest --list
act push -W .github/workflows/ci.yml -j governance-and-quality -P ubuntu-latest=catthehacker/ubuntu:act-latest --dryrun
```

## Unified Operational Stack

All FTI services share a single root stack in this repository:

- **`docker-compose.yml`:** Profile-based orchestration across `feature`, `training`, `inference`, `monitoring`, and `jupyter` with one shared `mlflow` service and internal-only volumes/networks (read-only `feast-data` mounts on `trainer`, `jupyter`, `api`, and `batch-scorer`).
- **`Makefile`:** Unified targets for quality gates (`make lint`, `make typecheck`, `make boundaries`, `make test`, `make test-e2e`, `make check`, `make security-ml-scan`, `make drift-check`), pipelines (`make feature-ingest`, `make feature-ingest-all`, `make train`, `make infer-batch`, `make infer-api`), and Compose profiles (`make compose-config`, `make up-feature`, `make up-training`, `make up-inference`, `make up-monitoring`, `make up-jupyter`, `make up-all`, `make down`).
- **`dvc.yaml` & `params.yaml`:** Unified DVC DAG covering `feature_ingest`, all four training domains (`train_credit_batch`, `train_fraud_batch`, `train_churn_batch`, `train_fraud_online`), and all three batch inference domains (`infer_credit_batch`, `infer_fraud_batch`, `infer_churn_batch`).
- **`tests/e2e/`:** Contract tests for the operational stack (`test_operational_stack.py`) and end-to-end `Feature -> Training -> Inference` lifecycle verification across both in-memory and real Feast/MLflow adapters (`test_fti_end_to_end.py`).

## Migration Roadmap

1. **#16 — Shared Foundation** *(closed)*: Extras, `(store_type, domain)` registry, Feature Group contracts + `schema_hash`, Pandera validation, `FeatureStore` port + `FeastFeatureStore` / `InMemoryFeatureStore`, GitFlow governance, and `import-linter` boundaries.
2. **#17 — Shared Model Layer** *(closed)*: `ModelRegistry` port (`RegisteredModel`), `InMemoryModelRegistry` & `MlflowModelRegistry`, unified `TabularPreprocessor`, and `AISystemClass` / `PredictionLog` contracts.
3. **#18 — Feature Pipeline Vertical Slice** *(closed)*: Causal aggregations (`t - 1`), backfill, Airflow DAG factory, and feature containers.
4. **#19 — Training Pipeline Vertical Slice** *(closed)*: LightGBM-to-ONNX training, promotion gates, MLflow 3 aliases, and training containers.
5. **#20 — Inference Pipeline Vertical Slice** *(closed)*: Real-time FastAPI/ONNX, batch scorer, prediction sink, and observability.
6. **#21 — Unified Stack & E2E Verification** *(closed, `v0.7.0`)*: Unified `docker-compose.yml`, `Makefile`, DVC config, full `F -> T -> I` verification, and retirement of the `v0.1.0` skeleton.
7. **#23 — CI/CD Phase 2 Security Gates** *(closed, `v0.8.0`)*: Trivy IaC/container scanning, Syft/Grype SBOM & CVE checks, ModelScan/Fickling artifact gates, Opengrep SAST, Ruff `S`, Pandera/Evidently drift gate, and OWASP ZAP DAST.
8. **#24 — CI/CD Phase 3 Supply-Chain Hardening** *(in progress)*: Reusable `workflow_call` orchestration, Harden-Runner, Cosign SBOM signing & SLSA provenance, CodeQL, OpenSSF Scorecard, `SECURITY.md`, `.github/CODEOWNERS`, and README badges.

## Local Reference Docs

The following documentation files remain untracked locally per `.gitignore`:

- `GLOSSARY.md`: Canonical FTI and Modular Monolith domain terminology.
- `SPEC-FTI-MIGRATION.md`: Full migration specification.
- `docs/adr/`: Architecture Decision Records (`0001`–`0006`).
- `docs/gitflow.md` and `docs/workflows/gitflow-merge-workflow.md`: Branching and PR promotion rules.
