# Financial ML Systems Platform — FTI Modular Monolith

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![Architecture: FTI Modular Monolith](https://img.shields.io/badge/Architecture-FTI%20Modular%20Monolith-0F766E)](src/fti_pipelines/)
[![CI/CD: GitHub Actions DevSecOps](https://img.shields.io/badge/CI%2FCD-GitHub%20Actions%20DevSecOps-2088FF?logo=githubactions&logoColor=white)](.github/workflows/ci.yml)
[![Security Policy](https://img.shields.io/badge/Security-Policy%20%26%20Supply--Chain-1D4ED8)](SECURITY.md)
[![Stack: Feast · MLflow 3 · ONNX · FastAPI](https://img.shields.io/badge/Stack-Feast%20%C2%B7%20MLflow%203%20%C2%B7%20ONNX%20%C2%B7%20FastAPI-111827)](docker-compose.yml)

<!--
Uncomment live dynamic workflow & OpenSSF Scorecard badges once the repository is switched to Public:
[![CI](https://github.com/lis-r-barreto/ml-system-fti-pipelines/actions/workflows/ci.yml/badge.svg)](https://github.com/lis-r-barreto/ml-system-fti-pipelines/actions/workflows/ci.yml)
[![CodeQL](https://github.com/lis-r-barreto/ml-system-fti-pipelines/actions/workflows/codeql.yml/badge.svg)](https://github.com/lis-r-barreto/ml-system-fti-pipelines/actions/workflows/codeql.yml)
[![OpenSSF Scorecard Workflow](https://github.com/lis-r-barreto/ml-system-fti-pipelines/actions/workflows/scorecard.yml/badge.svg)](https://github.com/lis-r-barreto/ml-system-fti-pipelines/actions/workflows/scorecard.yml)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/lis-r-barreto/ml-system-fti-pipelines/badge)](https://scorecard.dev/viewer/?uri=github.com/lis-r-barreto/ml-system-fti-pipelines)
-->

Production-oriented **Financial ML Systems Platform** covering **credit risk**, **fraud detection (batch & real-time)**, and **customer churn**. Built as a **Modular Monolith codebase with decoupled FTI (Feature, Training, Inference) runtimes**, synthesizing [Hopsworks FTI Pipelines](https://www.hopsworks.ai/post/mlops-to-ml-systems-with-fti-pipelines) and [Google Cloud MLOps Level 1 & 2](https://docs.cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning).

## Why This Architecture?

Most ML platforms fail in one of two ways: **monolithic scripts** that couple training and serving into a single fragile image, or **distributed monoliths** split across multiple Git repos that duplicate preprocessing logic and still break together on schema changes.

This repository resolves both failure modes by separating **code organization** from **runtime isolation**:

- **Modular Monolith Codebase:** All three pipelines live under `src/fti_pipelines/{shared,feature,training,inference}` with automated `import-linter` contracts enforcing that `feature`, `training`, and `inference` may import only from `shared` (never from each other), and `shared` never imports from any pipeline module.
- **Decoupled FTI Runtimes:** Each pipeline builds into its own slim, non-root Docker image using disjoint `uv` dependency extras (`[feature]`, `[train]`, `[serve]`). The inference API has **zero** dependency on LightGBM or training libraries.
- **Two Stateful Contracts Only:** Runtimes never call each other's internals — they communicate strictly through **Feast** (Offline Parquet + Online SQLite Feature Store) and **MLflow 3** (Model Registry with `@challenger`, `@champion`, and `@previous` aliases).
- **Zero Training–Serving Skew:** A single `TabularPreprocessor` in `fti_pipelines.shared` is fit strictly on temporal training splits and serialized as a plain-dict bundle alongside `model.onnx`, guaranteeing bit-consistent `float32` features at inference time.

---

## System Architecture

```mermaid
flowchart TB
  subgraph SHARED["Shared Kernel — fti_pipelines.shared (Hexagonal Ports, Pandera, TabularPreprocessor, Governance)"]
    direction LR
    PORTS["FeatureStore &amp; ModelRegistry Ports<br/>Contracts + SHA-256 + AISystemClass"]
  end

  subgraph F["1. Feature Runtime — fti_pipelines.feature (--extra feature)"]
    direction LR
    SIM["Data Sources<br/>(Simulator &amp; CSV)"] --> AF["Airflow DAG Factory (:8080)<br/>(Batch &amp; 5m Micro-Batch)"] --> VAL["Causal Aggr. (t - 1)<br/>Pandera + SHA-256 + Drift"]
  end

  subgraph FS["Stateful Contract 1 — Feast Feature Store (UI :8889)"]
    direction LR
    OFF[("Offline Store<br/>Parquet")]
    ON[("Online Store<br/>SQLite Low-Latency")]
  end

  subgraph T["2. Training Runtime — fti_pipelines.training (--extra train)"]
    direction LR
    READ["Feast Read-Only<br/>Point-in-Time Snapshot"] --> TRAIN["TabularPreprocessor<br/>+ LightGBM / ONNX"] --> GATES["Automated Gates<br/>Quality, Parity, Fairness, Security"]
  end

  subgraph MR["Stateful Contract 2 — MLflow 3 Model Registry (:5000)"]
    REG[("LoggedModels, @mlflow.trace &amp; Aliases<br/>@challenger → @champion / @previous<br/>model.onnx + plain-dict preprocessor.joblib")]
  end

  subgraph I["3. Inference Runtime — fti_pipelines.inference (--extra serve)"]
    direction LR
    API["FastAPI + ONNX Runtime (:8000)<br/>&amp; Batch Scorer CLI"] --> SINK["Online JSONL Sink &amp;<br/>Batch Parquet / JSON / HTML"]
    API --> OBS["Prometheus (:9090) →<br/>Grafana (:3000) Golden Signals + ML"]
  end

  SHARED -. "enforced by import-linter" .-> F
  SHARED -. "enforced by import-linter" .-> T
  SHARED -. "enforced by import-linter" .-> I
  VAL --> OFF
  VAL -->|"real_time"| ON
  OFF -->|"feast-data (:ro)"| READ
  GATES -->|"register &amp; promote"| REG
  REG -->|"champion_or_latest ONNX"| API
  OFF -->|"feast-data (:ro) batch"| API
  ON -->|"feast-data (:ro) online"| API
```

---

## Domain Matrix

All four `(store_type, domain)` pairs are registered centrally in `fti_pipelines.shared.domains.registry` and mirrored across Airflow DAGs, Feast Feature Views, Training YAML configs, JupyterLab notebooks (`01`–`04`), DVC stages (`dvc.yaml`), and FastAPI/batch inference endpoints:

| Store / Domain | Airflow Schedule & Feast Store | Registered Model (`Target`) | Serving Path | Entity Keys |
| :--- | :--- | :--- | :--- | :--- |
| `batch / credit` | `@daily` · Offline Parquet | `credit_risk_batch` (`default_label`) | Batch + API (`feast_offline`) | `application_id`, `customer_id` |
| `batch / fraud` | `@daily` · Offline Parquet | `fraud_batch` (`fraud_label`) | Batch + API (`feast_offline`) | `cc_num`, `customer_id` |
| `batch / churn` | `@daily` · Offline Parquet | `churn_batch` (`churn_label`) | Batch + API (`feast_offline`) | `customer_id` |
| `real_time / fraud` | `*/5 * * * *` · Parquet + SQLite Online | `fraud_online` (`fraud_label`) | Real-Time API (`feast_online`) | `cc_num`, `customer_id` |

---

## Quick Start (End-to-End with Docker Compose)

Prerequisites: Docker (with Compose v2) and `uv` (for local quality gates).

```bash
# 1. Start the full unified stack (Airflow, Feast UI, MLflow 3, JupyterLab, FastAPI, Prometheus, Grafana)
make up-all

# 2. Ingest features for all four domains into Feast Offline Parquet + Online SQLite
for pair in "batch:credit" "batch:fraud" "batch:churn" "real_time:fraud"; do
  docker compose --profile feature run --rm \
    -e FEATURE_STORE_TYPE="${pair%%:*}" \
    -e FEATURE_DOMAIN="${pair##*:}" \
    feature-ingest
done

# 3. Train all four LightGBM -> ONNX models with automated quality/parity/fairness/security gates
for cfg in configs/credit_risk.yaml configs/fraud_batch.yaml configs/churn_batch.yaml configs/fraud_online.yaml; do
  docker compose --profile training run --rm trainer \
    python -m fti_pipelines.training.pipeline \
    --config "/app/$cfg" --repo-path /app/feature_repo --data-dir /app/feature_repo/data \
    --artifact-dir /app/artifacts/models --mlflow-tracking-uri http://mlflow:5000 \
    --mlflow-experiment fti_pipelines --mlflow-environment local
done

# 4. Hot-reload models in FastAPI and run batch credit-risk scoring
curl -s -X POST http://localhost:8000/models/reload
docker compose --profile inference run --rm batch-scorer

# 5. Tear down when finished
make down
```

### Local Service Endpoints

| FTI Stage | Service | URL |
| :--- | :--- | :--- |
| Feature | Apache Airflow UI | `http://localhost:8080` |
| Feature | Feast Feature Store UI | `http://localhost:8889` |
| Training | MLflow 3 UI (Runs, Registry, Traces) | `http://localhost:5000` |
| Training | JupyterLab Validation Notebooks | `http://localhost:8888` |
| Inference | FastAPI Swagger UI & Health | `http://localhost:8000/docs` · `http://localhost:8000/health` |
| Monitoring | Prometheus Targets & Metrics | `http://localhost:9090/targets` |
| Monitoring | Grafana Dashboards (`admin` / `localdev`) | `http://localhost:3000` |

---

## End-to-End Demo & Visual Walkthrough

- **Full E2E Video Walkthrough (Airflow → Feast UI → MLflow 3 Runs, Registry & Traces → Live FastAPI ONNX Prediction → Prometheus → Grafana):** [assets/media/demo.mp4](assets/media/demo.mp4)

### 1. Feature Pipeline (Apache Airflow + Feast Feature Store)

![Apache Airflow UI displaying four active FTI feature ingestion DAGs for batch churn, batch credit, batch fraud, and real-time fraud with zero failures and daily or 5-minute schedules](assets/media/airflow-dags.png)
*Airflow DAG Factory (`dags/feature_ingest.py`) orchestrating all four `(store_type, domain)` pairs — `@daily` batch pipelines and a `*/5 * * * *` micro-batch `real_time/fraud` pipeline.*

![Apache Airflow Grid view for the real_time_fraud_feature_pipeline DAG showing consecutive green successful runs via ExternalPythonOperator](assets/media/airflow-dag-run.png)
*Grid view of `real_time_fraud_feature_pipeline` confirming consecutive green runs computing strictly causal `t - 1` rolling windows (`1d`, `7d`, `30d`) with Pandera validation and SHA-256 `schema_hash` contracts.*

![Feast Feature Store UI displaying five registered Feature Views including customer_profiles, card_window_aggs, and credit_applications across 30 features, 4 entities, and 3 data sources](assets/media/feast-ui.png)
*Feast Feature Store UI (`http://localhost:8889`) showing the 5 registered Feature Views, 30 unencoded features, 4 entities, and 3 data sources serving both offline training snapshots and low-latency online lookups.*

### 2. Training Pipeline (LightGBM → ONNX + MLflow 3 + Automated Gates)

![MLflow 3 Training Runs table for experiment fti_pipelines showing four completed runs for fraud_online, churn_batch, fraud_batch, and credit_risk_batch with registered LoggedModels](assets/media/mlflow-runs.png)
*MLflow 3 experiment `fti_pipelines` tracking all four domain training runs with lineage tags (`GIT_SHA`, `DVC_LOCK_HASH`, `dataset_sha256`, `feature_schema_hash`) and `LoggedModel`s.*

![MLflow 3 Registered Models table showing churn_batch, credit_risk_batch, fraud_batch, and fraud_online at Version 1 with @champion alias on credit_risk_batch and @challenger aliases on the other three models](assets/media/mlflow-registry.png)
*Governed promotion in practice: `credit_risk_batch` passed every quality, ONNX parity (`8.27e-8`), value-skew, artifact-security, and cohort-fairness gate (ROC-AUC `0.896`, Recall `0.834`, Brier `0.127`) and earned `@champion`; models that tripped a fairness or skew gate remain safely staged as `@challenger`.*

![MLflow 3 Traces inspector displaying four execution spans for feast_point_in_time_join, value_skew_check, lightgbm_train_and_onnx_export, and validation_gate with 6534 rows and 15 columns output](assets/media/mlflow-traces.png)
*MLflow 3 `@mlflow.trace` span tree auditing every stage of training (`feast_point_in_time_join` → `value_skew_check` → `lightgbm_train_and_onnx_export` → `validation_gate`) with structured inputs and outputs.*

![JupyterLab workspace open to notebook 01_batch_credit_training.ipynb importing FeastFeatureStore, MlflowModelRegistry, TabularPreprocessor, and onnxruntime from fti_pipelines.shared](assets/media/jupyter-notebook.png)
*Validation notebook (`notebooks/01_batch_credit_training.ipynb`) consuming the shared hexagonal adapters (`FeastFeatureStore`, `MlflowModelRegistry`, `TabularPreprocessor`) in read-only mode.*

### 3. Inference Pipeline & Observability (FastAPI + ONNX Runtime + Prometheus + Grafana)

![FastAPI Swagger OpenAPI 3.1 documentation for Financial ML Inference API listing system health, Prometheus metrics, model reload, and batch and online inference endpoints](assets/media/fastapi-swagger.png)
*FastAPI (`OAS 3.1`) service exposing `/health`, `/ready`, `/metrics`, `/models`, zero-downtime `/models/reload`, `/predict/{model_name}`, and `/predict/batch/credit-risk`.*

![Live Swagger UI execution of POST /predict/fraud_online on localhost returning HTTP 200 with feature_source feast_online, ai_system_class real-time, probability 0.3205, risk_band medium, and hardened security headers](assets/media/fastapi-predict-online.png)
*Live `POST http://localhost:8000/predict/fraud_online` call retrieving online features from Feast SQLite (`feast_online`) and scoring via ONNX Runtime in ~10–18 ms, with hardened HTTP headers (`nosniff`, `DENY`, `same-origin`).*

![Prometheus Target health page showing financial-inference-api at http://api:8000/metrics and prometheus both in green UP state](assets/media/prometheus-targets.png)
*Prometheus scraping `http://api:8000/metrics` every 5 seconds with both targets healthy (`UP`).*

![Grafana Four Golden Signals dashboard displaying HTTP p95 latency at 11.1 ms, request rate, 0 percent HTTP error rate, 0.418 percent CPU saturation, and latency percentiles over time](assets/media/grafana-golden-signals.png)
*Auto-provisioned Grafana **Four Golden Signals** dashboard tracking HTTP Latency (`p50`/`p95`/`p99`), Traffic by endpoint, `4xx`/`5xx` Errors, and CPU/Memory/FD Saturation.*

![Grafana ML Inference and Model Lifecycle dashboard showing feature_fetch versus onnx_inference p95 latency, prediction rate by model and risk band, predicted probability p50 and p95 distribution, and four loaded MLflow model versions](assets/media/grafana-ml-lifecycle.png)
*Grafana **ML Inference & Model Lifecycle** panels breaking down `feature_fetch` vs. `onnx_inference` latency, prediction volume by risk band (`low`/`medium`/`high`), score quantiles (`p50`/`p95`), and active MLflow model versions.*

---

## Package Structure & Dependency Isolation

```text
src/fti_pipelines/
├── shared/          # Hexagonal ports, Feast/MLflow/InMemory adapters, Pandera, Drift, TabularPreprocessor, GitFlow CLI
├── feature/         # Causal t - 1 rolling aggregations, backfill, and Feast materialization
├── training/        # LightGBM -> ONNX training, automated promotion gates, MLflow 3 tracing, artifact security
└── inference/       # FastAPI ONNX Runtime server, batch credit-risk scorer, JSONL PredictionLog sink, Prometheus metrics
```

| `uv` Extra | Installed Dependencies | Used By |
| :--- | :--- | :--- |
| `feature` | Feast, NumPy, Pandas, Pandera, PyArrow | `Dockerfile.feature`, `Dockerfile.airflow`, `feast-ui` |
| `train` | `feature` + LightGBM, MLflow 3, scikit-learn, joblib, `onnxmltools`, `skl2onnx`, ONNX Runtime, PyYAML | `Dockerfile.train`, `Dockerfile.jupyter` |
| `serve` | `feature` + FastAPI, Uvicorn, MLflow 3, scikit-learn, joblib, ONNX Runtime, Pydantic, Prometheus client | `Dockerfile.api`, `Dockerfile.serve` |
| `security` | Evidently AI, Fickling, ModelScan | ML drift & artifact security gates |
| `dev` | Pytest, pytest-cov, Ruff, Mypy, `import-linter`, `httpx`, `pre-commit` | Local verification & CI |

---

## Security & Supply-Chain CI/CD

See [SECURITY.md](SECURITY.md) for vulnerability reporting, supported versions, and branch protection controls.

| Layer | Controls Implemented in `.github/workflows/` |
| :--- | :--- |
| **Selective CI** | `dorny/paths-filter` triggers reusable `workflow_call` suites only for changed modules (`feature`, `training`, `inference`, `containers`, `workflows`, or all when `shared` changes) |
| **Code & Architecture** | `ruff` (including Bandit `S`), `mypy --strict`, `import-linter` boundary contracts, `pytest` (unit + stack + E2E), `fti-gitflow` Conventional Branch/Commit checks |
| **ML Security & Drift** | `ModelScan` + `Fickling` (malicious model/pickle detection), `Pandera` + `Evidently AI` `DataDriftPreset` gates |
| **Supply Chain & DAST** | `Gitleaks`, `OSV-Scanner` (`uv.lock`), `Opengrep` SAST, `Trivy` IaC/container scanning, `Syft`/`Grype` SBOM + `Cosign` signing + SLSA L3 provenance, ephemeral `OWASP ZAP` API DAST |
| **Workflow Hardening** | Top-level `permissions: {}`, full 40-char SHA pinning, `persist-credentials: false`, explicit `timeout-minutes`, `actionlint` + `zizmor`, `CodeQL`, `OpenSSF Scorecard`, StepSecurity `Harden-Runner` |

---

## Local Development & Quality Gates

```bash
# Install all extras and pre-commit hooks
make install

# Run full quality gate (lint, mypy --strict, import-linter, pytest, gitflow)
make check

# Run ML artifact security scan and Evidently drift gate locally
make security-ml-scan
make drift-check
```
