SHELL := /usr/bin/env bash
.DEFAULT_GOAL := help

UV ?= uv
COMPOSE ?= docker compose
FEAST_REPO_PATH ?= feature_repo
FEAST_DATA_DIR ?= feature_repo/data
RAW_DATA_DIR ?= data/raw
FEATURE_DATA_SOURCE ?= auto
FEATURE_STORE_TYPE ?= batch
FEATURE_DOMAIN ?= credit
MODEL_ARTIFACT_DIR ?= artifacts/models
MODEL_RESOLUTION_MODE ?= champion_or_latest
MLFLOW_TRACKING_URI ?= sqlite:///artifacts/mlflow/mlflow.db
MLFLOW_EXPERIMENT_NAME ?= fti_pipelines
MLFLOW_ENVIRONMENT ?= local
API_HOST ?= 0.0.0.0
API_PORT ?= 8000

.PHONY: help install lint format-check typecheck boundaries test test-e2e gitflow-check check \
	security-ml-scan drift-check \
	feature-ingest feature-ingest-all \
	train train-credit train-fraud-batch train-churn train-fraud-online \
	infer-batch infer-api \
	compose-config up-feature up-training up-inference up-monitoring up-jupyter up-all down

help:
	@echo "Available targets:"
	@echo "  install             Sync locked dependencies (all extras) and install pre-commit hooks"
	@echo "  lint                Run Ruff lint checks"
	@echo "  format-check        Check formatting with Ruff"
	@echo "  typecheck           Run strict Mypy type checks"
	@echo "  boundaries          Run import-linter modular monolith checks"
	@echo "  test                Run full pytest suite"
	@echo "  test-e2e            Run end-to-end and operational stack tests"
	@echo "  gitflow-check       Validate current branch against Conventional Branches 1.0.0"
	@echo "  security-ml-scan    Scan synthetic trained ONNX/joblib artifacts with ModelScan + Fickling"
	@echo "  drift-check         Verify Pandera + Evidently AI drift gates on nominal/shifted batches"
	@echo "  check               Run lint, typecheck, boundaries, test, and gitflow-check"
	@echo "  feature-ingest      Ingest features for FEATURE_STORE_TYPE/FEATURE_DOMAIN"
	@echo "  feature-ingest-all  Ingest features for all registered (store_type, domain) pairs"
	@echo "  train               Train model for FEATURE_STORE_TYPE/FEATURE_DOMAIN"
	@echo "  train-credit        Train batch credit risk model"
	@echo "  train-fraud-batch   Train batch fraud model"
	@echo "  train-churn         Train batch churn model"
	@echo "  train-fraud-online  Train real-time fraud model"
	@echo "  infer-batch         Run batch inference for FEATURE_STORE_TYPE/FEATURE_DOMAIN"
	@echo "  infer-api           Run local FastAPI ONNX inference server"
	@echo "  compose-config      Validate docker-compose.yml across all profiles"
	@echo "  up-feature          Start feature profile services"
	@echo "  up-training         Start training profile services"
	@echo "  up-inference        Start inference profile services"
	@echo "  up-monitoring       Start monitoring profile services"
	@echo "  up-jupyter          Start jupyter profile services"
	@echo "  up-all              Start all Compose profile services"
	@echo "  down                Stop all Compose services"

install:
	$(UV) sync --locked --extra feature --extra train --extra serve --extra dev --extra security
	$(UV) run pre-commit install

lint:
	$(UV) run ruff check src tests feature_repo

format-check:
	$(UV) run ruff format --check src tests feature_repo

typecheck:
	$(UV) run mypy src/

boundaries:
	$(UV) run lint-imports

test:
	$(UV) run pytest -q

test-e2e:
	$(UV) run pytest tests/e2e -q

gitflow-check:
	$(UV) run fti-gitflow validate-branch --branch "$$(git symbolic-ref --short HEAD)"

security-ml-scan:
	$(UV) run python -m fti_pipelines.training.artifact_security --smoke-train --require-scanners

drift-check:
	$(UV) run python -m fti_pipelines.shared.core.drift --require-evidently

check: lint typecheck boundaries test gitflow-check

feature-ingest:
	$(UV) run python -m fti_pipelines.feature.pipeline \
		--repo-path $(FEAST_REPO_PATH) \
		--data-dir $(FEAST_DATA_DIR) \
		--raw-dir $(RAW_DATA_DIR) \
		--data-source $(FEATURE_DATA_SOURCE) \
		--store-type $(FEATURE_STORE_TYPE) \
		--domain $(FEATURE_DOMAIN)

feature-ingest-all:
	$(UV) run python -m fti_pipelines.feature.pipeline --repo-path $(FEAST_REPO_PATH) --data-dir $(FEAST_DATA_DIR) --raw-dir $(RAW_DATA_DIR) --data-source $(FEATURE_DATA_SOURCE) --store-type batch --domain credit
	$(UV) run python -m fti_pipelines.feature.pipeline --repo-path $(FEAST_REPO_PATH) --data-dir $(FEAST_DATA_DIR) --raw-dir $(RAW_DATA_DIR) --data-source $(FEATURE_DATA_SOURCE) --store-type batch --domain fraud
	$(UV) run python -m fti_pipelines.feature.pipeline --repo-path $(FEAST_REPO_PATH) --data-dir $(FEAST_DATA_DIR) --raw-dir $(RAW_DATA_DIR) --data-source $(FEATURE_DATA_SOURCE) --store-type batch --domain churn
	$(UV) run python -m fti_pipelines.feature.pipeline --repo-path $(FEAST_REPO_PATH) --data-dir $(FEAST_DATA_DIR) --raw-dir $(RAW_DATA_DIR) --data-source $(FEATURE_DATA_SOURCE) --store-type real_time --domain fraud

train:
	$(UV) run python -m fti_pipelines.training.pipeline \
		--repo-path $(FEAST_REPO_PATH) \
		--data-dir $(FEAST_DATA_DIR) \
		--artifact-dir $(MODEL_ARTIFACT_DIR) \
		--store-type $(FEATURE_STORE_TYPE) \
		--domain $(FEATURE_DOMAIN) \
		--mlflow-tracking-uri $(MLFLOW_TRACKING_URI) \
		--mlflow-experiment $(MLFLOW_EXPERIMENT_NAME) \
		--mlflow-environment $(MLFLOW_ENVIRONMENT)

train-credit:
	$(UV) run python -m fti_pipelines.training.pipeline --config configs/credit_risk.yaml --repo-path $(FEAST_REPO_PATH) --data-dir $(FEAST_DATA_DIR) --artifact-dir $(MODEL_ARTIFACT_DIR) --mlflow-tracking-uri $(MLFLOW_TRACKING_URI) --mlflow-experiment $(MLFLOW_EXPERIMENT_NAME) --mlflow-environment $(MLFLOW_ENVIRONMENT)

train-fraud-batch:
	$(UV) run python -m fti_pipelines.training.pipeline --config configs/fraud_batch.yaml --repo-path $(FEAST_REPO_PATH) --data-dir $(FEAST_DATA_DIR) --artifact-dir $(MODEL_ARTIFACT_DIR) --mlflow-tracking-uri $(MLFLOW_TRACKING_URI) --mlflow-experiment $(MLFLOW_EXPERIMENT_NAME) --mlflow-environment $(MLFLOW_ENVIRONMENT)

train-churn:
	$(UV) run python -m fti_pipelines.training.pipeline --config configs/churn_batch.yaml --repo-path $(FEAST_REPO_PATH) --data-dir $(FEAST_DATA_DIR) --artifact-dir $(MODEL_ARTIFACT_DIR) --mlflow-tracking-uri $(MLFLOW_TRACKING_URI) --mlflow-experiment $(MLFLOW_EXPERIMENT_NAME) --mlflow-environment $(MLFLOW_ENVIRONMENT)

train-fraud-online:
	$(UV) run python -m fti_pipelines.training.pipeline --config configs/fraud_online.yaml --repo-path $(FEAST_REPO_PATH) --data-dir $(FEAST_DATA_DIR) --artifact-dir $(MODEL_ARTIFACT_DIR) --mlflow-tracking-uri $(MLFLOW_TRACKING_URI) --mlflow-experiment $(MLFLOW_EXPERIMENT_NAME) --mlflow-environment $(MLFLOW_ENVIRONMENT)

infer-batch:
	$(UV) run python -m fti_pipelines.inference.batch.pipeline \
		--store-type $(FEATURE_STORE_TYPE) \
		--domain $(FEATURE_DOMAIN) \
		$(if $(filter credit,$(FEATURE_DOMAIN)),--config configs/credit_risk.yaml) \
		--repo-path $(FEAST_REPO_PATH) \
		--data-dir $(FEAST_DATA_DIR) \
		--model-resolution $(MODEL_RESOLUTION_MODE) \
		--mlflow-tracking-uri $(MLFLOW_TRACKING_URI) \
		--mlflow-experiment $(MLFLOW_EXPERIMENT_NAME) \
		--mlflow-environment $(MLFLOW_ENVIRONMENT)

infer-api:
	MLFLOW_TRACKING_URI=$(MLFLOW_TRACKING_URI) \
	MLFLOW_EXPERIMENT_NAME=$(MLFLOW_EXPERIMENT_NAME) \
	MLFLOW_ENVIRONMENT=$(MLFLOW_ENVIRONMENT) \
	$(UV) run uvicorn --factory fti_pipelines.inference.api.app:get_app --host $(API_HOST) --port $(API_PORT)

compose-config:
	$(COMPOSE) --profile feature config -q
	$(COMPOSE) --profile training config -q
	$(COMPOSE) --profile inference config -q
	$(COMPOSE) --profile monitoring config -q
	$(COMPOSE) --profile jupyter config -q

up-feature:
	$(COMPOSE) --profile feature up --build -d

up-training:
	$(COMPOSE) --profile training up --build -d

up-inference:
	$(COMPOSE) --profile inference up --build -d

up-monitoring:
	$(COMPOSE) --profile monitoring up -d

up-jupyter:
	$(COMPOSE) --profile jupyter up --build -d

up-all:
	$(COMPOSE) --profile feature --profile training --profile inference --profile monitoring --profile jupyter up --build -d

down:
	$(COMPOSE) --profile feature --profile training --profile inference --profile monitoring --profile jupyter down
