# GLOSSARY.md
FTI Pipelines Migration Project

## Core FTI Pipeline Terms

### Feature Pipeline
A pipeline that takes raw data as input and produces **reusable feature data/DataFrame** stored in the feature store. Features computed by this pipeline can be shared across training and inference pipelines.

*Primary output: Feature data stored in feature store (online + offline)*

### Training Pipeline
A pipeline that takes feature data as input, trains a model, and outputs the **trained model version** stored in the model registry. This pipeline is responsible for model lifecycle management including versioning, metrics tracking, and model artifacts.

*Primary output: Trained model version in model registry*

### Inference Pipeline
A pipeline that takes feature data and a trained model as input and outputs **predictions and prediction logs**. This pipeline generates predictions for consumption by applications or end users.

*Primary output: Predictions and prediction logs*

## Shared Data Layer Terms

### Feature Store
The shared data layer that stores feature data in three stores:
- **Online store**: Row-oriented, low-latency access for inference pipelines and agents
- **Offline store**: Columnar store for training models and batch inference
- **Vector index** (also referred to as **vector store**): Over embeddings for inference pipelines and agents

*Role: Holds feature data consumed/produced by all three FTI pipelines*

### Model Registry
Versioned storage for trained models and their assets. Supports model versioning, metrics tracking, and model lifecycle management.

*Role: Provides trained models to inference pipelines; stores model v1, v2, metrics, and assets*

### FTI System
A complete AI system composed of three pipeline types (feature, training, inference) connected through the shared data layer (feature store + model registry). The FTI decomposition gives modularity and allows teams to build higher-quality systems faster.

*Role: The overarching architecture for the AI system*

## Data Flow Boundaries

### Training Pipeline Data Flow
- **Reads from**: Feature store (offline store)
- **Writes to**: Model registry (trained model version)
- **Purpose**: Train a model from features and persist the model for inference

### Inference Pipeline Data Flow
- **Reads from**: Feature store (online store for features) + Model registry (trained model)
- **Writes to**: Prediction logs
- **Purpose**: Generate predictions from features and a trained model

### Feature Pipeline Data Flow
- **Reads from**: Raw data sources
- **Writes to**: Feature store (both online and offline stores)
- **Purpose**: Compute and store reusable features from raw data

## AI System Classes (determined by inference pipeline)

Based on how the inference pipeline computes predictions, the system falls into one of four classes:
- **Real-time (interactive)**: Predictions in response to user requests
- **Agentic workflows**: Autonomous goal achievement using LLMs and tools
- **Batch**: Scheduled inference, predictions written to inference store
- **Stream processing**: Predictions on streaming data without user input

## Resolved Implementation Terms

- **Feature Group Schema**: Versioned contract (`FeatureGroupSchema`) defining feature names and expected types enforced by the Feature Store before writes and before scoring.
- **Backfill**: Idempotent historical feature ingestion mode (`mode="backfill"`) that replaces records within a timezone-aware `[start_time, end_time]` window in the offline store and updates the online store.
- **Model Lineage**: Immutable metadata (`ModelLineage`) linking a registered `ModelVersion` back to its offline `feature_group`, `feature_group_version`, training time window, and `hyperparameters`.
- **Prediction Log**: Structured audit record (`PredictionLog`) emitted by the Inference Pipeline containing the prediction value, entity key, `model_name`, `model_version`, `ai_system_class`, `feature_group`, and timestamp.

## Modular Monolith & Financial Platform Terms

- **Modular Monolith (FTI Codebase)**: Single-repository topology (`src/fti_pipelines/{shared,feature,training,inference}`) where Feature, Training, and Inference code share a single `pyproject.toml` with isolated dependency extras (`[feature]`, `[train]`, `[serve]`, `[dev]`) and automated import-boundary enforcement, while executing as decoupled runtime containers communicating only via the Feature Store and Model Registry.
- **Shared Module (`fti_pipelines.shared`)**: Foundational module housing domain contracts, Pandera validation, the `(store_type, domain)` registry, hexagonal ports (`FeatureStore`, `ModelRegistry`), storage adapters (`FeastFeatureStore`, `MlflowModelRegistry`, in-memory test adapters), unified `TabularPreprocessor`, and `governance`. Pipeline modules (`feature`, `training`, `inference`) may depend on `shared`, never on one another; `shared` never imports from any pipeline module.
- **Financial Domain & Store Type (`(store_type, domain)`)**: Parameterization pairing a storage/freshness tier (`batch` offline vs. `real_time` online) with a financial ML use case (`credit`, `fraud`, `churn`) across Feature, Training, and Inference pipelines (e.g., `credit_risk_batch`, `fraud_batch`, `churn_batch`, `fraud_online`).
- **Schema Hash (`schema_hash`)**: Deterministic SHA-256 digest of a Feature Group schema contract validated before Feature Store writes and propagated into Model Registry metadata to detect training-serving schema drift.
- **Causal Aggregation (`t - 1`)**: Point-in-time rolling window aggregation (e.g., `1d`, `7d`, `30d`) computed strictly prior to the event timestamp (`t - 1`) to prevent temporal leakage across Feature, Training, and Inference pipelines.
- **Tabular Preprocessor (`TabularPreprocessor`)**: Shared deterministic feature encoder/scaler in `fti_pipelines.shared` fit strictly on the training split during Training and persisted with the model artifact so Inference applies identical transformations without training-serving skew.
- **Model Promotion Gate**: Automated validation check evaluated after training (quality metrics, ONNX export parity, value skew, and cohort fairness) that must pass before a model version is eligible for promotion in the Model Registry.
- **Model Registry Alias**: Mutable lifecycle pointer in the Model Registry (`@challenger`, `@champion`, `@previous`) decoupled from immutable numeric model versions, enabling safe promotion and rollback for Inference.
- **Prediction Sink**: Persistent audit target where Inference Pipelines emit structured `PredictionLog` / scored output records for monitoring, feedback, and downstream consumption.

*Maintenance rule: Update this glossary inline whenever new domain terms or synonyms are resolved during implementation.*
