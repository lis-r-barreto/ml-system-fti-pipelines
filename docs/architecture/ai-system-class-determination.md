# AI System Class Determination

Per [GLOSSARY.md](../../GLOSSARY.md), [ADR 0005](../adr/0005-inference-pipeline-data-flow-boundaries.md), and [Inference Pipeline Data Flow](../data-flow/inference-pipeline.md), the **Inference Pipeline** design determines which of the four AI system classes an FTI system implements.

## Determined AI System Class

- **Primary interactive class:** `real-time` (synchronous request-response scoring over precomputed online features and a versioned model from the Model Registry).
- **Supported parameterized classes:** `InferencePipelineConnector` in [connector.py](../../src/fti_pipelines/inference_pipeline/connector.py) explicitly requires `ai_system_class: AISystemClass` (`"real-time" | "agentic" | "batch" | "stream"`) and enforces the corresponding Feature Store tier and prediction log metadata.

## How Inference Pipeline Design Determines the Class

| AI System Class | Execution Trigger | Feature Store Tier Read | Connector Input | Output & Traceability |
| --- | --- | --- | --- | --- |
| `real-time` | Synchronous user/app request | `OnlineStore` (row-oriented lookup) | `entity_keys` | `PredictionRecord` list + `PredictionLog` (`ai_system_class="real-time"`) |
| `agentic` | Autonomous LLM/tool loop | `OnlineStore` (and vector index when configured) | `entity_keys` | `PredictionRecord` list + `PredictionLog` (`ai_system_class="agentic"`) |
| `batch` | Scheduled job over a time window | `OfflineStore` (columnar historical read) | `start_time`, `end_time` | `PredictionRecord` list + `PredictionLog` (`ai_system_class="batch"`) |
| `stream` | Continuous event-driven stream | `OnlineStore` (low-latency lookup per event) | `entity_keys` | `PredictionRecord` list + `PredictionLog` (`ai_system_class="stream"`) |

## Verification Criteria

1. Every `InferencePipelineConnector` instance must declare a valid `ai_system_class` (`ContractViolationError` is raised otherwise).
2. `batch` inference with a time window (`start_time`, `end_time`) reads from `FeatureStore.offline`, whereas `real-time`, `agentic`, and `stream` read from `FeatureStore.online` by `entity_keys`.
3. Every `PredictionLog` written to `PredictionLogStore` records `ai_system_class`, `model_name`, `model_version`, `feature_group`, and `feature_group_version` so predictions remain traceable to both the model version and the declared AI system class.
