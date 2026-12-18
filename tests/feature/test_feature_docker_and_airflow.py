"""Tier 3 tests for containerized Feast, Feature Pipeline CLI, and Airflow DAG factory."""

from __future__ import annotations

import importlib.util
import json
import sys
import tomllib
import types
from datetime import datetime, timedelta
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from fti_pipelines.feature import pipeline as feature_pipeline_mod
from fti_pipelines.shared.adapters.feast_store import FeastFeatureStore
from fti_pipelines.shared.domains import list_domain_specs

_REPO_ROOT = Path(__file__).resolve().parents[2]
_FORBIDDEN_CONTAINER_TOKENS = (
    "--extra train",
    "--extra serve",
    "xgboost",
    "lightgbm",
    "onnxmltools",
    "onnxruntime",
    "tensorflow",
    "torch",
    "mlflow",
    "fastapi",
    "uvicorn",
    "financial_feature_store",
    "additional_contexts",
    "../",
    "README.md",
)


def _load_dag_module(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _install_fake_airflow(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeDataset:
        def __init__(self, uri: str) -> None:
            self.uri = uri

    class _FakeParam:
        def __init__(self, default: Any, **kwargs: Any) -> None:
            self.default = default
            self.kwargs = kwargs

    class _FakeDAG:
        def __init__(
            self,
            *,
            dag_id: str,
            description: str,
            schedule: str,
            start_date: datetime,
            catchup: bool,
            is_paused_upon_creation: bool,
            max_active_runs: int,
            render_template_as_native_obj: bool,
            params: dict[str, Any],
            tags: list[str],
        ) -> None:
            self.dag_id = dag_id
            self.description = description
            self.schedule = schedule
            self.schedule_interval = schedule
            self.start_date = start_date
            self.catchup = catchup
            self.is_paused_upon_creation = is_paused_upon_creation
            self.max_active_runs = max_active_runs
            self.render_template_as_native_obj = render_template_as_native_obj
            self.params = params
            self.tags = tags
            self._tasks: dict[str, Any] = {}

        def get_task(self, task_id: str) -> Any:
            return self._tasks[task_id]

    class _FakeExternalPythonOperator:
        def __init__(
            self,
            *,
            task_id: str,
            python: str,
            python_callable: Any,
            op_kwargs: dict[str, Any],
            dag: _FakeDAG,
            outlets: list[_FakeDataset],
            retries: int,
            retry_delay: timedelta,
            execution_timeout: timedelta,
        ) -> None:
            self.task_id = task_id
            self.python = python
            self.python_callable = python_callable
            self.op_kwargs = op_kwargs
            self.dag = dag
            self.outlets = outlets
            self.retries = retries
            self.retry_delay = retry_delay
            self.execution_timeout = execution_timeout
            dag._tasks[task_id] = self

    airflow_mod = types.ModuleType("airflow")
    airflow_mod.DAG = _FakeDAG  # type: ignore[attr-defined]

    datasets_mod = types.ModuleType("airflow.datasets")
    datasets_mod.Dataset = _FakeDataset  # type: ignore[attr-defined]

    models_mod = types.ModuleType("airflow.models")
    param_mod = types.ModuleType("airflow.models.param")
    param_mod.Param = _FakeParam  # type: ignore[attr-defined]

    operators_mod = types.ModuleType("airflow.operators")
    python_op_mod = types.ModuleType("airflow.operators.python")
    python_op_mod.ExternalPythonOperator = _FakeExternalPythonOperator  # type: ignore[attr-defined]

    for name, mod in (
        ("airflow", airflow_mod),
        ("airflow.datasets", datasets_mod),
        ("airflow.models", models_mod),
        ("airflow.models.param", param_mod),
        ("airflow.operators", operators_mod),
        ("airflow.operators.python", python_op_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)


def test_feature_pipeline_cli_runs_backfill_and_incremental_drift_into_feast(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo_dir = tmp_path / "feast_repo"
    data_dir = tmp_path / "feast_data"

    exit_code = feature_pipeline_mod.main(
        [
            "--data-source",
            "simulator",
            "--repo-path",
            str(repo_dir),
            "--data-dir",
            str(data_dir),
            "--num-customers",
            "15",
            "--backfill-days",
            "14",
            "--incremental-batches",
            "1",
            "--simulate-drift",
        ]
    )
    assert exit_code == 0

    payload = json.loads(capsys.readouterr().out)
    assert payload["store_type"] == "batch"
    assert payload["domain"] == "credit"
    assert payload["online_materialized"] is False
    assert payload["batches_run"] == 2
    assert payload["drift_detected"] is True
    assert payload["rows_written"]["customer_profiles"] == 30
    assert (data_dir / "customer_profiles.parquet").exists()
    assert (data_dir / "card_window_aggs.parquet").exists()
    assert (data_dir / "credit_applications.parquet").exists()
    assert (data_dir / "registry.db").exists()


def test_feature_pipeline_cli_real_time_fraud_materializes_online_store(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo_dir = tmp_path / "feast_repo"
    data_dir = tmp_path / "feast_data"

    exit_code = feature_pipeline_mod.main(
        [
            "--store-type",
            "real_time",
            "--domain",
            "fraud",
            "--data-source",
            "simulator",
            "--repo-path",
            str(repo_dir),
            "--data-dir",
            str(data_dir),
            "--num-customers",
            "10",
            "--backfill-days",
            "7",
            "--incremental-batches",
            "0",
        ]
    )
    assert exit_code == 0

    payload = json.loads(capsys.readouterr().out)
    assert payload["store_type"] == "real_time"
    assert payload["domain"] == "fraud"
    assert payload["online_materialized"] is True
    assert (data_dir / "online_store.db").exists()

    store = FeastFeatureStore(repo_dir, data_dir=data_dir, read_only=True)
    online = store.get_online_features(
        [{"customer_id": "CUST-00000"}],
        ["customer_profiles"],
    )
    assert len(online) == 1
    assert online.loc[0, "home_ownership"] in {"RENT", "MORTGAGE", "OWN", "OTHER"}


def test_feature_and_airflow_dockerfiles_use_feature_extra_and_in_repo_paths() -> None:
    required_files = [
        _REPO_ROOT / ".dockerignore",
        _REPO_ROOT / "docker" / "Dockerfile.airflow",
        _REPO_ROOT / "docker" / "Dockerfile.feature",
        _REPO_ROOT / "dags" / "feature_ingest.py",
    ]
    for path in required_files:
        assert path.exists(), f"Missing required container file: {path}"

    dockerignore = (_REPO_ROOT / ".dockerignore").read_text(encoding="utf-8")
    assert ".venv/" in dockerignore
    assert "feature_repo/data/" in dockerignore

    airflow_dockerfile = (_REPO_ROOT / "docker" / "Dockerfile.airflow").read_text(encoding="utf-8")
    assert "apache/airflow:2.11.2" in airflow_dockerfile
    assert "ghcr.io/astral-sh/uv:0.13.8" in airflow_dockerfile
    assert "USER root" not in airflow_dockerfile
    assert "--extra feature" in airflow_dockerfile
    assert "COPY --chown=airflow:0 dags ./dags" in airflow_dockerfile
    for token in _FORBIDDEN_CONTAINER_TOKENS:
        assert token not in airflow_dockerfile

    feature_dockerfile = (_REPO_ROOT / "docker" / "Dockerfile.feature").read_text(encoding="utf-8")
    assert "ghcr.io/astral-sh/uv:0.13.8" in feature_dockerfile
    assert "USER 50000:0" in feature_dockerfile
    assert "--extra feature" in feature_dockerfile
    assert "python -m fti_pipelines.feature.pipeline" in feature_dockerfile
    for token in _FORBIDDEN_CONTAINER_TOKENS:
        assert token not in feature_dockerfile

    pyproject = tomllib.loads((_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    extras = pyproject["project"]["optional-dependencies"]
    assert "feature" in extras
    assert all(
        pkg not in " ".join(extras["feature"]).lower()
        for pkg in ("lightgbm", "mlflow", "fastapi", "uvicorn", "onnxruntime")
    )


def test_feature_ingest_dag_factory_registers_all_domains_and_executes_callable(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    _install_fake_airflow(monkeypatch)
    ingest_module = _load_dag_module(_REPO_ROOT / "dags" / "feature_ingest.py")

    expected_dags = {
        ("batch", "credit"): "@daily",
        ("batch", "fraud"): "@daily",
        ("batch", "churn"): "@daily",
        ("real_time", "fraud"): "*/5 * * * *",
    }
    specs = list_domain_specs()
    assert {(s.store_type, s.domain): s.schedule for s in specs} == expected_dags

    for spec in specs:
        dag_id = f"{spec.store_type}_{spec.domain}_feature_pipeline"
        dag = getattr(ingest_module, dag_id)
        assert dag.dag_id == dag_id
        assert dag.catchup is False
        assert dag.is_paused_upon_creation is False
        assert dag.schedule_interval == spec.schedule
        assert dag.max_active_runs == 1
        assert {spec.store_type, spec.domain, "feast", "fti-feature-pipeline"}.issubset(
            set(dag.tags)
        )
        assert {"data_source", "num_customers", "backfill_days", "seed", "simulate_drift"}.issubset(
            set(dag.params.keys())
        )
        task = dag.get_task("ingest_features")
        assert task.retries == 2
        assert task.retry_delay == timedelta(minutes=5)
        assert task.execution_timeout is not None
        expected_uri = (
            f"file:///opt/airflow/datasets/{spec.store_type}_{spec.domain}_features_ready"
        )
        assert any(outlet.uri == expected_uri for outlet in task.outlets)

    monkeypatch.setenv("FEAST_REPO_PATH", str(tmp_path / "feast_repo"))
    monkeypatch.setenv("FEAST_DATA_DIR", str(tmp_path / "feast_data"))
    monkeypatch.setenv("RAW_DATA_DIR", str(tmp_path / "raw_data"))

    rt_summary = ingest_module._ingest_domain_features(
        store_type="real_time",
        domain="fraud",
        params={
            "data_source": "simulator",
            "num_customers": 10,
            "backfill_days": 7,
            "incremental_batches": 0,
        },
    )
    assert rt_summary["store_type"] == "real_time"
    assert rt_summary["domain"] == "fraud"
    assert rt_summary["online_materialized"] is True
    assert (tmp_path / "feast_data" / "online_store.db").exists()


def test_feature_ingest_dags_with_real_airflow_when_installed() -> None:
    pytest.importorskip("airflow")
    ingest_module = _load_dag_module(_REPO_ROOT / "dags" / "feature_ingest.py")
    for spec in list_domain_specs():
        dag_id = f"{spec.store_type}_{spec.domain}_feature_pipeline"
        dag = getattr(ingest_module, dag_id)
        assert dag.dag_id == dag_id
        assert dag.schedule_interval == spec.schedule
