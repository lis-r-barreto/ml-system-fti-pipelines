"""Airflow DAG factory: one DAG per (store_type, domain) in FTI Feature Pipeline."""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta
from typing import Any

from airflow import DAG
from airflow.datasets import Dataset
from airflow.models.param import Param
from airflow.operators.python import ExternalPythonOperator

from fti_pipelines.shared.domains import DomainSpec, list_domain_specs

DEFAULT_START = datetime(2026, 2, 1, tzinfo=UTC)
_DEFAULT_PYTHON = "/home/airflow/ml-system-fti-pipelines/.venv/bin/python"


def _ingest_domain_features(
    store_type: str,
    domain: str,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    import os
    from pathlib import Path

    from fti_pipelines.feature.pipeline import run_feature_ingestion

    params = params or {}
    repo_path = Path(
        os.environ.get("FEAST_REPO_PATH", "/home/airflow/ml-system-fti-pipelines/feature_repo")
    )
    data_dir = Path(
        os.environ.get("FEAST_DATA_DIR", "/home/airflow/ml-system-fti-pipelines/feature_repo/data")
    )
    raw_dir = Path(
        os.environ.get("RAW_DATA_DIR", "/home/airflow/ml-system-fti-pipelines/data/raw")
    )

    incremental_raw = params.get("incremental_batches")
    incremental_batches = 1 if incremental_raw is None else int(incremental_raw)
    seed_raw = params.get("seed")
    seed = 42 if seed_raw is None else int(seed_raw)
    summary = run_feature_ingestion(
        repo_path=repo_path,
        data_dir=data_dir,
        data_source=str(params.get("data_source") or "auto"),  # type: ignore[arg-type]
        raw_dir=raw_dir,
        num_customers=int(params.get("num_customers") or 120),
        backfill_days=int(params.get("backfill_days") or 90),
        seed=seed,
        incremental_batches=incremental_batches,
        simulate_drift=bool(params.get("simulate_drift") or False),
        store_type=store_type,  # type: ignore[arg-type]
        domain=domain,  # type: ignore[arg-type]
    )
    return summary.to_dict()


def build_domain_dag(spec: DomainSpec) -> DAG:
    """Build an Airflow DAG dedicated to a single (store_type, domain) feature pipeline."""
    dag_id = f"{spec.store_type}_{spec.domain}_feature_pipeline"
    dataset_uri = f"file:///opt/airflow/datasets/{spec.store_type}_{spec.domain}_features_ready"

    dag = DAG(
        dag_id=dag_id,
        description=f"[{spec.store_type.upper()} | {spec.domain.upper()}] {spec.description}",
        schedule=spec.schedule,
        start_date=DEFAULT_START,
        catchup=False,
        is_paused_upon_creation=False,
        max_active_runs=1,
        render_template_as_native_obj=True,
        params={
            "data_source": Param("auto", type="string", enum=["auto", "csv", "simulator"]),
            "num_customers": Param(120, type="integer", minimum=1),
            "backfill_days": Param(90, type="integer", minimum=1),
            "seed": Param(42, type="integer"),
            "incremental_batches": Param(1, type="integer", minimum=0),
            "simulate_drift": Param(False, type="boolean"),
        },
        tags=[spec.store_type, spec.domain, "feast", "fti-feature-pipeline"],
    )

    ExternalPythonOperator(
        task_id="ingest_features",
        python=os.environ.get("FTI_FEATURE_PYTHON", _DEFAULT_PYTHON),
        python_callable=_ingest_domain_features,
        op_kwargs={
            "store_type": spec.store_type,
            "domain": spec.domain,
            "params": "{{ params }}",
        },
        dag=dag,
        outlets=[Dataset(uri=dataset_uri)],
        retries=2,
        retry_delay=timedelta(minutes=5),
        execution_timeout=timedelta(hours=1),
    )
    return dag


for _spec in list_domain_specs():
    _dag = build_domain_dag(_spec)
    globals()[_dag.dag_id] = _dag
