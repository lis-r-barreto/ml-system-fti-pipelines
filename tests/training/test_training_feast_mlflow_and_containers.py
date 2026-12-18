"""Tier 3 tests for Feast + MLflow 3 integration, CLI, notebooks, and training containers."""

from __future__ import annotations

import ast
import json
import tomllib
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import pytest

from fti_pipelines.shared.adapters.feast_store import FeastFeatureStore
from fti_pipelines.shared.adapters.mlflow_registry import MlflowModelRegistry
from fti_pipelines.shared.core.contracts import (
    CARD_WINDOW_AGGS_CONTRACT,
    CREDIT_APPLICATIONS_CONTRACT,
    CUSTOMER_PROFILES_CONTRACT,
)
from fti_pipelines.shared.core.preprocessor import TabularPreprocessor
from fti_pipelines.shared.domains import FeatureDomain, FeatureStoreType
from fti_pipelines.training import pipeline as training_pipeline_mod
from fti_pipelines.training.domains import resolve_training_domain_spec
from fti_pipelines.training.pipeline import run_training

pytest.importorskip("lightgbm")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_FORBIDDEN_CONTAINER_TOKENS = (
    "--extra feature",
    "--extra serve",
    "fastapi",
    "uvicorn",
    "airflow",
    "--from=feature_store",
    "additional_contexts",
    "../",
    "README.md",
    "financial_feature_store",
    "financial_training_pipeline",
    "--allow-root",
    "--ServerApp.token=",
    "--ServerApp.password=",
)


def _populate_feast_store(
    repo_path: Path, data_dir: Path, num_customers: int = 200
) -> None:
    store = FeastFeatureStore(repo_path=repo_path, data_dir=data_dir)
    rng = np.random.default_rng(19)
    base_time = datetime(2026, 1, 1, tzinfo=UTC)

    home = np.resize(["RENT", "MORTGAGE", "OWN", "OTHER"], num_customers)
    income = np.resize([35_000.0, 72_000.0, 125_000.0], num_customers) + rng.normal(
        0, 2_500.0, size=num_customers
    )
    income = np.clip(income, 22_000.0, 180_000.0)
    profiles = pd.DataFrame(
        {
            "customer_id": [f"cust-{i}" for i in range(num_customers)],
            "event_timestamp": base_time,
            "age_years": rng.integers(22, 60, size=num_customers),
            "income_annual": income,
            "employment_years": rng.integers(0, 30, size=num_customers).astype(float),
            "home_ownership": home,
            "tenure_months": rng.integers(1, 120, size=num_customers),
            "num_active_cards": rng.integers(1, 5, size=num_customers),
        }
    )

    aggs = pd.DataFrame(
        {
            "cc_num": [f"card-{i}" for i in range(num_customers)],
            "customer_id": [f"cust-{i}" for i in range(num_customers)],
            "event_timestamp": base_time,
            "tx_amount_mavg_7d": rng.uniform(50.0, 500.0, size=num_customers),
            "tx_amount_mstd_7d": rng.uniform(5.0, 100.0, size=num_customers),
            "tx_count_24h": rng.integers(0, 10, size=num_customers),
            "tx_count_7d": rng.integers(1, 50, size=num_customers),
            "loc_delta_mavg_7d": rng.uniform(0.0, 20.0, size=num_customers),
        }
    )

    app_count = num_customers * 2
    cust_indices = np.arange(app_count) % num_customers
    incomes_for_apps = income[cust_indices]
    loan_amounts = rng.normal(300_000, 120_000, size=app_count).clip(50_000, 800_000)
    dti_ratios = rng.uniform(0.10, 0.70, size=app_count)
    delinq = rng.integers(0, 5, size=app_count)
    logit = (
        3.5 * (dti_ratios - 0.40)
        + 0.9 * (delinq - 2.0)
        + (65_000.0 - incomes_for_apps) / 45_000.0
    )
    default_labels = (1.0 / (1.0 + np.exp(-logit)) >= 0.5).astype(int)

    apps = pd.DataFrame(
        {
            "application_id": [f"app-{i:04d}" for i in range(app_count)],
            "customer_id": [f"cust-{idx}" for idx in cust_indices],
            "event_timestamp": [
                base_time + timedelta(hours=int(i * 4 + 24)) for i in range(app_count)
            ],
            "loan_amount": loan_amounts,
            "loan_term_months": rng.choice([12, 24, 36, 60], size=app_count),
            "dti_ratio": dti_ratios,
            "existing_delinquencies": delinq,
            "utilization_ratio": rng.uniform(0.05, 0.95, size=app_count),
            "pub_rec_flag": rng.integers(0, 2, size=app_count),
            "default_label": default_labels,
        }
    )

    store.write_feature_group(
        "customer_profiles", profiles, schema_hash=CUSTOMER_PROFILES_CONTRACT.schema_hash()
    )
    store.write_feature_group(
        "card_window_aggs", aggs, schema_hash=CARD_WINDOW_AGGS_CONTRACT.schema_hash()
    )
    store.write_feature_group(
        "credit_applications", apps, schema_hash=CREDIT_APPLICATIONS_CONTRACT.schema_hash()
    )


def test_read_only_feast_store_raises_when_unpopulated(tmp_path: Path) -> None:
    repo_path = tmp_path / "feature_repo"
    data_dir = repo_path / "data"
    with pytest.raises(FileNotFoundError, match="Feature Store data not found"):
        FeastFeatureStore(
            repo_path=repo_path,
            data_dir=data_dir,
            apply_on_init=False,
            read_only=True,
        )


@pytest.mark.parametrize(
    ("store_type", "domain", "expected_model"),
    [
        ("batch", "credit", "credit_risk_batch"),
        ("batch", "fraud", "fraud_batch"),
        ("batch", "churn", "churn_batch"),
        ("real_time", "fraud", "fraud_online"),
    ],
)
def test_training_consumes_feast_store_and_registers_mlflow_models(
    tmp_path: Path,
    store_type: FeatureStoreType,
    domain: FeatureDomain,
    expected_model: str,
) -> None:
    repo_path = tmp_path / "feature_repo"
    data_dir = tmp_path / "feast_data"
    _populate_feast_store(repo_path, data_dir)

    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').resolve()}"
    artifact_dir = tmp_path / "models"

    result = run_training(
        repo_path=repo_path,
        data_dir=data_dir,
        artifact_dir=artifact_dir,
        store_type=store_type,
        domain=domain,
        mlflow_tracking_uri=tracking_uri,
        mlflow_experiment="test_training_integration",
        executor="local_docker",
    )

    assert result.model_name == expected_model
    assert result.store_type == store_type
    assert result.domain == domain
    assert result.rows_used > 0
    assert result.challenger_registered is True
    assert result.registry_backend == "mlflow"

    registry = MlflowModelRegistry(
        tracking_uri=tracking_uri,
        experiment_name="test_training_integration",
    )
    registered = registry.get_latest(expected_model)
    assert registered is not None
    assert registered.feature_view_version == "v1"
    assert registered.feature_schema_hash != ""
    assert registered.dataset_sha256 == result.dataset_sha256
    assert registered.executor == "local_docker"
    assert "roc_auc" in registered.metrics
    assert "parity_passed" in registered.gate_flags

    # Hydrated ONNX + TabularPreprocessor can score each domain's own Feast rows directly
    spec = resolve_training_domain_spec(store_type, domain)
    preproc = TabularPreprocessor.load(registered.preprocessor_path)
    sess = ort.InferenceSession(registered.onnx_model_path)
    store = FeastFeatureStore(
        repo_path=repo_path, data_dir=data_dir, apply_on_init=False, read_only=True
    )
    spine = store.read_feature_group(spec.entity_group).head(3)
    joined = store.get_historical_features(
        spine[[*spec.entity_keys, "event_timestamp"]],
        spec.feature_groups,
    )
    probs = np.asarray(sess.run(None, {"input": preproc.transform_features(joined)})[1])[:, 1]
    assert probs.shape == (3,)
    assert np.all((probs >= 0.0) & (probs <= 1.0))

    if store_type == "batch" and domain == "credit":
        assert result.gate_passed is True
        assert result.promoted is True
        champion = registry.get_champion(expected_model)
        assert champion is not None
        assert champion.version == result.champion_version

        # Second passing run rotates @champion -> @previous
        second = run_training(
            repo_path=repo_path,
            data_dir=data_dir,
            artifact_dir=artifact_dir,
            store_type="batch",
            domain="credit",
            mlflow_tracking_uri=tracking_uri,
            mlflow_experiment="test_training_integration",
            num_boost_round=120,
        )
        assert second.promoted is True
        assert second.previous_version == result.champion_version
        previous = registry.get_previous(expected_model)
        assert previous is not None
        assert previous.version == result.champion_version


def test_training_cli_executes_with_feast_mlflow_and_require_promotion(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo_path = tmp_path / "feature_repo"
    data_dir = tmp_path / "feast_data"
    _populate_feast_store(repo_path, data_dir)
    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').resolve()}"

    exit_ok = training_pipeline_mod.main(
        [
            "--config",
            str(_REPO_ROOT / "configs" / "credit_risk.yaml"),
            "--repo-path",
            str(repo_path),
            "--data-dir",
            str(data_dir),
            "--artifact-dir",
            str(tmp_path / "artifacts"),
            "--mlflow-tracking-uri",
            tracking_uri,
            "--require-promotion",
        ]
    )
    assert exit_ok == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["model_name"] == "credit_risk_batch"
    assert payload["promoted"] is True
    assert payload["registry_backend"] == "mlflow"

    # Strict config blocks promotion and exits 1 when --require-promotion is set
    strict_cfg = tmp_path / "strict.yaml"
    strict_cfg.write_text(
        "store_type: batch\ndomain: credit\nvalidation_gate:\n  min_roc_auc: 0.999999\n",
        encoding="utf-8",
    )
    exit_blocked = training_pipeline_mod.main(
        [
            "--config",
            str(strict_cfg),
            "--repo-path",
            str(repo_path),
            "--data-dir",
            str(data_dir),
            "--artifact-dir",
            str(tmp_path / "artifacts"),
            "--mlflow-tracking-uri",
            tracking_uri,
            "--require-promotion",
        ]
    )
    assert exit_blocked == 1
    blocked_payload = json.loads(capsys.readouterr().out)
    assert blocked_payload["promoted"] is False


def test_training_and_jupyter_dockerfiles_use_train_extra_and_in_repo_paths() -> None:
    train_df_path = _REPO_ROOT / "docker" / "Dockerfile.train"
    jupyter_df_path = _REPO_ROOT / "docker" / "Dockerfile.jupyter"
    assert train_df_path.is_file(), f"Missing {train_df_path}"
    assert jupyter_df_path.is_file(), f"Missing {jupyter_df_path}"

    train_dockerfile = train_df_path.read_text(encoding="utf-8")
    assert "ghcr.io/astral-sh/uv:0.13.8" in train_dockerfile
    assert "libgomp1" in train_dockerfile
    assert "USER 50000:0" in train_dockerfile
    assert "--extra train" in train_dockerfile
    assert '"python", "-m", "fti_pipelines.training.pipeline"' in train_dockerfile
    for token in _FORBIDDEN_CONTAINER_TOKENS:
        assert token not in train_dockerfile

    jupyter_dockerfile = jupyter_df_path.read_text(encoding="utf-8")
    assert "ghcr.io/astral-sh/uv:0.13.8" in jupyter_dockerfile
    assert "libgomp1" in jupyter_dockerfile
    assert "USER 50000:0" in jupyter_dockerfile
    assert "--extra train" in jupyter_dockerfile
    assert "jupyterlab==" in jupyter_dockerfile
    assert "--no-cache" in train_dockerfile
    assert "--no-cache" in jupyter_dockerfile
    assert "COPY --chown=50000:0 notebooks ./notebooks" in jupyter_dockerfile
    for token in _FORBIDDEN_CONTAINER_TOKENS:
        assert token not in jupyter_dockerfile

    pyproject = tomllib.loads((_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    extras = pyproject["project"]["optional-dependencies"]
    assert "train" in extras
    train_joined = " ".join(extras["train"]).lower()
    for pkg in ("lightgbm", "mlflow", "onnxmltools", "onnxruntime", "pyyaml", "scikit-learn"):
        assert pkg in train_joined


def test_notebooks_are_valid_nbformat_with_clean_outputs_and_fti_imports() -> None:
    expected_notebooks = [
        "01_batch_credit_training.ipynb",
        "02_batch_fraud_training.ipynb",
        "03_batch_churn_training.ipynb",
        "04_realtime_fraud_training.ipynb",
        "validate_models_and_features.ipynb",
    ]
    notebooks_dir = _REPO_ROOT / "notebooks"
    for filename in expected_notebooks:
        nb_path = notebooks_dir / filename
        assert nb_path.is_file(), f"Missing notebook: {nb_path}"
        data = json.loads(nb_path.read_text(encoding="utf-8"))
        assert data["nbformat"] == 4
        cells = data["cells"]
        assert any(c["cell_type"] == "markdown" for c in cells)
        code_cells = [c for c in cells if c["cell_type"] == "code"]
        assert len(code_cells) >= 2

        full_source = ""
        for cell in code_cells:
            assert cell["outputs"] == [], f"Expected empty outputs in {filename}"
            assert cell["execution_count"] is None, f"Expected null execution_count in {filename}"
            source = "".join(cell["source"])
            ast.parse(source, filename=filename)
            full_source += source + "\n"

        assert "fti_pipelines.shared" in full_source
        assert "financial_feature_store" not in full_source
        assert "financial_training_pipeline" not in full_source
