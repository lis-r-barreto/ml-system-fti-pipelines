"""MLflow-specific persistence, artifact restoration, environment, and isolation tests."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from types import MappingProxyType

import pytest
from mlflow.tracking import MlflowClient

from fti_pipelines.shared.adapters.mlflow_registry import MlflowModelRegistry
from fti_pipelines.shared.ports.model_registry import RegisteredModel

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_bundle_files(
    base_dir: Path,
    tag: str,
    *,
    include_report: bool = False,
) -> dict[str, Path]:
    base_dir.mkdir(parents=True, exist_ok=True)
    native = base_dir / f"model_{tag}.txt"
    onnx = base_dir / f"model_{tag}.onnx"
    preproc = base_dir / f"preprocessor_{tag}.joblib"
    native.write_text(f"native-booster-{tag}", encoding="utf-8")
    onnx.write_bytes(f"onnx-bytes-{tag}".encode())
    preproc.write_bytes(f"joblib-bytes-{tag}".encode())
    files = {"native": native, "onnx": onnx, "preprocessor": preproc}
    if include_report:
        report = base_dir / f"validation_report_{tag}.json"
        report.write_text('{"ok": true}', encoding="utf-8")
        files["report"] = report
    return files


def _candidate(base_dir: Path, *, tag: str, include_report: bool = False) -> RegisteredModel:
    files = _make_bundle_files(base_dir, tag, include_report=include_report)
    return RegisteredModel(
        model_name="credit_risk_batch",
        version=0,
        status="challenger",
        run_id=f"run-{tag}",
        created_at="2026-05-01T12:00:00+00:00",
        feature_view_name="credit_applications",
        feature_view_version="v1",
        feature_schema_hash="schema-hash-abc123",
        dataset_sha256="dataset-sha-xyz789",
        native_model_path=str(files["native"]),
        onnx_model_path=str(files["onnx"]),
        preprocessor_path=str(files["preprocessor"]),
        validation_report_path=str(files["report"]) if include_report else None,
        params=MappingProxyType({"max_depth": "6"}),
        metrics=MappingProxyType({"roc_auc": 0.87, "default_recall": 0.78, "brier_score": 0.12}),
    )


def test_mlflow_registry_persists_and_restores_artifacts_after_source_deletion(
    tmp_path: Path,
) -> None:
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    registry = MlflowModelRegistry(
        tracking_uri=tracking_uri,
        experiment_name="fti_pipelines_test",
        environment="hom",
    )

    train_dir = tmp_path / "ephemeral_train"
    registered = registry.register_challenger(_candidate(train_dir, tag="v1", include_report=True))
    assert registered.version == 1

    # Remove original artifact directory and verify restoration from MLflow store
    shutil.rmtree(train_dir)
    fresh = MlflowModelRegistry(
        tracking_uri=tracking_uri,
        experiment_name="fti_pipelines_test",
        environment="hom",
        artifact_cache_dir=tmp_path / "restored_cache",
    )
    fetched = fresh.get_challenger("credit_risk_batch")
    assert fetched is not None
    assert Path(fetched.native_model_path).read_text(encoding="utf-8") == "native-booster-v1"
    assert Path(fetched.onnx_model_path).read_bytes() == b"onnx-bytes-v1"
    assert Path(fetched.preprocessor_path).read_bytes() == b"joblib-bytes-v1"
    assert fetched.validation_report_path is not None
    assert Path(fetched.validation_report_path).read_text(encoding="utf-8") == '{"ok": true}'

    downloaded = fresh.download_artifacts(fetched, tmp_path / "explicit_dst")
    assert downloaded["native"].read_text(encoding="utf-8") == "native-booster-v1"
    assert downloaded["onnx"].read_bytes() == b"onnx-bytes-v1"
    assert downloaded["preprocessor"].read_bytes() == b"joblib-bytes-v1"

    client = MlflowClient(tracking_uri=tracking_uri)
    bundle_entries = {item.path for item in client.list_artifacts(fetched.run_id, "bundle")}
    assert "bundle/validation_report_v1.json" in bundle_entries
    assert not (_REPO_ROOT / "mlruns").exists()


def test_mlflow_registry_missing_artifact_raises_file_not_found(tmp_path: Path) -> None:
    registry = MlflowModelRegistry(tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}")
    missing = RegisteredModel(
        model_name="credit_risk_batch",
        version=0,
        status="challenger",
        run_id="r0",
        created_at="2026-05-01T00:00:00+00:00",
        feature_view_name="credit_applications",
        feature_view_version="v1",
        feature_schema_hash="h1",
        dataset_sha256="s1",
        native_model_path=str(tmp_path / "missing.txt"),
        onnx_model_path=str(tmp_path / "missing.onnx"),
        preprocessor_path=str(tmp_path / "missing.joblib"),
    )
    with pytest.raises(FileNotFoundError, match="Missing native artifact"):
        registry.register_challenger(missing)


def test_mlflow_registry_from_env_configuration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("MLFLOW_EXPERIMENT_NAME", raising=False)
    monkeypatch.delenv("MLFLOW_ENVIRONMENT", raising=False)
    monkeypatch.delenv("MLFLOW_UI_URL", raising=False)

    with pytest.raises(ValueError, match="MLFLOW_TRACKING_URI"):
        MlflowModelRegistry.from_env()

    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'local.db'}")
    local_reg = MlflowModelRegistry.from_env()
    assert local_reg.environment == "local"
    assert local_reg.experiment_name == "fti_pipelines"

    monkeypatch.setenv("MLFLOW_ENVIRONMENT", "hom")
    hom_reg = MlflowModelRegistry.from_env()
    assert hom_reg.environment == "hom"
    assert hom_reg.experiment_name == "fti_pipelines_hom"

    monkeypatch.setenv("MLFLOW_ENVIRONMENT", "prd")
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "custom_prd_exp")
    monkeypatch.setenv("MLFLOW_UI_URL", "http://localhost:5000/")
    prd_reg = MlflowModelRegistry.from_env()
    assert prd_reg.environment == "prd"
    assert prd_reg.experiment_name == "custom_prd_exp"
    assert prd_reg.ui_url == "http://localhost:5000"


def test_mlflow_registry_formats_run_and_model_ui_urls(tmp_path: Path) -> None:
    tracking_uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    no_ui = MlflowModelRegistry(tracking_uri=tracking_uri)
    registered = no_ui.register_challenger(_candidate(tmp_path / "art_ui", tag="ui"))
    assert no_ui.run_ui_url(registered.run_id) is None
    assert no_ui.model_ui_url("credit_risk_batch", registered.version) is None

    with_ui = MlflowModelRegistry(tracking_uri=tracking_uri, ui_url="http://localhost:5000/")
    run_url = with_ui.run_ui_url(registered.run_id)
    assert run_url is not None
    assert run_url.startswith("http://localhost:5000/#/experiments/")
    assert run_url.endswith(f"/runs/{registered.run_id}")
    assert (
        with_ui.model_ui_url("credit_risk_batch", registered.version)
        == f"http://localhost:5000/#/models/credit_risk_batch/versions/{registered.version}"
    )
    assert (
        with_ui.model_ui_url("credit_risk_batch")
        == "http://localhost:5000/#/models/credit_risk_batch"
    )


def test_ports_and_adapters_init_do_not_eagerly_import_mlflow_or_sklearn() -> None:
    code = (
        "import sys; "
        "import fti_pipelines.shared.ports; "
        "from fti_pipelines.shared.adapters import ("
        "    FeastFeatureStore, InMemoryFeatureStore, InMemoryModelRegistry"
        "); "
        "assert 'mlflow' not in sys.modules; "
        "assert 'sklearn' not in sys.modules"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
