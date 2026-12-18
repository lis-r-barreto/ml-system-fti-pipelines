"""External-behavior contract tests for ModelRegistry (InMemory and MLflow adapters)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import MappingProxyType

import pytest

from fti_pipelines.shared.adapters.in_memory_model_registry import InMemoryModelRegistry
from fti_pipelines.shared.adapters.mlflow_registry import MlflowModelRegistry
from fti_pipelines.shared.ports.model_registry import (
    ModelRegistry,
    RegisteredModel,
    resolve_model_artifact,
    validate_model_name,
)


def _write_dummy_artifacts(base_dir: Path, tag: str) -> tuple[str, str, str]:
    base_dir.mkdir(parents=True, exist_ok=True)
    native = base_dir / f"model_{tag}.txt"
    onnx = base_dir / f"model_{tag}.onnx"
    preproc = base_dir / f"preprocessor_{tag}.joblib"
    native.write_text(f"native-{tag}", encoding="utf-8")
    onnx.write_bytes(f"onnx-{tag}".encode())
    preproc.write_bytes(f"preproc-{tag}".encode())
    return str(native), str(onnx), str(preproc)


def _build_candidate(
    artifact_dir: Path,
    *,
    model_name: str = "credit_risk_batch",
    tag: str = "v1",
    run_id: str = "run-1",
    feature_view_version: str = "v1",
    feature_schema_hash: str = "schema-hash-1",
    roc_auc: float = 0.86,
) -> RegisteredModel:
    native_path, onnx_path, preproc_path = _write_dummy_artifacts(artifact_dir, tag)
    return RegisteredModel(
        model_name=model_name,
        version=0,
        status="challenger",
        run_id=run_id,
        created_at="2026-05-01T12:00:00+00:00",
        feature_view_name="credit_applications",
        feature_view_version=feature_view_version,
        feature_schema_hash=feature_schema_hash,
        dataset_sha256=f"dataset-{tag}",
        native_model_path=native_path,
        onnx_model_path=onnx_path,
        preprocessor_path=preproc_path,
        git_sha="deadbeef1234",
        dvc_lock_hash="dvc-hash-1",
        pipeline_version="0.2.0",
        compute_backend="cpu",
        executor="pytest_contract",
        timestamp_start="2026-05-01T00:00:00+00:00",
        timestamp_end="2026-05-01T11:59:00+00:00",
        colab_gpu_type="T4",
        colab_session_name="sess-1",
        colab_runtime_id="rt-1",
        cloud_provider="github_actions",
        cloud_trigger_event="workflow_dispatch",
        cloud_workflow_run_id="999",
        store_type="batch",
        domain="credit",
        target_column="default_label",
        feature_groups=("customer_profiles", "card_window_aggs", "credit_applications"),
        gate_passed=True,
        gate_reasons=("roc_auc>=0.75", "onnx_parity_ok"),
        gate_flags=MappingProxyType({"quality_ok": True, "fairness_ok": True}),
        params=MappingProxyType({"num_leaves": "31", "learning_rate": "0.05"}),
        model_description="Credit risk LightGBM classifier",
        metrics=MappingProxyType(
            {
                "roc_auc": roc_auc,
                "default_recall": 0.79,
                "brier_score": 0.11,
            }
        ),
    )


@pytest.fixture(params=["in_memory", "mlflow"])
def registry_factory(
    request: pytest.FixtureRequest,
    tmp_path: Path,
) -> Callable[[], ModelRegistry]:
    backend = str(request.param)
    if backend == "in_memory":
        instance = InMemoryModelRegistry()
        return lambda: instance

    tracking_uri = f"sqlite:///{tmp_path / 'mlflow_contract.db'}"
    cache_dir = tmp_path / "mlflow_cache"

    def _make_mlflow() -> ModelRegistry:
        return MlflowModelRegistry(
            tracking_uri=tracking_uri,
            experiment_name="fti_contract_test",
            environment="hom",
            artifact_cache_dir=cache_dir,
        )

    return _make_mlflow


def test_registry_implements_protocol_and_empty_lookups(
    registry_factory: Callable[[], ModelRegistry],
) -> None:
    registry = registry_factory()
    assert isinstance(registry, ModelRegistry)
    assert registry.get_champion("credit_risk_batch") is None
    assert registry.get_challenger("credit_risk_batch") is None
    assert registry.get_previous("credit_risk_batch") is None
    assert registry.get_by_alias("credit_risk_batch", "champion") is None
    assert registry.get_latest("credit_risk_batch") is None


def test_register_challenger_assigns_monotonic_versions_and_preserves_full_lineage(
    registry_factory: Callable[[], ModelRegistry],
    tmp_path: Path,
) -> None:
    registry = registry_factory()
    c1 = registry.register_challenger(
        _build_candidate(tmp_path / "c1", tag="v1", run_id="r1", roc_auc=0.84)
    )
    c2 = registry.register_challenger(
        _build_candidate(tmp_path / "c2", tag="v2", run_id="r2", roc_auc=0.88)
    )

    assert c1.version == 1
    assert c1.status == "challenger"
    assert c2.version == 2
    assert c2.status == "challenger"

    # Re-instantiate to exercise persistence for MlflowModelRegistry
    fresh = registry_factory()
    active = fresh.get_challenger("credit_risk_batch")
    assert active is not None
    assert active.version == 2
    assert active.status == "challenger"
    assert active.feature_view_name == "credit_applications"
    assert active.feature_view_version == "v1"
    assert active.feature_schema_hash == "schema-hash-1"
    assert active.dataset_sha256 == "dataset-v2"
    assert active.timestamp_start == "2026-05-01T00:00:00+00:00"
    assert active.timestamp_end == "2026-05-01T11:59:00+00:00"
    assert dict(active.params) == {"num_leaves": "31", "learning_rate": "0.05"}
    assert active.metrics["roc_auc"] == pytest.approx(0.88)
    assert active.metrics["default_recall"] == pytest.approx(0.79)
    assert active.gate_passed is True
    assert active.gate_reasons == ("roc_auc>=0.75", "onnx_parity_ok")
    assert dict(active.gate_flags) == {"quality_ok": True, "fairness_ok": True}
    assert active.store_type == "batch"
    assert active.domain == "credit"
    assert active.target_column == "default_label"
    assert active.feature_groups == ("customer_profiles", "card_window_aggs", "credit_applications")
    assert active.git_sha == "deadbeef1234"
    assert active.dvc_lock_hash == "dvc-hash-1"
    assert active.pipeline_version == "0.2.0"
    assert active.compute_backend == "cpu"
    assert active.executor == "pytest_contract"
    assert active.colab_gpu_type == "T4"
    assert active.colab_session_name == "sess-1"
    assert active.colab_runtime_id == "rt-1"
    assert active.cloud_provider == "github_actions"
    assert active.cloud_trigger_event == "workflow_dispatch"
    assert active.cloud_workflow_run_id == "999"
    assert active.model_description == "Credit risk LightGBM classifier"


def test_promote_to_champion_gate_blocking_and_atomic_rotation(
    registry_factory: Callable[[], ModelRegistry],
    tmp_path: Path,
) -> None:
    registry = registry_factory()
    c1 = registry.register_challenger(_build_candidate(tmp_path / "c1", tag="v1", run_id="r1"))

    blocked = registry.promote_to_champion(
        "credit_risk_batch",
        challenger_version=c1.version,
        validation_passed=False,
        validation_summary="fairness gate failed",
    )
    assert blocked["ok"] is False
    assert blocked["error"] == "fairness gate failed"
    assert registry.get_champion("credit_risk_batch") is None
    assert registry.get_challenger("credit_risk_batch") is not None

    wrong_ver = registry.promote_to_champion(
        "credit_risk_batch",
        challenger_version=99,
        validation_passed=True,
    )
    assert wrong_ver["ok"] is False
    assert "99" in str(wrong_ver["error"])

    p1 = registry.promote_to_champion(
        "credit_risk_batch",
        challenger_version=c1.version,
        validation_passed=True,
        validation_summary="all gates passed",
    )
    assert p1 == {
        "ok": True,
        "model_name": "credit_risk_batch",
        "champion_version": 1,
        "previous_version": None,
        "error": None,
    }
    assert registry.get_challenger("credit_risk_batch") is None
    champ1 = registry.get_champion("credit_risk_batch")
    assert champ1 is not None and champ1.version == 1

    c2 = registry.register_challenger(_build_candidate(tmp_path / "c2", tag="v2", run_id="r2"))
    p2 = registry.promote_to_champion(
        "credit_risk_batch",
        challenger_version=c2.version,
        validation_passed=True,
    )
    assert p2 == {
        "ok": True,
        "model_name": "credit_risk_batch",
        "champion_version": 2,
        "previous_version": 1,
        "error": None,
    }
    champ2 = registry.get_champion("credit_risk_batch")
    prev1 = registry.get_previous("credit_risk_batch")
    assert champ2 is not None and champ2.version == 2
    assert prev1 is not None and prev1.version == 1
    assert registry.get_challenger("credit_risk_batch") is None


def test_rollback_to_previous_compatibility_and_challenger_preservation(
    registry_factory: Callable[[], ModelRegistry],
    tmp_path: Path,
) -> None:
    registry = registry_factory()
    c1 = registry.register_challenger(
        _build_candidate(tmp_path / "c1", tag="v1", run_id="r1", feature_view_version="v1")
    )
    registry.promote_to_champion("credit_risk_batch", c1.version, validation_passed=True)

    no_prev = registry.rollback_to_previous("credit_risk_batch")
    assert no_prev["ok"] is False
    assert no_prev["error"] == "no @previous to roll back to"

    c2 = registry.register_challenger(
        _build_candidate(tmp_path / "c2", tag="v2", run_id="r2", feature_view_version="v2")
    )
    registry.promote_to_champion("credit_risk_batch", c2.version, validation_passed=True)

    # Register a new challenger v3 to confirm rollback preserves unrelated @challenger
    c3 = registry.register_challenger(
        _build_candidate(tmp_path / "c3", tag="v3", run_id="r3", feature_view_version="v2")
    )

    mismatch = registry.rollback_to_previous("credit_risk_batch")
    assert mismatch["ok"] is False
    assert "feature_view_version" in str(mismatch["error"])
    champ = registry.get_champion("credit_risk_batch")
    assert champ is not None and champ.version == 2

    explicit_mismatch = registry.rollback_to_previous(
        "credit_risk_batch", expected_feature_view_version="v2"
    )
    assert explicit_mismatch["ok"] is False
    assert "feature_view_version" in str(explicit_mismatch["error"])

    allowed = registry.rollback_to_previous(
        "credit_risk_batch", expected_feature_view_version="v1"
    )
    assert allowed == {
        "ok": True,
        "model_name": "credit_risk_batch",
        "champion_version": 1,
        "previous_version": 2,
        "feature_view_version": "v1",
        "error": None,
    }
    champ_after = registry.get_champion("credit_risk_batch")
    prev_after = registry.get_previous("credit_risk_batch")
    chall_after = registry.get_challenger("credit_risk_batch")
    assert champ_after is not None and champ_after.version == 1
    assert prev_after is not None and prev_after.version == 2
    assert chall_after is not None and chall_after.version == c3.version


def test_get_by_alias_get_latest_and_resolve_model_artifact(
    registry_factory: Callable[[], ModelRegistry],
    tmp_path: Path,
) -> None:
    registry = registry_factory()
    c1 = registry.register_challenger(_build_candidate(tmp_path / "c1", tag="v1", run_id="r1"))
    registry.promote_to_champion("credit_risk_batch", c1.version, validation_passed=True)
    c2 = registry.register_challenger(_build_candidate(tmp_path / "c2", tag="v2", run_id="r2"))

    by_champ = registry.get_by_alias("credit_risk_batch", "champion")
    by_chall = registry.get_by_alias("credit_risk_batch", "challenger")
    latest = registry.get_latest("credit_risk_batch")

    assert by_champ is not None and by_champ.version == c1.version
    assert by_chall is not None and by_chall.version == c2.version
    assert latest is not None and latest.version == c2.version
    assert latest == by_chall

    assert resolve_model_artifact(
        registry, "credit_risk_batch", resolution_mode="champion"
    ) == by_champ
    assert resolve_model_artifact(
        registry, "credit_risk_batch", resolution_mode="latest"
    ) == latest
    assert resolve_model_artifact(
        registry, "credit_risk_batch", resolution_mode="champion_or_latest"
    ) == by_champ

    with pytest.raises(ValueError, match="resolution_mode"):
        resolve_model_artifact(
            registry, "credit_risk_batch", resolution_mode="invalid"  # type: ignore[arg-type]
        )

    # When no champion exists, champion_or_latest falls back to latest
    c_only = registry.register_challenger(
        _build_candidate(tmp_path / "f1", model_name="fraud_online", tag="f1", run_id="rf1")
    )
    assert resolve_model_artifact(registry, "fraud_online", resolution_mode="champion") is None
    fallback = resolve_model_artifact(
        registry, "fraud_online", resolution_mode="champion_or_latest"
    )
    assert fallback is not None and fallback.version == c_only.version


@pytest.mark.parametrize(
    "bad_name",
    ["", "   ", "bad name", "name' OR '1'='1", "../evil", ".hidden", "-dash"],
)
def test_validate_model_name_rejects_unsafe_names(
    registry_factory: Callable[[], ModelRegistry],
    bad_name: str,
) -> None:
    with pytest.raises(ValueError, match="model_name"):
        validate_model_name(bad_name)

    registry = registry_factory()
    with pytest.raises(ValueError, match="model_name"):
        registry.get_by_alias(bad_name, "champion")
    with pytest.raises(ValueError, match="model_name"):
        registry.get_latest(bad_name)


def test_registered_model_freezes_mappings_and_in_memory_guards_duplicates(
    tmp_path: Path,
) -> None:
    raw_params = {"lr": "0.1"}
    model = RegisteredModel(
        model_name="credit_risk_batch",
        version=1,
        status="challenger",
        run_id="r1",
        created_at="2026-05-01T00:00:00+00:00",
        feature_view_name="credit_applications",
        feature_view_version="v1",
        feature_schema_hash="h1",
        dataset_sha256="d1",
        native_model_path="n.txt",
        onnx_model_path="o.onnx",
        preprocessor_path="p.joblib",
        params=raw_params,
    )
    raw_params["lr"] = "0.9"
    assert isinstance(model.params, MappingProxyType)
    assert model.params["lr"] == "0.1"

    mem = InMemoryModelRegistry()
    assert mem.get_champion("unknown_model") is None
    assert "unknown_model" not in mem._entries

    c1 = _build_candidate(tmp_path / "m1", tag="m1", run_id="rm1")
    mem.register_challenger(RegisteredModel(**{**c1.__dict__, "version": 1}))
    with pytest.raises(ValueError, match="already exists"):
        mem.register_challenger(RegisteredModel(**{**c1.__dict__, "version": 1}))
