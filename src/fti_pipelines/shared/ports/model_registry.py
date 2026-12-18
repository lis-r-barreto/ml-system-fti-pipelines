"""Hexagonal ModelRegistry port for multi-model champion/challenger/previous lifecycle."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal, Protocol, runtime_checkable

ModelAlias = Literal["challenger", "champion", "previous"]
ResolutionMode = Literal["latest", "champion", "champion_or_latest"]

_MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


def validate_model_name(model_name: str) -> str:
    """Validate and return a safe registered model name, raising ValueError otherwise."""
    if not isinstance(model_name, str) or not _MODEL_NAME_RE.fullmatch(model_name):
        raise ValueError(
            f"Invalid model_name {model_name!r}; must match {_MODEL_NAME_RE.pattern!r}."
        )
    return model_name


@dataclass(frozen=True)
class RegisteredModel:
    """A registered model version carrying full Model Lineage metadata and artifact paths."""

    model_name: str
    version: int
    status: str  # "challenger" | "champion" | "previous" | "latest"
    run_id: str
    created_at: str

    feature_view_name: str
    feature_view_version: str
    feature_schema_hash: str
    dataset_sha256: str
    native_model_path: str
    onnx_model_path: str
    preprocessor_path: str

    git_sha: str | None = None
    dvc_lock_hash: str | None = None
    pipeline_version: str | None = None
    compute_backend: str | None = None
    executor: str | None = None
    timestamp_start: str | None = None
    timestamp_end: str | None = None
    colab_gpu_type: str | None = None
    colab_session_name: str | None = None
    colab_runtime_id: str | None = None
    cloud_provider: str | None = None
    cloud_trigger_event: str | None = None
    cloud_workflow_run_id: str | None = None
    store_type: str | None = None
    domain: str | None = None
    target_column: str | None = None
    feature_groups: tuple[str, ...] = ()
    gate_passed: bool | None = None
    gate_reasons: tuple[str, ...] = ()
    gate_flags: Mapping[str, bool] = field(default_factory=lambda: MappingProxyType({}))
    params: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))
    model_description: str | None = None
    validation_report_path: str | None = None
    native_model_obj: object | None = None
    metrics: Mapping[str, float] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        object.__setattr__(self, "feature_groups", tuple(self.feature_groups))
        object.__setattr__(self, "gate_reasons", tuple(self.gate_reasons))
        object.__setattr__(self, "gate_flags", MappingProxyType(dict(self.gate_flags)))
        object.__setattr__(self, "params", MappingProxyType(dict(self.params)))
        object.__setattr__(self, "metrics", MappingProxyType(dict(self.metrics)))


@runtime_checkable
class ModelRegistry(Protocol):
    """Multi-model alias registry (`@challenger`, `@champion`, `@previous`) for FTI models."""

    def register_challenger(self, model: RegisteredModel) -> RegisteredModel:
        """Register a candidate model version as the active `@challenger`."""
        ...

    def get_champion(self, model_name: str) -> RegisteredModel | None:
        """Return the currently promoted `@champion` for `model_name`, if any."""
        ...

    def get_challenger(self, model_name: str) -> RegisteredModel | None:
        """Return the active `@challenger` for `model_name`, if any."""
        ...

    def get_previous(self, model_name: str) -> RegisteredModel | None:
        """Return the last demoted `@previous` for `model_name`, if any."""
        ...

    def get_by_alias(self, model_name: str, alias: str) -> RegisteredModel | None:
        """Return the model version currently assigned to `alias`, if any."""
        ...

    def get_latest(self, model_name: str) -> RegisteredModel | None:
        """Return the highest-numbered registered version for `model_name`, if any."""
        ...

    def promote_to_champion(
        self,
        model_name: str,
        challenger_version: int,
        *,
        validation_passed: bool,
        validation_summary: str | None = None,
    ) -> dict[str, object]:
        """Atomically promote a validated `@challenger` to `@champion`."""
        ...

    def rollback_to_previous(
        self,
        model_name: str,
        *,
        expected_feature_view_version: str | None = None,
    ) -> dict[str, object]:
        """Atomically demote `@champion` and restore `@previous` as `@champion`."""
        ...


def validate_rollback_compatibility(
    *,
    model_name: str,
    current_champion: RegisteredModel | None,
    previous: RegisteredModel | None,
    expected_feature_view_version: str | None,
) -> dict[str, object] | None:
    """Return a structured failure payload if rollback is invalid, else `None`."""
    champion_version = current_champion.version if current_champion is not None else None
    if previous is None:
        return {
            "ok": False,
            "model_name": model_name,
            "champion_version": champion_version,
            "previous_version": None,
            "error": "no @previous to roll back to",
        }
    target_fv = (
        expected_feature_view_version
        if expected_feature_view_version is not None
        else (current_champion.feature_view_version if current_champion is not None else None)
    )
    if target_fv is not None and previous.feature_view_version != target_fv:
        return {
            "ok": False,
            "model_name": model_name,
            "champion_version": champion_version,
            "previous_version": previous.version,
            "feature_view_version": previous.feature_view_version,
            "error": (
                "incompatible feature_view_version: "
                f"previous={previous.feature_view_version!r}, expected={target_fv!r}"
            ),
        }
    return None


def version_of(model: RegisteredModel | None) -> int | None:
    """Return `model.version` when `model` is present, else `None`."""
    return model.version if model is not None else None


def resolve_model_artifact(
    registry: ModelRegistry,
    model_name: str,
    *,
    resolution_mode: ResolutionMode = "latest",
) -> RegisteredModel | None:
    """Resolve a `RegisteredModel` via `champion`, `latest`, or `champion_or_latest`."""
    safe_name = validate_model_name(model_name)
    if resolution_mode == "champion":
        return registry.get_by_alias(safe_name, "champion")
    if resolution_mode == "champion_or_latest":
        champion = registry.get_by_alias(safe_name, "champion")
        if champion is not None:
            return champion
        return registry.get_latest(safe_name)
    if resolution_mode == "latest":
        return registry.get_latest(safe_name)
    raise ValueError(
        f"Unsupported resolution_mode {resolution_mode!r}; "
        "expected 'latest', 'champion', or 'champion_or_latest'."
    )
