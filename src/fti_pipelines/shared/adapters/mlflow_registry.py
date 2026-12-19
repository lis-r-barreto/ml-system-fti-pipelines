"""MLflow 3 ModelRegistry adapter supporting local SQLite, MLflow server, and DagsHub."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from types import MappingProxyType

import mlflow
from mlflow.entities.model_registry import ModelVersion
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from fti_pipelines.shared.ports.model_registry import (
    RegisteredModel,
    validate_model_name,
    validate_rollback_compatibility,
    version_of,
)

_ARTIFACT_BUNDLE_DIR = "bundle"
_MISSING_ALIAS_ERRORS = frozenset({"RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE"})
_ARTIFACT_SPECS = (
    ("native", "native_artifact_relpath", "model.txt"),
    ("onnx", "onnx_artifact_relpath", "model.onnx"),
    ("preprocessor", "preprocessor_artifact_relpath", "preprocessor.joblib"),
)


class MlflowModelRegistry:
    """MLflow 3 implementation of the `ModelRegistry` protocol."""

    backend_name: str = "mlflow"

    def __init__(
        self,
        tracking_uri: str,
        *,
        experiment_name: str = "fti_pipelines",
        environment: str = "local",
        registry_uri: str | None = None,
        artifact_location: str | None = None,
        artifact_cache_dir: str | Path | None = None,
        ui_url: str | None = None,
    ) -> None:
        self.tracking_uri = tracking_uri
        self.experiment_name = experiment_name
        self.environment = environment
        self.registry_uri = registry_uri

        raw_ui = ui_url if ui_url is not None else os.environ.get("MLFLOW_UI_URL", "")
        stripped_ui = raw_ui.strip().rstrip("/")
        if stripped_ui:
            self.ui_url: str | None = stripped_ui
        elif tracking_uri.startswith(("http://", "https://")):
            self.ui_url = tracking_uri.rstrip("/")
        else:
            self.ui_url = None

        resolved_artifact_location: str | None
        if tracking_uri.startswith("sqlite:///"):
            db_path = Path(tracking_uri.removeprefix("sqlite:///")).resolve()
            db_path.parent.mkdir(parents=True, exist_ok=True)
            resolved_artifact_location = (
                artifact_location
                if artifact_location is not None
                else (db_path.parent / "mlartifacts").resolve().as_uri()
            )
            resolved_cache_dir = (
                Path(artifact_cache_dir).resolve()
                if artifact_cache_dir is not None
                else (db_path.parent / ".mlflow_artifact_cache").resolve()
            )
        else:
            resolved_artifact_location = artifact_location
            resolved_cache_dir = (
                Path(artifact_cache_dir).resolve()
                if artifact_cache_dir is not None
                else Path(tempfile.mkdtemp(prefix="fti_mlflow_cache_")).resolve()
            )

        self._artifact_location = resolved_artifact_location
        self._cache_dir = resolved_cache_dir
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._client = MlflowClient(tracking_uri=tracking_uri, registry_uri=registry_uri)

    @classmethod
    def from_env(
        cls,
        *,
        tracking_uri: str | None = None,
        experiment_name: str | None = None,
        environment: str | None = None,
        ui_url: str | None = None,
    ) -> MlflowModelRegistry:
        """Construct an `MlflowModelRegistry` from environment variables."""
        resolved_uri = (
            tracking_uri if tracking_uri is not None else os.environ.get("MLFLOW_TRACKING_URI", "")
        ).strip()
        if not resolved_uri:
            raise ValueError("MLFLOW_TRACKING_URI must be set to configure MlflowModelRegistry")

        resolved_env = (
            environment
            if environment is not None
            else os.environ.get("MLFLOW_ENVIRONMENT", "local")
        ).strip() or "local"
        default_exp = (
            f"fti_pipelines_{resolved_env}"
            if resolved_env in {"hom", "prd"}
            else "fti_pipelines"
        )
        resolved_exp = (
            experiment_name
            if experiment_name is not None
            else os.environ.get("MLFLOW_EXPERIMENT_NAME", "")
        ).strip() or default_exp
        registry_uri = os.environ.get("MLFLOW_REGISTRY_URI") or None
        cache_dir = os.environ.get("MLFLOW_ARTIFACT_CACHE_DIR") or None
        resolved_ui = ui_url if ui_url is not None else (os.environ.get("MLFLOW_UI_URL") or None)
        return cls(
            tracking_uri=resolved_uri,
            experiment_name=resolved_exp,
            environment=resolved_env,
            registry_uri=registry_uri,
            artifact_cache_dir=cache_dir,
            ui_url=resolved_ui,
        )

    def register_challenger(self, model: RegisteredModel) -> RegisteredModel:
        """Log run, upload ONNX/native/preprocessor bundle, and assign `@challenger`."""
        safe_name = validate_model_name(model.model_name)
        artifact_paths = {
            "native": Path(model.native_model_path),
            "onnx": Path(model.onnx_model_path),
            "preprocessor": Path(model.preprocessor_path),
        }
        for kind, path in artifact_paths.items():
            if not path.is_file():
                raise FileNotFoundError(f"Missing {kind} artifact for registration: {path}")

        report_relpath: str | None = None
        if model.validation_report_path:
            report_path = Path(model.validation_report_path)
            if report_path.is_file():
                report_relpath = f"{_ARTIFACT_BUNDLE_DIR}/{report_path.name}"

        tags = self._build_lineage_tags(
            model,
            artifact_paths,
            validation_report_relpath=report_relpath,
        )
        experiment_id = self._ensure_experiment()
        run_name = (
            f"{safe_name} | {model.store_type}/{model.domain} | {model.run_id}"
            if model.store_type and model.domain
            else f"{safe_name} | {model.run_id}"
        )
        run = self._client.create_run(
            experiment_id=experiment_id,
            run_name=run_name,
            tags=tags,
        )
        mlflow_run_id = run.info.run_id
        try:
            for param_name, param_value in model.params.items():
                self._client.log_param(mlflow_run_id, param_name, param_value)
            for metric_name, metric_value in model.metrics.items():
                self._client.log_metric(mlflow_run_id, metric_name, float(metric_value))
            for path in artifact_paths.values():
                self._client.log_artifact(
                    mlflow_run_id,
                    str(path),
                    artifact_path=_ARTIFACT_BUNDLE_DIR,
                )
            if model.validation_report_path:
                report_path = Path(model.validation_report_path)
                if report_path.is_file():
                    self._client.log_artifact(
                        mlflow_run_id,
                        str(report_path),
                        artifact_path=_ARTIFACT_BUNDLE_DIR,
                    )
            if model.native_model_obj is not None and not self.tracking_uri.startswith(
                "sqlite:///"
            ):
                mlflow.set_tracking_uri(self.tracking_uri)
                mlflow.set_experiment(self.experiment_name)
                with mlflow.start_run(run_id=mlflow_run_id):
                    mlflow.lightgbm.log_model(
                        model.native_model_obj,
                        name=safe_name,
                    )
        except Exception:
            self._client.set_terminated(mlflow_run_id, status="FAILED")
            raise
        self._client.set_terminated(mlflow_run_id, status="FINISHED")

        self._ensure_registered_model(safe_name, description=model.model_description)
        version_description = self._build_version_description(model)
        mv = self._client.create_model_version(
            name=safe_name,
            source=f"runs:/{mlflow_run_id}/{_ARTIFACT_BUNDLE_DIR}",
            run_id=mlflow_run_id,
            tags=tags,
            description=version_description,
        )
        version_int = int(mv.version)
        self._client.set_registered_model_alias(safe_name, "challenger", str(version_int))
        return replace(
            model,
            model_name=safe_name,
            version=version_int,
            status="challenger",
            run_id=mlflow_run_id,
            feature_groups=tuple(model.feature_groups),
            gate_reasons=tuple(model.gate_reasons),
            gate_flags=MappingProxyType(dict(model.gate_flags)),
            params=MappingProxyType(dict(model.params)),
            metrics=MappingProxyType(dict(model.metrics)),
        )

    def get_by_alias(self, model_name: str, alias: str) -> RegisteredModel | None:
        """Fetch a registered model version by alias and restore its artifact bundle."""
        safe_name = validate_model_name(model_name)
        try:
            mv = self._client.get_model_version_by_alias(safe_name, alias)
        except MlflowException as exc:
            if exc.error_code in _MISSING_ALIAS_ERRORS:
                return None
            raise
        return self._hydrate_model_version(mv, status=alias)

    def get_champion(self, model_name: str) -> RegisteredModel | None:
        """Return the currently promoted `@champion` for `model_name`, if any."""
        return self.get_by_alias(model_name, "champion")

    def get_challenger(self, model_name: str) -> RegisteredModel | None:
        """Return the active `@challenger` for `model_name`, if any."""
        return self.get_by_alias(model_name, "challenger")

    def get_previous(self, model_name: str) -> RegisteredModel | None:
        """Return the last demoted `@previous` for `model_name`, if any."""
        return self.get_by_alias(model_name, "previous")

    def get_latest(self, model_name: str) -> RegisteredModel | None:
        """Return the highest-numbered registered version for `model_name`, if any."""
        safe_name = validate_model_name(model_name)
        try:
            versions = self._client.search_model_versions(f"name='{safe_name}'")
        except MlflowException as exc:
            if exc.error_code in _MISSING_ALIAS_ERRORS:
                return None
            raise
        if not versions:
            return None
        latest_mv = max(versions, key=lambda item: int(item.version))
        status = self._resolve_alias_status(safe_name, int(latest_mv.version))
        return self._hydrate_model_version(latest_mv, status=status)

    def promote_to_champion(
        self,
        model_name: str,
        challenger_version: int,
        *,
        validation_passed: bool,
        validation_summary: str | None = None,
    ) -> dict[str, object]:
        """Atomically rotate `@champion -> @previous` and `@challenger -> @champion`."""
        safe_name = validate_model_name(model_name)
        current_champion = self.get_champion(safe_name)
        current_previous = self.get_previous(safe_name)

        if not validation_passed:
            return {
                "ok": False,
                "model_name": safe_name,
                "champion_version": version_of(current_champion),
                "previous_version": version_of(current_previous),
                "error": validation_summary or "validation gate not met",
            }

        challenger = self.get_challenger(safe_name)
        if challenger is None or challenger.version != challenger_version:
            return {
                "ok": False,
                "model_name": safe_name,
                "champion_version": version_of(current_champion),
                "previous_version": version_of(current_previous),
                "error": f"no challenger at version {challenger_version}",
            }

        if validation_summary:
            self._client.set_model_version_tag(
                safe_name, str(challenger_version), "validation_summary", validation_summary
            )
        self._client.set_model_version_tag(safe_name, str(challenger_version), "promoted", "true")

        previous_version: int | None = None
        try:
            if current_champion is not None:
                previous_version = current_champion.version
                self._client.set_registered_model_alias(
                    safe_name, "previous", str(previous_version)
                )
            self._client.set_registered_model_alias(safe_name, "champion", str(challenger_version))
            self._delete_alias_if_present(safe_name, "challenger")
        except Exception:
            self._restore_aliases(
                safe_name,
                champion_version=version_of(current_champion),
                previous_version=version_of(current_previous),
                challenger_version=challenger.version,
            )
            raise
        return {
            "ok": True,
            "model_name": safe_name,
            "champion_version": challenger_version,
            "previous_version": previous_version,
            "error": None,
        }

    def rollback_to_previous(
        self,
        model_name: str,
        *,
        expected_feature_view_version: str | None = None,
    ) -> dict[str, object]:
        """Atomically restore `@champion <- @previous` after checking `feature_view_version`."""
        safe_name = validate_model_name(model_name)
        current_champion = self.get_champion(safe_name)
        previous = self.get_previous(safe_name)
        failure = validate_rollback_compatibility(
            model_name=safe_name,
            current_champion=current_champion,
            previous=previous,
            expected_feature_view_version=expected_feature_view_version,
        )
        if failure is not None:
            return failure
        if previous is None:
            raise RuntimeError(
                "Invariant violated: previous model missing after compatibility check."
            )

        new_previous_version: int | None = None
        try:
            if current_champion is not None:
                new_previous_version = current_champion.version
                self._client.set_registered_model_alias(
                    safe_name, "previous", str(new_previous_version)
                )
            else:
                self._delete_alias_if_present(safe_name, "previous")

            self._client.set_registered_model_alias(safe_name, "champion", str(previous.version))
        except Exception:
            self._restore_aliases(
                safe_name,
                champion_version=version_of(current_champion),
                previous_version=previous.version,
            )
            raise
        return {
            "ok": True,
            "model_name": safe_name,
            "champion_version": previous.version,
            "previous_version": new_previous_version,
            "feature_view_version": previous.feature_view_version,
            "error": None,
        }

    def download_artifacts(self, model: RegisteredModel, dst_dir: str | Path) -> dict[str, Path]:
        """Download ONNX, native, and preprocessor artifacts for `model` into `dst_dir`."""
        safe_name = validate_model_name(model.model_name)
        target = Path(dst_dir)
        target.mkdir(parents=True, exist_ok=True)
        mv = self._client.get_model_version(safe_name, str(model.version))
        tags = dict(mv.tags or {})
        run_id = mv.run_id or model.run_id
        fallbacks = {
            "native": Path(model.native_model_path).name,
            "onnx": Path(model.onnx_model_path).name,
            "preprocessor": Path(model.preprocessor_path).name,
        }
        return self._download_bundle(run_id, tags, target, fallback_names=fallbacks)

    def run_ui_url(self, run_id: str) -> str | None:
        """Return a host-accessible MLflow UI URL for `run_id`, or `None`."""
        if self.ui_url is None or not run_id:
            return None
        run = self._client.get_run(run_id)
        return f"{self.ui_url}/#/experiments/{run.info.experiment_id}/runs/{run_id}"

    def model_ui_url(self, model_name: str, version: int | None = None) -> str | None:
        """Return a host-accessible MLflow UI URL for `model_name` (and optional version)."""
        safe_name = validate_model_name(model_name)
        if self.ui_url is None:
            return None
        if version is not None:
            return f"{self.ui_url}/#/models/{safe_name}/versions/{version}"
        return f"{self.ui_url}/#/models/{safe_name}"

    def _resolve_alias_status(self, model_name: str, version: int) -> str:
        try:
            rm = self._client.get_registered_model(model_name)
        except MlflowException as exc:
            if exc.error_code in _MISSING_ALIAS_ERRORS:
                return "latest"
            raise
        aliases_map = getattr(rm, "aliases", None) or {}
        for alias in ("champion", "challenger", "previous"):
            aliased_ver = aliases_map.get(alias)
            if aliased_ver is not None and int(aliased_ver) == version:
                return alias
        return "latest"

    def _ensure_experiment(self) -> str:
        exp = self._client.get_experiment_by_name(self.experiment_name)
        if exp is not None:
            return str(exp.experiment_id)
        return str(
            self._client.create_experiment(
                self.experiment_name,
                artifact_location=self._artifact_location,
            )
        )

    def _ensure_registered_model(self, model_name: str, *, description: str | None = None) -> None:
        try:
            self._client.create_registered_model(model_name, description=description)
        except MlflowException as exc:
            if exc.error_code != "RESOURCE_ALREADY_EXISTS":
                raise
            if description:
                self._client.update_registered_model(model_name, description=description)

    def _delete_alias_if_present(self, model_name: str, alias: str) -> None:
        try:
            self._client.delete_registered_model_alias(model_name, alias)
        except MlflowException as exc:
            if exc.error_code not in _MISSING_ALIAS_ERRORS:
                raise

    def _build_lineage_tags(
        self,
        model: RegisteredModel,
        artifact_paths: dict[str, Path],
        *,
        validation_report_relpath: str | None = None,
    ) -> dict[str, str]:
        tags = {
            "feature_view_name": model.feature_view_name,
            "feature_view_version": model.feature_view_version,
            "feature_schema_hash": model.feature_schema_hash,
            "dataset_sha256": model.dataset_sha256,
            "created_at": model.created_at,
            "environment": self.environment,
            "pipeline_run_id": model.run_id,
            "native_artifact_relpath": f"{_ARTIFACT_BUNDLE_DIR}/{artifact_paths['native'].name}",
            "onnx_artifact_relpath": f"{_ARTIFACT_BUNDLE_DIR}/{artifact_paths['onnx'].name}",
            "preprocessor_artifact_relpath": (
                f"{_ARTIFACT_BUNDLE_DIR}/{artifact_paths['preprocessor'].name}"
            ),
        }
        optional_tags: dict[str, str | None] = {
            "git_sha": model.git_sha,
            "dvc_lock_hash": model.dvc_lock_hash,
            "pipeline_version": model.pipeline_version,
            "compute_backend": model.compute_backend,
            "executor": model.executor,
            "start_time": model.timestamp_start,
            "end_time": model.timestamp_end,
            "colab_gpu_type": model.colab_gpu_type,
            "colab_session_name": model.colab_session_name,
            "colab_runtime_id": model.colab_runtime_id,
            "cloud_provider": model.cloud_provider,
            "cloud_trigger_event": model.cloud_trigger_event,
            "cloud_workflow_run_id": model.cloud_workflow_run_id,
            "store_type": model.store_type,
            "domain": model.domain,
            "target_column": model.target_column,
            "feature_groups": ",".join(model.feature_groups) if model.feature_groups else None,
            "model_description": model.model_description,
            "validation_report_relpath": validation_report_relpath,
            "gate_passed": (
                "true"
                if model.gate_passed is True
                else ("false" if model.gate_passed is False else None)
            ),
            "gate_status": (
                "PASSED"
                if model.gate_passed is True
                else ("BLOCKED" if model.gate_passed is False else None)
            ),
            "gate_reasons": (
                "; ".join(model.gate_reasons)
                if model.gate_reasons
                else ("none" if model.gate_passed is not None else None)
            ),
            "gate_reasons_json": (
                json.dumps(list(model.gate_reasons)) if model.gate_reasons else None
            ),
            "promoted": "false",
        }
        for key, value in optional_tags.items():
            if value is not None:
                tags[key] = value
        for flag_name, flag_value in model.gate_flags.items():
            tags[f"flag_{flag_name}"] = "true" if flag_value else "false"
        return tags

    @staticmethod
    def _build_version_description(model: RegisteredModel) -> str | None:
        parts: list[str] = []
        if model.model_description:
            parts.append(model.model_description)
        if model.gate_passed is not None:
            status = "PASSED" if model.gate_passed else "BLOCKED"
            parts.append(f"Gate: {status}")
            if model.gate_reasons:
                parts.append(f"Reasons: {'; '.join(model.gate_reasons)}")
        auc = model.metrics.get("roc_auc")
        recall = model.metrics.get("default_recall")
        brier = model.metrics.get("brier_score")
        if auc is not None and recall is not None and brier is not None:
            parts.append(f"Metrics: AUC={auc:.3f}, Recall={recall:.3f}, Brier={brier:.3f}")
        return " | ".join(parts) if parts else None

    def _hydrate_model_version(self, mv: ModelVersion, *, status: str) -> RegisteredModel:
        tags = dict(mv.tags or {})
        run_id = mv.run_id or ""
        metrics: dict[str, float] = {}
        params: dict[str, str] = {}
        if run_id:
            try:
                run = self._client.get_run(run_id)
                metrics = {k: float(v) for k, v in run.data.metrics.items()}
                params = {str(k): str(v) for k, v in run.data.params.items()}
                for k, v in run.data.tags.items():
                    tags.setdefault(k, v)
            except MlflowException:
                pass

        version_cache = self._cache_dir / mv.name / f"v{mv.version}"
        version_cache.mkdir(parents=True, exist_ok=True)
        bundle = self._download_bundle(run_id, tags, version_cache)
        restored_report_path: str | None = None
        report_relpath = tags.get("validation_report_relpath")
        if report_relpath and run_id:
            local_report = self._client.download_artifacts(
                run_id, report_relpath, dst_path=str(version_cache)
            )
            restored_report_path = str(Path(local_report))

        gate_passed_raw = tags.get("gate_passed")
        gate_passed: bool | None = (
            True
            if gate_passed_raw == "true"
            else (False if gate_passed_raw == "false" else None)
        )

        gate_reasons: tuple[str, ...]
        if "gate_reasons_json" in tags:
            parsed_reasons = json.loads(tags["gate_reasons_json"])
            gate_reasons = tuple(str(item) for item in parsed_reasons)
        elif "gate_reasons" in tags and tags["gate_reasons"] != "none":
            gate_reasons = tuple(
                part.strip() for part in tags["gate_reasons"].split(";") if part.strip()
            )
        else:
            gate_reasons = ()

        gate_flags = {
            key.removeprefix("flag_"): val == "true"
            for key, val in tags.items()
            if key.startswith("flag_")
        }

        raw_feature_groups = tags.get("feature_groups", "")
        feature_groups = tuple(
            item for item in raw_feature_groups.split(",") if item
        )

        return RegisteredModel(
            model_name=mv.name,
            version=int(mv.version),
            status=status,
            run_id=run_id,
            created_at=tags.get("created_at", ""),
            feature_view_name=tags.get("feature_view_name", ""),
            feature_view_version=tags.get("feature_view_version", ""),
            feature_schema_hash=tags.get("feature_schema_hash", ""),
            dataset_sha256=tags.get("dataset_sha256", ""),
            native_model_path=str(bundle["native"]),
            onnx_model_path=str(bundle["onnx"]),
            preprocessor_path=str(bundle["preprocessor"]),
            git_sha=tags.get("git_sha"),
            dvc_lock_hash=tags.get("dvc_lock_hash"),
            pipeline_version=tags.get("pipeline_version"),
            compute_backend=tags.get("compute_backend"),
            executor=tags.get("executor"),
            timestamp_start=tags.get("start_time"),
            timestamp_end=tags.get("end_time"),
            colab_gpu_type=tags.get("colab_gpu_type"),
            colab_session_name=tags.get("colab_session_name"),
            colab_runtime_id=tags.get("colab_runtime_id"),
            cloud_provider=tags.get("cloud_provider"),
            cloud_trigger_event=tags.get("cloud_trigger_event"),
            cloud_workflow_run_id=tags.get("cloud_workflow_run_id"),
            store_type=tags.get("store_type"),
            domain=tags.get("domain"),
            target_column=tags.get("target_column"),
            feature_groups=feature_groups,
            gate_passed=gate_passed,
            gate_reasons=gate_reasons,
            gate_flags=MappingProxyType(gate_flags),
            params=MappingProxyType(params),
            model_description=tags.get("model_description"),
            validation_report_path=restored_report_path,
            metrics=MappingProxyType(metrics),
        )

    def _download_bundle(
        self,
        run_id: str,
        tags: Mapping[str, str],
        dst_dir: Path,
        *,
        fallback_names: Mapping[str, str] | None = None,
    ) -> dict[str, Path]:
        resolved: dict[str, Path] = {}
        for kind, tag_key, default_filename in _ARTIFACT_SPECS:
            filename = (
                fallback_names.get(kind, default_filename)
                if fallback_names is not None
                else default_filename
            )
            relpath = tags.get(tag_key, f"{_ARTIFACT_BUNDLE_DIR}/{filename}")
            local = self._client.download_artifacts(run_id, relpath, dst_path=str(dst_dir))
            resolved[kind] = Path(local)
        return resolved

    def _restore_aliases(
        self,
        model_name: str,
        *,
        champion_version: int | None,
        previous_version: int | None,
        challenger_version: int | None = None,
    ) -> None:
        alias_targets = (
            ("champion", champion_version),
            ("previous", previous_version),
            ("challenger", challenger_version),
        )
        for alias, version in alias_targets:
            try:
                if version is not None:
                    self._client.set_registered_model_alias(model_name, alias, str(version))
                elif alias != "challenger":
                    self._delete_alias_if_present(model_name, alias)
            except MlflowException:
                pass


__all__: list[str] = ["MlflowModelRegistry"]
