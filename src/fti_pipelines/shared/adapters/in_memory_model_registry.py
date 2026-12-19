"""In-memory ModelRegistry adapter for fast offline tests and local runs."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from types import MappingProxyType

from fti_pipelines.shared.ports.model_registry import (
    RegisteredModel,
    validate_model_name,
    validate_rollback_compatibility,
    version_of,
)


@dataclass
class _RegistryEntry:
    model_name: str
    challenger: RegisteredModel | None = None
    champion: RegisteredModel | None = None
    previous: RegisteredModel | None = None
    next_version: int = 1
    history: list[RegisteredModel] = field(default_factory=list)


class InMemoryModelRegistry:
    """Thread-unsafe in-memory implementation of the ModelRegistry protocol."""

    backend_name: str = "in_memory"

    def __init__(self) -> None:
        self._entries: dict[str, _RegistryEntry] = {}

    def _entry(self, model_name: str) -> _RegistryEntry:
        safe_name = validate_model_name(model_name)
        entry = self._entries.get(safe_name)
        if entry is None:
            entry = _RegistryEntry(model_name=safe_name)
            self._entries[safe_name] = entry
        return entry

    def _peek_entry(self, model_name: str) -> _RegistryEntry | None:
        safe_name = validate_model_name(model_name)
        return self._entries.get(safe_name)

    def register_challenger(self, model: RegisteredModel) -> RegisteredModel:
        """Register a candidate model version as the active `@challenger`."""
        entry = self._entry(model.model_name)
        if model.version <= 0:
            assigned_version = entry.next_version
            entry.next_version += 1
        else:
            if any(existing.version == model.version for existing in entry.history):
                raise ValueError(
                    f"Model '{entry.model_name}' version {model.version} already exists"
                )
            assigned_version = model.version
            entry.next_version = max(entry.next_version, model.version + 1)

        challenger = replace(
            model,
            version=assigned_version,
            status="challenger",
            feature_groups=tuple(model.feature_groups),
            gate_reasons=tuple(model.gate_reasons),
            gate_flags=MappingProxyType(dict(model.gate_flags)),
            params=MappingProxyType(dict(model.params)),
            metrics=MappingProxyType(dict(model.metrics)),
        )
        entry.challenger = challenger
        entry.history.append(challenger)
        return challenger

    def get_by_alias(self, model_name: str, alias: str) -> RegisteredModel | None:
        """Return the model version assigned to `alias`, if any."""
        entry = self._peek_entry(model_name)
        if entry is None:
            return None
        if alias == "champion":
            return entry.champion
        if alias == "challenger":
            return entry.challenger
        if alias == "previous":
            return entry.previous
        return None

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
        entry = self._peek_entry(model_name)
        if entry is None or not entry.history:
            return None
        latest = max(entry.history, key=lambda item: item.version)
        for active in (entry.champion, entry.challenger, entry.previous):
            if active is not None and active.version == latest.version:
                return active
        return replace(latest, status="latest")

    def promote_to_champion(
        self,
        model_name: str,
        challenger_version: int,
        *,
        validation_passed: bool,
        validation_summary: str | None = None,
    ) -> dict[str, object]:
        """Atomically rotate `@champion -> @previous` and `@challenger -> @champion`."""
        entry = self._entry(model_name)
        if not validation_passed:
            return {
                "ok": False,
                "model_name": entry.model_name,
                "champion_version": version_of(entry.champion),
                "previous_version": version_of(entry.previous),
                "error": validation_summary or "validation gate not met",
            }
        if entry.challenger is None or entry.challenger.version != challenger_version:
            return {
                "ok": False,
                "model_name": entry.model_name,
                "champion_version": version_of(entry.champion),
                "previous_version": version_of(entry.previous),
                "error": f"no challenger at version {challenger_version}",
            }

        old_champion = entry.champion
        new_champion = self._with_status(entry.challenger, "champion")
        entry.champion = new_champion
        entry.previous = (
            old_champion if old_champion is None else replace(old_champion, status="previous")
        )
        entry.challenger = None
        return {
            "ok": True,
            "model_name": entry.model_name,
            "champion_version": new_champion.version,
            "previous_version": version_of(entry.previous),
            "error": None,
        }

    def rollback_to_previous(
        self,
        model_name: str,
        *,
        expected_feature_view_version: str | None = None,
    ) -> dict[str, object]:
        """Atomically swap `@champion` and `@previous` while preserving any `@challenger`."""
        entry = self._entry(model_name)
        failure = validate_rollback_compatibility(
            model_name=entry.model_name,
            current_champion=entry.champion,
            previous=entry.previous,
            expected_feature_view_version=expected_feature_view_version,
        )
        if failure is not None:
            return failure
        if entry.previous is None:
            raise RuntimeError(
                "Invariant violated: previous model missing after compatibility check."
            )

        demoted_champion = entry.champion
        new_champion = self._with_status(entry.previous, "champion")
        entry.champion = new_champion
        entry.previous = (
            demoted_champion
            if demoted_champion is None
            else replace(demoted_champion, status="previous")
        )
        return {
            "ok": True,
            "model_name": entry.model_name,
            "champion_version": new_champion.version,
            "previous_version": version_of(entry.previous),
            "feature_view_version": new_champion.feature_view_version,
            "error": None,
        }

    @staticmethod
    def _with_status(model: RegisteredModel, status: str) -> RegisteredModel:
        return model if model.status == status else replace(model, status=status)
