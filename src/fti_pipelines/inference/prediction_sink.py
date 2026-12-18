"""Append-only JSONL Prediction Sink persisting shared PredictionLog audit records."""

from __future__ import annotations

import json
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from fti_pipelines.shared.core.inference import PredictionLog
from fti_pipelines.shared.ports.model_registry import validate_model_name


@runtime_checkable
class PredictionSink(Protocol):
    """Port for persisting structured `PredictionLog` audit records."""

    def write_logs(self, model_name: str, logs: Sequence[PredictionLog]) -> int:
        """Persist `logs` for `model_name` and return the count written."""
        ...


class JsonlPredictionSink:
    """Thread-safe append-only JSONL Prediction Sink for online and batch scoring."""

    def __init__(
        self,
        base_dir: str | Path,
        *,
        filename: str = "predictions.jsonl",
        partition_by_model: bool = True,
    ) -> None:
        if not filename.strip():
            raise ValueError("filename must be a non-empty string.")
        self._base_dir = Path(base_dir)
        self._filename = filename
        self._partition_by_model = partition_by_model
        self._lock = threading.Lock()

    @property
    def base_dir(self) -> Path:
        """Return the root directory where prediction logs are persisted."""
        return self._base_dir

    def log_path(self, model_name: str) -> Path:
        """Return the JSONL log path for `model_name`."""
        safe_name = validate_model_name(model_name)
        if self._partition_by_model:
            return self._base_dir / safe_name / self._filename
        return self._base_dir / self._filename

    def write_logs(self, model_name: str, logs: Sequence[PredictionLog]) -> int:
        """Append serialized `PredictionLog` records as JSON lines and flush."""
        if not logs:
            return 0
        target = self.log_path(model_name)
        lines = [json.dumps(log.to_dict(), sort_keys=True) + "\n" for log in logs]
        with self._lock:
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("a", encoding="utf-8") as handle:
                handle.writelines(lines)
                handle.flush()
        return len(lines)

    def read_logs(self, model_name: str) -> list[dict[str, Any]]:
        """Read all persisted JSONL prediction log records for `model_name`."""
        target = self.log_path(model_name)
        with self._lock:
            if not target.is_file():
                return []
            raw_lines = target.read_text(encoding="utf-8").splitlines()
        return [dict(json.loads(line)) for line in raw_lines if line.strip()]


OnlinePredictionSink = JsonlPredictionSink
