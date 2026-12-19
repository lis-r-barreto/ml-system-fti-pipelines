"""Tests verifying isolated optional dependency extras in pyproject.toml."""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"
_NAME_SPLIT_RE = re.compile(r"[<>=\[!~;\s]")


def _extract_package_names(requirements: list[str]) -> set[str]:
    names: set[str] = set()
    for req in requirements:
        pkg = _NAME_SPLIT_RE.split(req.strip(), maxsplit=1)[0].lower().replace("_", "-")
        if pkg:
            names.add(pkg)
    return names


def test_pyproject_defines_isolated_pipeline_extras() -> None:
    data = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    project = data["project"]
    assert project["dependencies"] == []

    optional = project["optional-dependencies"]
    assert {"feature", "train", "serve", "dev", "security"}.issubset(optional.keys())

    feature_pkgs = _extract_package_names(optional["feature"])
    train_pkgs = _extract_package_names(optional["train"])
    serve_pkgs = _extract_package_names(optional["serve"])
    security_pkgs = _extract_package_names(optional["security"])

    assert {"feast", "numpy", "pandas", "pandera", "pyarrow"}.issubset(feature_pkgs)
    assert feature_pkgs.isdisjoint(
        {"lightgbm", "fastapi", "mlflow", "uvicorn", "evidently", "fickling", "modelscan"}
    )

    assert {"ml-system-fti-pipelines", "lightgbm", "mlflow", "onnxruntime"}.issubset(train_pkgs)
    assert train_pkgs.isdisjoint(
        {"fastapi", "uvicorn", "prometheus-client", "evidently", "fickling", "modelscan"}
    )

    assert {"ml-system-fti-pipelines", "fastapi", "mlflow", "onnxruntime", "uvicorn"}.issubset(
        serve_pkgs
    )
    assert serve_pkgs.isdisjoint(
        {"lightgbm", "skl2onnx", "onnxmltools", "evidently", "fickling", "modelscan"}
    )

    assert {"evidently", "fickling", "modelscan"}.issubset(security_pkgs)
