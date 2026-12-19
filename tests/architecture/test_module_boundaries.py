"""Architectural boundary tests enforcing modular monolith import rules."""

from __future__ import annotations

import ast
import tomllib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_ROOT = REPO_ROOT / "src" / "fti_pipelines"
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"
MODULAR_ROOTS = ("shared", "feature", "training", "inference")
PIPELINE_ROOTS = frozenset({"feature", "training", "inference"})


def _resolve_relative_module(module_name: str, level: int, imported: str | None) -> str:
    parts = module_name.split(".")
    # For a package __init__ or regular module, anchor up `level` segments from module parts.
    base_parts = parts[:-level] if level <= len(parts) else []
    if imported:
        return ".".join([*base_parts, *imported.split(".")])
    return ".".join(base_parts)


def find_boundary_violations(source: str, *, module_name: str) -> list[str]:
    """Return human-readable boundary violations for a Python module under fti_pipelines."""
    parts = module_name.split(".")
    if len(parts) < 2 or parts[0] != "fti_pipelines":
        return []
    owner_root = parts[1]
    if owner_root not in MODULAR_ROOTS:
        return []

    tree = ast.parse(source, filename=module_name)
    imported_targets: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_targets.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                resolved = _resolve_relative_module(module_name, node.level, node.module)
                if resolved:
                    imported_targets.append(resolved)
                if node.module is None and resolved == "fti_pipelines":
                    for alias in node.names:
                        imported_targets.append(f"fti_pipelines.{alias.name}")
            elif node.module:
                imported_targets.append(node.module)
                if node.module == "fti_pipelines":
                    for alias in node.names:
                        imported_targets.append(f"fti_pipelines.{alias.name}")

    violations: list[str] = []
    for target in imported_targets:
        target_parts = target.split(".")
        if len(target_parts) < 2 or target_parts[0] != "fti_pipelines":
            continue
        target_root = target_parts[1]
        if target_root not in MODULAR_ROOTS:
            continue
        is_shared_to_pipeline = owner_root == "shared" and target_root in PIPELINE_ROOTS
        is_cross_pipeline = (
            owner_root in PIPELINE_ROOTS
            and target_root in PIPELINE_ROOTS
            and target_root != owner_root
        )
        if is_shared_to_pipeline or is_cross_pipeline:
            violations.append(f"{module_name} illegally imports {target}")
    return violations


def _module_name_from_path(py_file: Path) -> str:
    rel = py_file.relative_to(REPO_ROOT / "src").with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        # Keep __init__ sentinel so relative level=1 resolves within the package itself.
        return ".".join(parts)
    return ".".join(parts)


def test_modular_monolith_codebase_has_zero_boundary_violations() -> None:
    violations: list[str] = []
    for root_name in MODULAR_ROOTS:
        root_dir = PACKAGE_ROOT / root_name
        if not root_dir.exists():
            continue
        for py_file in sorted(root_dir.rglob("*.py")):
            mod_name = _module_name_from_path(py_file)
            violations.extend(
                find_boundary_violations(py_file.read_text(encoding="utf-8"), module_name=mod_name)
            )
    assert violations == [], f"Boundary violations found: {violations}"


@pytest.mark.parametrize(
    ("module_name", "source"),
    [
        ("fti_pipelines.feature.ingest", "import fti_pipelines.training.pipeline"),
        ("fti_pipelines.training.trainer", "from fti_pipelines.inference import api"),
        ("fti_pipelines.inference.api", "from ..feature import causal_aggs"),
        ("fti_pipelines.shared.ports", "from fti_pipelines.feature import pipeline"),
        ("fti_pipelines.shared.adapters", "import fti_pipelines.training"),
        ("fti_pipelines.shared.contracts", "from fti_pipelines.inference.api import app"),
    ],
)
def test_boundary_checker_flags_illegal_cross_module_imports(
    module_name: str, source: str
) -> None:
    violations = find_boundary_violations(source, module_name=module_name)
    assert len(violations) >= 1


def test_boundary_checker_allows_valid_shared_imports() -> None:
    for owner in ("feature", "training", "inference"):
        violations = find_boundary_violations(
            "from fti_pipelines.shared.core.contracts import FeatureGroupContract\n"
            "from ..shared.ports import FeatureStore\n",
            module_name=f"fti_pipelines.{owner}.runner",
        )
        assert violations == []


def test_pyproject_configures_importlinter_contracts() -> None:
    data = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    il_config = data["tool"]["importlinter"]
    assert il_config["root_package"] == "fti_pipelines"

    contracts = il_config["contracts"]
    independence = [c for c in contracts if c["type"] == "independence"]
    forbidden = [c for c in contracts if c["type"] == "forbidden"]

    assert len(independence) == 1
    assert set(independence[0]["modules"]) == {
        "fti_pipelines.feature",
        "fti_pipelines.training",
        "fti_pipelines.inference",
    }

    assert len(forbidden) == 1
    assert forbidden[0]["source_modules"] == ["fti_pipelines.shared"]
    assert set(forbidden[0]["forbidden_modules"]) == {
        "fti_pipelines.feature",
        "fti_pipelines.training",
        "fti_pipelines.inference",
    }


def test_retired_v010_skeleton_packages_do_not_exist() -> None:
    retired = {
        "feature_pipeline",
        "feature_store",
        "training_pipeline",
        "model_registry",
        "inference_pipeline",
    }
    subpackages = {
        entry.name
        for entry in PACKAGE_ROOT.iterdir()
        if entry.is_dir() and entry.name != "__pycache__"
    }
    assert subpackages.isdisjoint(retired), (
        f"Retired v0.1.0 skeleton packages still present: {sorted(subpackages & retired)}"
    )
    assert subpackages == set(MODULAR_ROOTS), (
        f"Unexpected subpackages under src/fti_pipelines: {sorted(subpackages)}"
    )
