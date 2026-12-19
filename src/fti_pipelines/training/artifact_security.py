"""ML model artifact security gate using ModelScan and Fickling (with safe fallback)."""

from __future__ import annotations

import argparse
import ast
import bz2
import gzip
import io
import json
import lzma
import pickletools
import tempfile
import zlib
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

DEFAULT_ALLOWED_PICKLE_MODULES: tuple[str, ...] = (
    "builtins",
    "collections",
    "copyreg",
    "datetime",
    "fti_pipelines.shared.core.preprocessor",
    "functools",
    "joblib",
    "numpy",
    "pandas",
    "scipy",
    "sklearn",
    "typing",
    "_codecs",
)

_PICKLE_EXTENSIONS = frozenset({".joblib", ".pkl", ".pickle", ".pt", ".bin"})
_DANGEROUS_MODULES = frozenset(
    {
        "commands",
        "http",
        "nt",
        "os",
        "posix",
        "pty",
        "shutil",
        "socket",
        "subprocess",
        "sys",
        "urllib",
        "webbrowser",
    }
)
_DANGEROUS_CALL_NAMES = frozenset(
    {
        "__import__",
        "compile",
        "eval",
        "exec",
        "open",
        "popen",
        "system",
    }
)
_BLOCKING_SEVERITIES_STRICT = frozenset({"LOW", "MEDIUM", "HIGH", "CRITICAL"})
_BLOCKING_SEVERITIES_LOW_ALLOWED = frozenset({"MEDIUM", "HIGH", "CRITICAL"})


@dataclass(frozen=True)
class ArtifactSecurityConfig:
    """Configuration for scanning serialized ML model and preprocessor artifacts."""

    max_allowed_severity: Literal["LOW", "NONE"] = "NONE"
    require_scanners: bool = False
    allowed_pickle_modules: tuple[str, ...] = DEFAULT_ALLOWED_PICKLE_MODULES


@dataclass(frozen=True)
class ArtifactSecurityFinding:
    """Single security finding emitted by an artifact scanner."""

    scanner: Literal["modelscan", "fickling", "pickletools"]
    path: str
    severity: str
    detail: str

    def to_dict(self) -> dict[str, str]:
        """Serialize finding into a JSON-compatible dictionary."""
        return {
            "scanner": self.scanner,
            "path": self.path,
            "severity": self.severity,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class ArtifactSecurityReport:
    """Aggregated outcome of scanning model artifacts before registry promotion."""

    passed: bool
    scanned_files: tuple[str, ...]
    findings: tuple[ArtifactSecurityFinding, ...]
    modelscan_executed: bool
    fickling_executed: bool

    def to_dict(self) -> dict[str, object]:
        """Serialize report into a JSON-compatible dictionary."""
        return {
            "passed": self.passed,
            "scanned_files": list(self.scanned_files),
            "findings": [f.to_dict() for f in self.findings],
            "modelscan_executed": self.modelscan_executed,
            "fickling_executed": self.fickling_executed,
        }


def _is_module_allowed(module_name: str, allowed_prefixes: tuple[str, ...]) -> bool:
    if module_name in _DANGEROUS_MODULES:
        return False
    root = module_name.split(".", maxsplit=1)[0]
    if root in _DANGEROUS_MODULES:
        return False
    return any(
        module_name == prefix or module_name.startswith(f"{prefix}.") for prefix in allowed_prefixes
    )


def _decompress_if_needed(raw: bytes) -> tuple[bytes, bool]:
    """Safely decompress common joblib wrappers without deserializing pickle data."""
    if raw.startswith((b"\x78\x01", b"\x78\x9c", b"\x78\xda")):
        try:
            return zlib.decompress(raw), True
        except zlib.error:
            return raw, False
    if raw.startswith(b"\x1f\x8b"):
        try:
            return gzip.decompress(raw), True
        except OSError:
            return raw, False
    if raw.startswith(b"BZh"):
        try:
            return bz2.decompress(raw), True
        except OSError:
            return raw, False
    if raw.startswith(b"\xfd7zXZ\x00"):
        try:
            return lzma.decompress(raw), True
        except lzma.LZMAError:
            return raw, False
    return raw, False


def _blocking_severities(config: ArtifactSecurityConfig) -> frozenset[str]:
    if config.max_allowed_severity == "NONE":
        return _BLOCKING_SEVERITIES_STRICT
    return _BLOCKING_SEVERITIES_LOW_ALLOWED


def _run_modelscan_on_file(
    file_path: Path,
    *,
    display_path: str,
    config: ArtifactSecurityConfig,
) -> tuple[list[ArtifactSecurityFinding], bool]:
    try:
        from modelscan.modelscan import ModelScan
    except ImportError:
        if config.require_scanners:
            return (
                [
                    ArtifactSecurityFinding(
                        scanner="modelscan",
                        path=display_path,
                        severity="CRITICAL",
                        detail="modelscan is required but not installed.",
                    )
                ],
                False,
            )
        return [], False

    blocked = _blocking_severities(config)
    findings: list[ArtifactSecurityFinding] = []
    scanner = ModelScan()
    result: dict[str, Any] = scanner.scan(file_path)

    for issue in result.get("issues", []):
        severity = str(issue.get("severity", "HIGH")).upper()
        if severity in blocked:
            detail = str(issue.get("description") or issue)
            findings.append(
                ArtifactSecurityFinding(
                    scanner="modelscan",
                    path=display_path,
                    severity=severity,
                    detail=detail,
                )
            )

    for err in result.get("errors", []):
        findings.append(
            ArtifactSecurityFinding(
                scanner="modelscan",
                path=display_path,
                severity="HIGH",
                detail=f"modelscan error: {err}",
            )
        )

    return findings, True


def _inspect_fickling_ast(
    pickled: Any,
    *,
    display_path: str,
    config: ArtifactSecurityConfig,
) -> list[ArtifactSecurityFinding]:
    findings: list[ArtifactSecurityFinding] = []
    module_ast = pickled.ast
    for node in ast.walk(module_ast):
        if isinstance(node, ast.ImportFrom):
            mod_name = node.module or ""
            for alias in node.names:
                symbol = alias.name
                full_ref = f"{mod_name}.{symbol}" if mod_name else symbol
                if mod_name in _DANGEROUS_MODULES or symbol in _DANGEROUS_CALL_NAMES:
                    findings.append(
                        ArtifactSecurityFinding(
                            scanner="fickling",
                            path=display_path,
                            severity="CRITICAL",
                            detail=f"dangerous import detected: {full_ref}",
                        )
                    )
                elif mod_name and not _is_module_allowed(mod_name, config.allowed_pickle_modules):
                    findings.append(
                        ArtifactSecurityFinding(
                            scanner="fickling",
                            path=display_path,
                            severity="HIGH",
                            detail=f"disallowed pickle module import: {full_ref}",
                        )
                    )
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if not _is_module_allowed(alias.name, config.allowed_pickle_modules):
                    findings.append(
                        ArtifactSecurityFinding(
                            scanner="fickling",
                            path=display_path,
                            severity="HIGH",
                            detail=f"disallowed pickle module import: {alias.name}",
                        )
                    )
        elif isinstance(node, ast.Call):
            func_name: str | None = None
            if isinstance(node.func, ast.Name):
                func_name = node.func.id
            elif isinstance(node.func, ast.Attribute):
                func_name = node.func.attr
            if func_name in _DANGEROUS_CALL_NAMES:
                findings.append(
                    ArtifactSecurityFinding(
                        scanner="fickling",
                        path=display_path,
                        severity="CRITICAL",
                        detail=f"dangerous call detected: {func_name}(...)",
                    )
                )
    return findings


def _run_fickling_on_bytes(
    data: bytes,
    *,
    display_path: str,
    config: ArtifactSecurityConfig,
) -> tuple[list[ArtifactSecurityFinding], bool]:
    try:
        from fickling.fickle import Pickled
    except ImportError:
        if config.require_scanners:
            return (
                [
                    ArtifactSecurityFinding(
                        scanner="fickling",
                        path=display_path,
                        severity="CRITICAL",
                        detail="fickling is required but not installed.",
                    )
                ],
                False,
            )
        return _run_pickletools_fallback(data, display_path=display_path, config=config), False

    try:
        pickled = Pickled.load(io.BytesIO(data))
        findings = _inspect_fickling_ast(pickled, display_path=display_path, config=config)
    except Exception as exc:
        return (
            [
                ArtifactSecurityFinding(
                    scanner="fickling",
                    path=display_path,
                    severity="HIGH",
                    detail=f"failed to parse pickle bytecode with fickling: {exc}",
                )
            ],
            True,
        )
    return findings, True


def _run_pickletools_fallback(
    data: bytes,
    *,
    display_path: str,
    config: ArtifactSecurityConfig,
) -> list[ArtifactSecurityFinding]:
    findings: list[ArtifactSecurityFinding] = []
    stack: list[str] = []
    try:
        for opcode, arg, _pos in pickletools.genops(io.BytesIO(data)):
            if opcode.name in {"SHORT_BINUNICODE", "BINUNICODE", "UNICODE"} and isinstance(
                arg, str
            ):
                stack.append(arg)
            elif opcode.name == "GLOBAL" and isinstance(arg, str):
                parts = arg.split(" ", maxsplit=1)
                mod_name = parts[0]
                attr_name = parts[1] if len(parts) > 1 else ""
                if (
                    mod_name in _DANGEROUS_MODULES
                    or attr_name in _DANGEROUS_CALL_NAMES
                    or not _is_module_allowed(mod_name, config.allowed_pickle_modules)
                ):
                    findings.append(
                        ArtifactSecurityFinding(
                            scanner="pickletools",
                            path=display_path,
                            severity="CRITICAL",
                            detail=f"disallowed GLOBAL opcode: {arg}",
                        )
                    )
            elif opcode.name == "STACK_GLOBAL" and len(stack) >= 2:
                attr_name = stack.pop()
                mod_name = stack.pop()
                if (
                    mod_name in _DANGEROUS_MODULES
                    or attr_name in _DANGEROUS_CALL_NAMES
                    or not _is_module_allowed(mod_name, config.allowed_pickle_modules)
                ):
                    findings.append(
                        ArtifactSecurityFinding(
                            scanner="pickletools",
                            path=display_path,
                            severity="CRITICAL",
                            detail=f"disallowed STACK_GLOBAL opcode: {mod_name}.{attr_name}",
                        )
                    )
    except ValueError as exc:
        findings.append(
            ArtifactSecurityFinding(
                scanner="pickletools",
                path=display_path,
                severity="HIGH",
                detail=f"malformed pickle stream: {exc}",
            )
        )
    return findings


def _dedupe_findings(
    findings: Sequence[ArtifactSecurityFinding],
) -> tuple[ArtifactSecurityFinding, ...]:
    seen: set[tuple[str, str, str, str]] = set()
    unique: list[ArtifactSecurityFinding] = []
    for item in findings:
        key = (item.scanner, item.path, item.severity, item.detail)
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return tuple(unique)


def scan_model_artifacts(
    paths: Sequence[str | Path],
    *,
    config: ArtifactSecurityConfig | None = None,
) -> ArtifactSecurityReport:
    """Scan model artifact files or directories with ModelScan and Fickling."""
    cfg = config or ArtifactSecurityConfig()
    files: list[Path] = []
    for raw_path in paths:
        target = Path(raw_path)
        if target.is_dir():
            files.extend(sorted(p for p in target.rglob("*") if p.is_file()))
        elif target.is_file():
            files.append(target)

    findings: list[ArtifactSecurityFinding] = []
    modelscan_ran = False
    fickling_ran = False
    if not files:
        if cfg.require_scanners:
            try:
                import modelscan.modelscan as _ms  # noqa: F401

                modelscan_ran = True
            except ImportError:
                findings.append(
                    ArtifactSecurityFinding(
                        scanner="modelscan",
                        path="",
                        severity="CRITICAL",
                        detail="modelscan is required but not installed.",
                    )
                )
            try:
                import fickling.fickle as _fk

                fickling_ran = True
            except ImportError:
                findings.append(
                    ArtifactSecurityFinding(
                        scanner="fickling",
                        path="",
                        severity="CRITICAL",
                        detail="fickling is required but not installed.",
                    )
                )
        return ArtifactSecurityReport(
            passed=len(findings) == 0,
            scanned_files=(),
            findings=_dedupe_findings(findings),
            modelscan_executed=modelscan_ran,
            fickling_executed=fickling_ran,
        )

    has_pickle_file = False
    for file_path in files:
        display = str(file_path)
        is_pickle_like = file_path.suffix.lower() in _PICKLE_EXTENSIONS
        raw_bytes = file_path.read_bytes()
        decompressed, was_compressed = (
            _decompress_if_needed(raw_bytes) if is_pickle_like else (raw_bytes, False)
        )

        if was_compressed:
            with tempfile.NamedTemporaryFile(suffix=".pkl", delete=True) as tmp_file:
                tmp_file.write(decompressed)
                tmp_file.flush()
                ms_findings, ms_ok = _run_modelscan_on_file(
                    Path(tmp_file.name),
                    display_path=display,
                    config=cfg,
                )
        else:
            ms_findings, ms_ok = _run_modelscan_on_file(
                file_path,
                display_path=display,
                config=cfg,
            )
        findings.extend(ms_findings)
        modelscan_ran = modelscan_ran or ms_ok

        if is_pickle_like:
            has_pickle_file = True
            fk_findings, fk_ok = _run_fickling_on_bytes(
                decompressed,
                display_path=display,
                config=cfg,
            )
            findings.extend(fk_findings)
            fickling_ran = fickling_ran or fk_ok

    if not has_pickle_file and cfg.require_scanners:
        try:
            import fickling.fickle as _fk  # noqa: F401

            fickling_ran = True
        except ImportError:
            findings.append(
                ArtifactSecurityFinding(
                    scanner="fickling",
                    path="",
                    severity="CRITICAL",
                    detail="fickling is required but not installed.",
                )
            )

    deduped = _dedupe_findings(findings)
    return ArtifactSecurityReport(
        passed=len(deduped) == 0,
        scanned_files=tuple(str(p) for p in files),
        findings=deduped,
        modelscan_executed=modelscan_ran,
        fickling_executed=fickling_ran,
    )


def _run_smoke_train(artifact_root: Path) -> Path:
    import numpy as np
    import pandas as pd

    from fti_pipelines.shared.adapters.in_memory import InMemoryFeatureStore
    from fti_pipelines.shared.adapters.in_memory_model_registry import InMemoryModelRegistry
    from fti_pipelines.shared.core.contracts import (
        CARD_WINDOW_AGGS_CONTRACT,
        CREDIT_APPLICATIONS_CONTRACT,
        CUSTOMER_PROFILES_CONTRACT,
    )
    from fti_pipelines.training.pipeline import TrainingPipeline

    store = InMemoryFeatureStore()
    registry = InMemoryModelRegistry()
    rng = np.random.default_rng(42)
    base_time = datetime(2026, 1, 1, tzinfo=UTC)
    num_customers = 120
    home = np.resize(["RENT", "MORTGAGE", "OWN", "OTHER"], num_customers)
    income = np.resize([35_000.0, 72_000.0, 125_000.0], num_customers) + rng.normal(
        0, 2_000.0, size=num_customers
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
    dti_ratios = rng.uniform(0.10, 0.70, size=app_count)
    delinq = rng.integers(0, 5, size=app_count)
    logit = (
        3.5 * (dti_ratios - 0.40)
        + 0.9 * (delinq - 2.0)
        + (65_000.0 - income[cust_indices]) / 45_000.0
    )
    apps = pd.DataFrame(
        {
            "application_id": [f"app-{i:04d}" for i in range(app_count)],
            "customer_id": [f"cust-{idx}" for idx in cust_indices],
            "event_timestamp": [
                base_time + timedelta(hours=int(i * 4 + 24)) for i in range(app_count)
            ],
            "loan_amount": rng.normal(300_000, 120_000, size=app_count).clip(50_000, 800_000),
            "loan_term_months": rng.choice([12, 24, 36, 60], size=app_count),
            "dti_ratio": dti_ratios,
            "existing_delinquencies": delinq,
            "utilization_ratio": rng.uniform(0.05, 0.95, size=app_count),
            "pub_rec_flag": rng.integers(0, 2, size=app_count),
            "default_label": (1.0 / (1.0 + np.exp(-logit)) >= 0.5).astype(int),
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

    pipeline = TrainingPipeline(
        feature_store=store,
        model_registry=registry,
        artifact_dir=artifact_root,
    )
    result = pipeline.train(num_boost_round=40, random_state=42)
    if not result.artifact_dir:
        raise RuntimeError(f"Smoke training produced no artifacts: {result.gate_reasons}")
    return Path(result.artifact_dir)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Scan ML model artifacts with ModelScan and Fickling."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--artifact-dir",
        help="Directory or file containing serialized model artifacts to scan.",
    )
    group.add_argument(
        "--smoke-train",
        action="store_true",
        help="Run a synthetic in-memory training run and scan its exported artifacts.",
    )
    parser.add_argument(
        "--require-scanners",
        action="store_true",
        help="Fail closed when modelscan or fickling is unavailable.",
    )
    parser.add_argument(
        "--allow-low",
        action="store_true",
        help="Permit LOW-severity findings instead of blocking all severities.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ModelScan + Fickling artifact security scanning."""
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    config = ArtifactSecurityConfig(
        max_allowed_severity="LOW" if args.allow_low else "NONE",
        require_scanners=bool(args.require_scanners),
    )

    if args.smoke_train:
        with tempfile.TemporaryDirectory(prefix="fti_artifact_scan_") as tmp_dir:
            run_dir = _run_smoke_train(Path(tmp_dir))
            report = scan_model_artifacts([run_dir], config=config)
    else:
        report = scan_model_artifacts([Path(args.artifact_dir)], config=config)

    print(json.dumps(report.to_dict(), sort_keys=True))
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
