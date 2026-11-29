"""Reproducibility manifest: file hashes, environment versions, and verification."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, Any

from src.core.io import compute_config_hash, get_git_hash, is_git_dirty
from src.data.loader import resolve_data_path

if TYPE_CHECKING:
    from src.core.config import BenchmarkConfig

__all__ = [
    "build_run_manifest",
    "collect_file_hashes",
    "sha256_file",
    "verify_results_manifest",
]

_TRACKED_SUFFIXES = {".json", ".csv", ".tex", ".png", ".pdf"}
_PACKAGES = (
    "numpy",
    "pandas",
    "scikit-learn",
    "scipy",
    "lightgbm",
    "xgboost",
    "catboost",
    "optuna",
    "mapie",
    "shap",
    "matplotlib",
)


def sha256_file(path: str | Path, *, chunk_size: int = 1 << 20) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_file_hashes(root: str | Path) -> dict[str, str]:
    """Hash every tracked artifact under ``root`` using relative POSIX paths."""
    base = Path(root)
    if not base.is_dir():
        return {}
    return {
        path.relative_to(base).as_posix(): sha256_file(path)
        for path in sorted(base.rglob("*"))
        if path.is_file() and path.suffix.lower() in _TRACKED_SUFFIXES
    }


def _package_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for package in _PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "not-installed"
    return versions


def _dataset_info(cfg: BenchmarkConfig, data_path: str | Path | None) -> dict[str, Any]:
    path = resolve_data_path(
        explicit_path=data_path,
        candidate_paths=cfg.base.data.candidate_paths,
        kaggle_glob=cfg.base.data.kaggle_glob,
    )
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
    }


def build_run_manifest(
    cfg: BenchmarkConfig,
    *,
    data_path: str | Path | None = None,
    results_dir: str | Path | None = None,
    paper_dir: str | Path | None = None,
    phases: list[str] | None = None,
) -> dict[str, Any]:
    """Build a deterministic manifest describing data, config, code, and artifacts."""
    results_root = Path(results_dir or Path(cfg.base.outputs.p0_dir).parent)
    paper_root = Path(paper_dir or cfg.base.outputs.paper_dir)

    hashes = {
        f"results/{key}": value
        for key, value in collect_file_hashes(results_root).items()
        if key != "manifest.json"
    }
    hashes.update(
        {
            f"paper/{key}": value
            for key, value in collect_file_hashes(paper_root).items()
        }
    )

    return {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "project": cfg.base.project.name,
        "git_hash": get_git_hash(),
        "git_dirty": is_git_dirty(),
        "config_hash": compute_config_hash(cfg.to_hashable_dict()),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "package_versions": _package_versions(),
        "dataset": _dataset_info(cfg, data_path),
        "protocol": {
            "test_size": cfg.base.splits.test_size,
            "n_folds": cfg.base.splits.n_folds,
            "seeds": list(cfg.base.splits.seeds),
            "cal_fraction_within_train": (cfg.base.splits.cal_fraction_within_train),
            "conf_fraction_within_train": (cfg.base.splits.conf_fraction_within_train),
            "tune_fraction": cfg.models.tuning.tune_fraction,
            "variants": list(cfg.models.variants),
            "feature_sets": list(cfg.models.feature_sets),
            "models": cfg.models.all_enabled_estimator_names(),
        },
        "phases": phases or [],
        "files": hashes,
    }


def verify_results_manifest(manifest_path: str | Path) -> dict[str, Any]:
    """Verify that every hashed artifact still matches the manifest."""
    path = Path(manifest_path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    files: dict[str, str] = payload.get("files", {})
    root = path.parent.parent

    missing: list[str] = []
    mismatched: list[str] = []
    for relative, expected in files.items():
        target = root / relative
        if not target.is_file():
            missing.append(relative)
        elif sha256_file(target) != expected:
            mismatched.append(relative)

    expected_paths = set(files)
    unexpected: list[str] = []
    for directory in ("results", "paper"):
        base = root / directory
        if not base.is_dir():
            continue
        for candidate in base.rglob("*"):
            if not candidate.is_file():
                continue
            relative = candidate.relative_to(root).as_posix()
            if relative.endswith("manifest.json"):
                continue
            if (
                candidate.suffix.lower() in _TRACKED_SUFFIXES
                and relative not in expected_paths
            ):
                unexpected.append(relative)

    return {
        "ok": not (missing or mismatched or unexpected),
        "manifest": str(path),
        "n_checked": len(files),
        "missing": missing,
        "mismatched": mismatched,
        "unexpected": unexpected,
    }
