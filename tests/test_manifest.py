"""Tests for reproducibility manifest hashing and verification."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from src.reporting.manifest import sha256_file, verify_results_manifest

if TYPE_CHECKING:
    from pathlib import Path


def _write_manifest(root: Path, relative: str, digest: str) -> Path:
    manifest = root / "results" / "manifest.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({"files": {relative: digest}}), encoding="utf-8")
    return manifest


def test_manifest_verification_accepts_untouched_artifact(tmp_path: Path) -> None:
    """A clean artifact must verify successfully."""
    artifact = tmp_path / "results" / "metrics.csv"
    artifact.parent.mkdir(parents=True)
    artifact.write_text("auc\n0.8\n", encoding="utf-8")
    manifest = _write_manifest(tmp_path, "results/metrics.csv", sha256_file(artifact))
    result = verify_results_manifest(manifest)
    assert result["ok"] is True
    assert result["n_checked"] == 1


def test_manifest_verification_detects_tampering(tmp_path: Path) -> None:
    """Changing a hashed artifact must fail verification."""
    artifact = tmp_path / "results" / "metrics.csv"
    artifact.parent.mkdir(parents=True)
    artifact.write_text("auc\n0.8\n", encoding="utf-8")
    manifest = _write_manifest(tmp_path, "results/metrics.csv", sha256_file(artifact))
    artifact.write_text("auc\n0.9\n", encoding="utf-8")
    result = verify_results_manifest(manifest)
    assert result["ok"] is False
    assert result["mismatched"] == ["results/metrics.csv"]


def test_manifest_verification_detects_missing_artifact(tmp_path: Path) -> None:
    """Deleting a hashed artifact must fail verification."""
    artifact = tmp_path / "results" / "metrics.csv"
    artifact.parent.mkdir(parents=True)
    artifact.write_text("auc\n0.8\n", encoding="utf-8")
    manifest = _write_manifest(tmp_path, "results/metrics.csv", sha256_file(artifact))
    artifact.unlink()
    result = verify_results_manifest(manifest)
    assert result["ok"] is False
    assert result["missing"] == ["results/metrics.csv"]
