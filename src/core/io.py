"""Configuration loading and provenance-tracked JSON/CSV serialization."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

if TYPE_CHECKING:
    import pandas as pd


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file into a dictionary."""
    cfg_path = Path(path)
    with cfg_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise TypeError(f"Expected mapping in YAML file: {cfg_path}")
    return data


@lru_cache(maxsize=1)
def _git_snapshot() -> tuple[str, bool]:
    """Capture commit and dirty state once, before the run writes artifacts."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (subprocess.SubprocessError, FileNotFoundError):
        commit = "uninitialized"

    try:
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        dirty = bool(status.strip())
    except (subprocess.SubprocessError, FileNotFoundError):
        dirty = False
    return commit or "uninitialized", dirty


def get_git_hash() -> str:
    """Return the short git commit SHA captured at process start."""
    return _git_snapshot()[0]


def is_git_dirty() -> bool:
    """Return the dirty flag captured before this run wrote any artifact."""
    return _git_snapshot()[1]


def compute_config_hash(payload: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 prefix for a configuration mapping."""
    serialized = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()[:12]


def save_json_with_provenance(
    payload: dict[str, Any],
    output_path: str | Path,
    *,
    seed: int | None = None,
    config: dict[str, Any] | None = None,
) -> Path:
    """Write a JSON artifact stamped with provenance metadata."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {
        "provenance": {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "git_hash": get_git_hash(),
            "git_dirty": is_git_dirty(),
            "seed": seed,
            "config_hash": compute_config_hash(config) if config is not None else None,
        },
        **payload,
    }
    with target.open("w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, ensure_ascii=False)
    return target


def save_dataframe_csv(df: pd.DataFrame, output_path: str | Path) -> Path:
    """Save a DataFrame to CSV, creating parent directories if needed."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(target, index=False)
    return target
