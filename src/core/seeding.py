"""Deterministic random seed utilities."""

from __future__ import annotations

import os
import random

import numpy as np

from src.core.logging import get_logger

logger = get_logger(__name__)


def set_global_seed(seed: int) -> None:
    """Set deterministic seeds across Python's RNG and NumPy's legacy RNG.

    Note: ``PYTHONHASHSEED`` only affects newly spawned Python subprocesses; the
    ``Makefile`` exports it prior to interpreter startup for full hash determinism.
    """
    env_hash_seed = os.environ.get("PYTHONHASHSEED")
    if env_hash_seed is not None and env_hash_seed != str(seed):
        logger.debug(
            "Interpreter PYTHONHASHSEED=%s differs from requested seed=%s.",
            env_hash_seed,
            seed,
        )
    random.seed(seed)
    # Global legacy NumPy seed kept intentionally for sklearn/third-party parity.
    np.random.seed(seed)
