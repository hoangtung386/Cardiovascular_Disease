"""Deterministic random seed utilities."""

from __future__ import annotations

import os
import random

import numpy as np


def set_global_seed(seed: int) -> None:
    """Set deterministic seeds across Python, NumPy, and hash randomization."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    # Global legacy NumPy seed kept intentionally for sklearn/third-party parity.
    np.random.seed(seed)
