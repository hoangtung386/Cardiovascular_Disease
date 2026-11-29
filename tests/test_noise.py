"""Unit tests for label-noise detection (fold-safe confident learning, C3-B)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.registry import build_model_pipeline
from src.noise.confident_learning import (
    compute_oof_probabilities_grouped,
    confident_learning_mask,
    confident_learning_thresholds,
    noise_robust_weights,
)


def test_mask_flags_low_confidence_labels_by_given_class() -> None:
    """Rows whose given-label probability < class self-confidence are flagged."""
    y_true = np.array([0, 1, 1, 0], dtype=np.int64)
    y_prob = np.array(
        [
            [0.9, 0.1],  # given=0, p(0)=0.9
            [0.8, 0.2],  # given=1, p(1)=0.2 -> noisy
            [0.1, 0.9],  # given=1, p(1)=0.9
            [0.2, 0.8],  # given=0, p(0)=0.2 -> noisy
        ],
        dtype=np.float64,
    )
    thresholds = confident_learning_thresholds(y_true, y_prob)
    assert np.allclose(thresholds, [0.55, 0.55])
    mask = confident_learning_mask(y_true, y_prob)
    assert mask.tolist() == [False, True, False, True]


def test_reweight_and_prune_weights() -> None:
    """Reweight and prune actions apply configured weights to noisy rows."""
    y_true = np.array([0, 1, 1, 0], dtype=np.int64)
    y_prob = np.array(
        [[0.9, 0.1], [0.8, 0.2], [0.1, 0.9], [0.2, 0.8]], dtype=np.float64
    )
    pruned = noise_robust_weights(y_true, y_prob, action="prune")
    assert pruned.tolist() == [1.0, 0.0, 1.0, 0.0]

    reweighted = noise_robust_weights(
        y_true, y_prob, action="reweight", downweight=0.25
    )
    assert reweighted.tolist() == [1.0, 0.25, 1.0, 0.25]


def test_compute_oof_probabilities_grouped_shape() -> None:
    """OOF confident-learning probabilities return valid normalized 2-D matrix."""
    rng = np.random.default_rng(42)
    n = 80
    df = pd.DataFrame(
        {
            "id": np.arange(1, n + 1),
            "age": rng.integers(14000, 23000, size=n),
            "gender": rng.integers(1, 3, size=n),
            "height": rng.integers(155, 185, size=n),
            "weight": rng.uniform(55.0, 95.0, size=n),
            "ap_hi": rng.integers(100, 170, size=n),
            "ap_lo": rng.integers(65, 100, size=n),
            "cholesterol": rng.integers(1, 4, size=n),
            "gluc": rng.integers(1, 4, size=n),
            "smoke": rng.integers(0, 2, size=n),
            "alco": rng.integers(0, 2, size=n),
            "active": rng.integers(0, 2, size=n),
            "cardio": rng.integers(0, 2, size=n),
        }
    )
    oof = compute_oof_probabilities_grouped(
        lambda: build_model_pipeline("logistic_regression", "raw_only", seed=42),
        df,
        n_folds=4,
        seed=42,
    )
    assert oof.shape == (n, 2)
    assert np.allclose(oof.sum(axis=1), 1.0)
