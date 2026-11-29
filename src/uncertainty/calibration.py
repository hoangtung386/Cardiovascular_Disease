"""Post-hoc probability calibration methods (Phase P3).

All calibrators expose ``fit``/``predict_proba`` and are fitted exclusively on
a dedicated calibration split (never on validation or holdout test data).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import numpy as np
from scipy import optimize
from scipy.special import expit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from src.core.types import ensure_binary_labels, to_positive_probs

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray

    from src.core.types import CalibrationMethodName

_CLIP = 1e-6


class Calibrator(Protocol):
    """Protocol implemented by every probability calibrator."""

    def fit(self, y_true: ArrayLike, y_prob: ArrayLike) -> Calibrator: ...

    def predict_proba(self, y_prob: ArrayLike) -> NDArray[np.float64]: ...


def _to_logits(y_prob: ArrayLike) -> NDArray[np.float64]:
    probs = to_positive_probs(y_prob)
    clipped = np.clip(probs, _CLIP, 1.0 - _CLIP)
    return np.log(clipped / (1.0 - clipped))


class PlattCalibrator:
    """Platt scaling: logistic regression on the log-odds of the input scores."""

    def __init__(self) -> None:
        self._model: LogisticRegression | None = None

    def fit(self, y_true: ArrayLike, y_prob: ArrayLike) -> PlattCalibrator:
        """Fit the 1-D logistic calibrator on log-odds features."""
        labels = ensure_binary_labels(y_true)
        logits = _to_logits(y_prob).reshape(-1, 1)
        model = LogisticRegression(C=1e6, solver="lbfgs")
        model.fit(logits, labels)
        self._model = model
        return self

    def predict_proba(self, y_prob: ArrayLike) -> NDArray[np.float64]:
        """Return calibrated positive-class probabilities."""
        if self._model is None:
            raise RuntimeError("PlattCalibrator must be fitted before use.")
        logits = _to_logits(y_prob).reshape(-1, 1)
        return np.asarray(self._model.predict_proba(logits)[:, 1], dtype=np.float64)


class IsotonicCalibrator:
    """Isotonic regression calibrator with out-of-range clipping."""

    def __init__(self, *, y_min: float = 0.0, y_max: float = 1.0) -> None:
        self._y_min = y_min
        self._y_max = y_max
        self._model: IsotonicRegression | None = None

    def fit(self, y_true: ArrayLike, y_prob: ArrayLike) -> IsotonicCalibrator:
        """Fit the monotone (non-decreasing) calibration map."""
        labels = ensure_binary_labels(y_true).astype(np.float64)
        probs = to_positive_probs(y_prob)
        model = IsotonicRegression(
            out_of_bounds="clip", y_min=self._y_min, y_max=self._y_max
        )
        model.fit(probs, labels)
        self._model = model
        return self

    def predict_proba(self, y_prob: ArrayLike) -> NDArray[np.float64]:
        """Return calibrated positive-class probabilities."""
        if self._model is None:
            raise RuntimeError("IsotonicCalibrator must be fitted before use.")
        probs = to_positive_probs(y_prob)
        return np.asarray(self._model.predict(probs), dtype=np.float64)


class TemperatureCalibrator:
    """Single-parameter temperature scaling on logits (T > 0)."""

    def __init__(self) -> None:
        self._temperature: float = 1.0
        self._fitted: bool = False

    @property
    def temperature(self) -> float:
        """Fitted positive temperature scalar."""
        return self._temperature

    def fit(self, y_true: ArrayLike, y_prob: ArrayLike) -> TemperatureCalibrator:
        """Optimize the temperature by minimizing log-loss via bounded scalar search."""
        labels = ensure_binary_labels(y_true).astype(np.float64)
        logits = _to_logits(y_prob)

        def objective(log_t: float) -> float:
            temperature = float(np.exp(log_t))
            scaled = np.clip(expit(logits / temperature), _CLIP, 1.0 - _CLIP)
            return float(
                -np.mean(
                    labels * np.log(scaled) + (1.0 - labels) * np.log(1.0 - scaled)
                )
            )

        result = optimize.minimize_scalar(
            objective, bounds=(-5.0, 5.0), method="bounded"
        )
        self._temperature = float(np.exp(result.x))
        self._fitted = True
        return self

    def predict_proba(self, y_prob: ArrayLike) -> NDArray[np.float64]:
        """Return temperature-scaled probabilities."""
        if not self._fitted:
            raise RuntimeError("TemperatureCalibrator must be fitted before use.")
        logits = _to_logits(y_prob) / self._temperature
        return np.asarray(expit(logits), dtype=np.float64)


class BetaCalibrator:
    """Beta calibration (Kull et al., 2017): sigmoid(a*log(p) - b*log(1-p) + c)."""

    def __init__(self) -> None:
        self._params: NDArray[np.float64] | None = None

    @property
    def params(self) -> NDArray[np.float64] | None:
        """Return fitted ``(a, b, c)`` parameters with ``a >= 0, b >= 0``."""
        return self._params

    def fit(self, y_true: ArrayLike, y_prob: ArrayLike) -> BetaCalibrator:
        """Fit ``(a >= 0, b >= 0, c)`` by minimizing log-loss with L-BFGS-B."""
        p = np.clip(to_positive_probs(y_prob), _CLIP, 1.0 - _CLIP)
        labels = ensure_binary_labels(y_true).astype(np.float64)
        log_p = np.log(p)
        log_1mp = np.log(1.0 - p)

        def objective(params: NDArray[np.float64]) -> float:
            a, b, c = params
            z = a * log_p - b * log_1mp + c
            return float(np.mean(np.logaddexp(0.0, z) - labels * z))

        init = np.array([1.0, 1.0, 0.0], dtype=np.float64)
        bounds = [(0.0, None), (0.0, None), (None, None)]
        result = optimize.minimize(objective, init, method="L-BFGS-B", bounds=bounds)
        self._params = np.asarray(result.x, dtype=np.float64)
        return self

    def predict_proba(self, y_prob: ArrayLike) -> NDArray[np.float64]:
        """Return beta-calibrated probabilities."""
        if self._params is None:
            raise RuntimeError("BetaCalibrator must be fitted before use.")
        p = np.clip(to_positive_probs(y_prob), _CLIP, 1.0 - _CLIP)
        a, b, c = self._params
        z = a * np.log(p) - b * np.log(1.0 - p) + c
        return np.asarray(expit(z), dtype=np.float64)


def build_calibrator(method: CalibrationMethodName) -> Calibrator:
    """Instantiate a post-hoc calibrator by canonical method name."""
    if method == "platt":
        return PlattCalibrator()
    if method == "isotonic":
        return IsotonicCalibrator()
    if method == "temperature":
        return TemperatureCalibrator()
    if method == "beta":
        return BetaCalibrator()
    raise ValueError(f"Unsupported calibration method: {method!r}")
