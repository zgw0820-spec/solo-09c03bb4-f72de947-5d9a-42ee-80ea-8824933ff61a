"""NumPy linear-regression primitives (MSE loss / full-batch gradient)."""

from __future__ import annotations

import numpy as np


def _validate(X: np.ndarray, y: np.ndarray, weights: np.ndarray) -> None:
    if X.ndim != 2:
        raise ValueError("X must be 2-D")
    if y.ndim != 1 or y.shape[0] != X.shape[0]:
        raise ValueError("y must be 1-D with one target per row of X")
    if weights.shape != (X.shape[1],):
        raise ValueError("weight shape does not match feature dimension")
    if X.shape[0] == 0:
        raise ValueError("empty batch")


def mse_loss(
    X: np.ndarray, y: np.ndarray, weights: np.ndarray, bias: float
) -> float:
    """Mean squared error of ``X @ weights + bias`` against ``y``."""

    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    _validate(X, y, weights)
    residual = X @ weights + float(bias) - y
    return float(np.mean(residual * residual))


def mse_gradient(
    X: np.ndarray, y: np.ndarray, weights: np.ndarray, bias: float
) -> tuple[np.ndarray, float]:
    """Full-batch gradient of :func:`mse_loss` at ``(weights, bias)``."""

    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    _validate(X, y, weights)
    n = X.shape[0]
    residual = X @ weights + float(bias) - y
    grad_w = (2.0 / n) * (X.T @ residual)
    grad_b = float((2.0 / n) * np.sum(residual))
    return grad_w, grad_b
