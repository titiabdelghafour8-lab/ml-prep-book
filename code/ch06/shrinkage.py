"""Ridge, lasso and cross-validation."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from standardize import Standardizer

Solver = Callable[[np.ndarray, np.ndarray, float], np.ndarray]


# [snip:ridge]
def ridge(x: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    """Minimize |y - x w|^2 / 2 + lam |w|^2 / 2, for lam > 0."""
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    return vt.T @ (s / (s**2 + lam) * (u.T @ y))
# [/snip]


# [snip:soft]
def soft_threshold(z: float, lam: float) -> float:
    """The w that minimizes (w - z)^2 / 2 + lam |w|."""
    return float(np.sign(z) * max(abs(z) - lam, 0.0))
# [/snip]


# [snip:lasso]
def lasso(
    x: np.ndarray, y: np.ndarray, lam: float, sweeps: int = 1000, tol: float = 1e-7
) -> np.ndarray:
    """Minimize |y - x w|^2 / 2 + lam * sum |w_j|, one coordinate at a time."""
    w, residual = np.zeros(x.shape[1]), y.astype(float)
    size = (x**2).sum(axis=0)  # a_j
    for _ in range(sweeps):
        largest = 0.0
        for j in np.flatnonzero(size):
            rho = x[:, j] @ residual + size[j] * w[j]  # as if w_j were 0
            new = soft_threshold(rho, lam) / size[j]
            if new != w[j]:
                residual -= x[:, j] * (new - w[j])
                largest = max(largest, abs(new - w[j]))
                w[j] = new
        if largest < tol:
            break
    return w
# [/snip]


# [snip:model]
@dataclass(frozen=True)
class LinearModel:
    scale: Standardizer  # the statistics of its own training rows
    w: np.ndarray
    bias: float

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.scale(x) @ self.w + self.bias


def fit(solver: Solver, x: np.ndarray, y: np.ndarray, lam: float) -> LinearModel:
    """Scale, remove the mean of y, solve. The solver never sees the intercept."""
    scale = Standardizer.fit(x)
    bias = float(y.mean())
    return LinearModel(scale, solver(scale(x), y - bias, lam), bias)
# [/snip]


# [snip:cv]
def cross_validate(
    solver: Solver, x: np.ndarray, y: np.ndarray, strengths: Sequence[float],
    folds: int = 5, seed: int = 0,
) -> np.ndarray:
    """Squared error on each held-out fold, shape (len(strengths), folds)."""
    order = np.random.default_rng(seed).permutation(len(x))
    errors = np.zeros((len(strengths), folds))
    for k, held in enumerate(np.array_split(order, folds)):
        rest = np.setdiff1d(order, held)
        for i, lam in enumerate(strengths):
            model = fit(solver, x[rest], y[rest], lam)  # scaling included
            errors[i, k] = ((model(x[held]) - y[held]) ** 2).mean()
    return errors
# [/snip]
