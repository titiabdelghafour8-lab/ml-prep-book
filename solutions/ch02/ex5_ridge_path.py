"""With X = U S V^T, the solution is w = V diag(s / (s^2 + lambda)) U^T y. Only the diagonal
depends on lambda."""
from collections.abc import Sequence

import numpy as np


def ridge_path(x: np.ndarray, y: np.ndarray, lambdas: Sequence[float]) -> np.ndarray:
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    shrink = s / (s**2 + np.asarray(lambdas, dtype=float)[:, None])  # (L, R)
    return (shrink * (u.T @ y)) @ vt
