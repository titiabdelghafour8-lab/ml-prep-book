"""x x^T x = U S^3 V^T, so each singular value follows s -> 1.5 s - 0.5 s^3. Its fixed points are 0 and 1. On
(0, 1) the map increases s, and near 1 the error is squared at each step. The Frobenius norm is at
least the largest singular value, so dividing by it is a safe scaling. Transpose tall matrices: the
small product is cheaper."""
import numpy as np


def orthogonalize(g: np.ndarray, steps: int = 25) -> np.ndarray:
    if g.shape[0] > g.shape[1]:
        return orthogonalize(g.T, steps).T
    x = g / np.linalg.norm(g)
    for _ in range(steps):
        x = 1.5 * x - 0.5 * (x @ x.T) @ x
    return x
