"""A reflection H = I - 2 v v^T (with |v| = 1) keeps lengths, so it keeps the problem unchanged:
||X w - y|| = ||H X w - H y||. Choosing v = column + sign * norm * e1 avoids subtracting two
nearly equal numbers."""
import numpy as np


def least_squares(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    r, b = x.astype(float).copy(), y.astype(float).copy()
    n, d = r.shape
    for j in range(d):
        v = r[j:, j].copy()
        v[0] += np.copysign(np.linalg.norm(v), v[0])
        v /= np.linalg.norm(v)
        r[j:, j:] -= 2 * np.outer(v, v @ r[j:, j:])
        b[j:] -= 2 * v * (v @ b[j:])
    w = np.zeros(d)
    for j in reversed(range(d)):
        w[j] = (b[j] - r[j, j + 1 :] @ w[j + 1 :]) / r[j, j]
    return w
