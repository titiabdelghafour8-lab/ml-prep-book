"""Eigenvectors and low-rank approximation."""
from __future__ import annotations

import numpy as np


# [snip:power]
def top_eigenvector(
    a: np.ndarray, steps: int = 200, seed: int = 0
) -> tuple[float, np.ndarray]:
    """Eigenpair of a symmetric matrix whose largest |eigenvalue| stands alone."""
    v = np.random.default_rng(seed).normal(size=len(a))
    for _ in range(steps):
        v = a @ v
        v /= np.linalg.norm(v)
    return float(v @ a @ v), v
# [/snip]


# [snip:truncate]
def low_rank(a: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Best rank-k approximation of a, as two thin factors (M, k) and (k, N)."""
    u, s, vt = np.linalg.svd(a, full_matrices=False)  # s is sorted, largest first
    return u[:, :k] * s[:k], vt[:k]
# [/snip]


# [snip:randomized]
def randomized_low_rank(
    a: np.ndarray, k: int, extra: int = 10, power: int = 2, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Almost the same factors, without a full SVD. a: (M, N)."""
    rng = np.random.default_rng(seed)
    y = a @ rng.normal(size=(a.shape[1], k + extra))  # random mixtures of the columns
    for _ in range(power):
        q, _ = np.linalg.qr(y)
        y = a @ (a.T @ q)  # make the large directions dominate
    q, _ = np.linalg.qr(y)  # orthonormal basis, (M, k + extra)
    left, right = low_rank(q.T @ a, k)  # SVD of a small matrix
    return q @ left, right
# [/snip]
