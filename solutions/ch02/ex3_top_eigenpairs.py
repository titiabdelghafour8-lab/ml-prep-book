"""Eigenvectors of a symmetric matrix are orthogonal. So run power iteration again, but stay
orthogonal to the vectors already found. Project at every step: rounding brings them back."""
from collections.abc import Callable

import numpy as np


def top_eigenpairs(matvec: Callable[[np.ndarray], np.ndarray], dim: int, k: int,
                   steps: int = 2000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    found, values = np.zeros((dim, 0)), []
    for _ in range(k):
        v = rng.normal(size=dim)
        for _ in range(steps):
            v = matvec(v)
            v = v - found @ (found.T @ v)
            v /= np.linalg.norm(v)
        values.append(v @ matvec(v))
        found = np.column_stack([found, v])
    return np.array(values), found
