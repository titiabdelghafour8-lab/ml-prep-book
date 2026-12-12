"""Eigenvectors of a symmetric matrix are orthogonal. So run power iteration again, but stay
orthogonal to the vectors already found. Project at every step: rounding brings them back."""
import numpy as np


def top_eigenpairs(matvec, dim, k, steps=2000, seed=0):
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
