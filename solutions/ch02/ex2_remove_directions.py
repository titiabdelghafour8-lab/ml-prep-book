"""Subtracting the directions one by one is wrong when they are not orthogonal. Build an
orthonormal basis of their span first. The SVD also handles dependent directions: those show up as
singular values that are zero, up to rounding."""
import numpy as np


def remove_directions(x: np.ndarray, directions: np.ndarray) -> np.ndarray:
    directions = np.asarray(directions, dtype=float)
    _, s, vt = np.linalg.svd(directions, full_matrices=False)
    tol = s[0] * max(directions.shape) * np.finfo(directions.dtype).eps
    basis = vt[s > tol]  # (rank, D), orthonormal rows
    return x - (x @ basis.T) @ basis
