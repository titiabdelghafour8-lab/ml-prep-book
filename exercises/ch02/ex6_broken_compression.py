"""Exercise 2.6 (core): repair this function. It runs without errors and has three bugs."""
import numpy as np


def compress(x: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Describe each row of x (N, D) with k numbers, losing as little as possible.

    Return (mean, directions, codes) with shapes (D,), (k, D) and (N, k), such that
    mean + codes @ directions is the best approximation of x. The directions are orthonormal,
    and the first one explains the most variance.
    """
    mean = x.mean(axis=0)
    cov = x.T @ x / len(x)
    values, vectors = np.linalg.eigh(cov)
    directions = vectors[:k]
    codes = (x - mean) @ directions.T
    return mean, directions, codes
