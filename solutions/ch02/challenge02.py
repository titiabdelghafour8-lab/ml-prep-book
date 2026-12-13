"""Alternating least squares. Each half-step is a ridge regression per row."""
import numpy as np


def fit_rows(ratings: np.ndarray, mask: np.ndarray, other: np.ndarray, reg: float) -> np.ndarray:
    out = np.zeros((len(ratings), other.shape[1]))
    for i, known in enumerate(mask):
        f = other[known]  # (number of known ratings, k)
        out[i] = np.linalg.solve(f.T @ f + reg * np.eye(f.shape[1]), f.T @ ratings[i, known])
    return out


def complete(ratings: np.ndarray, mask: np.ndarray, k: int, reg: float = 0.01,
             rounds: int = 50, seed: int = 0) -> np.ndarray:
    v = np.random.default_rng(seed).normal(size=(ratings.shape[1], k))
    for _ in range(rounds):
        u = fit_rows(ratings, mask, v, reg)
        v = fit_rows(ratings.T, mask.T, u, reg)
    return u @ v.T
