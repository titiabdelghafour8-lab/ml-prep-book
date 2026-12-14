"""Is a probability of 80% right 80% of the time?"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax


# [snip:bins]
def reliability(p: np.ndarray, y: np.ndarray, bins: int = 10) -> np.ndarray:
    """One row per bin that is not empty: rows, mean probability, share of ones."""
    which = np.minimum((p * bins).astype(int), bins - 1)  # p = 1: last bin
    rows = np.bincount(which, minlength=bins)
    used = rows > 0
    mean_p, mean_y = (np.bincount(which, v, bins)[used] / rows[used] for v in (p, y))
    return np.column_stack([rows[used], mean_p, mean_y])


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error: the mean gap, weighted by the rows of each bin."""
    rows, mean_p, mean_y = reliability(p, y, bins).T
    return float((rows * abs(mean_p - mean_y)).sum() / len(p))
# [/snip]


# [snip:brier]
def brier_parts(p: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Calibration, resolution, uncertainty. Brier score = first - second + third."""
    values, which = np.unique(p, return_inverse=True)
    share = np.bincount(which) / len(p)
    mean_y, base = np.bincount(which, y) / np.bincount(which), y.mean()
    return (float((share * (values - mean_y) ** 2).sum()),
            float((share * (mean_y - base) ** 2).sum()), float(base * (1 - base)))
# [/snip]


# [snip:temperature]
def fit_temperature(scores: np.ndarray, label: np.ndarray) -> float:
    """scores: (N, K) before softmax, label: (N,). Lowest log loss, 0.05 < T < 148."""
    rows = np.arange(len(label))

    def log_loss(log_t: float) -> float:
        return -log_softmax(scores / np.exp(log_t), axis=1)[rows, label].mean()

    return float(np.exp(minimize_scalar(log_loss, bounds=(-3, 5), method="bounded").x))
# [/snip]
