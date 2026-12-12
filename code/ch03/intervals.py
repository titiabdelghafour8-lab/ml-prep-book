"""Confidence intervals for accuracies and for differences between two models."""
from __future__ import annotations

import numpy as np


# [snip:wald]
def wald_interval(correct: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """The textbook interval. Poor for small n, or when the accuracy is near 0 or 1."""
    p = correct / n
    half = z * np.sqrt(p * (1 - p) / n)
    return p - half, p + half
# [/snip]


# [snip:wilson]
def wilson_interval(correct: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Every p that the observed accuracy does not rule out at z standard errors."""
    p = correct / n
    center = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return center - half, center + half
# [/snip]


# [snip:paired]
def paired_difference(a: np.ndarray, b: np.ndarray, z: float = 1.96):
    """a, b: (N,) scores on the SAME questions. Return difference, low, high."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    half = z * d.std(ddof=1) / np.sqrt(len(d))
    return d.mean(), d.mean() - half, d.mean() + half
# [/snip]


# [snip:bootstrap]
def bootstrap_interval(data: np.ndarray, statistic, rounds: int = 2000, seed: int = 0):
    """95% interval for any statistic. Rows of data are the independent units."""
    rng = np.random.default_rng(seed)
    n = len(data)
    values = [statistic(data[rng.integers(0, n, size=n)]) for _ in range(rounds)]
    return tuple(np.percentile(values, [2.5, 97.5]))
# [/snip]
