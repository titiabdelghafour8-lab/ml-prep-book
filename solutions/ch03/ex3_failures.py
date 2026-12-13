"""log L = sum_failed (log r - r t_i) + sum_working (-r t_i) = F log r - r * (total time).
Derivative: F / r - total = 0, so r = failures / total time observed.
"""
import numpy as np


def fit_rate(times: np.ndarray, failed: np.ndarray) -> float:
    return failed.sum() / times.sum()


def fit_rate_naive(times: np.ndarray, failed: np.ndarray) -> float:
    return 1.0 / times[failed].mean()
