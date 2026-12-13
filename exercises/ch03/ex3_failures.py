"""Exercise 3.3 (core): how long do disks last, when most of them have not failed yet?

Lifetimes follow the density rate * exp(-rate * t). A disk that still works at time t tells you only
that its lifetime is larger than t, which has probability exp(-rate * t).
"""
import numpy as np


def fit_rate(times: np.ndarray, failed: np.ndarray) -> float:
    """times: (N,) hours observed. failed: (N,) bool, False if the disk was still working.

    Return the maximum likelihood rate. Derive it on paper: the log-likelihood has one term for each
    failed disk and another kind of term for each working one.
    """
    raise NotImplementedError


def fit_rate_naive(times: np.ndarray, failed: np.ndarray) -> float:
    """The tempting mistake: drop the disks that still work, then return 1 / (mean lifetime)."""
    raise NotImplementedError
