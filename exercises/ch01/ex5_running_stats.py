"""Exercise 1.5 (core): mean and standard deviation of data too large for memory."""
from __future__ import annotations

import numpy as np


class RunningStats:
    """Feed batches of shape (n, D), then read .mean and .std, each of shape (D,).

    The batches may be float32, and the mean may be a billion times larger than the spread.
    Derive the update on paper first. Accumulating the sum of x**2 is not accurate enough.
    """

    def __init__(self, dim: int) -> None:
        raise NotImplementedError

    def update(self, batch: np.ndarray) -> None:
        raise NotImplementedError

    def merge(self, other: RunningStats) -> None:
        """Absorb the statistics of another worker, as if its batches had been fed here."""
        raise NotImplementedError

    @property
    def mean(self) -> np.ndarray:
        raise NotImplementedError

    @property
    def std(self) -> np.ndarray:
        raise NotImplementedError
