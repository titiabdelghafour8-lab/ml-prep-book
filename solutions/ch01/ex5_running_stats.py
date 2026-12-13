"""Keep n, the mean m, and S = sum of (x - m)^2. Joining groups A and B, with d = m_B - m_A:

    m = m_A + d * n_B / n
    S = S_A + S_B + d^2 * n_A * n_B / n

The last term is the spread between the two group means.
"""
from __future__ import annotations

import numpy as np


class RunningStats:
    def __init__(self, dim: int) -> None:
        self.n, self._mean, self._s = 0, np.zeros(dim), np.zeros(dim)

    def _join(self, n: int, mean: np.ndarray, s: np.ndarray) -> None:
        total = self.n + n
        if total == 0:
            return
        d = mean - self._mean
        self._s = self._s + s + d**2 * self.n * n / total
        self._mean = self._mean + d * n / total
        self.n = total

    def update(self, batch: np.ndarray) -> None:
        if len(batch) == 0:
            return
        batch = np.asarray(batch, dtype=np.float64)
        mean = batch.mean(axis=0)
        self._join(len(batch), mean, ((batch - mean) ** 2).sum(axis=0))

    def merge(self, other: RunningStats) -> None:
        self._join(other.n, other._mean, other._s)

    @property
    def mean(self) -> np.ndarray:
        return self._mean

    @property
    def std(self) -> np.ndarray:
        return np.sqrt(self._s / self.n)
