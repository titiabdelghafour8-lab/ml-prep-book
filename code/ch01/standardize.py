"""Standardize features with statistics from the training set only."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# [snip:standardizer]
@dataclass(frozen=True)
class Standardizer:
    """Shift and scale each column to mean 0 and standard deviation 1."""

    mean: np.ndarray  # (D,)
    std: np.ndarray  # (D,)

    @classmethod
    def fit(cls, x: np.ndarray) -> Standardizer:
        if x.ndim != 2:
            raise ValueError(f"expected shape (N, D), got {x.shape}")
        std = x.std(axis=0)
        return cls(x.mean(axis=0), np.where(std > 0, std, 1.0))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std  # (N, D) - (D,)
# [/snip]
