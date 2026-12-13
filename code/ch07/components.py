"""Principal component analysis and whitening."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# [snip:pca]
@dataclass(frozen=True)
class PCA:
    mean: np.ndarray  # (D,)
    directions: np.ndarray  # (k, D), orthonormal rows, largest variance first
    variances: np.ndarray  # (k,)

    @classmethod
    def fit(cls, x: np.ndarray, k: int) -> PCA:
        mean = x.mean(axis=0)
        _, s, vt = np.linalg.svd(x - mean, full_matrices=False)
        return cls(mean, vt[:k], s[:k] ** 2 / len(x))

    def encode(self, x: np.ndarray, whiten: bool = False) -> np.ndarray:
        z = (x - self.mean) @ self.directions.T  # (N, k)
        return z / np.sqrt(self.variances) if whiten else z

    def decode(self, z: np.ndarray) -> np.ndarray:
        return self.mean + z @ self.directions
# [/snip]
