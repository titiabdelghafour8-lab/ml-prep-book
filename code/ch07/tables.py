"""Simulated tables for this chapter."""
from __future__ import annotations

import numpy as np


# [snip:friedman]
def friedman(rows: int, rng: np.random.Generator, noise: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Ten features between 0 and 1. The target uses the first five, in a curved way."""
    x = rng.random((rows, 10))
    return x, friedman_truth(x) + noise * rng.normal(size=rows)


def friedman_truth(x: np.ndarray) -> np.ndarray:
    return (10 * np.sin(np.pi * x[:, 0] * x[:, 1]) + 20 * (x[:, 2] - 0.5) ** 2
            + 10 * x[:, 3] + 5 * x[:, 4])
# [/snip]
