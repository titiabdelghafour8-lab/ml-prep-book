"""Shuffled mini-batches that can be reproduced and resumed."""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np


# [snip:loader]
@dataclass(frozen=True)
class BatchLoader:
    x: np.ndarray  # (N, ...)
    y: np.ndarray  # (N,)
    batch_size: int
    seed: int = 0
    drop_last: bool = False

    def __post_init__(self) -> None:
        if len(self.x) != len(self.y):
            raise ValueError(f"{len(self.x)} inputs but {len(self.y)} targets")
        if self.batch_size < 1:
            raise ValueError("batch_size must be at least 1")

    def epoch(self, number: int) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield the batches of one epoch. The order depends only on (seed, number)."""
        order = np.random.default_rng([self.seed, number]).permutation(len(self.x))
        for start in range(0, len(order), self.batch_size):
            rows = order[start : start + self.batch_size]
            if self.drop_last and len(rows) < self.batch_size:
                return
            yield self.x[rows], self.y[rows]
# [/snip]
