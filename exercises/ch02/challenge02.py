"""Stream challenge: complete a ratings matrix. 25 minutes, no AI, no notes.

Users rated only some films. Assume ratings = U V^T with a small rank k. Fix V: each user's row of U
is then a small ridge regression on the films they rated. Fix U, do the same for V, and repeat.
"""
import numpy as np


def complete(ratings: np.ndarray, mask: np.ndarray, k: int, reg: float = 0.01,
             rounds: int = 50, seed: int = 0) -> np.ndarray:
    """ratings: (N, M), mask: (N, M) bool, True where the rating is known.

    Entries outside the mask are NaN. Return predictions for all entries, shape (N, M).
    """
    raise NotImplementedError
