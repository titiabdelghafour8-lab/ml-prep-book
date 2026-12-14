"""Exercise 6.3 (core): a ridge model that learns one row at a time, and can forget a row."""
import numpy as np


class OnlineRidge:
    """Always holds the w that minimizes sum over its rows of (y - x . w)^2 / 2 + lam |w|^2 / 2. No intercept.

    Assume positive lam and well-scaled rows with squared norm at most 1e6 * lam.
    Much larger rows can cause catastrophic cancellation in the inverse update.
    Each call costs O(D^2). Do not store the rows, and never solve a system or invert a matrix again.
    """

    def __init__(self, dim: int, lam: float) -> None:
        raise NotImplementedError

    def add(self, x: np.ndarray, y: float) -> None:
        """Learn one row. x: (D,)."""
        raise NotImplementedError

    def remove(self, x: np.ndarray, y: float) -> None:
        """Forget a row that was added before, as if it had never been there."""
        raise NotImplementedError

    def weights(self) -> np.ndarray:
        raise NotImplementedError
