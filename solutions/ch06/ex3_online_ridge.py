"""Keep P = A^-1 with A = X^T X + lam I, and b = X^T y. Then w = P b. Adding a row changes A by x x^T, and

    (A + x x^T)^-1 = P - (P x)(P x)^T / (1 + x^T P x).

Check by multiplying with A + x x^T, writing q = P x and c = x^T q: the extra terms are x q^T - x q^T (1 + c) / (1 + c) = 0.
Removing a row is the same with -x x^T. The rounding errors add up over many removals, so a long-running service rebuilds P
from time to time. The update also subtracts two nearly equal numbers when |x|^2 is much larger than lam: with lam = 1 and x = 10^9,
P becomes 0 and so does w. So scale the features first. (Libraries update a Cholesky factor instead, which is safer.)"""
import numpy as np


class OnlineRidge:
    def __init__(self, dim: int, lam: float) -> None:
        self.lam = lam
        self.p, self.b = np.eye(dim) / lam, np.zeros(dim)

    def _update(self, x: np.ndarray, y: float, sign: float) -> None:
        if x @ x > 1e6 * self.lam:
            raise ValueError("scale rows before inverse updates")
        q = self.p @ x
        self.p -= sign * np.outer(q, q) / (1 + sign * (x @ q))
        self.b += sign * y * x

    def add(self, x: np.ndarray, y: float) -> None:
        self._update(x, y, 1.0)

    def remove(self, x: np.ndarray, y: float) -> None:
        self._update(x, y, -1.0)

    def weights(self) -> np.ndarray:
        return self.p @ self.b
