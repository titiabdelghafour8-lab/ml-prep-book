"""Exercise 2.5 (core): solve ridge regression for many strengths at the price of one."""
from collections.abc import Sequence

import numpy as np


def ridge_path(x: np.ndarray, y: np.ndarray, lambdas: Sequence[float]) -> np.ndarray:
    """Return W of shape (len(lambdas), D). Row i minimizes ||x w - y||^2 + lambdas[i] * ||w||^2.

    Decompose x only once. All lambdas are positive. N may be smaller than D.
    """
    raise NotImplementedError
