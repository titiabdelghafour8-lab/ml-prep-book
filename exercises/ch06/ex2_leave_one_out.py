"""Exercise 6.2 (core): cross-validation with N folds, for the price of one fit."""
from collections.abc import Sequence

import numpy as np


def leave_one_out(x: np.ndarray, y: np.ndarray, strengths: Sequence[float]) -> np.ndarray:
    """x: (N, D), y: (N,). Return E of shape (len(strengths), N).

    E[l, i] = y[i] - (prediction for row i of a ridge model fitted on all the OTHER rows).
    The model minimizes sum of (y - x w - b)^2 / 2 + strengths[l] * |w|^2 / 2, so b is not punished. Do not scale x.

    Decompose x once and never refit. First find a formula that gives the held-out error of row i from its ordinary
    residual. All strengths are positive. N may be smaller than D.
    """
    raise NotImplementedError
