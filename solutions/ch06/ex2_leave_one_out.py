"""Fit on all rows. The predictions are H y with a fixed matrix H, so let h = H[i, i].

Let m be the prediction for row i of the model fitted WITHOUT row i. Replace y_i by m and fit all rows: the model without
row i is still the best one, because row i now adds no error to it. So its prediction for row i is again m. Changing
y_i by m - y_i changes the prediction by h (m - y_i):  m = pred_i + h (m - y_i).  Subtract both sides from y_i:
(y_i - m)(1 - h) = y_i - pred_i, and the held-out error is the ordinary residual divided by 1 - h.

The intercept adds 1/N to h. The rest is the sum over directions of u_i^2 s^2 / (s^2 + lam), with x centered.

When one row decides a direction almost alone, h is close to 1 and 1 - h loses its digits. The task excludes this case. Outside this exercise refit the unstable row."""
from collections.abc import Sequence

import numpy as np


def leave_one_out(x: np.ndarray, y: np.ndarray, strengths: Sequence[float]) -> np.ndarray:
    u, s, _ = np.linalg.svd(x - x.mean(axis=0), full_matrices=False)
    keep = s**2 / (s**2 + np.asarray(strengths, dtype=float)[:, None])  # (L, R)
    centered = y - y.mean()
    residual = centered - (keep * (u.T @ centered)) @ u.T  # (L, N)
    h = 1 / len(x) + keep @ (u**2).T
    if np.any(1 - h <= np.finfo(float).eps):
        raise ArithmeticError("leverage too close to one for the residual formula")
    return residual / (1 - h)
