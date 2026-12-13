"""Logistic regression with an L2 penalty on the weights, and none on the intercept."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


# [snip:logistic]
def fit_logistic(x: np.ndarray, y: np.ndarray, lam: float) -> tuple[np.ndarray, float]:
    """x: (N, D), y: 0 or 1. Minimize the summed log loss + lam |w|^2 / 2."""

    def loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w, bias = theta[:-1], theta[-1]
        score = x @ w + bias
        loss = np.logaddexp(0, score).sum() - y @ score + lam * (w @ w) / 2
        wrong = expit(score) - y  # p - y: expit is the sigmoid
        return loss, np.append(x.T @ wrong + lam * w, wrong.sum())

    start = np.zeros(x.shape[1] + 1)
    best = minimize(loss_and_grad, start, jac=True, method="L-BFGS-B",
                    options={"maxiter": 5000, "ftol": 1e-12, "gtol": 1e-6})
    return best.x[:-1], float(best.x[-1])
# [/snip]
