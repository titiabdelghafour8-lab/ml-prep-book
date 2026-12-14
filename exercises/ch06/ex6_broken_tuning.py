"""Exercise 6.6 (core): repair this pipeline. It runs, its scores look reasonable, and it has three bugs."""
import numpy as np


def tune_and_fit(x: np.ndarray, y: np.ndarray, fold: np.ndarray, strengths: list[float],
                 ) -> tuple[np.ndarray, np.ndarray, float]:
    """x: (N, D), y: (N,), fold: (N,) says in which fold each row is held out. No column of x is constant, even in the rows left when a fold is held out.

    Return the cross-validated squared error of each strength (the mean over all N held-out rows), then w and b so that
    the final model predicts x @ w + b, for x in its original units. The final model uses the best strength. Each model
    minimizes sum (y - z w - c)^2 / 2 + lam |w|^2 / 2, where z is x standardized, and c is not punished.
    """
    mean, std = x.mean(axis=0), x.std(axis=0)
    z = np.column_stack([(x - mean) / std, np.ones(len(x))])
    punish = np.eye(z.shape[1])
    squared = np.zeros((len(strengths), len(x)))
    for k in np.unique(fold):
        held, rest = fold == k, fold != k
        for i, lam in enumerate(strengths):
            theta = np.linalg.solve(z[rest].T @ z[rest] + lam * punish, z[rest].T @ y[rest])
            squared[i, held] = (z[held] @ theta - y[held]) ** 2
    scores = squared.mean(axis=1)
    best = strengths[int(scores.argmin())]
    theta = np.linalg.solve(z[rest].T @ z[rest] + best * punish, z[rest].T @ y[rest])
    w = theta[:-1] / std
    return scores, w, float(theta[-1] - mean @ w)
