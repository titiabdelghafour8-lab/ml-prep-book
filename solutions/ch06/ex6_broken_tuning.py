"""1. The scaling statistics came from all rows, so each fold had already seen its held-out rows.
2. The column of ones was punished like a feature, which pulls every prediction towards 0.
3. The final model was fitted on `rest`, the rows left over from the last fold, and not on all rows.
"""
import numpy as np


def tune_and_fit(x: np.ndarray, y: np.ndarray, fold: np.ndarray, strengths: list[float],
                 ) -> tuple[np.ndarray, np.ndarray, float]:
    def solve(x: np.ndarray, y: np.ndarray, lam: float) -> tuple[np.ndarray, float]:
        mean, std = x.mean(axis=0), x.std(axis=0)
        z = (x - mean) / std
        w = np.linalg.solve(z.T @ z + lam * np.eye(z.shape[1]), z.T @ (y - y.mean())) / std
        return w, float(y.mean() - mean @ w)

    squared = np.zeros((len(strengths), len(x)))
    for k in np.unique(fold):
        held, rest = fold == k, fold != k
        for i, lam in enumerate(strengths):
            w, b = solve(x[rest], y[rest], lam)
            squared[i, held] = (x[held] @ w + b - y[held]) ** 2
    scores = squared.mean(axis=1)
    return scores, *solve(x, y, strengths[int(scores.argmin())])
