"""One good answer: scale and center inside each fold, then let cross-validation choose both the penalty and its strength.
Ridge handles the world where everything matters a little, lasso the one where few features matter."""
from collections.abc import Callable

import numpy as np


def ridge(z: np.ndarray, y: np.ndarray, shares: np.ndarray) -> np.ndarray:
    u, s, vt = np.linalg.svd(z, full_matrices=False)
    strengths = shares * s[0] ** 2
    return (s / (s**2 + strengths[:, None]) * (u.T @ y)) @ vt


def lasso(z: np.ndarray, y: np.ndarray, shares: np.ndarray) -> np.ndarray:
    w, r, size, path = np.zeros(z.shape[1]), y.copy(), (z**2).sum(axis=0), []
    for lam in shares * np.abs(z.T @ y).max():  # at share 1, every weight is 0. Largest first: warm starts
        for _ in range(200):
            old = w.copy()
            for j in np.flatnonzero(size):
                rho = z[:, j] @ r + size[j] * w[j]
                new = np.sign(rho) * max(abs(rho) - lam, 0.0) / size[j]
                if new != w[j]:
                    r -= z[:, j] * (new - w[j])
                    w[j] = new
            if np.abs(w - old).max() < 1e-4 * np.abs(w).max() + 1e-12:
                break
        path.append(w.copy())
    return np.array(path)


def fit_predict(x: np.ndarray, y: np.ndarray, x_new: np.ndarray) -> np.ndarray:
    plans = [(ridge, np.logspace(1, -5, 25)), (lasso, np.logspace(0, -3, 20))]

    def predict(solver: Callable, shares: np.ndarray, x: np.ndarray, y: np.ndarray, x_new: np.ndarray) -> np.ndarray:
        mean, std = x.mean(axis=0), x.std(axis=0)
        std = np.where(std > 0, std, 1.0)
        w = solver((x - mean) / std, y - y.mean(), shares)  # (strengths, D)
        return w @ ((x_new - mean) / std).T + y.mean()

    folds = np.array_split(np.random.default_rng(0).permutation(len(x)), 5)
    best = (np.inf, None, 0)
    for solver, shares in plans:
        error = np.zeros(len(shares))
        for held in folds:
            rest = np.setdiff1d(np.arange(len(x)), held)
            error += ((predict(solver, shares, x[rest], y[rest], x[held]) - y[held]) ** 2).sum(axis=1)
        if error.min() < best[0]:
            best = (error.min(), (solver, shares), int(error.argmin()))
    _, (solver, shares), i = best
    return predict(solver, shares, x, y, x_new)[i]
