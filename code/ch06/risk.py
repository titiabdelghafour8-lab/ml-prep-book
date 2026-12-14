"""Training error, error on new data, and where that error comes from."""
from __future__ import annotations

import numpy as np


# [snip:powers]
def powers(t: np.ndarray, degree: int) -> np.ndarray:
    """Columns 1, t, t^2, ..., t^degree. Shape (N, degree + 1)."""
    return np.vander(t, degree + 1, increasing=True)
# [/snip]


# [snip:decompose]
def decompose(
    x: np.ndarray, truth: np.ndarray, x_new: np.ndarray, truth_new: np.ndarray,
    sigma: float, rounds: int = 20_000, seed: int = 0,
) -> dict[str, float]:
    """Fit least squares to `rounds` training sets that differ only in their noise."""
    rng = np.random.default_rng(seed)
    y = truth + sigma * rng.normal(size=(rounds, len(x)))  # one training set per row
    w = np.linalg.lstsq(x, y.T)[0]  # (D, rounds)
    pred = (x_new @ w).T  # (rounds, M)
    y_new = truth_new + sigma * rng.normal(size=pred.shape)  # fresh noise
    return {
        "bias^2": float(((pred.mean(axis=0) - truth_new) ** 2).mean()),
        "variance": float(pred.var(axis=0).mean()),
        "new error": float(((pred - y_new) ** 2).mean()),
        "train error": float((((x @ w).T - y) ** 2).mean()),
    }
# [/snip]


def gaussian_errors(n: int, d: int, rounds: int = 2000, seed: int = 0) -> tuple[float, float]:
    """Least squares with Gaussian inputs and noise of variance 1. Average training error, and average
    error on new data. The true weights do not matter for d <= n, so we take them as 0."""
    rng = np.random.default_rng(seed)
    train, new = [], []
    for _ in range(rounds):
        x, noise = rng.normal(size=(n, d)), rng.normal(size=n)
        w = np.linalg.lstsq(x, noise)[0]
        train.append(((x @ w - noise) ** 2).mean())
        new.append(1 + w @ w)  # exact average over new inputs: E[(x . w)^2] = |w|^2
    return float(np.mean(train)), float(np.mean(new))


def many_views(
    n: int, features: list[int], strengths: list[float], hidden: int = 5, sigma: float = 0.5,
    rounds: int = 300, seed: int = 0, useful: int | None = None,
) -> np.ndarray:
    """Each feature is a random mixture of a few hidden numbers, plus its own noise of variance 1. The target
    is another mixture of the same hidden numbers. Return the errors on new data, shape
    (len(strengths), len(features), rounds). Strength 0 is the solution of minimum norm."""
    rng, widest = np.random.default_rng(seed), max(features)
    out = np.zeros((len(strengths), len(features), rounds))
    for r in range(rounds):
        mix, direction = rng.normal(size=(hidden, widest)), rng.normal(size=hidden)
        direction /= np.linalg.norm(direction)
        if useful is not None:
            mix[:, useful:] = 0  # pure noise after the useful features

        def draw(rows: int) -> tuple[np.ndarray, np.ndarray]:
            z = rng.normal(size=(rows, hidden))
            return z @ mix + rng.normal(size=(rows, widest)), z @ direction

        (x, truth), (x_new, truth_new) = draw(n), draw(400)
        y = truth + sigma * rng.normal(size=n)
        for i, d in enumerate(features):
            u, s, vt = np.linalg.svd(x[:, :d], full_matrices=False)
            for j, lam in enumerate(strengths):
                pred = x_new[:, :d] @ (vt.T @ (s / (s**2 + lam) * (u.T @ y)))
                out[j, i, r] = ((pred - truth_new) ** 2).mean() + sigma**2
    return out
