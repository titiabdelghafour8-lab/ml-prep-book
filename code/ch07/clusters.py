"""k-means with a careful start, and EM for a mixture of Gaussians in one dimension."""
from __future__ import annotations

import numpy as np


# [snip:kmeans]
def squared_distances(x: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """x: (N, D), centers: (K, D). Return (N, K)."""
    return ((x[:, None] - centers) ** 2).sum(axis=2)


def kmeans(
    x: np.ndarray, centers: np.ndarray, steps: int = 100
) -> tuple[np.ndarray, np.ndarray, float]:
    """Improve the given centers. Return (centers, labels, cost)."""
    labels, centers = None, centers.astype(float)
    for _ in range(steps):
        new = squared_distances(x, centers).argmin(axis=1)  # each point picks one
        if labels is not None and (new == labels).all():
            break
        labels, centers = new, centers.copy()
        for k in np.unique(labels):  # an empty group keeps its old center
            centers[k] = x[labels == k].mean(axis=0)
    cost = float(((x - centers[labels]) ** 2).sum())
    return centers, labels, cost
# [/snip]


# [snip:plusplus]
def spread_start(x: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """k-means++: draw each new center with probability proportional to its squared
    distance to the nearest center so far."""
    centers = x[rng.integers(len(x), size=1)]
    while len(centers) < k:
        nearest = squared_distances(x, centers).min(axis=1)
        total = nearest.sum()  # 0: every point is on a center, so take any row
        row = rng.choice(len(x), p=nearest / total if total > 0 else None)
        centers = np.vstack([centers, x[row]])
    return centers
# [/snip]


# [snip:em]
def em(
    x: np.ndarray, mean: np.ndarray, var: np.ndarray, share: np.ndarray,
    steps: int = 200,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[float]]:
    """Mixture of K Gaussians on numbers x: (N,). Start values have shape (K,)."""
    log_likelihood = []
    for _ in range(steps):
        log_joint = (np.log(share) - 0.5 * np.log(2 * np.pi * var)
                     - (x[:, None] - mean) ** 2 / (2 * var))  # (N, K)
        log_p = np.logaddexp.reduce(log_joint, axis=1)  # (N,): ln p(x_i)
        log_likelihood.append(float(log_p.sum()))
        r = np.exp(log_joint - log_p[:, None])  # E step: each row adds up to 1
        size = r.sum(axis=0)  # M step: weighted averages
        mean = (r * x[:, None]).sum(axis=0) / size
        var = (r * (x[:, None] - mean) ** 2).sum(axis=0) / size
        share = size / len(x)
    return mean, var, share, log_likelihood
# [/snip]
