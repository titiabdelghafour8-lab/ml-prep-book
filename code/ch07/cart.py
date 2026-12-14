"""One decision tree. Squared error for numbers, Gini impurity for one-hot classes: the same code."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# [snip:split]
def best_split(
    x: np.ndarray, y: np.ndarray, min_leaf: int = 1
) -> tuple[float, int, float]:
    """x: (N, D), y: (N, K), N >= 2. Return (gain, feature, threshold)."""
    y = y - y.mean(axis=0)  # same gains, and no digits are lost when y is far from 0
    n, total = len(x), y.sum(axis=0)
    order = np.argsort(x, axis=0)  # (N, D): each column gets its own order
    ranked = np.take_along_axis(x, order, axis=0)
    left = np.cumsum(y[order], axis=0)[:-1]  # (N-1, D, K): sums of the first rows
    k = np.arange(1, n)[:, None]  # how many rows go left
    score = (left**2).sum(axis=2) / k + ((total - left) ** 2).sum(axis=2) / (n - k)
    allowed = (ranked[1:] > ranked[:-1]) & (k >= min_leaf) & (n - k >= min_leaf)
    score = np.where(allowed, score, -np.inf)
    i, j = np.unravel_index(score.argmax(), score.shape)
    gain = score[i, j] - (total @ total) / n
    low, high = ranked[i, j], ranked[i + 1, j]
    middle = float(low) / 2 + float(high) / 2
    threshold = middle if low <= middle < high else low  # rounding can give high
    return float(gain), int(j), float(threshold)
# [/snip]


# [snip:node]
@dataclass
class Node:
    value: np.ndarray  # (K,): the prediction if we stop here
    gain: float = 0.0
    feature: int = -1
    threshold: float = 0.0
    left: Node | None = None  # rows with x[feature] <= threshold
    right: Node | None = None


def predict(node: Node, x: np.ndarray) -> np.ndarray:
    """x: (M, D). Return (M, K)."""
    if node.left is None:
        return np.tile(node.value, (len(x), 1))
    out = np.empty((len(x), len(node.value)))
    small = x[:, node.feature] <= node.threshold
    out[small], out[~small] = predict(node.left, x[small]), predict(node.right, x[~small])
    return out
# [/snip]


# [snip:grow]
def grow(
    x: np.ndarray, y: np.ndarray, depth: int = 50, min_leaf: int = 1,
    tries: int | None = None, rng: np.random.Generator | None = None,
) -> Node:
    """Grow a tree. With `tries`, each split looks at that many random features."""
    node = Node(y.mean(axis=0))
    if depth == 0 or len(x) < 2 * min_leaf or len(x) < 2 or (y == y[0]).all():
        return node
    columns = np.arange(x.shape[1])
    if tries is not None:
        columns = rng.choice(columns, size=tries, replace=False)
    gain, j, threshold = best_split(x[:, columns], y, min_leaf)
    if gain <= 1e-12:  # no split helps, or none is allowed
        return node
    node.gain, node.feature, node.threshold = gain, int(columns[j]), threshold
    small = x[:, node.feature] <= threshold
    node.left = grow(x[small], y[small], depth - 1, min_leaf, tries, rng)
    node.right = grow(x[~small], y[~small], depth - 1, min_leaf, tries, rng)
    return node
# [/snip]


def leaves(node: Node) -> int:
    """Number of leaves."""
    return 1 if node.left is None else leaves(node.left) + leaves(node.right)
