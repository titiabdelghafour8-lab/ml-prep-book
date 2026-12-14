"""Random forests: bootstrap, random features, out-of-bag error, and two kinds of importance."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from cart import Node, grow, predict


# [snip:forest]
@dataclass
class Forest:
    trees: list[Node]
    bags: np.ndarray  # (B, N): how often each tree saw each training row

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return np.mean([predict(tree, x) for tree in self.trees], axis=0)


def fit_forest(
    x: np.ndarray, y: np.ndarray, trees: int = 100, tries: int | None = None,
    min_leaf: int = 1, seed: int = 0,
) -> Forest:
    """y: (N, K). With tries=None each split sees every feature: this is bagging."""
    rng, n, grown = np.random.default_rng(seed), len(x), []
    bags = np.zeros((trees, n), dtype=int)
    for b in range(trees):
        rows = rng.integers(0, n, size=n)  # N rows, with replacement
        bags[b] = np.bincount(rows, minlength=n)
        grown.append(grow(x[rows], y[rows], min_leaf=min_leaf, tries=tries, rng=rng))
    return Forest(grown, bags)
# [/snip]


# [snip:oob]
def out_of_bag(forest: Forest, x: np.ndarray) -> np.ndarray:
    """Predict each training row with the trees that never saw it. Shape (N, K)."""
    total = np.zeros((len(x), len(forest.trees[0].value)))
    for tree, bag in zip(forest.trees, forest.bags):
        total[bag == 0] += predict(tree, x[bag == 0])
    votes = (forest.bags == 0).sum(axis=0)[:, None]  # rarely 0 with 50 trees
    return np.divide(total, votes, out=np.full_like(total, np.nan), where=votes > 0)
# [/snip]


# [snip:impurity]
def split_importance(trees: list[Node], features: int) -> np.ndarray:
    """Total gain of the splits on each feature, as shares that add up to 1 (all 0 without any split)."""
    total = np.zeros(features)
    stack = list(trees)
    while stack:
        node = stack.pop()
        if node.left is not None:
            total[node.feature] += node.gain
            stack += [node.left, node.right]
    return total / total.sum() if total.any() else total
# [/snip]


# [snip:permute]
def permutation_importance(
    model: Callable[[np.ndarray], np.ndarray], x: np.ndarray, y: np.ndarray,
    rounds: int = 10, seed: int = 0,
) -> np.ndarray:
    """How much the squared error on (x, y) grows when one column is shuffled."""
    rng = np.random.default_rng(seed)

    def error(x: np.ndarray) -> float:
        return float(((model(x) - y) ** 2).mean())

    base, rise = error(x), np.zeros(x.shape[1])
    for j in range(x.shape[1]):
        for _ in range(rounds):
            mixed = x.copy()
            mixed[:, j] = rng.permutation(mixed[:, j])
            rise[j] += (error(mixed) - base) / rounds
    return rise
# [/snip]
