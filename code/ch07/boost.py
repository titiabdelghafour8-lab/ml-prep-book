"""Gradient boosting with second-order trees and histogram bins."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from cart import Node, predict

# maps the current predictions f to (g, h): first and second derivative of each example's loss
Derivatives = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]


# [snip:bins]
def make_bins(x: np.ndarray, count: int = 64) -> tuple[np.ndarray, list[np.ndarray]]:
    """Replace each value by the number of its bin. code <= b means x <= edges[b]."""
    quantiles = np.linspace(0, 1, count + 1)[1:-1]
    edges = [np.unique(np.quantile(column, quantiles)) for column in x.T]
    codes = [np.searchsorted(e, column) for e, column in zip(edges, x.T)]
    return np.column_stack(codes), edges
# [/snip]


# [snip:tree]
def newton_tree(
    codes: np.ndarray, edges: list[np.ndarray], g: np.ndarray, h: np.ndarray,
    depth: int, lam: float,
) -> Node:
    """Leaf value -G / (H + lam), for lam > 0. Split where the loss falls most."""
    if lam <= 0:
        raise ValueError("the histogram can contain empty children")
    g_all, h_all = g.sum(), h.sum()
    node = Node(np.array([-g_all / (h_all + lam)]))
    if depth == 0:
        return node
    for j, e in enumerate(edges):
        g_left = np.bincount(codes[:, j], g, len(e) + 1).cumsum()[:-1]  # x <= e[b]
        h_left = np.bincount(codes[:, j], h, len(e) + 1).cumsum()[:-1]
        gain = 0.5 * (g_left**2 / (h_left + lam)
                      + (g_all - g_left) ** 2 / (h_all - h_left + lam)
                      - g_all**2 / (h_all + lam))
        b = int(gain.argmax())
        if gain[b] > node.gain + 1e-12:
            node.gain, node.feature, node.threshold = float(gain[b]), j, float(e[b])
            small = codes[:, j] <= b
    if node.feature >= 0:
        node.left, node.right = (
            newton_tree(codes[side], edges, g[side], h[side], depth - 1, lam)
            for side in (small, ~small))
    return node
# [/snip]


# [snip:boost]
@dataclass
class Boosted:
    start: float
    rate: float
    trees: list[Node]

    def __call__(self, x: np.ndarray) -> np.ndarray:
        steps = sum(predict(tree, x)[:, 0] for tree in self.trees)
        return self.start + self.rate * steps


def boost(
    x: np.ndarray, derivatives: Derivatives, rounds: int = 300, rate: float = 0.1,
    depth: int = 3, lam: float = 1.0,
) -> Boosted:
    if lam <= 0:
        raise ValueError("histogram boosting requires a positive leaf penalty")
    g, h = derivatives(np.zeros(len(x)))
    model = Boosted(start=float(-g.sum() / h.sum()), rate=rate, trees=[])
    f = np.full(len(x), model.start)
    codes, edges = make_bins(x)
    for _ in range(rounds):
        g, h = derivatives(f)
        model.trees.append(newton_tree(codes, edges, g, h, depth, lam))
        f += rate * predict(model.trees[-1], x)[:, 0]
    return model
# [/snip]


def staged_errors(model: Boosted, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Squared error after 0, 1, 2, ... trees."""
    f, errors = np.full(len(x), model.start), []
    for tree in [None, *model.trees]:
        if tree is not None:
            f = f + model.rate * predict(tree, x)[:, 0]
        errors.append(float(((f - y) ** 2).mean()))
    return np.array(errors)
