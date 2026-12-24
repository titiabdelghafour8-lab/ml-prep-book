"""Solution 12.8. -log s(t) = log(1 + exp(-t)) = logaddexp(0, -t), and its slope is s(t) - 1. For a wrong word, the slope of -log s(-t) is s(t).

One word can occur many times in the batch, as centre, as neighbour and as a wrong word. np.add.at adds all of it.
"""
import numpy as np


def sigmoid(t: np.ndarray) -> np.ndarray:
    return np.exp(-np.logaddexp(0.0, -t))


def sampled_gradients(E: np.ndarray, C: np.ndarray, centre: np.ndarray, near: np.ndarray,
                      wrong: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    n = len(centre)
    e, c, w = E[centre], C[near], C[wrong]              # (N, D), (N, D), (N, K, D)
    right, bad = (e * c).sum(axis=1), np.einsum("nd,nkd->nk", e, w)
    loss = (np.logaddexp(0.0, -right).sum() + np.logaddexp(0.0, bad).sum()) / n
    gr, gb = -sigmoid(-right) / n, sigmoid(bad) / n
    dE, dC = np.zeros_like(E, dtype=float), np.zeros_like(C, dtype=float)
    np.add.at(dE, centre, gr[:, None] * c + np.einsum("nk,nkd->nd", gb, w))
    np.add.at(dC, near, gr[:, None] * e)
    np.add.at(dC, wrong, gb[:, :, None] * e[:, None, :])
    return float(loss), dE, dC
