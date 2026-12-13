"""For the log-odds f and p = sigmoid(f), the loss ln(1 + e^f) - y f has g = p - y and h = p (1 - p) (Section 6.7).
The best constant makes the average of p equal to the share of ones, so it is the log-odds of that share.

A heap gives the open leaf with the largest gain. Python's heap returns the smallest entry, so it stores minus the gain, and a
counter breaks ties before Python tries to compare two arrays."""
import heapq
from itertools import count

import numpy as np
from scipy.special import expit, logit


def best_split(codes: np.ndarray, g: np.ndarray, h: np.ndarray, lam: float) -> tuple[float, int, int]:
    """Gain, feature and bin. One histogram for all features: feature j uses the cells j * bins to (j + 1) * bins - 1."""
    n, d = codes.shape
    bins = int(codes.max()) + 1
    cells = (codes + bins * np.arange(d)).ravel()
    g_left, h_left = (np.bincount(cells, np.repeat(v, d), bins * d).reshape(d, bins).cumsum(axis=1) for v in (g, h))
    g_all, h_all = g.sum(), h.sum()
    gain = 0.5 * (g_left**2 / (h_left + lam) + (g_all - g_left) ** 2 / (h_all - h_left + lam) - g_all**2 / (h_all + lam))
    j, b = np.unravel_index(gain.argmax(), gain.shape)
    return float(gain[j, b]), int(j), int(b)


def leafwise_tree(codes: np.ndarray, g: np.ndarray, h: np.ndarray, codes_new: np.ndarray, max_leaves: int,
                  lam: float) -> tuple[np.ndarray, np.ndarray]:
    out, out_new = np.zeros(len(codes)), np.zeros(len(codes_new))
    heap, ticket = [], count()

    def open_leaf(rows: np.ndarray, rows_new: np.ndarray) -> None:
        value = -g[rows].sum() / (h[rows].sum() + lam)
        out[rows], out_new[rows_new] = value, value  # overwritten if this leaf is split later
        gain, j, b = best_split(codes[rows], g[rows], h[rows], lam)
        heapq.heappush(heap, (-gain, next(ticket), j, b, rows, rows_new))

    open_leaf(np.arange(len(codes)), np.arange(len(codes_new)))
    for _ in range(max_leaves - 1):
        gain, _, j, b, rows, rows_new = heapq.heappop(heap)
        if -gain <= 1e-12:
            break
        left, left_new = codes[rows, j] <= b, codes_new[rows_new, j] <= b
        open_leaf(rows[left], rows_new[left_new])
        open_leaf(rows[~left], rows_new[~left_new])
    return out, out_new


def boost_logistic(codes: np.ndarray, y: np.ndarray, codes_new: np.ndarray, rounds: int = 100, rate: float = 0.1,
                   max_leaves: int = 8, lam: float = 1.0) -> np.ndarray:
    start = float(logit(y.mean()))
    f, f_new = np.full(len(codes), start), np.full(len(codes_new), start)
    for _ in range(rounds):
        p = expit(f)
        step, step_new = leafwise_tree(codes, p - y, p * (1 - p), codes_new, max_leaves, lam)
        f += rate * step
        f_new += rate * step_new
    return f_new
