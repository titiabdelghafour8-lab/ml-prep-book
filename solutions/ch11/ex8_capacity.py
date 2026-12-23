"""One unit more saves `shortage` if the demand is higher (probability 1 - F), and costs `idle` if it is not (probability F).
They balance at F = shortage / (shortage + idle). So the best amount is a quantile, and for equal costs it is the median."""
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, eye, hstack


def quantile_fit(x: np.ndarray, y: np.ndarray, q: float) -> np.ndarray:
    n = len(y)
    a = np.column_stack([x, np.ones(n)])
    d = a.shape[1]
    # unknowns: w (free), low >= 0, high >= 0, with a w + low - high = y
    cost = np.concatenate([np.zeros(d), np.full(n, q), np.full(n, 1 - q)])
    equal = hstack([csr_matrix(a), eye(n), -eye(n)], format="csr")
    found = linprog(cost, A_eq=equal, b_eq=y, bounds=[(None, None)] * d + [(0, None)] * (2 * n), method="highs")
    return found.x[:d]


def capacity(x: np.ndarray, y: np.ndarray, x_new: np.ndarray, shortage: float, idle: float) -> np.ndarray:
    w = quantile_fit(x, y, shortage / (shortage + idle))
    return np.maximum(x_new @ w[:-1] + w[-1], 0.0)
