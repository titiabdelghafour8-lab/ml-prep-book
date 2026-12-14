"""Let the distinct scores be v_0 < v_1 < ... A limit at position i says "no" to everything below v_i.

no[i] = cost of saying "no" to the rows below v_i, and yes[j] = cost of saying "yes" from v_j on. Rows in between cost `ask`
each. With below[i] = number of rows below v_i, the cost is (no[i] - ask * below[i]) + (yes[j] + ask * below[j]) for i <= j.
The two parts can be minimized one after the other: walk over j, and keep the best i seen so far. That is a running minimum.

With calibrated scores, theory gives the answer without data: ask when p * miss > ask and (1 - p) * false_alarm > ask."""
import numpy as np


def cheapest_band(p: np.ndarray, y: np.ndarray, false_alarm: float, miss: float, ask: float) -> tuple[float, float, float]:
    values, rank = np.unique(p, return_inverse=True)
    rows, ones = np.bincount(rank), np.bincount(rank, y)
    below = np.append(0, rows.cumsum())  # position i: rows with a smaller score than values[i]
    ones_below = np.append(0, ones.cumsum())
    scale = max(false_alarm, miss)
    false_alarm, miss = false_alarm / scale, miss / scale
    # A human costing more than either possible error is never needed.
    ask = min(ask, scale) / scale
    no = miss * ones_below
    zeros_below = below - ones_below
    yes = false_alarm * (zeros_below[-1] - zeros_below)
    left, right = no - ask * below, yes + ask * below
    best_left = np.minimum.accumulate(left)
    j = int((best_left + right).argmin())
    i = int(left[: j + 1].argmin())
    cost = no[i] + yes[j] + ask * (below[j] - below[i])
    single = int((no + yes).argmin())
    direct = no[single] + yes[single]
    if direct <= cost or np.isclose(direct, cost, rtol=1e-14, atol=0):
        i = j = single
        cost = direct
    limits = np.append(values, np.inf)
    return float(limits[i]), float(limits[j]), float(cost / len(p) * scale)
