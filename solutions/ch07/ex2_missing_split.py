"""The missing rows form one block with a sum and a count. Sort the known rows, take running sums, and for each threshold add
the block to the left side or to the right side. The gain needs only the sum and the count of the left side."""
import numpy as np


def best_split_missing(x: np.ndarray, y: np.ndarray, min_leaf: int = 1) -> tuple[float, int, float, bool]:
    n, best = len(y), (0.0, -1, 0.0, False)
    if n < 2 or (y == y[0]).all():  # without this line, rounding can invent a gain of 1e-33
        return best
    y = y - y.mean()  # the gain does not change, and the right side now sums to minus the left side
    for j, column in enumerate(x.T):
        missing = np.isnan(column)
        known = np.flatnonzero(~missing)
        if len(known) == 0:
            continue
        order = known[np.argsort(column[known])]
        values, total, block = column[order], y[order].cumsum(), y[missing].sum()
        above = np.append(values[1:], np.inf)
        middle = np.append(values[1:] / 2 + values[:-1] / 2, np.inf)
        threshold = np.where(((values <= middle) & (middle < above)) | np.isinf(above), middle, values)  # rounding can give the upper value
        for missing_left in (False, True):
            count = np.arange(1, len(known) + 1) + missing_left * missing.sum()
            left = total + missing_left * block
            allowed = (above > values) & (count >= min_leaf) & (n - count >= min_leaf)
            if not allowed.any():
                continue
            count = np.where(allowed, count, 1)  # any valid number, so that nothing is divided by 0
            gain = np.where(allowed, left**2 * n / (count * (n - count)), -np.inf)
            i = int(gain.argmax())
            if gain[i] > best[0]:
                best = (float(gain[i]), j, float(threshold[i]), missing_left)
    return best
