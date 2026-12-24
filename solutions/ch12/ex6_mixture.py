"""Solution 12.6. In w, the chance is a straight line, -log of a line is convex, and a mean of convex functions is convex.

So the slope only rises: look for its zero by halving. If it never crosses zero, the best w is at an end.
The slope is a quotient of chances, so 1e-300 does no harm. A product of the chances of a whole text would become 0.

Where the two models agree to the last digits, the sign of the slope is lost in rounding, and more halving cannot bring it back. Then w can
be far from the best place, but the loss is not: it is flat there.
"""
import numpy as np


def best_share(p_first: np.ndarray, p_second: np.ndarray) -> float:
    if np.array_equal(p_first, p_second):
        return 0.5

    def rises(w: float) -> bool:
        return np.mean((p_second - p_first) / (w * p_first + (1 - w) * p_second)) > 0

    if rises(0.0):
        return 0.0
    if not rises(1.0):
        return 1.0
    low, high = 0.0, 1.0
    for _ in range(40):
        middle = (low + high) / 2
        low, high = (low, middle) if rises(middle) else (middle, high)
    return (low + high) / 2
