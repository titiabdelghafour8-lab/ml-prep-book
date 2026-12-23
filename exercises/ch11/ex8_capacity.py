"""Exercise 11.8 (optional, hard): buy the right capacity when a shortage costs more than idle machines."""
import numpy as np

def quantile_fit(x: np.ndarray, y: np.ndarray, q: float) -> np.ndarray:
    """x: (N, D), y: (N,), 0 < q < 1. Return w, (D + 1,), with the intercept last, that minimizes exactly

        sum over i of  q * max(y_i - f_i, 0) + (1 - q) * max(f_i - y_i, 0),   f = x @ w[:-1] + w[-1].

    Too low costs q per unit, and too high costs 1 - q. For q = 0.5 this is half the sum of absolute errors.
    Write it as a linear program for scipy.optimize.linprog: split each error into a positive and a negative part.
    N is at most 2,000 and D at most 10. If several w are best, return any of them.
    """
    raise NotImplementedError


def capacity(x: np.ndarray, y: np.ndarray, x_new: np.ndarray, shortage: float, idle: float) -> np.ndarray:
    """How much to buy for each new row, if one missing unit costs `shortage` and one unused unit costs `idle` (both positive)?

    Use quantile_fit with the right q. Derive q on paper first: at the best amount, buying a little more must cost on average as
    much as it saves. Nobody can buy less than 0.
    """
    raise NotImplementedError
