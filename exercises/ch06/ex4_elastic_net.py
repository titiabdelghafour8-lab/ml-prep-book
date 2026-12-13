"""Exercise 6.4 (core, the longest one): both penalties at once, for a whole list of strengths."""
import numpy as np


def elastic_net_path(x: np.ndarray, y: np.ndarray, strengths: np.ndarray, ratio: float,
                     tol: float = 1e-8, max_sweeps: int = 10_000) -> tuple[np.ndarray, list[int]]:
    """Row l of the first result, shape (len(strengths), D), minimizes

        |y - x w|^2 / 2 + s * ratio * sum |w_j| + s * (1 - ratio) * |w|^2 / 2,    with s = strengths[l].

    strengths is sorted, largest first. Start each problem from the solution of the previous one, and stop a problem
    when a whole sweep changes no weight by more than tol. The second result is the number of sweeps that each strength
    needed. No intercept. A column of x may be all zeros: its weight is 0. ratio is above 0 and at most 1.
    """
    raise NotImplementedError
