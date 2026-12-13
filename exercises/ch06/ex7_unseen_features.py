"""Exercise 6.7 (optional, hard): ridge on millions of features that you never build."""
import numpy as np


def quadratic_ridge(x: np.ndarray, y: np.ndarray, x_new: np.ndarray, lam: float) -> np.ndarray:
    """x: (N, D), y: (N,), x_new: (M, D). Return the M predictions of a ridge model on the features

        phi(x) = (1,  sqrt(2) x_i for each i,  x_i^2 for each i,  sqrt(2) x_i x_j for each pair i < j).

    It minimizes sum (y - phi(x) . w)^2 / 2 + lam |w|^2 / 2, with lam > 0. With D = 3000, phi has 4.5 million entries, so
    you cannot build it. Two steps on paper first:
    1. Show that the solution is w = F^T a for some a of length N, where the rows of F are the phi(x). Find a.
    2. Predictions then need only dot products phi(x) . phi(x'). Compute one from x . x' alone.
    """
    raise NotImplementedError
