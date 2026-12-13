"""Minimize 1/2 x^T A x - b^T x along directions p that satisfy p_i^T A p_j = 0. Progress along
one direction is then never undone by the next."""
from collections.abc import Callable

import numpy as np


def conjugate_gradient(matvec: Callable[[np.ndarray], np.ndarray], b: np.ndarray,
                       tol: float = 1e-10, max_steps: int | None = None) -> np.ndarray:
    x = np.zeros_like(b, dtype=float)
    r = b.astype(float).copy()  # residual b - A x
    p, rr = r.copy(), r @ r
    for _ in range(max_steps or 10 * len(b)):
        if np.sqrt(rr) <= tol * np.linalg.norm(b):
            break
        ap = matvec(p)
        step = rr / (p @ ap)
        x += step * p
        r -= step * ap
        rr_new = r @ r
        p = r + (rr_new / rr) * p
        rr = rr_new
    return x
