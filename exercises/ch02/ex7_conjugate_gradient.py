"""Exercise 2.7 (optional, hard): solve A x = b when A is too large to store.

This is how second-order methods such as TRPO avoid building a Hessian.
"""
from collections.abc import Callable

import numpy as np


def conjugate_gradient(matvec: Callable[[np.ndarray], np.ndarray], b: np.ndarray,
                       tol: float = 1e-10, max_steps: int | None = None) -> np.ndarray:
    """matvec(v) returns A v for a hidden symmetric positive definite A. Return x with A x = b.

    Stop when ||A x - b|| <= tol * ||b||. Call matvec once per step.
    With exact arithmetic, D steps are always enough. Fewer are needed when A has few
    different eigenvalues.
    """
    raise NotImplementedError
