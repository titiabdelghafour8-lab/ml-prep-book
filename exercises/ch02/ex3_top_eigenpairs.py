"""Exercise 2.3 (core): several eigenvectors of a matrix you are not allowed to see."""
from collections.abc import Callable

import numpy as np


def top_eigenpairs(matvec: Callable[[np.ndarray], np.ndarray], dim: int, k: int,
                   steps: int = 2000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """matvec(v) returns A v for a hidden symmetric matrix A of size (dim, dim).

    Return (values, vectors), shapes (k,) and (dim, k): the k eigenvalues largest in absolute value,
    in decreasing order of absolute value, with orthonormal eigenvectors as columns.
    You may assume their absolute values are clearly different. Call matvec on 1-D vectors only.
    """
    raise NotImplementedError
