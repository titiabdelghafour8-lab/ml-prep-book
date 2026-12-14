"""Exercise 7.5 (core): PCA of a stream, in one pass, without storing the data or a D x D matrix."""
import numpy as np


class StreamPCA:
    """After any number of updates:

    mean: (D,), the exact mean of all rows seen so far.
    directions: (r, D) with r <= k, orthonormal rows, largest variance first.
    variances: (r,), the average of the squared projections on each direction, like `PCA` in the chapter.

    If the centered rows span at most k directions, the result must be exactly that of PCA on all rows at once. Otherwise it
    is an approximation, because what lies outside the k directions kept after each batch is forgotten. The variances are then
    lower bounds on the full-data variances along the returned directions and can be much too small.
    Memory: O((k + batch) D). With D = 20,000, a D x D matrix would need 3 GB.
    """

    def __init__(self, k: int) -> None:
        raise NotImplementedError

    def update(self, batch: np.ndarray) -> None:
        """batch: (B, D), with B >= 1. Batches can have different sizes."""
        raise NotImplementedError
