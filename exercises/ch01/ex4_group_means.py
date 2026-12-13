"""Exercise 1.4 (core): the mean of each group. No Python loops, not even over the groups."""
import numpy as np


def group_means(x: np.ndarray, labels: np.ndarray, k: int) -> np.ndarray:
    """x: (N, D) floats, labels: (N,) integers in [0, k). Return means of shape (k, D).

    A group with no member gets a row of NaN, without any warning.
    """
    raise NotImplementedError
