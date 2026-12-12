"""Exercise 4.3 (core): derive the gradient of an operation the chapter does not show."""
import numpy as np


def pairwise_sq_dists(x, y):
    """x: (N, D), y: (M, D). Return d of shape (N, M) with d[i, j] = ||x[i] - y[j]||^2.

    Do not create an array of shape (N, M, D): expand the square first.
    """
    raise NotImplementedError


def vjp_pairwise_sq_dists(g, x, y):
    """Return (dL/dx, dL/dy) given g = dL/dd of shape (N, M). Same memory rule."""
    raise NotImplementedError
