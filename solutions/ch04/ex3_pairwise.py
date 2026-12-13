"""||x - y||^2 = ||x||^2 - 2 x.y + ||y||^2.

dL = sum_ij g_ij * 2 (x_i - y_j) . (dx_i - dy_j), so
dL/dx_i = 2 * (sum_j g_ij) x_i - 2 * sum_j g_ij y_j, and the same for y with the roles swapped.
"""
import numpy as np


def pairwise_sq_dists(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    xx = (x**2).sum(axis=1)[:, None]
    yy = (y**2).sum(axis=1)[None, :]
    return xx - 2.0 * x @ y.T + yy


def vjp_pairwise_sq_dists(g: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dx = 2.0 * (g.sum(axis=1)[:, None] * x - g @ y)
    dy = 2.0 * (g.sum(axis=0)[:, None] * y - g.T @ x)
    return dx, dy
