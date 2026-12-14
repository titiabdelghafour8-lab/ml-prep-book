"""1. The gradient is zero when lam w = F^T (y - F w). So w = F^T a with a = (y - F w) / lam. Put w = F^T a back in:
lam a = y - F F^T a, so a = (K + lam I)^-1 y with K = F F^T, a small (N, N) matrix of dot products.
2. (1 + x . x')^2 = 1 + 2 sum_i x_i x'_i + sum_i x_i^2 x'_i^2 + 2 sum_{i<j} x_i x_j x'_i x'_j, which is phi(x) . phi(x').
The prediction is phi(x_new) . w = sum_n a_n (1 + x_new . x_n)^2. Replacing dot products like this is called the kernel trick.
The cost is O(N^2 D + N^3) to find a, and O(M N D) for M predictions, so it suits few rows and many features."""
import numpy as np


def quadratic_ridge(x: np.ndarray, y: np.ndarray, x_new: np.ndarray, lam: float) -> np.ndarray:
    k = (1 + x @ x.T) ** 2
    a = np.linalg.solve(k + lam * np.eye(len(x)), y)
    return (1 + x_new @ x.T) ** 2 @ a
