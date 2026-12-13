"""With p = sigmoid(X w): g = X^T (p - y) / N + reg w, and H = X^T diag(p (1 - p)) X / N + reg I.
H is positive definite, so the loss is strictly convex. Multiplying the rows of X by p (1 - p)
replaces the (N, N) diagonal matrix."""
import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    return np.where(z >= 0, 1 / (1 + np.exp(-np.abs(z))), np.exp(-np.abs(z)) / (1 + np.exp(-np.abs(z))))


def newton_logistic(x: np.ndarray, y: np.ndarray, reg: float = 1e-3, steps: int = 10) -> np.ndarray:
    n, d = x.shape
    w = np.zeros(d)
    for _ in range(steps):
        p = sigmoid(x @ w)
        g = x.T @ (p - y) / n + reg * w
        h = (x * (p * (1 - p))[:, None]).T @ x / n + reg * np.eye(d)
        w = w - np.linalg.solve(h, g)
    return w
