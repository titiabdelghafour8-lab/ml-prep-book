"""Solution 12.2. All pairs with the same (a, b) have the same loss and the same gradient, so the counts are enough.

One pair adds (p - y) to row a. The sum over the pairs that start with a is n_a * p - n[a]. A row without pairs gets only the decay.
"""
import numpy as np


def loss_and_gradient(W: np.ndarray, n: np.ndarray, decay: float = 0.0) -> tuple[float, np.ndarray]:
    W, n = np.asarray(W, dtype=float), np.asarray(n, dtype=float)  # small types overflow in W - max and in W**2
    z = W - W.max(axis=1, keepdims=True)
    log_p = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    total = n.sum()
    grad = (n.sum(axis=1, keepdims=True) * np.exp(log_p) - n) / total + decay * W
    return float(-(n * log_p).sum() / total + 0.5 * decay * (W**2).sum()), grad
