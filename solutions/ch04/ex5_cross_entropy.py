import numpy as np


def cross_entropy_and_grad(logits: np.ndarray, targets: np.ndarray,
                           ignore_index: int = -100) -> tuple[float, np.ndarray]:
    grad = np.zeros_like(logits, dtype=float)
    keep = np.flatnonzero(targets != ignore_index)
    if len(keep) == 0:
        return 0.0, grad
    z = logits[keep]
    z = z - z.max(axis=1, keepdims=True)
    log_p = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    t = targets[keep]
    rows = np.arange(len(keep))
    d = np.exp(log_p)
    d[rows, t] -= 1.0
    grad[keep] = d / len(keep)
    return float(-log_p[rows, t].mean()), grad
