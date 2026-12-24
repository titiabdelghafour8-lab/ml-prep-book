"""Solution 12.3. E is used in two places, so it gets two gradients, and they add up (Section 4.3)."""
import numpy as np


def tied_gradients(E: np.ndarray, U: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    n = len(y)
    e = E[x]
    f = e.reshape(n, -1)
    q = np.tanh(f @ U)
    z = q @ E.T
    z = z - z.max(axis=1, keepdims=True)
    log_p = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    dz = np.exp(log_p)
    dz[np.arange(n), y] -= 1.0
    dz /= n
    dE = dz.T @ q                         # as weights before the scores: every letter gets something
    da = (dz @ E) * (1.0 - q**2)
    np.add.at(dE, x, (da @ U.T).reshape(e.shape))  # as a look-up: only the letters that occur
    return float(-log_p[np.arange(n), y].mean()), dE, f.T @ da
