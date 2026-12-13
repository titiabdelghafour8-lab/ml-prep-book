"""H v is the derivative of the gradient along v, so use a central difference (Section 4.2).
Then run power iteration (Section 2.5)."""
from collections.abc import Callable

import numpy as np


def largest_stable_lr(grad: Callable[[np.ndarray], np.ndarray], w: np.ndarray,
                      steps: int = 100, seed: int = 0) -> float:
    v = np.random.default_rng(seed).normal(size=w.shape)
    v /= np.linalg.norm(v)
    h = 1e-5 * (1 + np.linalg.norm(w))
    for _ in range(steps):
        hv = (grad(w + h * v) - grad(w - h * v)) / (2 * h)
        largest = v @ hv
        v = hv / np.linalg.norm(hv)
    return 2.0 / largest
