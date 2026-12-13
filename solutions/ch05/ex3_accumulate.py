"""Weight each piece by its number of examples. Clip once, at the end: clipping each piece would
change the direction of the total."""
from collections.abc import Callable

import numpy as np


def accumulated_gradient(grad_mean: Callable[[np.ndarray], list[np.ndarray]], pieces: list[np.ndarray],
                         max_norm: float) -> list[np.ndarray]:
    total, count = None, sum(len(p) for p in pieces)
    for piece in pieces:
        grads = grad_mean(piece)
        if total is None:
            total = [np.zeros_like(g) for g in grads]
        for t, g in zip(total, grads):
            t += g * (len(piece) / count)
    norm = np.sqrt(sum((t * t).sum() for t in total))
    scale = min(1.0, max_norm / norm) if norm > 0 else 1.0
    return [t * scale for t in total]
