"""Compare autograd gradients with central differences."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from tensor import Tensor


# [snip:gradcheck]
def gradcheck(f: Callable[..., Tensor], *arrays, h: float = 1e-5) -> float:
    """Return the worst relative error between autograd and central differences."""
    xs = [Tensor(np.array(a, dtype=np.float64), requires_grad=True) for a in arrays]
    out = f(*xs)
    # Random weights turn any output into one scalar, and hide no element.
    w = np.random.default_rng(0).normal(size=out.shape)
    (out * w).sum().backward()

    worst = 0.0
    for x in xs:
        numeric = np.zeros_like(x.data)
        for i in np.ndindex(x.shape):
            old = x.data[i]
            x.data[i] = old + h
            up = (f(*xs).data * w).sum()
            x.data[i] = old - h
            down = (f(*xs).data * w).sum()
            x.data[i] = old  # always restore
            numeric[i] = (up - down) / (2 * h)
        analytic = np.zeros_like(x.data) if x.grad is None else x.grad
        scale = np.linalg.norm(analytic) + np.linalg.norm(numeric)
        if scale > 0:
            worst = max(worst, np.linalg.norm(analytic - numeric) / scale)
    return float(worst)
# [/snip]
