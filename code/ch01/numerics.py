"""Numerically safe building blocks."""
from __future__ import annotations

import numpy as np


# [snip:softmax]
def log_softmax(z: np.ndarray, axis: int = -1) -> np.ndarray:
    z = z - z.max(axis=axis, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=axis, keepdims=True))
# [/snip]
