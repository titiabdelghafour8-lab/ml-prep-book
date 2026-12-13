"""1. uint8 - 128 stays uint8, so dark pixels wrap around: convert first.
2. Without keepdims, (N, D) / (N,) divides columns, and it only runs because N == D here.
3. Two calls to permutation give two different orders: draw one and use it twice.
"""
import numpy as np


def prepare(images: np.ndarray, labels: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    x = images.reshape(len(images), -1).astype(np.float64) - 128
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    order = np.random.default_rng(seed).permutation(len(x))
    return x[order], labels[order]
