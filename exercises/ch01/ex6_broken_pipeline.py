"""Exercise 1.6 (core): repair this function. It runs without errors and has three bugs.

It was tested by eye on 64 images of 8 x 8 pixels, and the output "looked fine".
"""
import numpy as np


def prepare(images: np.ndarray, labels: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """images: (N, H, W) uint8, labels: (N,). Return shuffled (x, y).

    Each row of x is one image: flattened, shifted so that pixel value 128 becomes 0,
    then divided by its own Euclidean norm. Row i of x must still match label i of y.
    """
    x = images.reshape(len(images), -1) - 128
    x = x / np.linalg.norm(x, axis=1)
    rng = np.random.default_rng(seed)
    return rng.permutation(x), rng.permutation(labels)
