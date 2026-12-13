"""Exercise 2.2 (core): remove directions from a set of embeddings.

Interpretability papers do this to ask "does the model still work without this concept?"
"""
import numpy as np


def remove_directions(x: np.ndarray, directions: np.ndarray) -> np.ndarray:
    """x: (N, D), directions: (K, D). Return x without its component in the span of directions.

    The directions may have any length, may not be orthogonal, and may be linearly dependent.
    """
    raise NotImplementedError
