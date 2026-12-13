"""Exercise 1.3 (core): batches for next-token prediction. No Python loops.

A language model reads tokens[i : i + length] and must predict tokens[i + 1 : i + length + 1].
"""
import numpy as np


def lm_batch(tokens: np.ndarray, starts: np.ndarray, length: int) -> tuple[np.ndarray, np.ndarray]:
    """tokens: (N,), starts: (B,). Return inputs and targets, each of shape (B, length).

    Raise ValueError if any window, including its last target, would run past the end.
    """
    raise NotImplementedError


def all_windows(tokens: np.ndarray, length: int) -> np.ndarray:
    """Return every window of `length` tokens, shape (N - length + 1, length), without copying."""
    raise NotImplementedError
