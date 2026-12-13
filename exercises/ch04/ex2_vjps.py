"""Exercise 4.2 (core): write three VJP rules by hand."""
import numpy as np


def vjp_div(g: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """y = a / b, same shapes. Return (dL/da, dL/db) given g = dL/dy."""
    raise NotImplementedError


def vjp_sigmoid(g: np.ndarray, s: np.ndarray) -> np.ndarray:
    """y = sigmoid(x). You receive the OUTPUT s = sigmoid(x), not x. Return dL/dx."""
    raise NotImplementedError


def vjp_max(g: np.ndarray, x: np.ndarray) -> np.ndarray:
    """y = x.max(axis=1) for x of shape (N, D). g has shape (N,). Return dL/dx.

    If several entries tie for the maximum, share the gradient equally between them.
    """
    raise NotImplementedError
