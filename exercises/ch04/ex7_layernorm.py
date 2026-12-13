"""Exercise 4.7 (optional, hard): backprop through layer normalization."""
import numpy as np


def layernorm_forward(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray,
                      eps: float = 1e-5) -> tuple[np.ndarray, tuple]:
    """Normalize each row of x (N, D), then scale by gamma (D,) and shift by beta (D,).

    Use the population variance (divide by D). Return (output, cache).
    """
    raise NotImplementedError


def layernorm_backward(g: np.ndarray, cache: tuple) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (dL/dx, dL/dgamma, dL/dbeta) given g = dL/doutput of shape (N, D)."""
    raise NotImplementedError
