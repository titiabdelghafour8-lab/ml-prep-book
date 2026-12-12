"""Exercise 4.7 (optional, hard): backprop through layer normalization."""
import numpy as np


def layernorm_forward(x, gamma, beta, eps=1e-5):
    """Normalize each row of x (N, D), then scale by gamma (D,) and shift by beta (D,).

    Use the population variance (divide by D). Return (output, cache).
    """
    raise NotImplementedError


def layernorm_backward(g, cache):
    """Return (dL/dx, dL/dgamma, dL/dbeta) given g = dL/doutput of shape (N, D)."""
    raise NotImplementedError
