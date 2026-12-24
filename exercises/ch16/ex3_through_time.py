"""Exercise 16.3 (core): the way back through time, by hand. NumPy only."""
import numpy as np

Arrays = dict[str, np.ndarray]


def forward(x: np.ndarray, p: Arrays) -> np.ndarray:
    """h[t] = tanh(x[t] @ U + h[t-1] @ W + b), and h before the first place is 0.

    x: (N, T, inputs), U: (inputs, width), W: (width, width), b: (width,). Returns all states, (N, T, width), with 64 bits.
    """
    raise NotImplementedError


def backward(x: np.ndarray, h: np.ndarray, dh: np.ndarray, p: Arrays) -> tuple[Arrays, np.ndarray]:
    """dh: (N, T, width), what the loss sends DIRECTLY to each state (0 where the loss does not use it).

    Return the gradients of U, W and b, by name, and the gradient of x. The same weights work at every place, so their parts add up.
    """
    raise NotImplementedError
