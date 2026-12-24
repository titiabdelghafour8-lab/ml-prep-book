"""Exercise 16.3 (core): the way back through time, by hand. NumPy only."""
import numpy as np

Arrays = dict[str, np.ndarray]


def forward(x: np.ndarray, p: Arrays) -> np.ndarray:
    """h[t] = tanh(x[t] @ U + h[t-1] @ W + b), and h before the first place is 0.

    x: (N, T, inputs), U: (inputs, width), W: (width, width), b: (width,). Returns all states, (N, T, width), with 64 bits.
    """
    n, places, _ = x.shape
    h = np.zeros((n, places + 1, len(p["b"])))
    for t in range(places):
        h[:, t + 1] = np.tanh(x[:, t] @ p["U"] + h[:, t] @ p["W"] + p["b"])
    return h[:, 1:]


def backward(x: np.ndarray, h: np.ndarray, dh: np.ndarray, p: Arrays) -> tuple[Arrays, np.ndarray]:
    """dh: (N, T, width), what the loss sends DIRECTLY to each state (0 where the loss does not use it).

    Return the gradients of U, W and b, by name, and the gradient of x. The same weights work at every place, so their parts add up.
    """
    grads = {name: np.zeros_like(value) for name, value in p.items()}
    dx = np.zeros_like(x)
    later = np.zeros_like(h[:, 0])
    for t in reversed(range(x.shape[1])):
        ds = (dh[:, t] + later) * (1 - h[:, t] ** 2)
        grads["U"] += x[:, t].T @ ds
        if t > 0:
            grads["W"] += h[:, t - 1].T @ ds
        grads["b"] += ds.sum(axis=0)
        dx[:, t] = ds @ p["U"].T
        later = ds @ p["W"].T
    return grads, dx
