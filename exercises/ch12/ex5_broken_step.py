"""Exercise 12.5 (core): repair a training step. It runs, the loss falls, and three things are wrong.

Each error alone makes the model worse, and none raises an exception. Find them with a check, not by reading alone.
Change only what is wrong: names, shapes and the plain update p - rate * gradient stay as they are.
"""
import numpy as np


def step(p: dict[str, np.ndarray], x: np.ndarray, y: np.ndarray, rate: float) -> float:
    """One step of gradient descent on the mean loss of this batch. Changes the arrays in p, returns the loss before the step.

    p holds E, W, b, V and c, as in Section 12.5. x is (N, context), y is (N,).
    """
    n = len(y)
    e = p["E"][x]
    f = e.reshape(n, -1)
    a = f @ p["W"] + p["b"]
    h = np.tanh(a)
    z = h @ p["V"] + p["c"]
    z = z - z.max(axis=1, keepdims=True)
    log_p = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    loss = -log_p[np.arange(n), y].mean()

    dz = np.exp(log_p)
    dz[np.arange(n), y] -= 1.0
    dz /= n
    p["V"] -= rate * h.T @ dz
    p["c"] -= rate * dz.sum(axis=0)
    da = (dz @ p["V"].T) * (1.0 - a**2)
    dW = f.T @ da
    de = (da @ p["W"].T).reshape(e.shape)
    p["W"] -= rate * dW
    p["b"] -= rate * da.sum(axis=0)
    p["E"][x] -= rate * de
    return float(loss)
