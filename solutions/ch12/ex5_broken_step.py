"""Solution 12.5. Three errors:

1. V was changed before the gradient went back through it. All gradients belong to the weights of the forward pass, so compute
   them all first, then change the weights.
2. The slope of tanh is 1 - h**2, from the output. With 1 - a**2, from the input, large inputs even change the sign.
3. `E[x] -= ...` writes one row per place and keeps the last one. A character that occurs often got one of its many gradients.
"""
import numpy as np


def step(p: dict[str, np.ndarray], x: np.ndarray, y: np.ndarray, rate: float) -> float:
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
    da = (dz @ p["V"].T) * (1.0 - h**2)
    dW = f.T @ da
    de = (da @ p["W"].T).reshape(e.shape)
    p["V"] -= rate * h.T @ dz
    p["c"] -= rate * dz.sum(axis=0)
    p["W"] -= rate * dW
    p["b"] -= rate * da.sum(axis=0)
    np.subtract.at(p["E"], x, rate * de)
    return float(loss)
