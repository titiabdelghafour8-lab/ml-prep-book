"""Solution: keep the input of every layer. On the way back, each layer needs its input, its weights and the gradient after it."""
import numpy as np


def start(letters: int, context: int, width: int, hidden: list[int], seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    arrays, sizes = [rng.normal(size=(letters, width))], [context * width, *hidden, letters]
    for i, (into, out) in enumerate(zip(sizes, sizes[1:])):
        scale = 0.01 if i == len(sizes) - 2 else 1 / np.sqrt(into)
        arrays += [rng.normal(size=(into, out)) * scale, np.zeros(out)]
    return arrays


def loss_and_gradients(arrays: list[np.ndarray], x: np.ndarray, y: np.ndarray) -> tuple[float, list[np.ndarray]]:
    n, layers = len(y), list(zip(arrays[1::2], arrays[2::2]))
    e = arrays[0][x]
    h, inputs = e.reshape(n, -1), []
    for i, (W, b) in enumerate(layers):
        inputs.append(h)
        h = h @ W + b
        if i < len(layers) - 1:
            h = np.tanh(h)
    z = h - h.max(axis=1, keepdims=True)
    log_p = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    d = np.exp(log_p)
    d[np.arange(n), y] -= 1.0
    d /= n
    back = []
    for i in range(len(layers) - 1, -1, -1):
        back += [d.sum(axis=0), inputs[i].T @ d]  # reversed below
        d = d @ layers[i][0].T
        if i > 0:
            d = d * (1.0 - inputs[i] ** 2)        # this input came out of a tanh
    dE = np.zeros_like(arrays[0])
    np.add.at(dE, x, d.reshape(e.shape))
    return float(-log_p[np.arange(n), y].mean()), [dE, *reversed(back)]
