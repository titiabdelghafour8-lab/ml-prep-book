"""Train an MLP on three spirals with our own engine."""
from __future__ import annotations

import numpy as np

from tensor import Tensor, cross_entropy


def make_spirals(per_class: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Three interleaved spiral arms in the plane, with angular noise."""
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for c in range(3):
        r = np.linspace(0.05, 1.0, per_class)
        angle = 2 * np.pi * c / 3 + 4.0 * r + rng.normal(scale=0.15, size=per_class)
        xs.append(np.stack([r * np.sin(angle), r * np.cos(angle)], axis=1))
        ys.append(np.full(per_class, c))
    return np.concatenate(xs), np.concatenate(ys)


# [snip:mlp]
class MLP:
    def __init__(self, sizes: list[int], seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.layers = []
        for n_in, n_out in zip(sizes[:-1], sizes[1:]):
            w = rng.normal(scale=np.sqrt(2.0 / n_in), size=(n_in, n_out))
            self.layers.append((Tensor(w, True), Tensor(np.zeros(n_out), True)))

    def parameters(self) -> list[Tensor]:
        return [p for layer in self.layers for p in layer]

    def __call__(self, x: Tensor) -> Tensor:
        *hidden, (w_out, b_out) = self.layers
        for w, b in hidden:
            x = (x @ w + b).relu()
        return x @ w_out + b_out


def train(
    model: MLP, x: np.ndarray, y: np.ndarray, steps: int = 1000, lr: float = 0.5
) -> list[float]:
    losses = []
    for _ in range(steps):
        for p in model.parameters():
            p.grad = None  # gradients accumulate, so reset them
        loss = cross_entropy(model(Tensor(x)), y)
        loss.backward()
        for p in model.parameters():
            p.data -= lr * p.grad
        losses.append(float(loss.data))
    return losses
# [/snip]


def accuracy(model: MLP, x: np.ndarray, y: np.ndarray) -> float:
    return float((model(Tensor(x)).data.argmax(axis=1) == y).mean())
