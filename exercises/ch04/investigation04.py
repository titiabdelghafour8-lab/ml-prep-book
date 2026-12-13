"""Investigation 4: where do the gradients go?   Run: python tools/investigate.py 4

The same deep network, with three sizes of starting weights. Only the first and last layers are shown.
"""
import numpy as np
from tensor import Tensor, cross_entropy


def gradient_norms(scale: float, depth: int = 20, width: int = 64, seed: int = 0,
                   activation: str = "tanh") -> list[float]:
    """Build a network whose weights have standard deviation scale / sqrt(width).

    Return the norm of the gradient of each weight matrix, from the first layer to the last.
    """
    rng = np.random.default_rng(seed)
    x, y = rng.normal(size=(128, width)), rng.integers(0, 10, size=128)
    sizes = [width] * depth + [10]
    weights = [Tensor(rng.normal(size=(a, b)) * scale / np.sqrt(a), True) for a, b in zip(sizes, sizes[1:])]
    h = Tensor(x)
    for w in weights[:-1]:
        h = getattr(h @ w, activation)()
    cross_entropy(h @ weights[-1], y).backward()
    return [float(np.linalg.norm(w.grad)) for w in weights]


if __name__ == "__main__":
    for scale in (0.5, 1.0, 3.0):
        g = gradient_norms(scale)
        print(f"scale {scale}: first layer {g[0]:.1e}, last layer {g[-1]:.1e}, ratio {g[0] / g[-1]:.1e}")
