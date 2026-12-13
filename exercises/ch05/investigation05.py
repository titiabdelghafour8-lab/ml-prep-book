"""Investigation 5: the strange training run.   Run: python tools/investigate.py 5

The loss falls nicely, but something keeps knocking it back up. Find the cause. Prove it. Then fix it.
"""
import numpy as np
from optimizers import SGD


def load() -> tuple[np.ndarray, np.ndarray]:
    """Return inputs (N, D) and targets (N,). Treat as a black box at first."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(1600, 10))
    y = x @ rng.normal(size=10) + 0.1 * rng.normal(size=1600)
    rows = rng.choice(np.arange(704, 736), size=6, replace=False)
    x[rows] *= 8.0
    y[rows] *= -1.0
    return x, y


def train(x: np.ndarray, y: np.ndarray, lr: float = 0.02, momentum: float = 0.9,
          epochs: int = 6, batch: int = 32) -> list[float]:
    """Linear regression. Return the loss of each batch, measured before its update."""
    w, losses = np.zeros(x.shape[1]), []
    opt = SGD([w], momentum)
    for _ in range(epochs):
        for start in range(0, len(x), batch):
            xb, yb = x[start : start + batch], y[start : start + batch]
            error = xb @ w - yb
            losses.append(float((error**2).mean()))
            opt.step([2 * xb.T @ error / len(xb)], lr)
    return losses


if __name__ == "__main__":
    losses = np.array(train(*load()))
    print("step   loss (largest of each 10 steps)")
    for start in range(0, len(losses), 10):
        top = losses[start : start + 10].max()
        print(f"{start:4} {top:9.3f} " + "#" * int(min(60, 8 * np.log10(1 + 100 * top))))
