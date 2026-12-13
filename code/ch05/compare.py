"""Compare optimizers on the spiral network of Chapter 4."""
from collections.abc import Callable, Sequence

import numpy as np
from optimizers import SGD, AdamW, warmup_cosine
from tensor import Tensor, cross_entropy
from train_spiral import MLP, make_spirals

X, Y = make_spirals(100, seed=0)
OPTIMIZERS = {
    "SGD": lambda p: SGD(p),
    "SGD + momentum": lambda p: SGD(p, momentum=0.9),
    "AdamW": lambda p: AdamW(p),
}


# [snip:run]
def final_loss(make_optimizer: Callable, lr: float, schedule: bool = False,
               steps: int = 400, batch: int = 32, seed: int = 0) -> float:
    """Train from scratch on mini-batches. Return the loss on the whole training set."""
    model = MLP([2, 32, 32, 3], seed=seed)
    optimizer = make_optimizer([p.data for p in model.parameters()])
    rng = np.random.default_rng(seed)
    for step in range(steps):
        rows = rng.integers(0, len(X), size=batch)
        for p in model.parameters():
            p.grad = None
        cross_entropy(model(Tensor(X[rows])), Y[rows]).backward()
        rate = warmup_cosine(step, lr, warmup=40, total=steps) if schedule else lr
        optimizer.step([p.grad for p in model.parameters()], rate)
    return float(cross_entropy(model(Tensor(X)), Y).data)
# [/snip]


def sweep(name: str, rates: Sequence[float], schedule: bool = False, seeds: int = 3) -> list[float]:
    make = OPTIMIZERS[name]
    return [np.mean([final_loss(make, lr, schedule, seed=s) for s in range(seeds)]) for lr in rates]
