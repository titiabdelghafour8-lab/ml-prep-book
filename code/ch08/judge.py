"""A simulated judge: it reads an answer as 64 numbers, and gives the log-odds that a person would accept it."""
from __future__ import annotations

import numpy as np
from logit import fit_logistic


# [snip:judge]
def answers(rows: int, side: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Embeddings of `rows` answers, and whether a person accepts them."""
    good = rng.integers(0, 2, size=rows)
    return rng.normal(size=(rows, 64)) + (good - 0.5)[:, None] * side, good


def train_judge(seed: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Train on 300 graded answers. Return (log-odds, label) for new answers."""
    rng = np.random.default_rng(seed)
    side = rng.normal(size=64)
    side *= 2 / np.linalg.norm(side)  # the two classes are 2 units apart
    x, good = answers(300, side, rng)
    w, b = fit_logistic(x, good.astype(float), lam=1e-3)
    out = {}
    for name, rows in (("validation", 500), ("test", 5000)):
        new, label = answers(rows, side, rng)
        out[name] = new @ w + b, label
    return out
# [/snip]
