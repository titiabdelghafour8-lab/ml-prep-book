"""Two independent proofs that a backward pass is right, and an honest comparison of two models."""
from collections.abc import Callable

import numpy as np

from handmlp import Arrays, losses
from tensor import Tensor, cross_entropy


# [snip:differences]
def largest_error(p: Arrays, grads: Arrays, x: np.ndarray, y: np.ndarray,
                  loss: Callable = losses, entries: int = 40,
                  h: float = 1e-5) -> dict[str, float]:
    """Central differences at a few random entries of each array. Relative errors."""
    rng, worst = np.random.default_rng(0), {}
    for name, array in p.items():
        flat, errors = array.reshape(-1), []  # a view: changing it changes the model
        for i in rng.choice(flat.size, size=min(entries, flat.size), replace=False):
            old = flat[i]
            flat[i] = old + h
            up = loss(p, x, y).mean()
            flat[i] = old - h
            down = loss(p, x, y).mean()
            flat[i] = old
            slope, mine = (up - down) / (2 * h), grads[name].reshape(-1)[i]
            errors.append(abs(slope - mine) / max(abs(slope) + abs(mine), 1e-6))
        worst[name] = max(errors)
    return worst
# [/snip]


# [snip:engine]
def engine_gradients(p: Arrays, x: np.ndarray, y: np.ndarray) -> Arrays:
    """The same model in the engine of Chapter 4, with one-hot rows for the look-up."""
    letters, width = p["E"].shape
    one_hot = np.eye(letters)
    blocks = [Tensor(w, True) for w in np.split(p["W"], x.shape[1])]  # one per position
    E, b, V, c = (Tensor(p[name], True) for name in "EbVc")
    a = b
    for position, block in enumerate(blocks):
        a = Tensor(one_hot[x[:, position]]) @ E @ block + a
    cross_entropy(a.tanh() @ V + c, y).backward()
    return {"E": E.grad, "W": np.concatenate([w.grad for w in blocks]),
            "b": b.grad, "V": V.grad, "c": c.grad}
# [/snip]


# [snip:interval]
def gain_interval(old: np.ndarray, new: np.ndarray, owner: np.ndarray,
                  rounds: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean loss of `old` minus `new`, with a 95% interval that draws whole names."""
    size = np.bincount(owner).astype(float)
    gain = np.bincount(owner, weights=old - new)
    names = np.random.default_rng(seed).integers(len(size), size=(rounds, len(size)))
    ratio = gain[names].sum(axis=1) / size[names].sum(axis=1)
    return float(gain.sum() / size.sum()), *np.quantile(ratio, [0.025, 0.975]).tolist()
# [/snip]
