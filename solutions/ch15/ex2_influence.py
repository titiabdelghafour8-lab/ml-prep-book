"""Exercise 15.2 (core): which example has an influence on which?"""
import torch
from torch import Tensor, nn


@torch.no_grad()
def influence(model: nn.Module, x: Tensor, other: Tensor, tolerance: float = 1e-6) -> Tensor:
    """A table of True and False with N rows and N columns, for a batch x with N examples.

    Entry (i, j) is True if any score of example i changes by more than `tolerance` when row j of x is replaced by row j of `other`.
    The model stays in the mode it has. Dropout draws the same numbers each time, so it is never an influence.
    Afterwards nothing has changed: not the model with its running averages, not x, not the random numbers of the program (CPU).
    A model may change its input in place, as nn.ReLU(inplace=True) does.
    """
    buffers = [b.clone() for b in model.buffers()]
    state = torch.get_rng_state()

    def scores(batch: Tensor) -> Tensor:
        torch.set_rng_state(state)
        out = model(batch.clone()).flatten(1).clone()
        for b, old in zip(model.buffers(), buffers):
            b.copy_(old)
        return out

    plain = scores(x)
    table = torch.zeros(len(x), len(x), dtype=torch.bool)
    for j in range(len(x)):
        changed = x.clone()
        changed[j] = other[j]
        table[:, j] = ((scores(changed) - plain).abs() > tolerance).any(dim=1)
    torch.set_rng_state(state)
    return table
