"""Exercise 15.4 (core): does the model look at the future?"""
import torch
from torch import Tensor, nn


def looks_ahead(model: nn.Module, x: Tensor, allowed: int = 0) -> list[tuple[int, int]]:
    """All pairs (t, s) with s > t + allowed where the output at place t depends on the input at place s, sorted.

    The model takes numbers of shape (N, T, features) and returns (N, T, outputs). `allowed` places ahead are fine.
    Find it with gradients: T backward passes, not T * T passes forward. No .grad changes.
    The first layer may change its input in place, as nn.ReLU(inplace=True) does.
    """
    x = x.detach().clone().requires_grad_()
    out = model(x.clone())  # a leaf that needs a gradient may not be changed in place
    pairs = []
    for t in range(x.shape[1]):
        # A random weight for each output: a plain sum could cancel out.
        weights = torch.randn_like(out[:, t])
        gradient, = torch.autograd.grad((out[:, t] * weights).sum(), x, retain_graph=True, allow_unused=True)
        if gradient is None:
            continue
        seen = (gradient != 0).any(dim=2).any(dim=0)
        pairs += [(t, s) for s in range(t + allowed + 1, x.shape[1]) if seen[s]]
    return pairs
