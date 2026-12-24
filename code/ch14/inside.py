"""Look inside a network: how large are the values, and how large are the gradients?"""
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn


# [snip:inside]
class Inside(NamedTuple):
    signal: list[float]    # typical size of what each block hands on
    flat: list[float]      # share of tanh outputs beyond 0.97 (slope below 0.06)
    gradient: list[float]  # typical size of the gradient of the weights


def size(t: Tensor) -> float:
    return t.square().mean().sqrt().item()


def look_inside(model: nn.Module, x: Tensor, y: Tensor) -> Inside:
    """One pass forward and back. The training goes on as if nobody had looked."""
    signal, flat = [], []
    hooks = [b.register_forward_hook(lambda m, i, out: signal.append(size(out)))
             for b in model.blocks]
    hooks += [b.tanh.register_forward_hook(
        lambda m, i, out: flat.append((out.abs() > 0.97).float().mean().item()))
        for b in model.blocks]
    kept = [b.clone() for b in model.buffers()]    # running averages would move
    try:
        with torch.random.fork_rng():              # dropout would use up numbers
            loss = F.cross_entropy(model(x), y)
        gradients = torch.autograd.grad(loss, [b.layer.weight for b in model.blocks])
    finally:
        for hook in hooks:
            hook.remove()
        for b, old in zip(model.buffers(), kept):
            b.copy_(old)
    return Inside(signal, flat, [size(g) for g in gradients])
# [/snip]
