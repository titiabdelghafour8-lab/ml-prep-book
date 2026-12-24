"""Exercise 14.4 (core): the fourth picture. How large is a step, compared with the weight?"""
import math
from collections.abc import Callable

import torch
from torch import nn


def step_sizes(model: nn.Module, step: Callable[[], object]) -> dict[str, float]:
    """Call step() exactly once. It changes the weights of the model in place.

    Return for every trainable parameter with two or more axes: name -> size(change) / size(weight before the step),
    where size is the root of the mean square. 0 if the weight did not change, also if it was all zeros.
    math.inf if it was all zeros and has changed. Parameters with requires_grad=False are left out.
    The weights can have 16 bits: then the sum of their squares does not fit into their own type.
    """
    before = {name: p.detach().to(torch.float64, copy=True) for name, p in model.named_parameters() if p.requires_grad and p.ndim >= 2}
    step()
    after = dict(model.named_parameters())
    out = {}
    for name, old in before.items():
        change, size = (after[name].detach().double() - old).norm().item(), old.norm().item()  # the number of entries cancels
        out[name] = change / size if size else (math.inf if change else 0.0)
    return out
