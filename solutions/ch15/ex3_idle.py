"""Exercise 15.3 (core): which weights do not learn, and why?"""
import torch
from torch import Tensor, nn


def idle_weights(model: nn.Module, optimizer: torch.optim.Optimizer, loss: Tensor) -> dict[str, str]:
    """{name: reason} for every parameter that the next step would not train. The first reason that is true, in this order:

    "frozen"                requires_grad is False
    "not in the optimizer"
    "rate is 0"             the rate of its group
    "not used"              the loss does not depend on it
    "gradient is 0"         every entry
    `loss` is the loss of one batch, with its graph. The function changes no weight and no .grad.
    """
    rate = {id(p): group["lr"] for group in optimizer.param_groups for p in group["params"]}
    named = dict(model.named_parameters())
    learning = {name: p for name, p in named.items() if p.requires_grad}
    gradients = dict(zip(learning, torch.autograd.grad(loss, list(learning.values()), allow_unused=True, retain_graph=True) if learning else ()))
    out = {}
    for name, p in named.items():
        if not p.requires_grad:
            out[name] = "frozen"
        elif id(p) not in rate:
            out[name] = "not in the optimizer"
        elif rate[id(p)] == 0:
            out[name] = "rate is 0"
        elif gradients[name] is None:
            out[name] = "not used"
        elif not gradients[name].any():
            out[name] = "gradient is 0"
    return out
