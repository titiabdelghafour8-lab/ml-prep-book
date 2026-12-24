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
    raise NotImplementedError
