"""Stream challenge 13: write your own small `torch.nn`, from an empty file. 45 minutes. No AI. The book stays closed.

Allowed: torch tensors and their gradients. Not allowed: torch.nn and torch.optim.
"""
import torch
from torch import Tensor


class Module:
    """Base class. A subclass sets its parts as attributes and writes `forward`. There is no super().__init__() to call.

    A part is a tensor with requires_grad=True, another Module, or a list or tuple of Modules.
    """

    training = True

    def __call__(self, *inputs: Tensor) -> Tensor:
        raise NotImplementedError

    def named(self) -> dict[str, Tensor]:
        """Every trainable tensor once, in the order of the attributes. Names as in PyTorch: "first.weight", "parts.0.bias".

        A tensor that is used in two places appears once, under its first name.
        """
        raise NotImplementedError

    def train(self, mode: bool = True) -> "Module":
        """Set `training` here and in every Module inside, at any depth. Return self."""
        raise NotImplementedError


class Linear(Module):
    """x @ weight.T + bias, with weight (outputs, inputs) ~ N(0, 1/inputs) and bias zeros."""

    def __init__(self, inputs: int, outputs: int) -> None:
        raise NotImplementedError


class Dropout(Module):
    """While training: each number becomes 0 with chance `rate`, the others are divided by (1 - rate). Else: nothing."""

    def __init__(self, rate: float) -> None:
        raise NotImplementedError


class Momentum:
    """For every tensor: v = momentum * v + grad, then tensor -= rate * v. Skip tensors whose grad is None."""

    def __init__(self, tensors: list[Tensor], rate: float, momentum: float = 0.9) -> None:
        raise NotImplementedError

    def zero_grad(self) -> None:
        raise NotImplementedError

    def step(self) -> None:
        raise NotImplementedError
