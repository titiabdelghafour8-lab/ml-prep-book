"""Exercise 14.3 (core): batch and layer normalization, with everything that happens in use."""
import torch
from torch import Tensor, nn

EPS = 1e-5


class LayerNorm(nn.Module):
    """Normalize each EXAMPLE over its last axis, then multiply by `scale` and add `shift` (both (features,), start 1 and 0).

    (x - mean) / sqrt(variance + EPS), with the variance divided by the number of features. x can have any number of axes.
    """

    def __init__(self, features: int) -> None:
        super().__init__()
        raise NotImplementedError

    def forward(self, x: Tensor) -> Tensor:
        raise NotImplementedError


class BatchNorm(nn.Module):
    """Normalize each FEATURE of x (N, features) over the batch, then multiply by `scale` and add `shift`.

    In training: use mean and variance (divided by N) of this batch. Also move two running averages, `mean` and `var`:
        new = 0.9 * old + 0.1 * value of this batch,   where the variance for `var` is divided by N - 1.
    They start at 0 and 1. They are saved with the model and move to the GPU with it, but the optimizer never sees them.
    In use (after .eval()): normalize with the running averages, and change nothing.
    One single example in training: ValueError.
    """

    def __init__(self, features: int) -> None:
        super().__init__()
        raise NotImplementedError

    def forward(self, x: Tensor) -> Tensor:
        raise NotImplementedError
