"""Exercise 15.4 (core): does the model look at the future?"""
import torch
from torch import Tensor, nn


def looks_ahead(model: nn.Module, x: Tensor, allowed: int = 0) -> list[tuple[int, int]]:
    """All pairs (t, s) with s > t + allowed where the output at place t depends on the input at place s, sorted.

    The model takes numbers of shape (N, T, features) and returns (N, T, outputs). `allowed` places ahead are fine.
    Find it with gradients: T backward passes, not T * T passes forward. No .grad changes.
    The first layer may change its input in place, as nn.ReLU(inplace=True) does.
    """
    raise NotImplementedError
