"""Exercise 13.6 (core): names of different lengths in one batch."""
import torch
from torch import Tensor

IGNORE = -100


def pad(names: list[Tensor]) -> tuple[Tensor, Tensor]:
    """Inputs and targets for a model that predicts the next character at EVERY place of a name.

    Each name is a 1-D tensor of character numbers from 1 on, without the end mark 0. For the name (5, 3, 9):
        input    0 5 3 9      target    5 3 9 0
    Both results are int64 tensors of shape (len(names), T), with the smallest T that is possible.
    Fill the rest of a shorter name with 0 in the input, and with IGNORE in the target.
    A name can be empty: its only target is the end mark. The names themselves must not change.
    """
    raise NotImplementedError
