"""Exercise 13.2 (core): write three modules yourself. No `nn.Linear`, no `nn.Embedding`, nothing from `torch.nn.functional`."""
import torch
from torch import Tensor, nn


class Lookup(nn.Module):
    """One row of numbers per character. Parameter `table`, shape (letters, width), normal random numbers."""

    def __init__(self, letters: int, width: int) -> None:
        super().__init__()
        raise NotImplementedError

    def forward(self, x: Tensor) -> Tensor:
        """x: whole numbers of any shape. Returns shape (*x.shape, width)."""
        raise NotImplementedError


class Affine(nn.Module):
    """x @ weight.T + bias. Parameters `weight`, shape (outputs, inputs), and `bias`, shape (outputs,).

    The weights start as normal random numbers divided by sqrt(inputs), the bias as zeros.
    """

    def __init__(self, inputs: int, outputs: int) -> None:
        super().__init__()
        raise NotImplementedError

    def forward(self, x: Tensor) -> Tensor:
        raise NotImplementedError


class TiedModel(nn.Module):
    """The name model with ONE table for both ends (Exercise 12.3).

    Look the characters up, put the vectors side by side, apply `first` (an Affine to `width` numbers) and tanh.
    The score of a character is the product of the result with ITS row in the table, plus its entry in `bias`.
    The parts are called `look`, `first` and `bias`, so that there are exactly four parameters:
    look.table, first.weight, first.bias, bias (zeros at the start).
    """

    def __init__(self, letters: int, context: int, width: int) -> None:
        super().__init__()
        raise NotImplementedError

    def forward(self, x: Tensor) -> Tensor:
        """x: (N, context). Returns the scores, (N, letters)."""
        raise NotImplementedError
