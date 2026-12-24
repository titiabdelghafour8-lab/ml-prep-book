"""Exercise 13.2 (core): write three modules yourself. No `nn.Linear`, no `nn.Embedding`, nothing from `torch.nn.functional`."""
import torch
from torch import Tensor, nn


class Lookup(nn.Module):
    """One row of numbers per character. Parameter `table`, shape (letters, width), normal random numbers."""

    def __init__(self, letters: int, width: int) -> None:
        super().__init__()
        self.table = nn.Parameter(torch.randn(letters, width))

    def forward(self, x: Tensor) -> Tensor:
        return self.table[x]


class Affine(nn.Module):
    """x @ weight.T + bias. The weights start as normal random numbers divided by sqrt(inputs)."""

    def __init__(self, inputs: int, outputs: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(outputs, inputs) / inputs**0.5)  # scale first, then wrap
        self.bias = nn.Parameter(torch.zeros(outputs))

    def forward(self, x: Tensor) -> Tensor:
        return x @ self.weight.T + self.bias


class TiedModel(nn.Module):
    def __init__(self, letters: int, context: int, width: int) -> None:
        super().__init__()
        self.look = Lookup(letters, width)
        self.first = Affine(context * width, width)
        self.bias = nn.Parameter(torch.zeros(letters))

    def forward(self, x: Tensor) -> Tensor:
        h = torch.tanh(self.first(self.look(x).flatten(1)))
        return h @ self.look.table.T + self.bias  # the same table, not a copy of it
