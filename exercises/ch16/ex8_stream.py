"""Exercise 16.8 (optional, hard): one character at a time, without computing the past again."""
import torch
from torch import Tensor

from sequences import Tree


class Stream:
    """Gives the same scores as tree(x), place by place. The work for one place does not grow with the place."""

    def __init__(self, tree: Tree, rows: int) -> None:
        """`rows` names are written at the same time. The tree is in eval mode."""
        raise NotImplementedError

    @torch.no_grad()
    def next(self, letters: Tensor) -> Tensor:
        """letters: (rows,), the characters at the next place. Returns scores (rows, letters of the alphabet)."""
        raise NotImplementedError
