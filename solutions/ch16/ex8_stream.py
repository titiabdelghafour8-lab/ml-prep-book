"""Exercise 16.8 (optional, hard): one character at a time, without computing the past again."""
from collections import deque

import torch
from torch import Tensor

from sequences import Tree


class Stream:
    """Gives the same scores as tree(x), place by place. The work for one place does not grow with the place."""

    def __init__(self, tree: Tree, rows: int) -> None:
        """`rows` names are written at the same time. The tree is in eval mode."""
        self.tree = tree
        width = tree.look.embedding_dim
        zero = tree.last.weight.new_zeros(rows, width)
        self.past = [deque([zero] * ((c.kernel - 1) * c.gap), maxlen=(c.kernel - 1) * c.gap) for c in tree.convs]

    @torch.no_grad()
    def next(self, letters: Tensor) -> Tensor:
        """letters: (rows,), the characters at the next place. Returns scores (rows, letters of the alphabet)."""
        h = self.tree.look(letters)
        for norm, conv, past in zip(self.tree.norms, self.tree.convs, self.past):
            now = norm(h)
            parts = [past[i * conv.gap] for i in range(conv.kernel - 1)] + [now]
            if past.maxlen:
                past.append(now)
            h = h + torch.relu(conv.layer(torch.cat(parts, dim=1)))
        return self.tree.last(h)
