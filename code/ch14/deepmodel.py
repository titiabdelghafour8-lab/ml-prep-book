"""The language model with any number of layers, and the parts that make depth work."""
import torch
import torch.nn.functional as F
from torch import Tensor, nn

NORMS = {"none": lambda size: nn.Identity(), "batch": nn.BatchNorm1d, "layer": nn.LayerNorm}


# [snip:model]
class Block(nn.Module):
    """One layer. With a shortcut, it adds something to its input."""

    def __init__(self, inputs: int, hidden: int, norm: str, shortcut: bool,
                 drop: float) -> None:
        super().__init__()
        self.layer, self.norm = nn.Linear(inputs, hidden), NORMS[norm](hidden)
        self.tanh, self.shortcut, self.drop = nn.Tanh(), shortcut, drop

    def forward(self, h: Tensor) -> Tensor:
        a = self.layer(self.norm(h)) if self.shortcut else self.norm(self.layer(h))
        new = F.dropout(self.tanh(a), self.drop, self.training)
        return h + new if self.shortcut else new


class DeepModel(nn.Module):
    def __init__(self, depth: int, hidden: int = 300, gain: float = 1.0,
                 norm: str = "none", shortcut: bool = False, drop: float = 0.0,
                 context: int = 8, width: int = 16, letters: int = 28) -> None:
        super().__init__()
        self.look = nn.Embedding(letters, width)
        self.blocks = nn.ModuleList(  # the first block changes the size: no shortcut
            Block(hidden if i else context * width, hidden, norm,
                  shortcut and i > 0, drop)
            for i in range(depth))
        self.last = nn.Linear(hidden, letters)
        with torch.no_grad():
            for block in self.blocks:
                block.layer.weight.normal_(0, gain / block.layer.in_features**0.5)
                block.layer.bias.zero_()
            self.last.weight *= 0.1

    def forward(self, x: Tensor) -> Tensor:
        h = self.look(x).flatten(1)
        for block in self.blocks:
            h = block(h)
        return self.last(h)
# [/snip]
