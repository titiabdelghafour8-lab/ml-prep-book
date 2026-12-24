"""One network for all places, or one network for each place? For Section 16.1.

    python code/ch16/apart.py shared 0          the loss at each place, mean of three starts. Two minutes on the GPU
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

sys.path.append(str(Path(__file__).resolve().parents[1] / "ch12"))
from places import split_names  # noqa: E402
from sequences import LETTERS, as_rows, train  # noqa: E402


class Window(nn.Module):
    """The network of Chapter 12: one hidden layer over the last 8 characters, at every place of a name.

    shared=True: the same weights at all places. shared=False: each place has its own hidden layer and its own scores.
    """

    def __init__(self, shared: bool, hidden: int = 300, width: int = 16, context: int = 8, places: int = 19, drop: float = 0.1) -> None:
        super().__init__()
        self.context, self.drop = context, drop
        copies = 1 if shared else places
        self.look = nn.Embedding(LETTERS, width)
        self.w1 = nn.Parameter(torch.randn(copies, context * width, hidden) / (context * width) ** 0.5)
        self.b1 = nn.Parameter(torch.zeros(copies, 1, hidden))
        self.w2 = nn.Parameter(0.1 * torch.randn(copies, hidden, LETTERS) / hidden**0.5)
        self.b2 = nn.Parameter(torch.zeros(copies, 1, LETTERS))

    def forward(self, x: Tensor) -> Tensor:
        """(names, places) -> scores (names, places, letters)"""
        h = F.pad(self.look(x), (0, 0, self.context - 1, 0))
        h = h.unfold(1, self.context, 1).flatten(2).transpose(0, 1)      # (places, names, context * width)
        h = F.dropout(torch.tanh(h @ self.w1 + self.b1), self.drop, self.training)
        return (h @ self.w2 + self.b2).transpose(0, 1)


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    names, choose, _ = split_names()
    x, y, a, b = (t.to(device) for t in (*as_rows(names), *as_rows(choose)))
    losses = []
    for seed in range(3):
        torch.manual_seed(seed)
        model = train(Window(sys.argv[1] == "shared", drop=float(sys.argv[2])).to(device), x, y, steps=6000, seed=seed)
        with torch.no_grad():
            losses.append(F.cross_entropy(model(a).flatten(0, 1), b.flatten(), ignore_index=-1, reduction="none").view_as(b))
    print("place  examples in the training  loss on the names for choices, three starts and mean,", *sys.argv[1:])
    for t in range(b.shape[1]):
        here = b[:, t] >= 0
        each = [loss[here, t].mean().item() for loss in losses]
        print(f"{t + 1:5} {(y[:, t] >= 0).sum():10} ", *(f"{value:7.3f}" for value in each), f"{sum(each) / 3:9.3f}")
