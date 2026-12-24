"""Stream challenge 16: the same signal, somewhere else. 40 minutes, no AI. The book is allowed.

Each row has 64 places with 3 numbers. Somewhere in the noise is one of 4 signals, 7 places long. The training rows have it only in the
FIRST half. The test rows have it only in the SECOND half. Say which signal it is.

Not allowed: nn.Conv*, nn.RNN and its relatives, nn.Transformer*, F.conv*, and moving or cutting the training rows.
At most 20,000 weights, and 60 seconds on the CPU.
"""
import torch
import torch.nn.functional as F
from torch import Tensor, nn


class Finder(nn.Module):
    """The same small network at every place, then the largest answer over all places."""

    def __init__(self, channels: int, classes: int, kernel: int = 7, width: int = 64) -> None:
        super().__init__()
        self.kernel = kernel
        self.first = nn.Linear(kernel * channels, width)
        self.last = nn.Linear(width, classes)

    def forward(self, x: Tensor) -> Tensor:
        windows = x.unfold(1, self.kernel, 1).flatten(2)
        return self.last(torch.relu(self.first(windows)).amax(dim=1))


def train(x: Tensor, y: Tensor, seed: int = 0) -> nn.Module:
    """x: (N, 64, 3), y: (N,) with values 0 to 3. Returns a model that gives scores (N, 4)."""
    torch.manual_seed(seed)
    model = Finder(x.shape[2], 4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.05)
    for _ in range(600):
        rows = torch.randint(len(y), (128,))
        loss = F.cross_entropy(model(x[rows]), y[rows])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval()
