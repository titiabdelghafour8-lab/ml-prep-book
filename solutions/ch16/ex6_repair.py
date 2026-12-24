"""Exercise 16.6 (core): repair a search by meaning. It trains, and it reports numbers. Five things are wrong.

Keep the names, the arguments and the layers. Change only what is wrong.
"""
import torch
import torch.nn.functional as F
from torch import Tensor, nn


class Matcher(nn.Module):
    """Rows of numbers (at least one each, 0 fills the end) become vectors of length 1. Rows with the same meaning should be close."""

    def __init__(self, letters: int, width: int = 32) -> None:
        super().__init__()
        self.look = nn.Embedding(letters, width)
        self.conv = nn.Conv1d(width, width, 3, padding=1)
        self.out = nn.Linear(width, width)

    def forward(self, x: Tensor) -> Tensor:
        """(N, places) -> (N, width). More zeros at the end of a batch must not change the result."""
        real = (x != 0)[:, :, None]
        h = self.look(x) * real
        h = torch.relu(self.conv(h.transpose(1, 2)).transpose(1, 2)) * real
        mean = h.sum(dim=1) / real.sum(dim=1).clamp_min(1)
        return F.normalize(self.out(mean), dim=1)


def loss(model: nn.Module, a: Tensor, b: Tensor, temperature: float = 0.1) -> Tensor:
    """a[i] and b[i] belong together, all other pairs do not. Mean of both directions: find b from a, and a from b."""
    scores = model(a) @ model(b).T / temperature
    right = torch.arange(len(a), device=a.device)
    return (F.cross_entropy(scores, right) + F.cross_entropy(scores.T, right)) / 2


@torch.no_grad()
def found(model: nn.Module, x: Tensor, group: Tensor, k: int = 1) -> float:
    """Search with each row among all OTHER rows. Share of the rows with a partner for which one of the k best has the same group."""
    vectors = model(x)
    scores = vectors @ vectors.T
    scores.fill_diagonal_(-torch.inf)
    best = scores.topk(min(k, len(x) - 1), dim=1).indices
    hit = (group[best] == group[:, None]).any(dim=1)
    partner = (group[:, None] == group[None]).sum(dim=1) > 1
    return hit[partner].float().mean().item()
