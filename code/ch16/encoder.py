"""A small network that turns a spelling into a direction, trained with pairs."""
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from places import NUMBER
from sequences import LETTERS
from spellings import LONGEST

END = LETTERS       # fills the rows after the end, 0 is the border in front of and behind the word


def codes(spellings: list[str]) -> Tensor:
    """Border, letters, border, then END."""
    x = torch.full((len(spellings), LONGEST + 2), END)
    for i, s in enumerate(spellings):
        x[i, :len(s) + 2] = torch.tensor([0, *(NUMBER[c] for c in s), 0])
    return x


# [snip:encoder]
class Encoder(nn.Module):
    """Three convolutions over the letters, one mean and one maximum over the places."""

    def __init__(self, width: int = 256, size: int = 128, drop: float = 0.1) -> None:
        super().__init__()
        self.look = nn.Embedding(LETTERS + 1, width)
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in range(3))
        self.convs = nn.ModuleList(nn.Conv1d(width, width, 3, padding=1)
                                   for _ in range(3))
        self.out = nn.Linear(2 * width, size)
        self.drop = drop

    def forward(self, x: Tensor) -> Tensor:
        """(N, places) -> (N, size), each row of length 1"""
        real = (x != END)[:, :, None]
        h = self.look(x) * real
        for norm, conv in zip(self.norms, self.convs):
            new = torch.relu(conv((norm(h) * real).transpose(1, 2)).transpose(1, 2))
            h = h + F.dropout(new, self.drop, self.training) * real
        mean = h.sum(dim=1) / real.sum(dim=1)
        top = h.masked_fill(~real, -torch.inf).amax(dim=1)
        return F.normalize(self.out(torch.cat([mean, top], dim=1)), dim=1)
# [/snip]


# [snip:contrast]
def contrast(u: Tensor, v: Tensor, temperature: float, same: Tensor) -> Tensor:
    """u[i] and v[i] belong together. same[i, j]: j is not wrong for i, leave it out."""
    scores = (u @ v.T / temperature).masked_fill(same, -torch.inf)
    right = torch.arange(len(u), device=u.device)
    return (F.cross_entropy(scores, right) + F.cross_entropy(scores.T, right)) / 2
# [/snip]


class Pairs:
    """Draws places, and two different spellings of each. All spellings are rows of `x`."""

    def __init__(self, places: list[list[str]], device: str, seed: int) -> None:
        spellings = sorted({s for place in places for s in place})
        number = {s: i for i, s in enumerate(spellings)}
        self.x = codes(spellings).to(device)
        self.count = torch.tensor([len(place) for place in places], device=device)
        self.rows = torch.full((len(places), max(map(len, places))), -1, device=device)
        for i, place in enumerate(places):
            self.rows[i, :len(place)] = torch.tensor([number[s] for s in place])
        self.draw = torch.Generator(device=device).manual_seed(seed)

    def batch(self, size: int) -> tuple[Tensor, Tensor, Tensor]:
        """Two spellings a and b of `size` places, and same[i, j]: j is no wrong answer for i."""
        place = torch.randint(len(self.rows), (size,), generator=self.draw, device=self.x.device)
        chance = torch.rand(2, size, generator=self.draw, device=self.x.device)
        first = (chance[0] * self.count[place]).long()
        second = (chance[1] * (self.count[place] - 1)).long()
        second += second >= first
        a, b = self.rows[place, first], self.rows[place, second]
        same = place[:, None] == place
        for u, v in ((a, a), (b, b), (a, b), (b, a)):
            same |= u[:, None] == v
        return self.x[a], self.x[b], same.fill_diagonal_(False)


def train_encoder(places: list[list[str]], steps: int = 2000, batch: int = 256, temperature: float = 0.07, rate: float = 2e-3,
                  seed: int = 0, device: str = "cpu", push: bool = True, model: Encoder | None = None, block: int | None = None) -> Encoder:
    """push=False: only pull the pairs together. block: the wrong answers come only from the own block of so many places."""
    torch.manual_seed(seed)
    pairs = Pairs(places, device, seed)
    model = (model or Encoder()).to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=0.01)
    plan = torch.optim.lr_scheduler.OneCycleLR(optimizer, rate, steps)
    number = torch.arange(batch, device=device) // (block or batch)
    for _ in range(steps):
        a, b, same = pairs.batch(batch)
        same |= number[:, None] != number
        u, v = model(a), model(b)
        loss = contrast(u, v, temperature, same) if push else (1 - (u * v).sum(dim=1)).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        plan.step()
    model.last_loss = loss.item()
    return model.eval()


@torch.no_grad()
def vectors(model: nn.Module, spellings: list[str]) -> np.ndarray:
    device = next(model.parameters()).device
    return model(codes(spellings).to(device)).cpu().numpy()
