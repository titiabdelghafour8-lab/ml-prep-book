"""Language models that read a whole name at once: a tree of convolutions and recurrent networks."""
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from places import NUMBER

LETTERS = len(NUMBER)


# [snip:data]
def as_rows(names: list[str], places: int = 19) -> tuple[Tensor, Tensor]:
    """One row per name. Input: the start, then the characters. Target: one step ahead.

    -1 marks places after the end. The loss ignores them.
    """
    x = torch.zeros(len(names), places, dtype=torch.long)
    y = torch.full((len(names), places), -1)
    for i, name in enumerate(names):
        numbers = torch.tensor([NUMBER[c] for c in name])
        x[i, 1:len(name) + 1] = numbers
        y[i, :len(name)] = numbers
        y[i, len(name)] = 0
    return x, y
# [/snip]


# [snip:causal]
class CausalConv(nn.Module):
    """Each output sees `kernel` inputs: its own place, and earlier ones `gap` apart."""

    def __init__(self, inputs: int, outputs: int,
                 kernel: int = 2, gap: int = 1) -> None:
        super().__init__()
        self.kernel, self.gap = kernel, gap
        self.layer = nn.Linear(kernel * inputs, outputs)

    def forward(self, h: Tensor) -> Tensor:
        """(names, places, inputs) -> (names, places, outputs)"""
        past = (self.kernel - 1) * self.gap
        h = F.pad(h, (0, 0, past, 0))               # zeros before the first place
        parts = [h[:, i * self.gap:h.shape[1] - past + i * self.gap]
                 for i in range(self.kernel)]
        return self.layer(torch.cat(parts, dim=2))
# [/snip]


# [snip:tree]
class Tree(nn.Module):
    """Causal convolutions with growing gaps, with shortcuts and layer normalization."""

    def __init__(self, gaps: tuple[int, ...] = (1, 2, 4, 8), width: int = 256,
                 kernel: int = 2, drop: float = 0.1) -> None:
        super().__init__()
        self.look = nn.Embedding(LETTERS, width)
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in gaps)
        self.convs = nn.ModuleList(CausalConv(width, width, kernel, g) for g in gaps)
        self.last = nn.Linear(width, LETTERS)
        self.drop = drop
        with torch.no_grad():
            self.last.weight *= 0.1

    def forward(self, x: Tensor) -> Tensor:
        """(names, places) -> scores (names, places, letters)"""
        h = self.look(x)
        for norm, conv in zip(self.norms, self.convs):
            h = h + F.dropout(torch.relu(conv(norm(h))), self.drop, self.training)
        return self.last(h)
# [/snip]


class Recurrent(nn.Module):
    """One state that is carried from place to place. kind: "tanh" or "gru"."""

    def __init__(self, kind: str = "gru", width: int = 512, layers: int = 1, drop: float = 0.1, look: int = 64) -> None:
        super().__init__()
        self.look = nn.Embedding(LETTERS, look)
        Net = nn.GRU if kind == "gru" else nn.RNN
        self.net = Net(look, width, layers, batch_first=True, dropout=drop if layers > 1 else 0.0)
        self.last = nn.Linear(width, LETTERS)
        self.drop = drop
        with torch.no_grad():
            self.last.weight *= 0.1

    def forward(self, x: Tensor) -> Tensor:
        h, _ = self.net(F.dropout(self.look(x), self.drop, self.training))
        return self.last(F.dropout(h, self.drop, self.training))


# [snip:loss]
def name_loss(model: nn.Module, x: Tensor, y: Tensor) -> Tensor:
    """Mean loss per character, over all real places."""
    return F.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=-1)
# [/snip]


def train(model: nn.Module, x: Tensor, y: Tensor, steps: int, rate: float = 2e-3, decay: float = 0.1, names: int = 96, seed: int = 0) -> nn.Module:
    """AdamW with a cosine. 96 names have about 1,024 characters, as in the earlier chapters."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=decay)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    draw = torch.Generator(device=x.device).manual_seed(seed)
    model.train()
    for _ in range(steps):
        rows = torch.randint(len(x), (names,), generator=draw, device=x.device)
        loss = name_loss(model, x[rows], y[rows])
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        plan.step()
    return model.eval()
