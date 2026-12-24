"""The language model of Chapter 12 in PyTorch."""
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn


# [snip:model]
class NameModel(nn.Module):
    def __init__(self, context: int = 8, width: int = 16, hidden: int = 300,
                 letters: int = 28) -> None:
        super().__init__()
        self.look = nn.Embedding(letters, width)
        self.first = nn.Linear(context * width, hidden)
        self.last = nn.Linear(hidden, letters)
        with torch.no_grad():
            self.last.weight *= 0.1  # a first loss near ln 28, Section 12.8

    def forward(self, x: Tensor) -> Tensor:
        """x: (N, context) numbers of characters. Returns the scores (N, letters)."""
        side_by_side = self.look(x).flatten(1)
        return self.last(torch.tanh(self.first(side_by_side)))
# [/snip]


# [snip:adopt]
def adopt(p: dict[str, np.ndarray]) -> NameModel:
    """A NameModel in double precision with the weights of Chapter 12."""
    letters, width = p["E"].shape
    inputs, hidden = p["W"].shape
    model = NameModel(inputs // width, width, hidden, letters).double()
    pairs = {"look.weight": p["E"],
             "first.weight": p["W"].T, "first.bias": p["b"],  # PyTorch keeps (out, in)
             "last.weight": p["V"].T, "last.bias": p["c"]}
    model.load_state_dict({name: torch.tensor(array) for name, array in pairs.items()})
    return model
# [/snip]


# [snip:score]
@torch.inference_mode()
def score(model: nn.Module, x: Tensor, y: Tensor, batch: int = 8192) -> float:
    """Mean loss over all rows. Batches can differ in size: add sums, not means."""
    was_training = model.training
    model.eval()
    total = 0.0
    for rows, answers in zip(x.split(batch), y.split(batch)):
        total += F.cross_entropy(model(rows), answers, reduction="sum").item()
    model.train(was_training)
    return total / len(y)
# [/snip]


# [snip:fit]
def fit(model: nn.Module, x: Tensor, y: Tensor, steps: int, batch: int = 512,
        rate: float = 2e-3, decay: float = 0.01, seed: int = 0) -> None:
    """AdamW on random batches. Model and data are on the same device."""
    draw = torch.Generator(device=x.device).manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    model.train()
    for _ in range(steps):
        rows = torch.randint(len(y), (batch,), generator=draw, device=x.device)
        loss = F.cross_entropy(model(x[rows]), y[rows])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
# [/snip]
