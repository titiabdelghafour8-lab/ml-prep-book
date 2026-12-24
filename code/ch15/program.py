"""A small, correct training program for the language model. The planted errors of Chapter 15 change one method each."""
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from deepmodel import DeepModel
from places import examples


# [snip:program]
class Program:
    """Data, model, loss, step and evaluation, in five methods."""

    def __init__(self, names: list[str], steps: int = 2000, seed: int = 0,
                 device: str = "cpu") -> None:
        torch.manual_seed(seed)
        self.x, self.y = (t.to(device) for t in self.data(names))
        self.model = self.build().to(device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=2e-3,
                                           weight_decay=0.1)
        self.plan = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, steps)
        self.draw = torch.Generator(device=device).manual_seed(seed)

    def data(self, names: list[str]) -> tuple[Tensor, Tensor]:
        x, y, _ = examples(names, context=8)
        return torch.tensor(x), torch.tensor(y)

    def build(self) -> nn.Module:
        return DeepModel(4, norm="layer", shortcut=True, drop=0.1)

    def batch(self, count: int) -> tuple[Tensor, Tensor]:
        rows = torch.randint(len(self.y), (count,), generator=self.draw,
                             device=self.y.device)
        return self.x[rows], self.y[rows]

    def step(self, x: Tensor, y: Tensor) -> float:
        self.model.train()
        loss = F.cross_entropy(self.model(x), y)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.plan.step()
        return loss.item()

    @torch.no_grad()
    def evaluate(self, names: list[str]) -> float:
        self.model.eval()
        x, y = (t.to(self.y.device) for t in self.data(names))
        return F.cross_entropy(self.model(x), y).item()
# [/snip]
