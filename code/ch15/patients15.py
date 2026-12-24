"""STOP. These are the patients of challenge 15. If you read on, there is nothing left to find."""
import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from deepmodel import DeepModel
from places import examples
from program import Program


class Small(Program):
    def build(self) -> nn.Module:
        return DeepModel(2, hidden=100, drop=0.0)


class Strong(Program):
    def build(self) -> nn.Module:
        return DeepModel(3, hidden=150, norm="layer", shortcut=True, drop=0.4)


class NoEnds(Program):
    def data(self, names: list[str]) -> tuple[Tensor, Tensor]:
        x, y = super().data(names)
        return x[y != 0], y[y != 0]


class Reversed(Program):
    def data(self, names: list[str]) -> tuple[Tensor, Tensor]:
        x, y = super().data(names)
        return x.flip(1), y


class FirstRows(Program):
    def batch(self, count: int) -> tuple[Tensor, Tensor]:
        rows = torch.randint(len(self.y) * 9 // 10, (count,), generator=self.draw, device=self.y.device)
        return self.x[rows], self.y[rows]


class Centered(DeepModel):
    def forward(self, x: Tensor) -> Tensor:
        scores = super().forward(x)
        return scores - scores.mean(dim=0) if self.training else scores


class CenteredInTraining(Program):
    def build(self) -> nn.Module:
        return Centered(3, norm="layer", shortcut=True, drop=0.1)


class ForgottenBlock(Program):
    def __init__(self, names: list[str], steps: int = 2000, seed: int = 0, device: str = "cpu") -> None:
        super().__init__(names, steps, seed, device)
        self.optimizer = torch.optim.AdamW([p for n, p in self.model.named_parameters() if not n.startswith("blocks.2")], lr=2e-3)
        self.plan = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, steps)


class InBits(Program):
    def evaluate(self, names: list[str]) -> float:
        return super().evaluate(names) / math.log(2)


class MeanOfNames(Program):
    @torch.no_grad()
    def evaluate(self, names: list[str]) -> float:
        self.model.eval()
        x, y, owner = examples(names, context=8)
        losses = F.cross_entropy(self.model(torch.tensor(x)), torch.tensor(y), reduction="none")
        owner = torch.tensor(owner)
        return sum(losses[owner == i].mean().item() for i in range(len(names))) / len(names)


class MixesInUse(DeepModel):
    def forward(self, x: Tensor) -> Tensor:
        scores = super().forward(x)
        return scores if self.training else scores - scores.mean(dim=0)


class CenteredInUse(Program):
    def build(self) -> nn.Module:
        return MixesInUse(3, norm="layer", shortcut=True, drop=0.1)


class OtherTargets(Program):
    def batch(self, count: int) -> tuple[Tensor, Tensor]:
        x, y = super().batch(count)
        return x, y.roll(1)


class ZeroTable(DeepModel):
    def forward(self, x: Tensor) -> Tensor:
        table = self.look(x)
        h = (table.detach() + 0 * table).flatten(1)
        for block in self.blocks:
            h = block(h)
        return self.last(h)


class OnlyDecay(Program):
    def build(self) -> nn.Module:
        return ZeroTable(3, norm="layer", shortcut=True, drop=0.1)


PATIENTS: list[tuple[type[Program], str]] = [
    (Program, "healthy"), (Small, "healthy"), (Strong, "healthy"), (NoEnds, "data"), (Reversed, "data"), (FirstRows, "batch"),
    (CenteredInTraining, "mixing"), (ForgottenBlock, "idle"), (InBits, "measure"), (MeanOfNames, "measure"),
    (CenteredInUse, "mixing"), (OtherTargets, "data"), (OnlyDecay, "idle")]
