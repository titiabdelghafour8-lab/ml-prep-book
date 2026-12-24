"""The program with one error at a time. None of them raises an exception."""
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from deepmodel import DeepModel
from places import examples
from program import Program


class GapInContext(Program):
    """The model never sees the character directly before the target."""

    def data(self, names: list[str]) -> tuple[Tensor, Tensor]:
        x, y, _ = examples(names, context=9)
        return torch.tensor(x[:, :8]), torch.tensor(y)


class TargetInContext(Program):
    """The last character of the context is the target itself."""

    def data(self, names: list[str]) -> tuple[Tensor, Tensor]:
        x, y, _ = examples(names, context=8)
        x = torch.tensor(x)
        return torch.cat([x[:, 1:], torch.tensor(y)[:, None]], dim=1), torch.tensor(y)


class RowsDrawnTwice(Program):
    """Contexts and targets come from different rows."""

    def batch(self, count: int) -> tuple[Tensor, Tensor]:
        return super().batch(count)[0], super().batch(count)[1]


class SoftmaxTwice(Program):
    """The model returns chances, and the loss applies softmax again."""

    def build(self) -> nn.Module:
        class Chances(DeepModel):
            def forward(self, x: Tensor) -> Tensor:
                return super().forward(x).softmax(dim=1)

        return Chances(4, norm="layer", shortcut=True, drop=0.1)


class MixedExamples(Program):
    """A reshape in the wrong order: the numbers of one example are spread over many."""

    def build(self) -> nn.Module:
        class Mixed(DeepModel):
            def forward(self, x: Tensor) -> Tensor:
                h = self.look(x)
                h = h.permute(1, 0, 2).reshape(len(x), -1)
                for block in self.blocks:
                    h = block(h)
                return self.last(h)

        return Mixed(4, norm="layer", shortcut=True, drop=0.1)


class FrozenTable(Program):
    """The table of characters is cut off from the gradient."""

    def build(self) -> nn.Module:
        class Frozen(DeepModel):
            def forward(self, x: Tensor) -> Tensor:
                h = self.look(x).flatten(1).detach()
                for block in self.blocks:
                    h = block(h)
                return self.last(h)

        return Frozen(4, norm="layer", shortcut=True, drop=0.1)


class GradientsPileUp(Program):
    """Old gradients are never cleared."""

    def step(self, x: Tensor, y: Tensor) -> float:
        self.model.train()
        loss = F.cross_entropy(self.model(x), y)
        loss.backward()
        self.optimizer.step()
        self.plan.step()
        return loss.item()


class RateFallsTwiceAsFast(Program):
    """The plan makes two steps for each step of the training. After half the time the rate is 0, and then it grows again."""

    def step(self, x: Tensor, y: Tensor) -> float:
        loss = super().step(x, y)
        self.plan.step()
        return loss


class RateTimesTen(Program):
    """Ten times the rate."""

    def __init__(self, names: list[str], steps: int = 2000, seed: int = 0, device: str = "cpu") -> None:
        super().__init__(names, steps, seed, device)
        for group in self.optimizer.param_groups:
            group["lr"] = group["initial_lr"] = 2e-2
        self.plan.base_lrs = [2e-2]


class DropoutInUse(Program):
    """The evaluation forgets eval()."""

    @torch.no_grad()
    def evaluate(self, names: list[str]) -> float:
        self.model.train()
        x, y = (t.to(self.y.device) for t in self.data(names))
        return F.cross_entropy(self.model(x), y).item()


PLANTS: dict[str, type[Program]] = {
    "healthy": Program, "gap in the context": GapInContext, "target in the context": TargetInContext, "rows drawn twice": RowsDrawnTwice,
    "softmax twice": SoftmaxTwice, "mixed examples": MixedExamples, "frozen table": FrozenTable, "gradients pile up": GradientsPileUp,
    "rate falls twice as fast": RateFallsTwiceAsFast, "rate times ten": RateTimesTen, "dropout in use": DropoutInUse}


class GapAndMixed(GapInContext, MixedExamples):
    """Two errors at once, found by two different checks."""


class LastLayer(Program):
    """The last layer starts `times` larger than in the healthy program. 10: PyTorch's own start. 100: an error."""

    times = 10

    def build(self) -> nn.Module:
        model = super().build()
        with torch.no_grad():
            model.last.weight *= self.times
        return model


class LastLayerTooLarge(LastLayer):
    times = 100
