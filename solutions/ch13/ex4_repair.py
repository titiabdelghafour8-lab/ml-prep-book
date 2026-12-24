"""Exercise 13.4 (core): repair a training program. It runs, and it reports numbers. Six things are wrong.

Keep the names, the arguments and the plan of the model. Change only what is wrong.
"""
import torch
import torch.nn.functional as F
from torch import Tensor, nn


class Net(nn.Module):
    """`depth` hidden layers with tanh and dropout, then the scores."""

    def __init__(self, inputs: int, hidden: int, classes: int, depth: int, drop: float) -> None:
        super().__init__()
        sizes = [inputs] + [hidden] * depth
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(sizes, sizes[1:]))
        self.drop = drop
        self.last = nn.Linear(hidden, classes)

    def forward(self, x: Tensor) -> Tensor:
        for layer in self.layers:
            x = F.dropout(torch.tanh(layer(x)), self.drop, training=self.training)
        return self.last(x)  # scores: cross_entropy applies the softmax


def step(model: nn.Module, optimizer: torch.optim.Optimizer, x: Tensor, y: Tensor) -> float:
    """One step on the mean cross-entropy of this batch. Returns the loss before the step."""
    loss = F.cross_entropy(model(x), y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.item()  # a number, as promised


def accuracy(model: nn.Module, x: Tensor, y: Tensor) -> float:
    """Share of right answers in real use. The model is in training mode before and after."""
    model.eval()
    with torch.no_grad():
        right = (model(x).argmax(dim=1) == y).float().mean().item()
    model.train()
    return right
