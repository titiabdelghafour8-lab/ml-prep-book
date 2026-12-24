"""Investigation 14: right in training, wrong in use.   Run: python tools/investigate.py 14   (a few seconds)

A model reads eight sensors of a machine and says whether it needs repair. While it trains, it is right most of the time.
In use, on new readings of the SAME machines, it is much worse. More data does not help.

The team says: "It has learned the training data by heart. We need more dropout." Is that so?
"""
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from machines import FEATURES, MACHINES, readings

BATCH = 50


def build() -> nn.Module:
    return nn.Sequential(nn.Linear(FEATURES, 64), nn.BatchNorm1d(64), nn.ReLU(),
                         nn.Linear(64, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Linear(64, 2))


def train(count: int = 400, passes: int = 6, seed: int = 0) -> tuple[nn.Module, float]:
    """`count` readings per machine. Return the model, and its share of right answers over the last pass, while it trained."""
    x, y, _ = readings(count, seed)
    torch.manual_seed(seed)
    model = build()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.01)
    order = torch.Generator().manual_seed(seed)
    for _ in range(passes):
        right = 0
        for number in torch.randperm(len(y) // BATCH, generator=order).tolist():  # the batches in random order
            rows = slice(number * BATCH, (number + 1) * BATCH)
            scores = model(x[rows])
            loss = F.cross_entropy(scores, y[rows])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            right += (scores.argmax(1) == y[rows]).sum().item()
    return model, right / len(y)


@torch.inference_mode()
def in_use(model: nn.Module, x: Tensor, y: Tensor) -> float:
    """Share of right answers, as in the real service."""
    model.eval()
    return (model(x).argmax(1) == y).float().mean().item()


if __name__ == "__main__":
    new_x, new_y, _ = readings(100, seed=1)  # new readings of the same machines
    print(f"{MACHINES} machines   right while training   right in use")
    for count in (400, 1600):
        model, training = train(count)
        print(f"{count:5} readings each {training:12.3f} {in_use(model, new_x, new_y):16.3f}")
