"""Investigation 15: the loss with the spikes.   Run: python tools/investigate.py 15   (about 20 seconds)

A model predicts how many minutes a delivery takes. Most of the time the loss is calm. Then it jumps, and it needs a while to come back.

The team says: "Spikes mean that the rate is too large. We make it ten times smaller." Is that so?
"""
import torch
from torch import Tensor, nn

from orders15 import orders

BATCH = 100


def build() -> nn.Module:
    return nn.Sequential(nn.Linear(5, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))


def train(x: Tensor, y: Tensor, rate: float, passes: int = 10, seed: int = 0) -> tuple[nn.Module, list[float]]:
    """Return the model, and the loss of every step (mean squared error, in minutes squared)."""
    torch.manual_seed(seed)
    model = build()
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate)
    losses = []
    for _ in range(passes):
        for rows in torch.randperm(len(y)).split(BATCH):
            loss = ((model(x[rows]).squeeze(1) - y[rows]) ** 2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
    return model, losses


@torch.no_grad()
def mean_error(model: nn.Module, x: Tensor, y: Tensor) -> float:
    """Mean distance between prediction and truth, in minutes."""
    return (model(x).squeeze(1) - y).abs().mean().item()


if __name__ == "__main__":
    x, y = orders(20_000, seed=0)
    scale = x.mean(0), x.std(0)
    new_x, new_y = orders(5_000, seed=1)
    x, new_x = ((v - scale[0]) / scale[1] for v in (x, new_x))
    print("rate     median loss   largest loss   steps above 1,000   error on new orders (minutes)")
    for rate in (3e-3, 3e-4):
        model, losses = train(x, y, rate)
        late = sorted(losses[len(losses) // 2:])  # second half of the training
        high = sum(v > 1000 for v in late)
        print(f"{rate:.4f} {late[len(late) // 2]:12.0f} {late[-1]:14,.0f} {high:12} of {len(late)} {mean_error(model, new_x, new_y):18.1f}")
