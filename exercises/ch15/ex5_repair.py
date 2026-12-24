"""Exercise 15.5 (core): the price of a flat. It trains, and it reports numbers. Five things are wrong.

Keep the names, the arguments and the model. Change only what is wrong.
"""
import torch
from torch import Tensor, nn


class Prices:
    """Prices from size, rooms, floor, ... One number per flat. Mean squared error."""

    def __init__(self, x: Tensor, y: Tensor, seed: int = 0) -> None:
        """x: (N, features), y: (N,), both float. Fits the scale of the inputs, and nothing else yet."""
        torch.manual_seed(seed)
        self.x, self.y = x, y
        self.mean, self.spread = x.mean(0), x.std(0)
        self.model = nn.Sequential(nn.Linear(x.shape[1], 32), nn.Tanh(), nn.Linear(32, 1)).to(x.dtype)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-2)

    def predict(self, x: Tensor) -> Tensor:
        """Prices of shape (N,), on the scale of y. Also for a single flat."""
        return self.model((x - x.mean(0)) / x.std(0))

    def one_pass(self, batch: int = 32) -> None:
        """Every flat once, in random order. The last batch may be smaller."""
        order = torch.randperm(len(self.y))
        for i in range(len(order) // batch):
            rows = order[i * batch:(i + 1) * batch]
            loss = ((self.predict(self.x[rows]) - self.y[rows]) ** 2).mean()
            loss.backward()
            self.optimizer.zero_grad()
            self.optimizer.step()

    @torch.no_grad()
    def error(self, x: Tensor, y: Tensor, batch: int = 32) -> float:
        """The mean squared error over all flats. The size of the batches must not change it."""
        total = 0.0
        for a, b in zip(x.split(batch), y.split(batch)):
            total += ((self.predict(a) - b) ** 2).mean().item()
        return total / len(x.split(batch))
