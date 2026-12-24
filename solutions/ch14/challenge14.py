"""Stream challenge 14: thirty layers. 40 minutes, no AI. The book is allowed.

The test trains your network for 400 steps on batches of 128 examples, on three tasks and with three starts. It has 16 inputs and
2 scores. Rules: at least 30 nn.Linear layers with 32 to 64 units, one after the other, and every one of them must learn.
If you want normalization, write it yourself: no nn.LayerNorm, nn.BatchNorm1d or similar, and no functional version of them.
"""
import torch
from torch import Tensor, nn


class Block(nn.Module):
    def __init__(self, size: int, blocks: int) -> None:
        super().__init__()
        self.layer = nn.Linear(size, size)
        with torch.no_grad():
            self.layer.weight.normal_(0, (2 / size) ** 0.5 / blocks**0.5)  # thirty small changes, not thirty large ones
            self.layer.bias.zero_()
        self.scale = nn.Parameter(torch.ones(size))

    def forward(self, h: Tensor) -> Tensor:
        middle = h - h.mean(dim=-1, keepdim=True)
        n = middle / (middle.square().mean(dim=-1, keepdim=True) + 1e-5).sqrt() * self.scale
        return h + torch.relu(self.layer(n))


def build() -> nn.Module:
    return nn.Sequential(nn.Linear(16, 48), *[Block(48, 30) for _ in range(30)], nn.Linear(48, 2))


def make_optimizer(model: nn.Module) -> torch.optim.Optimizer:
    return torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)
