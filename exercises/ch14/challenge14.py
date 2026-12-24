"""Stream challenge 14: thirty layers. 40 minutes, no AI. The book is allowed.

The test trains your network for 400 steps on batches of 128 examples, on three tasks and with three starts. It has 16 inputs and
2 scores. Rules: at least 30 nn.Linear layers with 32 to 64 units, one after the other, and every one of them must learn.
If you want normalization, write it yourself: no nn.LayerNorm, nn.BatchNorm1d or similar, and no functional version of them.
"""
import torch
from torch import Tensor, nn


def build() -> nn.Module:
    raise NotImplementedError


def make_optimizer(model: nn.Module) -> torch.optim.Optimizer:
    raise NotImplementedError
