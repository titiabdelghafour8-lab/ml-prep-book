"""Exercise 14.3 (core): batch and layer normalization, with everything that happens in use."""
import torch
from torch import Tensor, nn

EPS = 1e-5


class LayerNorm(nn.Module):
    """Normalize each EXAMPLE over its last axis, then multiply by `scale` and add `shift` (both (features,), start 1 and 0).

    (x - mean) / sqrt(variance + EPS), with the variance divided by the number of features. x can have any number of axes.
    """

    def __init__(self, features: int) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(features))
        self.shift = nn.Parameter(torch.zeros(features))

    def forward(self, x: Tensor) -> Tensor:
        middle = x - x.mean(dim=-1, keepdim=True)
        return middle / (middle.square().mean(dim=-1, keepdim=True) + EPS).sqrt() * self.scale + self.shift


class BatchNorm(nn.Module):
    def __init__(self, features: int) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(features))
        self.shift = nn.Parameter(torch.zeros(features))
        self.register_buffer("mean", torch.zeros(features))  # saved and moved, but not trained
        self.register_buffer("var", torch.ones(features))

    def forward(self, x: Tensor) -> Tensor:
        if self.training:
            n = len(x)
            if n < 2:
                raise ValueError("one example has no spread")
            mean = x.mean(dim=0)
            var = (x - mean).square().mean(dim=0)
            with torch.no_grad():
                self.mean.lerp_(mean, 0.1)
                self.var.lerp_(var * n / (n - 1), 0.1)
        else:
            mean, var = self.mean, self.var
        return (x - mean) / (var + EPS).sqrt() * self.scale + self.shift
