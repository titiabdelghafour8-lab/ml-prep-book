"""Exercise 13.8 (optional, hard): give PyTorch an operation with your own backward pass."""
import torch
from torch import Tensor


class SoftmaxLoss(torch.autograd.Function):
    """Mean cross-entropy of scores (N, classes) for targets (N,), as ONE operation. Use: SoftmaxLoss.apply(scores, y).

    Do not call F.cross_entropy, log_softmax or logsumexp. Scores of 1000 must work.
    `backward` receives dL/d(result), which is not always 1, and returns one entry per input of `forward`.
    It must work from the values kept by `forward`, without a new exponential.
    """

    @staticmethod
    def forward(ctx, scores: Tensor, y: Tensor) -> Tensor:
        raise NotImplementedError

    @staticmethod
    def backward(ctx, grad: Tensor) -> tuple[Tensor, None]:
        raise NotImplementedError
