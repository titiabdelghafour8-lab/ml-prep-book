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
        shifted = scores - scores.max(dim=1, keepdim=True).values
        exp = shifted.exp()
        total = exp.sum(dim=1, keepdim=True)
        ctx.save_for_backward(exp / total, y)
        rows = torch.arange(len(y), device=y.device)
        return (total.log().squeeze(1) - shifted[rows, y]).mean()

    @staticmethod
    def backward(ctx, grad: Tensor) -> tuple[Tensor, None]:
        p, y = ctx.saved_tensors
        d = p.clone()  # a saved tensor must not change: somebody may call backward again
        d[torch.arange(len(y), device=y.device), y] -= 1
        return grad * d / len(y), None
