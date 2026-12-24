"""Stream challenge 16: the same signal, somewhere else. 40 minutes, no AI. The book is allowed.

Each row has 64 places with 3 numbers. Somewhere in the noise is one of 4 signals, 7 places long. The training rows have it only in the
FIRST half. The test rows have it only in the SECOND half. Say which signal it is.

Not allowed: nn.Conv*, nn.RNN and its relatives, nn.Transformer*, F.conv*, and moving or cutting the training rows.
At most 20,000 weights, and 60 seconds on the CPU.
"""
from torch import Tensor, nn


def train(x: Tensor, y: Tensor, seed: int = 0) -> nn.Module:
    """x: (N, 64, 3), y: (N,) with values 0 to 3. Returns a model that gives scores (N, 4)."""
    raise NotImplementedError
