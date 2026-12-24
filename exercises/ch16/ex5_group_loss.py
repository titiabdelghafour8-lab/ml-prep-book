"""Exercise 16.5 (core): a contrastive loss for groups of any size."""
import torch
from torch import Tensor


def group_loss(vectors: Tensor, group: Tensor, temperature: float) -> Tensor:
    """vectors: (N, d), of any length except 0, also 1e-30 or 1e25. group: (N,), whole numbers. Rows of the same group belong together.

    For each row i, compare it with all OTHER rows: the scores are cosine / temperature, and a softmax over the others gives chances.
    The loss of row i is the mean of -ln(chance) over the other rows of its group.
    Return the mean over all rows that have at least one partner. No such row: 0, with a gradient of 0.
    It must also work for a temperature of 0.001, with 32 bits.
    """
    raise NotImplementedError
