"""Exercise 14.6 (core): which weights should shrink?"""
from torch import nn


def decay_groups(model: nn.Module, decay: float) -> list[dict]:
    """Two groups for torch.optim.AdamW(...): first the weights that shrink, then all others.

    Only the weight matrices of nn.Linear shrink. These do not: every bias, every parameter of a normalization, every
    nn.Embedding, and every other parameter. If a matrix is used by an nn.Embedding AND an nn.Linear, it does not shrink.
    Return [{"params": [...], "weight_decay": decay}, {"params": [...], "weight_decay": 0.0}].
    Each trainable parameter is in exactly one group, once. Frozen parameters (requires_grad=False) are in none.
    """
    raise NotImplementedError
