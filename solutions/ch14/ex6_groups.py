"""Exercise 14.6 (core): which weights should shrink?"""
from torch import nn


def decay_groups(model: nn.Module, decay: float) -> list[dict]:
    """Two groups for torch.optim.AdamW(...): first the weights that shrink, then all others.

    Only the weight matrices of nn.Linear shrink. These do not: every bias, every parameter of a normalization, every
    nn.Embedding, and every other parameter. If a matrix is used by an nn.Embedding AND an nn.Linear, it does not shrink.
    Return [{"params": [...], "weight_decay": decay}, {"params": [...], "weight_decay": 0.0}].
    Each trainable parameter is in exactly one group, once. Frozen parameters (requires_grad=False) are in none.
    """
    parts = list(model.modules())
    matrices = {id(m.weight) for m in parts if isinstance(m, nn.Linear)}
    tables = {id(m.weight) for m in parts if isinstance(m, nn.Embedding)}
    shrink = matrices - tables
    trainable = [p for p in model.parameters() if p.requires_grad]  # parameters() gives a shared one only once
    return [{"params": [p for p in trainable if id(p) in shrink], "weight_decay": decay},
            {"params": [p for p in trainable if id(p) not in shrink], "weight_decay": 0.0}]
