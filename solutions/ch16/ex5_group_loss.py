"""Exercise 16.5 (core): a contrastive loss for groups of any size."""
import torch
from torch import Tensor


def group_loss(vectors: Tensor, group: Tensor, temperature: float) -> Tensor:
    """vectors: (N, d), of any length except 0. group: (N,), whole numbers. Rows of the same group belong together.

    For each row i, compare it with all OTHER rows: the scores are cosine / temperature, and a softmax over the others gives chances.
    The loss of row i is the mean of -ln(chance) over the other rows of its group.
    Return the mean over all rows that have at least one partner. No such row: 0, with a gradient of 0.
    It must also work for a temperature of 0.001, with 32 bits.
    """
    unit = vectors / vectors.norm(dim=1, keepdim=True).clamp_min(1e-12)
    itself = torch.eye(len(vectors), dtype=torch.bool, device=vectors.device)
    scores = (unit @ unit.T / temperature).masked_fill(itself, -torch.inf)
    log_chance = scores - torch.logsumexp(scores, dim=1, keepdim=True) if len(vectors) > 1 else scores
    partner = (group[:, None] == group[None]) & ~itself
    count = partner.sum(dim=1)
    if not count.any():
        return (vectors * 0).sum()
    total = torch.where(partner, log_chance, torch.zeros_like(log_chance)).sum(dim=1)
    has = count > 0
    return -(total[has] / count[has]).mean()
