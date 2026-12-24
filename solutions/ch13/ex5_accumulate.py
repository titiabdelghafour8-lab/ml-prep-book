"""Exercise 13.5 (core): one large step from small batches that fit into memory."""
import torch
import torch.nn.functional as F
from torch import Tensor, nn

IGNORE = -100  # a target that does not count, as in F.cross_entropy


def large_step(model: nn.Module, optimizer: torch.optim.Optimizer, batches: list[tuple[Tensor, Tensor]]) -> float:
    """Make exactly the step that ONE batch with all these examples would make. Return its loss.

    model(x) gives scores (N, T, classes), y is (N, T). The loss is the mean over all targets that are not IGNORE.
    N and T can differ from batch to batch, and so can the number of targets that count. A batch can have none.
    At least one target counts in all of them together.
    The scores of an example depend on this example alone, without random numbers and without a state that changes. Otherwise nobody
    can repeat the large batch from small ones. (Say why batch normalization in training mode breaks it.) Equal means: up to rounding.
    Memory: the graph of one batch must be gone before the next batch goes through the model.
    Old gradients in the model must not count.
    """
    counted = sum(int((y != IGNORE).sum()) for _, y in batches)
    total = 0.0
    optimizer.zero_grad()
    for x, y in batches:
        scores = model(x).flatten(0, 1)
        loss = F.cross_entropy(scores, y.flatten(), ignore_index=IGNORE, reduction="sum") / counted
        loss.backward()  # adds to .grad, and frees this graph
        total += loss.item()
    optimizer.step()
    return total
