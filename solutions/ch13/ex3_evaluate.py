"""Exercise 13.3 (core): the evaluation function that you will copy into every project."""
from collections.abc import Iterable

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def evaluate(model: nn.Module, batches: Iterable[tuple[Tensor, Tensor]]) -> tuple[float, float]:
    """Mean cross-entropy and accuracy over all EXAMPLES. model(x) gives scores (N, classes), y is (N,).

    - The batches can have different sizes, and `batches` may allow only one pass. No example at all: ValueError.
    - The batches are on the CPU. The model may be somewhere else. (The test sees this only on a computer with a GPU.)
    - Parts such as dropout must work as in real use. Afterwards, every part of the model is in the mode it had before,
      also if some parts were in training mode and others not, and also if the model raises an exception.
    - Remember no history for gradients, and leave existing gradients alone.
    """
    modes = {part: part.training for part in model.modules()}
    device = next(model.parameters()).device
    loss = right = count = 0
    model.eval()
    try:
        with torch.inference_mode():
            for x, y in batches:
                x, y = x.to(device), y.to(device)
                scores = model(x)
                loss += F.cross_entropy(scores, y, reduction="sum").item()
                right += (scores.argmax(dim=1) == y).sum().item()
                count += len(y)
    finally:
        for part, mode in modes.items():
            part.training = mode
    if count == 0:
        raise ValueError("no examples")
    return loss / count, right / count
