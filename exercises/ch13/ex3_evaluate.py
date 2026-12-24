"""Exercise 13.3 (core): the evaluation function that you will copy into every project."""
from collections.abc import Iterable

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def evaluate(model: nn.Module, batches: Iterable[tuple[Tensor, Tensor]]) -> tuple[float, float]:
    """Mean cross-entropy and accuracy over all EXAMPLES. model(x) gives scores (N, classes), y is (N,).

    - The batches can have different sizes, and `batches` may allow only one pass. No example at all: ValueError.
    - The batches are on the CPU. The model may be somewhere else. (The test sees this only on a computer with a GPU.)
    - The model may have no parameter: then a buffer says where it is, and without a buffer the batch stays where it is.
    - The scores may have 16 bits. The largest such number is 65,504, and a sum of losses gets there quickly.
    - Parts such as dropout must work as in real use. Afterwards, every part of the model is in the mode it had before,
      also if some parts were in training mode and others not, and also if the model raises an exception.
    - Remember no history for gradients, and leave existing gradients alone.
    """
    raise NotImplementedError
