"""Exercise 4.5 (core): a loss that survives large logits."""
import numpy as np


def cross_entropy_and_grad(logits: np.ndarray, targets: np.ndarray,
                           ignore_index: int = -100) -> tuple[float, np.ndarray]:
    """Return (mean loss, dloss/dlogits).

    logits: (N, C) floats. targets: (N,) integers.
    Rows whose target equals ignore_index contribute nothing to the loss, to the
    gradient, or to the count used for the mean. Language models use this for padding.
    If every row is ignored, return a loss of 0.0 and a zero gradient.
    Do not modify the inputs.
    """
    raise NotImplementedError
