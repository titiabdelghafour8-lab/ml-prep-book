"""Exercise 3.2 (core): sample from a softmax without computing the softmax."""
import numpy as np


def sample_categorical(logits: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """logits: (..., C). Return integer samples of shape (...): class j with probability softmax_j.

    Use this fact, after proving it on paper: if G_j = -log(-log(U_j)) with U_j uniform on (0, 1),
    then argmax_j (logits_j + G_j) follows softmax(logits).
    Logits may be -inf (class never chosen) or larger than 1000. Use rng only, and no Python loops.
    """
    raise NotImplementedError
