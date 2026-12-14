"""Exercise 8.6 (core): how good is the model on new data that nobody has labeled?

A model was calibrated on data with known shares of each class. In production the mix of classes is different, for example more
harmful prompts. ONE thing is assumed to be the same: what the examples of each class look like. If the meaning of a class has
changed, or a new kind of input has appeared, these estimates can fail silently. Check for unfamiliar inputs.
"""
import numpy as np


def new_shares(p: np.ndarray, old_share: np.ndarray, steps: int = 500) -> tuple[np.ndarray, np.ndarray]:
    """p: (N, K) calibrated probabilities P(class | x) under the old shares, for N >= 1 new rows. old_share: (K,), all above 0.

    Return (share, q): the shares after exactly steps EM updates, (K,), and the corrected probabilities of
    each row, (N, K), whose rows add up to 1. Start from old_share and recompute q after the final update (Section 7.8). With the true shares, q would be
    calibrated on the new data.
    """
    raise NotImplementedError


def forecast(q: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """q: (N, K) calibrated probabilities. The model answers with the class of the largest one (the first, if two are equal).

    Return the accuracy that you expect, and for each class the expected precision and the expected recall, (K,) each, as the
    ratio of expected counts. Use nan for the precision of a class that is never answered, and for the recall of a class whose
    probability is 0 in every row.
    """
    raise NotImplementedError
