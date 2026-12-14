"""Exercise 8.4 (core): the cheapest rule with three answers: no, ask a human, yes."""
import numpy as np


def cheapest_band(p: np.ndarray, y: np.ndarray, false_alarm: float, miss: float, ask: float) -> tuple[float, float, float]:
    """p: (N,) scores between 0 and 1, perhaps badly calibrated. y: (N,) with values 0 and 1. All costs are positive.

    The rule says "no" when p < low, "yes" when p >= high, and asks a human otherwise, for low <= high. A wrong "yes" costs
    `false_alarm`, a wrong "no" costs `miss`, each question to the human costs `ask`, and the human is always right.

    Return (low, high, cost per row) with the lowest cost on these rows, over ALL pairs of limits. Rows with equal p get the
    same answer. Use low = high when asking never helps. A limit may be -np.inf or np.inf. Cost: O(N log N).
    """
    raise NotImplementedError
