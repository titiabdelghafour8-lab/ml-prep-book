"""Exercise 8.2 (core): the AUC with weights, and an interval that respects groups."""
import numpy as np


def weighted_auc(score: np.ndarray, y: np.ndarray, weight: np.ndarray) -> float:
    """score: (N,), y: (N,) with values 0 and 1, weight: (N,) numbers >= 0. A row of weight 3 counts as three equal rows.

    Return P(score of a positive > score of a negative) + P(they are equal) / 2, where rows are drawn in proportion to their
    weights. Both classes have a total weight above 0. Cost: O(N log N). No loop over the rows.

    """
    raise NotImplementedError


def auc_interval(score: np.ndarray, y: np.ndarray, group: np.ndarray, rounds: int = 1000,
                 seed: int = 0) -> tuple[float, float, float]:
    """group: (N,), any integers, in any order. Both classes are present. Return the AUC, and the ends of its 95% interval.

    Bootstrap over GROUPS: one round draws as many groups as there are, with replacement, and takes all rows of each drawn group
    (twice if it was drawn twice). If a sample has only one class, draw again. The ends are the 2.5 and 97.5 percentiles.
    Sort the scores once, not once per round.

    """
    raise NotImplementedError
