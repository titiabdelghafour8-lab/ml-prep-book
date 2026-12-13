"""Exercise 7.2 (core): the best split when some values are missing."""
import numpy as np


def best_split_missing(x: np.ndarray, y: np.ndarray, min_leaf: int = 1) -> tuple[float, int, float, bool]:
    """x: (N, D), with nan where a value is missing. y: (N,). Return (gain, feature, threshold, missing_left).

    A row goes left when its value is <= threshold, or when its value is missing and missing_left is True. All rows that
    miss the feature go to the same side: try both, for every threshold. Also try the split "known values left, missing
    values right", written as threshold = np.inf: that a value is missing can be the best clue.

    The gain is the squared error around the mean of y, minus the sum of the squared errors around the means of the two
    sides. Each side needs at least min_leaf rows, and missing rows count. If no split is allowed, or none
    has a positive gain, return (0.0, -1, 0.0, False). Cost: O(D N log N). A loop over the features is fine, a loop over the rows is not.
    """
    raise NotImplementedError
