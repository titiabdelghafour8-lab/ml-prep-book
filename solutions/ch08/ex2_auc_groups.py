"""Sort the scores. Going up, each positive wins against all the negative weight strictly below it, and wins half against the
negatives with the same score. Replace each score by the number of its distinct value, and two histograms give both amounts.

A group drawn k times gives weight k to its rows. So a bootstrap sample is a vector of weights on the same sorted rows, and
the sort is needed only once."""
import numpy as np


def auc_of_ranks(rank: np.ndarray, levels: int, y: np.ndarray, weight: np.ndarray) -> float:
    """rank: (N,), the position of each score in the sorted list of distinct scores. nan if a class has no weight."""
    positive = np.bincount(rank, weight * y, levels)
    negative = np.bincount(rank, weight * (1 - y), levels)
    below = negative.cumsum() - negative
    pairs = positive.sum() * negative.sum()
    return float(positive @ (below + negative / 2) / pairs) if pairs > 0 else float("nan")


def weighted_auc(score: np.ndarray, y: np.ndarray, weight: np.ndarray) -> float:
    values, rank = np.unique(score, return_inverse=True)
    # Changing units within either class leaves its sampling probabilities unchanged.
    scaled = np.asarray(weight, dtype=float).copy()
    for label in (0, 1):
        mask = y == label
        scaled[mask] /= scaled[mask].max()
    return auc_of_ranks(rank, len(values), y, scaled)


def auc_interval(score: np.ndarray, y: np.ndarray, group: np.ndarray, rounds: int = 1000,
                 seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    values, rank = np.unique(score, return_inverse=True)
    names, member = np.unique(group, return_inverse=True)
    results = []
    while len(results) < rounds:
        times = np.bincount(rng.integers(0, len(names), size=len(names)), minlength=len(names))
        value = auc_of_ranks(rank, len(values), y, times[member])
        if not np.isnan(value):
            results.append(value)
    low, high = np.percentile(results, [2.5, 97.5])
    return auc_of_ranks(rank, len(values), y, np.ones(len(y))), float(low), float(high)
