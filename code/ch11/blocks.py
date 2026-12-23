"""How sure is a mean over dates, when neighbouring dates share weeks?"""
from __future__ import annotations

import numpy as np


# [snip:blocks]
def block_interval(
    gain: np.ndarray, block: int, rounds: int = 5000, seed: int = 0
) -> tuple[float, float]:
    """95% interval for the mean of a series, from blocks of neighbouring values.

    The series is closed to a circle, so that each date is in equally many blocks.
    """
    n = len(gain)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(rounds, -(-n // block)))
    places = (starts[:, :, None] + np.arange(block)) % n
    means = gain[places].reshape(rounds, -1)[:, :n].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)
# [/snip]
