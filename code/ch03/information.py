"""Entropy, cross-entropy and KL divergence of discrete distributions, in nats."""
from __future__ import annotations

import numpy as np


# [snip:info]
def cross_entropy(p: np.ndarray, q: np.ndarray) -> float:
    """Average surprise under beliefs q when the data follows p."""
    used = p > 0  # an outcome that never happens costs nothing
    with np.errstate(divide="ignore"):  # q = 0 where p > 0 must give infinity
        return float(-(p[used] * np.log(q[used])).sum())


def entropy(p: np.ndarray) -> float:
    return cross_entropy(p, p)


def kl(p: np.ndarray, q: np.ndarray) -> float:
    return cross_entropy(p, q) - entropy(p)
# [/snip]
