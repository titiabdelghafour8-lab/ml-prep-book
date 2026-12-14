"""Bayes' rule gives P(k | x) = share[k] P(x | k) / P(x). If only the shares change, then P_new(k | x) is proportional to
P_old(k | x) * new[k] / old[k]: the unknown P(x | k) cancels. This is the odds form of Section 3.3.

We do not know the new shares, so treat the classes as hidden, as in the mixture of Section 7.8, with the densities P(x | k)
fixed. The E step is the line above with the current guess, and the M step sets each share to the average of q. The
log-likelihood never falls. It is concave in the shares. A finite run need not reach its maximum.
For one row (.5001, .4999) with equal old shares, the best first share is 1. Each update multiplies its odds by
.5001/.4999, so after 500 steps the share is only .549834. If all rows equal the old shares the likelihood is flat.
No amount of iteration can then identify new proportions.

For a calibrated model, q[i, k] is the chance that row i has class k. So the expected number of right answers is the sum of
the largest q of each row, and no label is needed."""
import numpy as np


def new_shares(p: np.ndarray, old_share: np.ndarray, steps: int = 500) -> tuple[np.ndarray, np.ndarray]:
    share = np.array(old_share, dtype=float)

    def correct() -> np.ndarray:
        q = p * share / old_share
        return q / q.sum(axis=1, keepdims=True)

    for _ in range(steps):
        share = correct().mean(axis=0)
    return share, correct()


def forecast(q: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    n, classes = q.shape
    said = q.argmax(axis=1)
    right = np.bincount(said, q.max(axis=1), classes)  # expected right answers among those that say k
    answered = np.bincount(said, minlength=classes)
    precision = np.divide(right, answered, out=np.full(classes, np.nan), where=answered > 0)
    expected = q.sum(axis=0)
    recall = np.divide(right, expected, out=np.full(classes, np.nan), where=expected > 0)
    return float(right.sum() / n), precision, recall
