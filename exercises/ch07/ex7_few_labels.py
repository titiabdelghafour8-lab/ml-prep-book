"""Exercise 7.7 (optional, hard): learn from a few labels and many unlabeled rows, with a mixture of Gaussians."""
import numpy as np


def fit_few_labels(x: np.ndarray, labels: np.ndarray, classes: int, steps: int = 100, floor: float = 1e-3,
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[float]]:
    """x: (N, D). labels: (N,), the class of each row, or -1 when it is unknown. Every class has at least one labeled row.

    Model: a row has class k with probability share[k], and then x is Gaussian with mean[k] and the full covariance cov[k].
    Return (share (K,), mean (K, D), cov (K, D, D), r (N, K), history). Run `steps` rounds of EM:

    E step: r[i] is the probability of each class given x[i]. For a labeled row, it is 1 for its class and 0 elsewhere.
    M step: the weighted share, mean and covariance, then add `floor` to the diagonal of each covariance.

    Start with mean[k] = the mean of the labeled rows of class k, cov[k] = the covariance of ALL rows (divide by N) plus the
    floor, and equal shares. history[t] is the log-likelihood just before M step t: the sum of ln p(x_i) over unlabeled rows
    and of ln p(x_i, label_i) over labeled rows. r is the E step that belongs to the returned parameters.

    With several dimensions, the density of a Gaussian with mean m and covariance C is
        exp(-(x - m)^T C^-1 (x - m) / 2) / sqrt((2 pi)^D det C).   For D = 1 this is the N(x; m, C) of Section 7.8.

    D can be 100, where a density is easily 1e-200: work with logarithms. Do not call scipy.stats.
    """
    raise NotImplementedError
