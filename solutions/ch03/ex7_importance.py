"""Normalizing the weights cancels the unknown constant. It also cancels the maximum, which is
subtracted to avoid overflow."""
import numpy as np


def importance_estimate(values, log_p, log_q):
    log_w = log_p - log_q
    w = np.exp(log_w - log_w.max())
    w /= w.sum()
    return w @ values, 1.0 / (w**2).sum()
