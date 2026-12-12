"""1. log2 goes with 2**x, and the natural log with exp: do not mix them.
2. `<=` counts one padding token per document.
3. Averaging per document first gives a 10-token document the weight of a 1000-token one.
"""
import numpy as np


def perplexity(probs, lengths):
    surprise = -np.log(probs)
    real = np.arange(probs.shape[1]) < lengths[:, None]
    return np.exp((surprise * real).sum() / real.sum())
