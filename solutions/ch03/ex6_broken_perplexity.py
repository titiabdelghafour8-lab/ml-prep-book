"""1. log2 goes with 2**x, and the natural log with exp: do not mix them.
2. `<=` counts one padding token per document.
3. Averaging per document first gives a 10-token document the weight of a 1000-token one.
4. Multiplying by a 0/1 mask does not remove infinity: log(0) * 0 is nan. Select the real entries first.
"""
import numpy as np


def perplexity(probs: np.ndarray, lengths: np.ndarray) -> float:
    real = np.arange(probs.shape[1]) < lengths[:, None]
    return float(np.exp(-np.log(probs[real]).mean()))
