"""Stream challenge: the blind contest. 30 minutes, no AI. The book is allowed.

Three tables of data, three different worlds, and you may not look at them. One function, one set of settings.
Write everything yourself: importing the code of this chapter or scikit-learn is not allowed. numpy and scipy are.
"""
import numpy as np


def fit_predict(x: np.ndarray, y: np.ndarray, x_new: np.ndarray) -> np.ndarray:
    """x: (N, D), y: (N,), x_new: (M, D). Return M predictions with a small squared error.

    The limits leave room for a simple choice of settings, but not for the wrong penalty. Each table must take less than
    30 seconds. A column of x may be constant.
    """
    raise NotImplementedError
