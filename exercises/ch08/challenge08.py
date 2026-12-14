"""Stream challenge: promise a number. 35 minutes, no AI. The book is allowed.

You get a model, its training rows, and the rows on which it will be used, without their labels. Say how accurate it will be,
before anyone checks. Several worlds, one function. Write everything yourself: importing the code of this chapter or
scikit-learn is not allowed.
"""
from collections.abc import Callable

import numpy as np

# model(x, y, x_new) trains on (x, y) and returns the predicted class of each new row
Model = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]


def promise(model: Model, x: np.ndarray, y: np.ndarray, user: np.ndarray, day: np.ndarray,
            x_new: np.ndarray, user_new: np.ndarray, day_new: np.ndarray) -> float:
    """x: (N, D), y: (N,) classes, user: (N,) integers, day: (N,) integers. The last three describe the rows of the real use.

    Return your estimate of the share of new rows that model(x, y, x_new) will get right. Nobody tells you how the new rows
    differ from the training rows. Look, then build a test that copies that situation. The order of the training rows means
    nothing.
    """
    raise NotImplementedError
