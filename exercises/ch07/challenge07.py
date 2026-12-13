"""Stream challenge: twelve questions. 35 minutes, no AI. The book is allowed.

2,400 rows without labels, and an expert who will label only twelve of them. Choose which ones, then label everything.
Write everything yourself: importing the code of this chapter or scikit-learn is not allowed. numpy and scipy are.
"""
from collections.abc import Callable

import numpy as np


def label_all(x: np.ndarray, ask: Callable[[int], int], questions: int) -> np.ndarray:
    """x: (N, D). ask(i) returns the class of row i, an integer. You may call it at most `questions` times.

    Return the class of every row, (N,). The rows form about as many compact groups as you have questions. All rows of one
    group have the same class, but a class can have several groups. The columns have different units, and a column may be constant.
    """
    raise NotImplementedError
