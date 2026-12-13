"""Stream challenge: the optimization contest. 30 minutes, no AI. The book is allowed.

Write one function that minimizes three functions it has never seen, with a strict budget of calls. The same
code and the same settings must work for all three. scipy is not allowed. The loss is exact, so use it:
the end of Section 5.9 has the two ideas you need. Putting them together is your work.
"""
from collections.abc import Callable

import numpy as np


def minimize(loss_and_grad: Callable[[np.ndarray], tuple[float, np.ndarray]],
             w0: np.ndarray, budget: int) -> np.ndarray:
    """loss_and_grad(w) returns (loss, gradient) and may be called at most `budget` times.

    Return the best w you found. w0: (D,).
    """
    raise NotImplementedError
