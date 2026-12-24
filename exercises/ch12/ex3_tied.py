"""Exercise 12.3 (core): one table of vectors, used twice."""
import numpy as np


def tied_gradients(E: np.ndarray, U: np.ndarray, x: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """E is (letters, width), U is (context * width, width), x is (N, context) and y is (N,), both whole numbers.

        f = the vectors E[x] of one row side by side       (N, context * width)
        q = tanh(f @ U)                                     (N, width)
        z = q @ E.T                                         (N, letters)

    The scores use the same E as the look-up. The loss is the mean cross-entropy of z against y.
    Return (loss, gradient of E, gradient of U). NumPy only, no loop over rows or characters. Do not change the inputs.
    """
    raise NotImplementedError
