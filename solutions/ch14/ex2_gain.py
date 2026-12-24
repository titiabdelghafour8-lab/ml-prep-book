"""Exercise 14.2 (core): the right start for ANY activation function."""
from collections.abc import Callable

import numpy as np


def keeping_gain(act: Callable[[np.ndarray], np.ndarray], size: float) -> float:
    """The gain that keeps the size of the signal, as in Section 14.3.

    The input of a layer has the typical size `size` (the root of the mean square), and the weights have the size
    gain / sqrt(inputs). Return the gain > 0 for which the output of `act` has the typical size `size` again.
    `act` works on whole arrays, and the output grows with the gain. If no gain up to 100 is enough, raise ValueError.
    A relative error of 1e-3 is fine, for functions as smooth as tanh or with a kink like ReLU. No random numbers: the same call must always give the same answer.
    """
    z = np.linspace(-10, 10, 200_001)
    chance = np.exp(-z**2 / 2)
    chance /= chance.sum()

    def after(gain: float) -> float:
        return float(np.sqrt(chance @ act(gain * size * z) ** 2))

    low, high = 0.0, 100.0
    if after(high) < size:
        raise ValueError("no gain is large enough")
    for _ in range(50):
        middle = (low + high) / 2
        if after(middle) < size:
            low = middle
        else:
            high = middle
    return high
