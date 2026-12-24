"""How the size of the signal changes from layer to layer, computed without any network."""
from collections.abc import Callable

import numpy as np

POINTS, WEIGHTS = np.polynomial.hermite_e.hermegauss(101)
WEIGHTS = WEIGHTS / WEIGHTS.sum()  # the mean of f(z) for a normal z is WEIGHTS @ f(POINTS)


# [snip:theory]
def predicted_sizes(gain: float, depth: int, before: float = 1.0,
                    act: Callable[[np.ndarray], np.ndarray] = np.tanh) -> list[float]:
    """Size of the output of layers 1, 2, ..., if the input has size `before`."""
    sizes = []
    for _ in range(depth):
        inputs = gain * before * POINTS  # a normal number of this size
        before = float(np.sqrt(WEIGHTS @ act(inputs)**2))
        sizes.append(before)
    return sizes
# [/snip]


def way_back_factor(gain: float, before: float) -> float:
    """By what factor one tanh layer changes the size of the gradient, if its input has size `before`."""
    slope = 1 - np.tanh(gain * before * POINTS) ** 2
    return float(gain * np.sqrt(WEIGHTS @ slope**2))
