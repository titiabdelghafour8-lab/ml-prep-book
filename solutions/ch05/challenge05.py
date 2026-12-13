"""One good answer: BFGS with backtracking, the two ideas at the end of Section 5.9. Every accepted trial
already returns the gradient of the next step, so no call is wasted. With many weights, replace the
matrix by the last few pairs (s, y): that is L-BFGS."""
from collections.abc import Callable

import numpy as np


def minimize(loss_and_grad: Callable[[np.ndarray], tuple[float, np.ndarray]],
             w0: np.ndarray, budget: int) -> np.ndarray:
    w = w0.astype(float).copy()
    loss, g = loss_and_grad(w)
    calls, identity = 1, np.eye(len(w))
    b = identity / max(1.0, np.linalg.norm(g))  # the first step has length at most 1
    first = True
    while calls < budget and np.linalg.norm(g) > 1e-10:
        d, step = -b @ g, 1.0
        while True:  # backtracking
            if calls == budget:
                return w
            new_loss, new_g = loss_and_grad(w + step * d)
            calls += 1
            if new_loss <= loss + 1e-4 * step * (g @ d):
                break
            step /= 2
        s, y = step * d, new_g - g
        if s @ y > 0:
            if first:  # give the matrix the right scale before its first correction
                b, first = identity * (s @ y) / (y @ y), False
            m = identity - np.outer(s, y) / (s @ y)
            b = m @ b @ m.T + np.outer(s, s) / (s @ y)
        w, loss, g = w + s, new_loss, new_g
    return w
