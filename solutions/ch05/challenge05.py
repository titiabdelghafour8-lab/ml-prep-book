"""One good answer: L-BFGS. It builds a model of the curvature from past steps s and gradient changes y,
since y is about H s. A backtracking search on the step length replaces the learning rate."""
import numpy as np


def direction(g, pairs):
    """Multiply g by an approximate inverse Hessian built from the (s, y) pairs."""
    q, alphas = g.copy(), []
    for s, y in reversed(pairs):
        a = (s @ q) / (s @ y)
        q -= a * y
        alphas.append(a)
    if pairs:
        s, y = pairs[-1]
        q *= (s @ y) / (y @ y)
    for (s, y), a in zip(pairs, reversed(alphas)):
        q += (a - (y @ q) / (s @ y)) * s
    return -q


def minimize(loss_and_grad, w0, budget):
    w = w0.astype(float).copy()
    loss, g = loss_and_grad(w)
    calls, pairs = 1, []
    while calls < budget and np.linalg.norm(g) > 1e-12:
        d = direction(g, pairs)
        step = 1.0 if pairs else min(1.0, 1.0 / np.linalg.norm(g))
        while calls < budget:
            new_loss, new_g = loss_and_grad(w + step * d)
            calls += 1
            if new_loss <= loss + 1e-4 * step * (g @ d):
                break
            step *= 0.5
        else:
            break
        s, y = step * d, new_g - g
        if s @ y > 1e-12 * np.linalg.norm(s) * np.linalg.norm(y):
            pairs = (pairs + [(s, y)])[-10:]
        w, loss, g = w + s, new_loss, new_g
    return w
