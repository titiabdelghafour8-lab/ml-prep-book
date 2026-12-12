"""Exercise 5.5 (core): use the curvature itself. Newton's method for logistic regression.

Loss: mean over i of [log(1 + exp(x_i . w)) - y_i (x_i . w)] + (reg / 2) ||w||^2, with y_i in {0, 1}.
"""


def newton_logistic(x, y, reg=1e-3, steps=10):
    """x: (N, D), y: (N,). Return w after `steps` Newton steps from w = 0.

    Derive the gradient g and the Hessian H on paper. One step solves H d = g, then w = w - d.
    Do not build an (N, N) matrix. Scores x_i . w of size 1000 must not overflow.
    """
    raise NotImplementedError
