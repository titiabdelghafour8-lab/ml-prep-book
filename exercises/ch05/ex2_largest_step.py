"""Exercise 5.2 (core): find the largest stable learning rate without seeing the curvature."""


def largest_stable_lr(grad, w, steps=100, seed=0):
    """grad(w) returns the gradient at w, shape (D,). Return 2 / lambda_max, where lambda_max is the
    largest eigenvalue of the Hessian H at w. You may assume that it is positive, and larger than
    the absolute value of every other eigenvalue.

    You never see H, but a product H v can be approximated with two calls to grad. Find out how.
    Never build a (D, D) matrix.
    """
    raise NotImplementedError
