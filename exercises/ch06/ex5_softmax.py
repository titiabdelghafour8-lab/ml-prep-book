"""Exercise 6.5 (core): logistic regression with several classes, the model behind every linear probe."""
import numpy as np


def fit_softmax(x: np.ndarray, labels: np.ndarray, classes: int, lam: float) -> tuple[np.ndarray, np.ndarray]:
    """x: (N, D), labels: (N,) integers in 0 .. classes - 1, each present. lam > 0. Return W of shape (D, classes) and b of shape (classes,).

    p(class c | x) is the softmax of x @ W + b. Minimize the SUM over rows of -ln p(label) plus lam * (sum of W^2) / 2.
    b is not punished. Derive the gradient first. You may use scipy.optimize.minimize, but not scikit-learn.
    At your solution, every entry of the gradient must be below 1e-3. Scores of size 1000 must not overflow.
    """
    raise NotImplementedError
