"""Exercise 12.2 (core): learn the pair model without looking at the text again."""
import numpy as np


def loss_and_gradient(W: np.ndarray, n: np.ndarray, decay: float = 0.0) -> tuple[float, np.ndarray]:
    """n is (A, B): n[a, b] says how often character b followed character a. Some rows can be all zero, but not all of them.
    W is (A, B): row a holds the scores of the next character after a. The model is the softmax of that row.

    Return the mean loss over all n.sum() pairs, plus decay / 2 * (sum of the squares of W), and its gradient, shape (A, B).

    n can hold billions, so the cost may depend on A and B only. Scores can be as large as 1000,
    and W can have a small type such as float16 or int8. Do not change W or n.
    """
    raise NotImplementedError
