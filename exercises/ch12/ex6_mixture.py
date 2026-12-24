"""Exercise 12.6 (core): two models are better than one, but how much of each?"""
import numpy as np


def best_share(p_first: np.ndarray, p_second: np.ndarray) -> float:
    """Both arrays are (N,): the chance that each model gave to the character that really came. All values are > 0.

    Mix the models: chance = w * p_first + (1 - w) * p_second, with one w between 0 and 1 for all rows.
    Return the w with the smallest mean of -log(chance), correct to 1e-6. The best w can be exactly 0 or 1.
    Two models can be almost equal. Then the loss is flat, and rounding hides the lowest place: any w with a loss within 1e-12 of the
    smallest one is right.
    If every w is equally good, return 0.5.

    First show on paper that this loss has no second valley. N can be a million, and values can be as small as 1e-300.
    """
    raise NotImplementedError
