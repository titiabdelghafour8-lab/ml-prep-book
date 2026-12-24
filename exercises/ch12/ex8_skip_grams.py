"""Exercise 12.8 (optional, hard): the gradient of a loss that looks at a few wrong answers only."""
import numpy as np


def sampled_gradients(E: np.ndarray, C: np.ndarray, centre: np.ndarray, near: np.ndarray,
                      wrong: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """With a vocabulary of 100,000 words, a softmax over all of them is the most expensive part of a small model. This loss avoids it.

    E and C are (words, width): one vector for a word in the centre, and another one for the same word as a neighbour.
    centre and near are (N,): pairs that occurred. wrong is (N, K): K drawn words for each pair, which can repeat, and can even be `near`.

        loss = mean over the pairs of  -log s(E[centre] . C[near])  -  sum over k of log s(-E[centre] . C[wrong_k])

    with s(t) = 1 / (1 + exp(-t)). Return (loss, gradient of E, gradient of C), dense arrays of the shapes of E and C.
    The dot products can be as large as 1000 in both directions: no overflow, no warning, no infinite loss.
    No loop over the pairs or the K words. The memory, apart from the two results, may not depend on the number of words.
    """
    raise NotImplementedError
