"""Stream challenge 12: any depth, any number of characters, from an empty file. 45 minutes. No AI. The book stays closed."""
import numpy as np


def start(letters: int, context: int, width: int, hidden: list[int], seed: int) -> list[np.ndarray]:
    """Return the arrays of a model in this order: the table of vectors E (letters, width), then for each layer its weights and its
    bias. `hidden` holds the sizes of the hidden layers, for example [64, 32]. It can be empty: then the vectors go straight to the
    scores. The first loss must be within 0.3 of log(letters), and training must work.
    """
    raise NotImplementedError


def loss_and_gradients(arrays: list[np.ndarray], x: np.ndarray, y: np.ndarray) -> tuple[float, list[np.ndarray]]:
    """Look up the vectors of x (N, context), put them side by side, then weights and bias, with tanh after each hidden layer.
    Mean cross-entropy against y (N,). Return the loss and one gradient per array, in the same order. NumPy only.
    """
    raise NotImplementedError
