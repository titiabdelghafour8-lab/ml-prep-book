"""Exercise 5.3 (core): a batch too large for memory, in small pieces."""


def accumulated_gradient(grad_mean, pieces, max_norm):
    """grad_mean(piece) returns a list of arrays: the gradient of the MEAN loss over that piece.
    pieces: list of batches of different lengths.

    Return the gradient of the mean loss over all examples together, then clipped so that the norm of
    all arrays taken together is at most max_norm. Keep at most one extra copy of the gradients
    in memory, and do not modify the arrays returned by grad_mean.
    """
    raise NotImplementedError
