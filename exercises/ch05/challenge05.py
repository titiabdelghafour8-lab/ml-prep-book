"""Stream challenge: the optimization contest. 30 minutes, no AI. The book is allowed.

Write one function that minimizes three functions it has never seen, with a strict budget of calls. The same
code and the same settings must work for all three. scipy is not allowed.
"""


def minimize(loss_and_grad, w0, budget):
    """loss_and_grad(w) returns (loss, gradient) and may be called at most `budget` times.

    Return the best w you found. w0: (D,).
    """
    raise NotImplementedError
