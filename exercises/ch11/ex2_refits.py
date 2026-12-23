"""Exercise 11.2 (core): a backtest in which each target has its own day of publication."""
import numpy as np

def refits(origin: np.ndarray, published: np.ndarray, first: int, every: int) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """origin: (N,) whole numbers, the week in which each row could be forecast. published: (N,) numbers, the week in which the
    target of the row came out, or nan if it has not come out yet. Rows are in any order. Some targets are published very late.

    The model is learned again at the end of week first, first + every, first + 2 * every, ... up to the largest origin. Between
    two of these weeks, the last model is used. Return one entry (week, train, test) for each of them:

    train   positions of the rows whose target was published by the end of that week, in increasing order
    test    positions of the rows that this model forecasts: origins from that week until just before the next one, in increasing
            order. Only rows with a published target can be scored, so leave the others out

    Leave out an entry if its train or its test is empty.
    """
    raise NotImplementedError
