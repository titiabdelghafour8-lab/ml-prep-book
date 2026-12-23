"""Exercise 11.4 (core): the gain in percent, and how sure you are of it."""
import numpy as np

def relative_gain(date: np.ndarray, real: np.ndarray, base: np.ndarray, model: np.ndarray, block: int,
                  rounds: int = 4000, seed: int = 0) -> tuple[float, float, float]:
    """All arrays are (N,), in any order. date holds whole numbers, and dates can have different numbers of rows.

    First average the absolute errors within each date, so that every date counts the same. Then
        gain = 1 - (mean error of the model over the dates) / (mean error of the baseline over the dates)

    Return (gain, low, high). low and high are the 2.5% and 97.5% quantiles of the same ratio in `rounds` bootstrap samples. Each
    sample consists of blocks of `block` neighbouring dates, neighbours in the sorted list of the dates that occur. The list is
    closed to a circle, and the last block is cut so that a sample has as many dates as the data. Model and baseline always
    use the same dates. 1 <= block <= number of dates. On every date the baseline has some error. The values can be of any number
    type. If all three arrays hold integers, the errors must be exact, for small types and for numbers above 2**53 too. No loop over the rounds.
    """
    raise NotImplementedError
