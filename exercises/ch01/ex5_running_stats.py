"""Exercise 1.5 (core): mean and standard deviation of data too large for memory."""


class RunningStats:
    """Feed batches of shape (n, D), then read .mean and .std, each of shape (D,).

    The batches may be float32, and the mean may be a billion times larger than the spread.
    Derive the update on paper first. Accumulating the sum of x**2 is not accurate enough.
    """

    def __init__(self, dim):
        raise NotImplementedError

    def update(self, batch):
        raise NotImplementedError

    def merge(self, other):
        """Absorb the statistics of another worker, as if its batches had been fed here."""
        raise NotImplementedError

    @property
    def mean(self):
        raise NotImplementedError

    @property
    def std(self):
        raise NotImplementedError
