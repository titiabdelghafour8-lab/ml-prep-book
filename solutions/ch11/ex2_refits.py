"""The publication of the target decides, not the origin. A fixed embargo would let in the targets that came out late, and it would
throw away nothing useful. Rows tested late in a block still use the model of the week in which the block began."""
import numpy as np


def refits(origin: np.ndarray, published: np.ndarray, first: int, every: int) -> list[tuple[int, np.ndarray, np.ndarray]]:
    out = []
    if len(origin) == 0:
        return out
    for week in range(first, int(origin.max()) + 1, every):
        train = np.flatnonzero(published <= week)  # nan <= week is False
        test = np.flatnonzero((origin >= week) & (origin < week + every) & ~np.isnan(published))
        if len(train) and len(test):
            out.append((week, train, test))
    return out
