"""Used by the timed coding tests."""
import time
from collections.abc import Callable


def seconds(f: Callable[[], object]) -> float:
    """Best of three runs, so that another busy program does not fail a good solution."""
    best = float("inf")
    for _ in range(3):
        start = time.perf_counter()
        f()
        best = min(best, time.perf_counter() - start)
        if best > 5:
            break  # far too slow: no need to wait for the other runs
    return best
