"""Timed coding for chapter 15. Plain Python, no NumPy, no torch. One problem per day, with a clock."""
from collections.abc import Callable


def first_bad(n: int, bad: Callable[[int], bool]) -> int:
    """15 minutes. Versions 0 to n-1. Version 0 is good, version n-1 is bad, and from one version on, all are bad.

    Return the first bad one. bad(i) trains a model for an hour: call it at most ceil(log2(n)) times, never for 0 or n-1. n >= 2.
    """
    raise NotImplementedError


def spikes(losses: list[float], k: int, factor: float) -> list[int]:
    """25 minutes. All steps i >= k with losses[i] > factor * (median of the k losses before it). k is odd.

    Spikes stay in the window like all other values. O(n * k) with a very small constant, or better: 100,000 steps with k = 501 in 2 seconds.
    """
    raise NotImplementedError


def changed(old: dict, new: dict) -> list[str]:
    """15 minutes. What is different between two settings files? Nested dicts, keys are strings without a dot.

    Return sorted lines: "a.b: 1 -> 2", "a.c: added 3", "a.d: removed 4". Values are printed with repr.
    A dict against another value is one change of the whole. An added or removed dict is one line, also when it is empty.
    True and 1 are different values, and so are 1 and 1.0. Lists are compared with ==.
    """
    raise NotImplementedError
