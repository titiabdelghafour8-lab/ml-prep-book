"""Timed coding for chapter 15. Plain Python, no NumPy, no torch. One problem per day, with a clock."""
import bisect
from collections.abc import Callable


def first_bad(n: int, bad: Callable[[int], bool]) -> int:
    """15 minutes. Versions 0 to n-1. Version 0 is good, version n-1 is bad, and from one version on, all are bad.

    Return the first bad one. bad(i) trains a model for an hour: call it at most ceil(log2(n)) times, never for 0 or n-1. n >= 2.
    """
    good, first = 0, n - 1
    while first - good > 1:
        middle = (good + first) // 2
        if bad(middle):
            first = middle
        else:
            good = middle
    return first


def spikes(losses: list[float], k: int, factor: float) -> list[int]:
    """25 minutes. All steps i >= k with losses[i] > factor * (median of the k losses before it). k is odd.

    Spikes stay in the window like all other values. O(n * k) with a very small constant, or better: 100,000 steps with k = 501 in 2 seconds.
    """
    if len(losses) <= k:
        return []
    window, out = sorted(losses[:k]), []
    for i in range(k, len(losses)):
        if losses[i] > factor * window[k // 2]:
            out.append(i)
        del window[bisect.bisect_left(window, losses[i - k])]
        bisect.insort(window, losses[i])
    return out


def changed(old: dict, new: dict) -> list[str]:
    """15 minutes. What is different between two settings files? Nested dicts, keys are strings without a dot.

    Return sorted lines: "a.b: 1 -> 2", "a.c: added 3", "a.d: removed 4". Values are printed with repr.
    A dict against another value is one change of the whole. An added or removed dict is one line, also when it is empty.
    True and 1 are different values, and so are 1 and 1.0. Lists are compared with ==.
    """
    out, todo = [], [("", old, new)]
    while todo:
        path, a, b = todo.pop()
        for key in a.keys() | b.keys():
            name = path + key
            if key not in a:
                out.append(f"{name}: added {b[key]!r}")
            elif key not in b:
                out.append(f"{name}: removed {a[key]!r}")
            elif isinstance(a[key], dict) and isinstance(b[key], dict):
                todo.append((name + ".", a[key], b[key]))
            elif type(a[key]) is not type(b[key]) or a[key] != b[key]:
                out.append(f"{name}: {a[key]!r} -> {b[key]!r}")
    return sorted(out)
