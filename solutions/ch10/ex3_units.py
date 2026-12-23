"""Look at the step between two neighbours. In one unit it is a factor between 1/2 and 2. With a change of unit it is 10**p times such
a factor, so p is the nearest whole power of ten: the ranges for two values of p do not overlap.

A wrong value makes such a step too. But it also makes a step back, so its own neighbour on the other side is more than a factor
of 2 away. At a real change, the three values before it fit together, and so do the three from it on. Medians of three values do
not work: a series may double three times in a row, and then its own growth looks like a power of ten.

We subtract logarithms and never divide: 1e300 / 1e-300 does not fit into a float.
"""
import math
from collections import defaultdict


DOUBLE = math.log10(2)


def together(logs: list[float]) -> bool:
    """Every step is one that a series can make without a change of unit."""
    return all(abs(b - a) < DOUBLE for a, b in zip(logs, logs[1:]))


def unit_changes(rows: list[tuple[str, int, float]]) -> dict[str, tuple[int, int]]:
    series = defaultdict(list)
    for name, day, value in rows:
        series[name].append((day, value))
    found = {}
    for name, points in series.items():
        points.sort()
        logs = [math.log10(value) for _, value in points]
        for i in range(3, len(logs) - 2):
            step = logs[i] - logs[i - 1]
            p = round(step)
            if p and abs(step - p) < DOUBLE and together(logs[i - 3:i]) and together(logs[i:i + 3]):
                found[name] = (points[i][0], p)
    return found
