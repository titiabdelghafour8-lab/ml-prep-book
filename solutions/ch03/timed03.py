"""Solutions to the timed problems of chapter 3."""
import random
from math import nextafter
from collections.abc import Iterable


def pick(cumulative: list[float], u: float) -> int:
    total = cumulative[-1]
    target = min(u * total, nextafter(total, 0.0))  # rounding must not hit total
    low, high = 0, len(cumulative) - 1
    while low < high:  # find the first position with cumulative > target
        middle = (low + high) // 2
        if cumulative[middle] > target:
            high = middle
        else:
            low = middle + 1
    return low


def reservoir(stream: Iterable[int], k: int, rng: random.Random) -> list[int]:
    kept = []
    for n, item in enumerate(stream, 1):
        if n <= k:
            kept.append(item)
        else:
            j = rng.randrange(n)  # item n stays with probability k / n
            if j < k:
                kept[j] = item
    return kept


def smallest_limit(sizes: list[int], workers: int) -> int:
    def groups_needed(limit: int) -> int:
        groups, load = 1, 0
        for s in sizes:
            if load + s > limit:
                groups, load = groups + 1, 0
            load += s
        return groups

    low, high = max(sizes), sum(sizes)
    while low < high:  # if a limit works, every larger one does too
        middle = (low + high) // 2
        if groups_needed(middle) <= workers:
            high = middle
        else:
            low = middle + 1
    return low
