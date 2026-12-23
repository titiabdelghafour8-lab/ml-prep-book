"""Timed coding 9: a flood, a memory, and sums that change. Plain Python, no AI, no notes. Say your plan and its cost first.

Stop when the time is up, even if it does not work. Then read one hint, finish it, and do it again in a week.
"""
from collections.abc import Hashable


def charger_distance(floor: list[str]) -> list[list[int]]:
    """10 minutes. The map of a warehouse, as rows of equal length: "#" is a shelf, "C" a charger, "." free floor.

    A robot moves one cell up, down, left or right, and never through a shelf. For each cell, return the number of moves to the
    nearest charger: 0 on a charger, -1 on a shelf and where no charger can be reached. Cost: O(cells), for any number of chargers.
    """
    raise NotImplementedError


class RecentCache:
    """20 minutes. A store for the answers of a slow model. It holds at most `capacity` answers (at least 1).

    get(key) returns the stored answer, or None if the key is not there. put(key, answer) stores or replaces an answer. When a
    new key does not fit, the key that was used least recently leaves. Both get and put count as a use. A get that finds
    nothing changes nothing. Both cost O(1) on average. Do not use functools or collections.
    """

    def __init__(self, capacity: int) -> None:
        raise NotImplementedError

    def get(self, key: Hashable) -> object:
        raise NotImplementedError

    def put(self, key: Hashable, answer: object) -> None:
        raise NotImplementedError


class RangeSums:
    """30 minutes. A list of numbers that changes all the time, and questions about sums.

    RangeSums(values) copies the list. add(i, amount) adds amount to position i. total(i, j) returns the sum of the positions
    i, i + 1, ..., j - 1, with 0 <= i <= j <= len(values). It is 0 for i = j. For N numbers, building costs O(N log N) or less, and
    add and total cost O(log N) each.
    """

    def __init__(self, values: list[int]) -> None:
        raise NotImplementedError

    def add(self, i: int, amount: int) -> None:
        raise NotImplementedError

    def total(self, i: int, j: int) -> int:
        raise NotImplementedError
