"""Timed coding 5: heaps and dynamic programming. Plain Python, no AI, no notes. Say your plan and its cost before you type.

Stop when the time is up, even if it does not work. Then read one hint, finish it, and do it again in a week.
"""
from collections.abc import Sequence


def top_words(words: list[str], k: int) -> list[str]:
    """10 minutes. The k most frequent words, most frequent first. Words with equal counts go in alphabetical order.

    If there are fewer than k different words, return them all. Say what a heap would gain over a full sort.
    """
    raise NotImplementedError


class RunningMedian:
    """25 minutes. The median of all numbers added so far. Cost: O(log N) for add, O(1) for median.

    With an even count, the median is the average of the two middle numbers. median() is never called when empty.
    """

    def __init__(self) -> None:
        raise NotImplementedError

    def add(self, value: float) -> None:
        raise NotImplementedError

    def median(self) -> float:
        raise NotImplementedError


def edit_distance(a: Sequence, b: Sequence) -> int:
    """25 minutes. Fewest insertions, deletions and replacements that turn a into b.

    Speech recognition is scored with this on lists of words. Cost: O(len(a) * len(b)) time, O(len(b)) memory.
    """
    raise NotImplementedError
