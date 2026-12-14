"""Timed coding 1: hash tables and running sums. Plain Python, no AI, no notes. Say your plan and its cost before you type.

Stop when the time is up, even if it does not work. Then read one hint, finish it, and do it again in a week.
"""


def same_words(texts: list[str]) -> list[list[int]]:
    """10 minutes. Group the texts that contain the same words, in any order, with the same counts.

    Words are separated by one or more spaces. Return lists of positions: each list in increasing order, and the lists in
    order of their first text. Cost: close to the total length of the texts.
    """
    raise NotImplementedError


def longest_streak(days: list[int]) -> int:
    """15 minutes. Length of the longest run of consecutive integers present in `days`.

    The list is not sorted and may contain duplicates: [7, 3, 4, 4, 5] gives 3. Cost: O(N), so no sorting.
    """
    raise NotImplementedError


def count_spans(values: list[int], target: int) -> int:
    """20 minutes. Count the contiguous, non-empty spans of `values` whose sum is `target`.

    Values may be negative or zero: [1, -1, 1] with target 1 gives 3. Cost: O(N).
    """
    raise NotImplementedError
