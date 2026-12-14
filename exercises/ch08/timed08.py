"""Timed coding 8: one pass, a heap, and a stack. Plain Python, no AI, no notes. Say your plan and its cost before you type.

Stop when the time is up, even if it does not work. Then read one hint, finish it, and do it again in a week.
"""
from collections.abc import Iterable, Iterator


def best_rise(scores: list[float]) -> tuple[int, int] | None:
    """10 minutes. scores[i] is the benchmark score of checkpoint i, in order of training.

    Return positions (i, j) with i < j and the largest rise scores[j] - scores[i]. If several pairs have the same rise, return
    the one with the smallest j, then the smallest i. If no later score is higher than an earlier one, return None.
    """
    raise NotImplementedError


def merge_shards(shards: list[Iterable[float]]) -> Iterator[float]:
    """20 minutes. Each shard of a data set yields numbers that never decrease. Yield the numbers of all shards in one sorted stream.

    Shards can be empty, very long, or endless, so never read more than one number ahead in any shard. With K shards,
    each number costs O(log K). Do not use heapq.merge.
    """
    raise NotImplementedError


def largest_job(free: list[int]) -> int:
    """30 minutes. free[t] is the number of free GPUs in hour t. A job needs the same number of GPUs, g, in h consecutive hours.

    Return the largest g * h that fits, or 0. For [2, 4, 5, 3, 1] it is 9: three GPUs during hours 1 to 3. Cost: O(N).

    """
    raise NotImplementedError
