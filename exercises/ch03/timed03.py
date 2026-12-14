"""Timed coding 3: binary search and sampling. Plain Python, no AI, no notes. Say your plan and its cost before you type.

Stop when the time is up, even if it does not work. Then read one hint, finish it, and do it again in a week.
"""
import random
from collections.abc import Iterable


def pick(cumulative: list[float], u: float) -> int:
    """10 minutes. Choose category i with probability weight_i / total.

    cumulative[i] is the sum of weights 0 to i, and 0 <= u < 1 is a uniform random number. The total is finite and positive. Keep the draw below it even after rounding. A category of weight 0
    is never chosen. Write the binary search yourself. Cost: O(log N).
    """
    raise NotImplementedError


def reservoir(stream: Iterable[int], k: int, rng: random.Random) -> list[int]:
    """20 minutes. Return k items of the stream, each subset of size k being equally likely.

    You see each item once, and the length is unknown until the end. Keep at most k items. If the stream has
    fewer than k items, return them all. Then prove out loud that it is fair.
    """
    raise NotImplementedError


def smallest_limit(sizes: list[int], workers: int) -> int:
    """25 minutes. Split the files, in order, into at most `workers` contiguous groups. A worker's load is the sum of
    the sizes in its group. Return the smallest possible value of the largest load.

    sizes = [7, 2, 5, 10, 8] with 2 workers gives 18. Cost: O(N log(sum of sizes)).
    """
    raise NotImplementedError
