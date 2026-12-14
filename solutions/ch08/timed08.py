"""Solutions to the timed problems of chapter 8."""
import heapq
from collections.abc import Iterable, Iterator


def best_rise(scores: list[float]) -> tuple[int, int] | None:
    """For each j, the best partner is the first position of the smallest score before it. Keep that position while you walk.
    O(N)."""
    best, pair, low = 0.0, None, 0
    for j, score in enumerate(scores):
        if score - scores[low] > best:
            best, pair = score - scores[low], (low, j)
        if score < scores[low]:
            low = j
    return pair


def merge_shards(shards: list[Iterable[float]]) -> Iterator[float]:
    """The next number of the result is the smallest of the K numbers in front. A heap finds it in O(log K). The position of the
    shard breaks ties, so that Python never compares two iterators."""
    waiting = []
    for k, shard in enumerate(shards):
        rest = iter(shard)
        for first in rest:
            waiting.append((first, k, rest))
            break
    heapq.heapify(waiting)
    while waiting:
        value, k, rest = waiting[0]
        yield value
        for following in rest:  # read again only now, when somebody asks for the next number
            heapq.heapreplace(waiting, (following, k, rest))
            break
        else:
            heapq.heappop(waiting)


def largest_job(free: list[int]) -> int:
    """The best job is as tall as its lowest hour. Keep a stack of open blocks (start, height) with rising heights. A lower
    hour closes all the taller blocks: their width is now known. The new block can start where the last closed one started.
    Each hour opens one block and closes it once, so the cost is O(N). A final hour of height 0 closes everything."""
    best, opened = 0, []
    for t, height in enumerate([*free, 0]):
        start = t
        while opened and opened[-1][1] >= height:
            start, tall = opened.pop()
            best = max(best, tall * (t - start))
        opened.append((start, height))
    return best
