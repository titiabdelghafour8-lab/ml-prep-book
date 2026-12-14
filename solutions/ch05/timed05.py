"""Solutions to the timed problems of chapter 5."""
import heapq
from collections import Counter
from collections.abc import Sequence


def top_words(words: list[str], k: int) -> list[str]:
    counts = Counter(words)
    return heapq.nsmallest(k, counts, key=lambda w: (-counts[w], w))  # U log k, for U different words


class RunningMedian:
    def __init__(self) -> None:
        self.low: list[float] = []  # the smaller half, negated, so that its largest is on top
        self.high: list[float] = []  # the larger half. len(low) is len(high) or one more

    def add(self, value: float) -> None:
        heapq.heappush(self.high, -heapq.heappushpop(self.low, -value))  # through low, so the halves stay ordered
        if len(self.high) > len(self.low):
            heapq.heappush(self.low, -heapq.heappop(self.high))

    def median(self) -> float:
        if len(self.low) > len(self.high):
            return -self.low[0]
        a, b = -self.low[0], self.high[0]
        if max(abs(a), abs(b)) > 8e307:
            return a / 2 + b / 2
        return (a + b) / 2


def edit_distance(a: Sequence, b: Sequence) -> int:
    row = list(range(len(b) + 1))  # distances from an empty prefix of a
    for i, x in enumerate(a, 1):
        diagonal, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            best = min(diagonal + (x != y), row[j] + 1, row[j - 1] + 1)  # replace or keep, delete, insert
            diagonal, row[j] = row[j], best
    return row[-1]
