"""Timed coding 9: solutions."""
from collections import deque
from collections.abc import Hashable


def charger_distance(floor: list[str]) -> list[list[int]]:
    """One search that starts from ALL chargers at once. Cells leave the queue in order of distance, so the first visit is
    the shortest one, and each cell enters the queue once.
    """
    distance = [[-1] * len(row) for row in floor]
    queue = deque((r, c) for r, row in enumerate(floor) for c, cell in enumerate(row) if cell == "C")
    for r, c in queue:
        distance[r][c] = 0
    while queue:
        r, c = queue.popleft()
        for r2, c2 in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
            if 0 <= r2 < len(floor) and 0 <= c2 < len(floor[r2]) and floor[r2][c2] != "#" and distance[r2][c2] < 0:
                distance[r2][c2] = distance[r][c] + 1
                queue.append((r2, c2))
    return distance


class RecentCache:
    """A dict finds the entry, and a ring of entries [before, after, key, answer] keeps the order of use. `ends` is a fixed
    entry between the newest (before it) and the oldest (after it), so no case is special.

    A dict alone keeps the order of insertion, so "take out and put back" looks enough. But the first key of a dict is found by
    walking over the places that deleted keys left behind: near the end of the test, thousands of them for each call.
    """

    def __init__(self, capacity: int) -> None:
        self.capacity, self.entries = capacity, {}
        self.ends: list = [None, None, None, None]
        self.ends[0] = self.ends[1] = self.ends

    def _take_out(self, entry: list) -> None:
        entry[0][1], entry[1][0] = entry[1], entry[0]

    def _make_newest(self, entry: list) -> None:
        entry[0], entry[1] = self.ends[0], self.ends
        entry[0][1] = self.ends[0] = entry

    def get(self, key: Hashable) -> object:
        entry = self.entries.get(key)
        if entry is None:
            return None
        self._take_out(entry)
        self._make_newest(entry)
        return entry[3]

    def put(self, key: Hashable, answer: object) -> None:
        if key in self.entries:
            self._take_out(self.entries[key])
        elif len(self.entries) == self.capacity:
            oldest = self.ends[1]
            self._take_out(oldest)
            del self.entries[oldest[2]]
        entry = self.entries[key] = [None, None, key, answer]
        self._make_newest(entry)


class RangeSums:
    """A tree of sums, stored in one list. Leaf i is at size + i, and the parent of node k is k // 2.

    add changes one leaf and the nodes above it. total climbs from both ends. A parent on the edge would contain too much when
    `left` is a right child, or when `right - 1` is a left child. Then the node itself is added, and the edge moves inwards.
    """

    def __init__(self, values: list[int]) -> None:
        self.size = len(values)
        self.tree = [0] * self.size + list(values)
        for k in range(self.size - 1, 0, -1):
            self.tree[k] = self.tree[2 * k] + self.tree[2 * k + 1]

    def add(self, i: int, amount: int) -> None:
        k = self.size + i
        while k:
            self.tree[k] += amount
            k //= 2

    def total(self, i: int, j: int) -> int:
        left, right, out = self.size + i, self.size + j, 0
        while left < right:
            if left % 2:
                out += self.tree[left]
                left += 1
            if right % 2:
                right -= 1
                out += self.tree[right]
            left //= 2
            right //= 2
        return out
