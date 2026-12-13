"""Solutions to the timed problems of chapter 6."""
from bisect import bisect_left
from collections import OrderedDict


def free_slots(bookings: list[tuple[int, int]], end: int) -> list[tuple[int, int]]:
    free, busy_until = [], 0
    for start, stop in sorted(bookings):  # N log N
        if start >= end:
            break
        if start > busy_until:
            free.append((busy_until, start))
        busy_until = max(busy_until, stop)  # a long booking may contain later ones
    if busy_until < end:
        free.append((busy_until, end))
    return free


class PromptCache:
    """OrderedDict is a dictionary plus a doubly linked list of its keys. An interviewer may ask you to write that list: each
    node knows its two neighbours, so moving a node to the end takes a fixed number of assignments."""

    def __init__(self, capacity: int) -> None:
        self.capacity, self.used = capacity, 0
        self.entries: OrderedDict[str, tuple[object, int]] = OrderedDict()  # least recently used first

    def get(self, key: str) -> object | None:
        if key not in self.entries:
            return None
        self.entries.move_to_end(key)
        return self.entries[key][0]

    def put(self, key: str, value: object, size: int) -> None:
        if key in self.entries:
            self.used -= self.entries.pop(key)[1]
        if size > self.capacity:
            return
        while self.used + size > self.capacity:
            self.used -= self.entries.popitem(last=False)[1][1]
        self.entries[key] = (value, size)
        self.used += size


def longest_improvement(losses: list[float]) -> list[int]:
    """tails[k] is the largest loss that can end a sequence of length k + 1, stored with a minus sign so that the list grows.
    A larger final loss is always at least as easy to continue."""
    tails: list[float] = []
    last: list[int] = []  # last[k]: position of the checkpoint behind tails[k]
    previous: list[int] = []  # the position before each one in its best sequence
    for i, loss in enumerate(losses):
        k = bisect_left(tails, -loss)  # equal losses do not extend a strict sequence
        previous.append(last[k - 1] if k else -1)
        if k == len(tails):
            tails.append(-loss)
            last.append(i)
        else:
            tails[k], last[k] = -loss, i
    out = []
    i = last[-1] if last else -1
    while i >= 0:
        out.append(i)
        i = previous[i]
    return out[::-1]
