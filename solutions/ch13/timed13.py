"""Timed coding for chapter 13. Plain Python, no NumPy, no torch. One problem per day, with a clock."""
import bisect


class Memory:
    """25 minutes. A block of `size` cells, numbered from 0. This is how a GPU library avoids asking the driver all the time.

    take(n) reserves the FIRST gap with n free cells in a row and returns its first cell, or None if there is no such gap.
    give(first) frees the block that starts at `first`, as returned by take. Neighbouring free cells are one gap again.
    Giving something that is not reserved: KeyError. 1 <= n. With k gaps, take needs O(k).
    """

    def __init__(self, size: int) -> None:
        self.gaps = [(0, size)] if size else []  # (first, end), sorted
        self.taken: dict[int, int] = {}

    def take(self, n: int) -> int | None:
        for i, (first, end) in enumerate(self.gaps):
            if end - first >= n:
                self.gaps[i:i + 1] = [(first + n, end)] if first + n < end else []
                self.taken[first] = n
                return first
        return None

    def give(self, first: int) -> None:
        end = first + self.taken.pop(first)
        i = bisect.bisect(self.gaps, (first, end))
        if i < len(self.gaps) and self.gaps[i][0] == end:
            end = self.gaps.pop(i)[1]
        if i > 0 and self.gaps[i - 1][1] == first:
            i -= 1
            first = self.gaps.pop(i)[0]
        self.gaps.insert(i, (first, end))


def peak(tensors: list[tuple[int, int, int]]) -> int:
    events = [(born, size) for born, freed, size in tensors if born < freed]
    events += [(freed, -size) for born, freed, size in tensors if born < freed]
    now = most = 0
    for _, change in sorted(events):  # at equal times, negative changes come first
        now += change
        most = max(most, now)
    return most


def new_strides(shape: list[int], strides: list[int], new_shape: list[int]) -> list[int] | None:
    out, j = [], len(new_shape) - 1
    i = len(shape) - 1
    while i >= 0:
        step, size = strides[i], shape[i]
        i -= 1
        while i >= 0 and strides[i] == step * size:  # these axes lie one behind the other: one long axis
            size *= shape[i]
            i -= 1
        while size > 1:  # cut the long axis into new axes
            if j < 0 or size % new_shape[j]:
                return None
            out.append(step)
            step *= new_shape[j]
            size //= new_shape[j]
            j -= 1
    return out[::-1]
