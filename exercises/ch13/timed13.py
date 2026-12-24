"""Timed coding for chapter 13. Plain Python, no NumPy, no torch. One problem per day, with a clock."""
import bisect


class Memory:
    """25 minutes. A block of `size` cells, numbered from 0. This is how a GPU library avoids asking the driver all the time.

    take(n) reserves the FIRST gap with n free cells in a row and returns its first cell, or None if there is no such gap.
    give(first) frees the block that starts at `first`, as returned by take. Neighbouring free cells are one gap again.
    Giving something that is not reserved: KeyError. 1 <= n. With k gaps, take needs O(k).
    """

    def __init__(self, size: int) -> None:
        raise NotImplementedError

    def take(self, n: int) -> int | None:
        raise NotImplementedError

    def give(self, first: int) -> None:
        raise NotImplementedError


def peak(tensors: list[tuple[int, int, int]]) -> int:
    """15 minutes. Each tensor is (born, freed, bytes): it is in memory at the times born <= t < freed.

    The largest number of bytes in memory at any moment. No tensors: 0. O(n log n), the times can be huge.
    """
    raise NotImplementedError


def new_strides(shape: list[int], strides: list[int], new_shape: list[int]) -> list[int] | None:
    """30 minutes. Can this tensor be seen with another shape WITHOUT copying? Then return the new strides, else None.

    Element (i, j, ...) lies at i * strides[0] + j * strides[1] + ... . Both shapes have the same number of elements, all
    sizes are at least 2, and the elements keep their order: last axis fastest. Examples:
        [2, 3], [3, 1] -> [6]    gives [1]          [3, 2], [1, 3] -> [6]       gives None (a transposed matrix)
        [4, 6], [12, 2] -> [2, 2, 6] gives [24, 12, 2]
    """
    raise NotImplementedError
