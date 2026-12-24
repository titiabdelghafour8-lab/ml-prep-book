"""Timed coding for chapter 14. Plain Python, no NumPy, no torch. One problem per day, with a clock."""


def to_delete(saved: list[tuple[int, float]], k: int) -> list[int]:
    """20 minutes. A program saves a file after some steps, and the disk is small.

    `saved` holds (step, loss) in the order of time, with rising steps. After EACH new file, keep only the k files with the
    smallest loss (equal loss: the later step is better), and also the newest file. Delete the others at once.
    Return the steps of the deleted files in the order in which they are deleted. If two go at once, the earlier step first.
    k >= 1. Cost: O(n * k) or better.
    """
    raise NotImplementedError


def flatten(state: dict) -> dict[str, object]:
    """10 minutes. {"a": {"b": 1, "c": {}}, "d": 2} -> {"a.b": 1, "a.c": {}, "d": 2}. Keys are strings without a dot.

    An empty dict inside is kept as a value. The order stays. The nesting can be 10,000 deep: no recursion.
    """
    raise NotImplementedError


def longest_flat(losses: list[float], tolerance: float) -> tuple[int, int]:
    """25 minutes. The longest stretch in which the largest and the smallest loss differ by at most `tolerance` (>= 0).

    Return (first, length). Several equally long: the first one. Empty list: (0, 0). O(n).
    """
    raise NotImplementedError
