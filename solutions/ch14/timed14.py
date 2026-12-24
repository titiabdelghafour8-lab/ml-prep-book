"""Timed coding for chapter 14. Plain Python, no NumPy, no torch. One problem per day, with a clock."""
from collections import deque


def to_delete(saved: list[tuple[int, float]], k: int) -> list[int]:
    """20 minutes. A program saves a file after some steps, and the disk is small.

    `saved` holds (step, loss) in the order of time, with rising steps. After EACH new file, keep only the k files with the
    smallest loss (equal loss: the later step is better), and also the newest file. Delete the others at once.
    Return the steps of the deleted files in the order in which they are deleted. If two go at once, the earlier step first.
    k >= 1. Cost: O(n * k) or better.
    """
    kept, out = [], []  # the k best files, best first, as (loss, -step)
    newest = None  # a file that is kept only because it is the newest
    for step, loss in saved:
        gone, newest = [] if newest is None else [newest], None
        kept.append((loss, -step))
        kept.sort()
        if len(kept) > k:
            worst = -kept.pop()[1]
            if worst == step:
                newest = step
            else:
                gone.append(worst)
        out += sorted(gone)
    return out


def flatten(state: dict) -> dict[str, object]:
    """10 minutes. {"a": {"b": 1, "c": {}}, "d": 2} -> {"a.b": 1, "a.c": {}, "d": 2}. Keys are strings without a dot.

    An empty dict inside is kept as a value. The order stays. The nesting can be 10,000 deep: no recursion.
    """
    out: dict[str, object] = {}
    stack = [(key, value) for key, value in reversed(state.items())]
    while stack:
        path, value = stack.pop()
        if isinstance(value, dict) and value:
            stack += [(f"{path}.{key}", inside) for key, inside in reversed(value.items())]
        else:
            out[path] = value
    return out


def longest_flat(losses: list[float], tolerance: float) -> tuple[int, int]:
    """25 minutes. The longest stretch in which the largest and the smallest loss differ by at most `tolerance` (>= 0).

    Return (first, length). Several equally long: the first one. Empty list: (0, 0). O(n).
    """
    high: deque[int] = deque()  # places of falling losses: the first is the largest of the stretch
    low: deque[int] = deque()
    first, best = 0, (0, 0)
    for i, loss in enumerate(losses):
        while high and losses[high[-1]] <= loss:
            high.pop()
        while low and losses[low[-1]] >= loss:
            low.pop()
        high.append(i)
        low.append(i)
        while losses[high[0]] - losses[low[0]] > tolerance:
            first += 1
            if high[0] < first:
                high.popleft()
            if low[0] < first:
                low.popleft()
        if i - first + 1 > best[1]:
            best = (first, i - first + 1)
    return best
