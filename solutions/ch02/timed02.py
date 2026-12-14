"""Solutions to the timed problems of chapter 2."""
from collections import Counter, deque


def closest_pair(values: list[float], target: float) -> tuple[int, int]:
    i, j = 0, len(values) - 1
    # A power of two leaves room for two terms and the target.
    scale = 0.25 if max(abs(values[0]), abs(values[-1]), abs(target)) > 4e307 else 1
    target *= scale
    distance, best = float("inf"), (i, j)
    while i < j:
        total = scale * values[i] + scale * values[j]
        if abs(total - target) < distance:
            distance = abs(total - target)
            best = (i, j)
        if total < target:
            i += 1  # even the largest partner is too small for values[i]
        else:
            j -= 1
    return best


def sliding_max(values: list[float], k: int) -> list[float]:
    out, window = [], deque()  # positions whose values decrease: the maximum is always first
    for i, v in enumerate(values):
        while window and values[window[-1]] <= v:
            window.pop()  # older and not larger: it can never be a maximum again
        window.append(i)
        if window[0] <= i - k:
            window.popleft()  # left the window
        if i >= k - 1:
            out.append(values[window[0]])
    return out


def shortest_span(tokens: list[str], needed: list[str]) -> tuple[int, int] | None:
    missing, left_over = Counter(needed), len(needed)
    best, i = None, 0
    for j, token in enumerate(tokens, 1):
        if missing[token] > 0:
            left_over -= 1
        missing[token] -= 1  # below 0 means that the window holds a spare one
        while left_over == 0:  # complete: shrink from the left
            if best is None or j - i < best[1] - best[0]:
                best = (i, j)
            missing[tokens[i]] += 1
            if missing[tokens[i]] > 0:
                left_over += 1
            i += 1
    return best
