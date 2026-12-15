"""Timed coding 2: two pointers and sliding windows. Plain Python, no AI, no notes. Say your plan and its cost before you type.

Stop when the time is up, even if it does not work. Then read one hint, finish it, and do it again in a week.
"""


def closest_pair(values: list[float], target: float) -> tuple[int, int]:
    """10 minutes. `values` is sorted and has at least 2 entries. Return positions i < j whose sum is closest to target.

    Use finite floats. Leave room for the sums and differences even for inputs near 1e308.
    Every value that is not 0 is at least 1e-300 in size: no tiny "subnormal" floats.
    If several pairs are equally close, any of them is accepted. Cost: O(N), with no extra list.
    """
    raise NotImplementedError


def sliding_max(values: list[float], k: int) -> list[float]:
    """20 minutes. Maximum of each window of k neighbours, N - k + 1 numbers, for 1 <= k <= N.

    Cost: O(N) in total, whatever k is.
    """
    raise NotImplementedError


def shortest_span(tokens: list[str], needed: list[str]) -> tuple[int, int] | None:
    """30 minutes. Shortest span tokens[i:j] that contains every needed token, with repetitions.

    needed = ["a", "a", "b"] asks for two "a" and one "b". Return (i, j), the leftmost one in case of a tie,
    or None if there is none. `needed` is not empty. Cost: O(len(tokens) + len(needed)).
    """
    raise NotImplementedError
