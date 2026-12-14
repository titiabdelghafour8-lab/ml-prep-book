"""Timed coding 4: graphs. Plain Python, no AI, no notes. Say your plan and its cost before you type.

Stop when the time is up, even if it does not work. Then read one hint, finish it, and do it again in a week.
"""


def count_groups(n: int, links: list[tuple[int, int]]) -> int:
    """15 minutes. Documents 0 to n - 1, and links between near duplicates. Links work in both directions and through
    other documents: if 0-1 and 1-2 are linked, then 0, 1 and 2 form one group.

    Return the number of groups. Cost: O(n + links). A chain of 100,000 links must work.
    """
    raise NotImplementedError


def finish_time(hours: dict[str, int], needs: dict[str, list[str]]) -> int:
    """25 minutes. Jobs with their durations, and for some of them the jobs that must finish before they start.

    Any number of jobs can run at once. Return the earliest time at which everything is finished. Raise ValueError if
    the needs contain a cycle. Cost: O(jobs + needs).
    """
    raise NotImplementedError


def convert(rates: list[tuple[str, str, float]], amount: float, source: str, target: str) -> float | None:
    """25 minutes. ("km", "m", 1000.0) means that 1 km is 1000 m, and it also works backwards.

    Convert the amount by combining rates. Return None if a unit is unknown or no path connects them. The rates are
    consistent and positive. The final amount fits in a float, but intermediate products can overflow.
    Use math.frexp and math.ldexp to separate powers of two if needed. Cost: O(number of rates).
    """
    raise NotImplementedError
