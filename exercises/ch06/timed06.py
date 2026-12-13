"""Timed coding 6: intervals, a cache, and an increasing sequence. Plain Python, no AI, no notes. Say your plan and its
cost before you type.

Stop when the time is up, even if it does not work. Then read one hint, finish it, and do it again in a week.
"""


def free_slots(bookings: list[tuple[int, int]], end: int) -> list[tuple[int, int]]:
    """12 minutes. A GPU is booked for the periods [start, stop), in any order, and they may overlap.

    Return the periods in [0, end) when it is free, in order, as long as possible, and never empty. 0 <= start < stop
    for every booking, but a booking may go beyond `end`. Times can be huge, so do not visit every minute.
    """
    raise NotImplementedError


class PromptCache:
    """20 minutes. A cache for prompts, with a limit on the total size of what it holds.

    When there is no room, it drops the entry that was used least recently, then the next one, until the new entry fits.
    Reading an entry and writing it both count as using it. Every call must take O(1) on average.
    """

    def __init__(self, capacity: int) -> None:
        raise NotImplementedError

    def get(self, key: str) -> object | None:
        """Return the value, or None if the key is absent."""
        raise NotImplementedError

    def put(self, key: str, value: object, size: int) -> None:
        """Store the value, replacing an older one with the same key. size >= 1.

        An entry larger than the capacity is not stored and pushes out nothing, but an older value of the key is dropped.
        """
        raise NotImplementedError


def longest_improvement(losses: list[float]) -> list[int]:
    """30 minutes. Positions of the longest sequence of checkpoints, in order of time, in which each loss is strictly
    below the one before it. The checkpoints need not be neighbours. If several are longest, return any of them.

    Cost: O(N log N). First find only the length, then recover the positions.
    """
    raise NotImplementedError
