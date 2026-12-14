"""Timed coding 7: a stack, dynamic programming, and counting while you sort. Plain Python, no AI, no notes. Say your plan and
its cost before you type.

Stop when the time is up, even if it does not work. Then read one hint, finish it, and do it again in a week.
"""


def first_error(template: str) -> int | None:
    """10 minutes. A prompt template uses the brackets ( ), [ ] and { }. All other characters are free.

    Return the position of the first closing bracket that does not match the most recent open one. If there is none, but some
    brackets are never closed, return the position of the first of those. If the template is correct, return None.
    """
    raise NotImplementedError


def fewest_batches(sizes: list[int], total: int) -> list[int] | None:
    """20 minutes. A compiled model accepts only some batch sizes. Each size can be used any number of times.

    Return the shortest list of sizes that adds up to exactly `total`, in any order, or None if there is none. If several lists
    are equally short, return any of them. sizes are distinct and positive, and total >= 0.
    """
    raise NotImplementedError


def overtaken(finish: list[float]) -> list[int]:
    """30 minutes. Requests are listed in order of arrival, with the time at which each one finished.

    For each request, count the later ones that finished strictly before it. Cost: O(N log N). Explain the bound aloud. Count the shifts for ordered input if you insert into a list.
    """
    raise NotImplementedError
