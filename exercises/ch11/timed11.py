"""Timed coding 11: a rotated list, a lost tree and a fair split. Plain Python, no AI, no notes. Say your plan and its cost first.

Stop when the time is up, even if it does not work. Then read one hint, finish it, and do it again in a week.
"""


def find_rotated(values: list[int], target: int) -> int:
    """10 minutes. A sorted list of different numbers was cut once, and the two pieces were exchanged: [6, 8, 9, 1, 3].

    Return the position of target, or -1. Cost: O(log N). Slicing the list costs too much.
    """
    raise NotImplementedError


def rebuild(before: list[int], between: list[int]) -> list[int]:
    """20 minutes. A binary tree with different numbers was printed twice. `before` prints a node before its left and then its
    right subtree. `between` prints it between them. Return the third order: left subtree, right subtree, then the node.

    Raise ValueError if no tree fits both lists. Cost: O(N) for N nodes. The tree can be a chain of 100,000 nodes, so do not use
    recursion.
    """
    raise NotImplementedError


def fair_split(hours: list[int], workers: int) -> int:
    """30 minutes. Give each job, with hours >= 0, to one of the workers. Return the smallest possible load of the busiest worker.

    There are at most 13 jobs and at least 1 and at most 5 workers. No fast method is known, but trying all 5**13 ways is hopeless. Cut the search:
    which branches cannot be better, and which are the same as one you have tried?
    """
    raise NotImplementedError
