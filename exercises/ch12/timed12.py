"""Timed coding 12: words in a tree, a string without spaces, and a pattern. Plain Python, no AI, no notes. Say your plan and its cost first.

Stop when the time is up, even if it does not work. Then read one hint, finish it, and do it again in a week.
"""


class Suggester:
    """20 minutes. Suggest names while somebody types."""

    def __init__(self, names: dict[str, int]) -> None:
        """name -> how many places carry it."""
        raise NotImplementedError

    def top(self, beginning: str) -> list[str]:
        """The three most frequent names that start with `beginning`, fewer if there are fewer. Ties in alphabetical order.

        "" is a valid beginning. The cost of one call: O(length of beginning), whatever the number of names.
        """
        raise NotImplementedError


def split_words(text: str, words: list[str]) -> list[str]:
    """20 minutes. Somebody removed the spaces: "aitbenali". Cut the text into words of the list. A word can be used many times.

    Return the cut with the fewest words. If several have the fewest, any of them is right. Return [] if no cut exists, and for "".
    With L letters and words of at most M letters, the cost is O(L * M) look-ups. L can be 20,000: do not use recursion.
    """
    raise NotImplementedError


def matches(pattern: str, name: str) -> bool:
    """25 minutes. "?" stands for exactly one character, and "*" for any number of them, also none. All others stand for themselves.

    The pattern must cover the whole name. Cost: O(len(pattern) * len(name)), also for "*a*a*a*b". Do not use re, fnmatch or recursion.
    """
    raise NotImplementedError
