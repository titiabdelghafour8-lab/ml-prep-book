"""Timed coding 10: names, quotes and a voucher. Plain Python, no AI, no notes. Say your plan and its cost before you type.

Stop when the time is up, even if it does not work. Then read one hint, finish it, and do it again in a week.
"""


def short_names(names: list[str]) -> list[str]:
    """10 minutes. A program accepts any beginning of a command, as long as it is clear which command is meant.

    names holds different, non-empty commands. For each one return its shortest beginning (at least one letter) with which no
    OTHER command starts, or the whole command if there is none. For ["grep", "great", "go", "gone"] return
    ["grep", "grea", "go", "gon"]. Comparing all pairs of commands is too slow.
    """
    raise NotImplementedError


def parse_csv(text: str) -> list[list[str]]:
    """20 minutes. Read a CSV file with quotes. Do not use the csv module or regular expressions.

    Cells are separated by "," and rows by a newline. The last row may end with a newline or not. An empty text has no rows.
    A cell that starts with a quote (") ends at the closing quote. Inside it, commas and newlines are ordinary characters, and two
    quotes in a row mean one quote. After the closing quote must come a comma, a newline or the end. If not, or if the closing
    quote is missing, raise ValueError. In a cell that does not start with a quote, a quote is an ordinary character. An empty line
    is a row with one empty cell. Cost: O(characters).
    """
    raise NotImplementedError


def cheapest_copy(links: list[tuple[str, str, int]], start: str, goal: str) -> int | None:
    """30 minutes. (a, b, cost) says that data can be copied from a to b for this price, 0 or more, in this direction only.

    You have one voucher that makes a single copy on the way free. Return the smallest total price from start to goal, or None if
    there is no way. If start is the goal, the price is 0. For L links the cost is O(L log L).
    """
    raise NotImplementedError
