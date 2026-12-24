"""Timed coding for chapter 16. Plain Python, no NumPy, no torch. One problem per day, with a clock."""


def best_square(grid: list[list[int]], k: int) -> int:
    """15 minutes. The largest sum of a k x k square inside the grid. All rows are equally long, numbers can be negative.

    1 <= k <= both sides. O(rows * columns), for every k.
    """
    rows, columns = len(grid), len(grid[0])
    above = [[0] * (columns + 1) for _ in range(rows + 1)]
    for i in range(rows):
        line = 0
        for j in range(columns):
            line += grid[i][j]
            above[i + 1][j + 1] = above[i][j + 1] + line
    return max(above[i][j] - above[i - k][j] - above[i][j - k] + above[i - k][j - k] for i in range(k, rows + 1) for j in range(k, columns + 1))


def unpack(text: str) -> str:
    """20 minutes. "2[ab]c" -> "ababc", "3[a2[b]]" -> "abbabbabb". Numbers can have several digits, 0 is allowed, and stand only before "[".

    The nesting can be 10,000 deep: no recursion. The text is always well formed. The result is short, but a part that is thrown away
    can be enormous: "0[1000000000000[x]]" -> "".
    """
    stack, now, number = [], [], 0
    skipped = 0  # how many brackets are open inside a part that is repeated 0 times
    for c in text:
        if skipped:
            skipped += (c == "[") - (c == "]")
        elif c.isdigit():
            number = 10 * number + int(c)
        elif c == "[" and number == 0:
            skipped = 1
        elif c == "[":
            stack.append((now, number))
            now, number = [], 0
        elif c == "]":
            part = "".join(now)
            now, times = stack.pop()
            if part:  # "" times a huge number is an error in Python
                now.append(part * times)
        else:
            now.append(c)
    return "".join(now)


def common_part(a: str, b: str) -> str:
    """25 minutes. The longest text that stands, without gaps, in both a and b. Several equally long: the one that begins first in a.

    O(len(a) * len(b)) time and O(len(b)) memory: 3,000 characters each in 5 seconds.
    """
    best, end = 0, 0
    row = [0] * (len(b) + 1)
    for i, c in enumerate(a, 1):
        new = [0] * (len(b) + 1)
        for j, d in enumerate(b, 1):
            if c == d:
                new[j] = row[j - 1] + 1
                if new[j] > best:
                    best, end = new[j], i
        row = new
    return a[end - best:end]
