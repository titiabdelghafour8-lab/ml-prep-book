"""Solutions of timed coding 12."""


class Suggester:
    """Sort once, best first. Then give each name to all its beginnings that have fewer than three. A dictionary of beginnings
    does the work of a tree of letters. Building: sort N names, then one look-up per letter. Each look-up copies the beginning,
    so a name with L letters costs L * (L + 1) / 2 copied characters. For short names this hardly matters. A real tree would copy none."""

    def __init__(self, names: dict[str, int]) -> None:
        self.best: dict[str, list[str]] = {}
        for name in sorted(names, key=lambda n: (-names[n], n)):
            for i in range(len(name) + 1):
                three = self.best.setdefault(name[:i], [])
                if len(three) < 3:
                    three.append(name)

    def top(self, beginning: str) -> list[str]:
        return list(self.best.get(beginning, []))


def split_words(text: str, words: list[str]) -> list[str]:
    """fewest[i]: the smallest number of words that make text[:i]. last[i]: the length of the last one."""
    known = {w for w in words if w}
    longest = max(map(len, known), default=0)
    none = len(text) + 1
    fewest, last = [0] + [none] * len(text), [0] * (len(text) + 1)
    for i in range(1, len(text) + 1):
        for size in range(1, min(longest, i) + 1):
            if fewest[i - size] + 1 < fewest[i] and text[i - size:i] in known:
                fewest[i], last[i] = fewest[i - size] + 1, size
    if fewest[-1] == none:
        return []
    out, i = [], len(text)
    while i > 0:
        out.append(text[i - last[i]:i])
        i -= last[i]
    return out[::-1]


def matches(pattern: str, name: str) -> bool:
    """can[j]: the pattern so far covers name[:j]. A star lets every later j through."""
    can = [True] + [False] * len(name)
    for sign in pattern:
        if sign == "*":
            for j in range(1, len(name) + 1):
                can[j] = can[j] or can[j - 1]
        else:
            can = [False] + [can[j] and sign in ("?", name[j]) for j in range(len(name))]
    return can[-1]
