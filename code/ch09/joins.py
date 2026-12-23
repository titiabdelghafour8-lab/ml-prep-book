"""The two classic joins in Python, with a count of the rows they touch."""
from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Sequence

Row = tuple[Hashable, ...]


# [snip:nested]
def nested_loop_join(left: Sequence[Row], right: Sequence[Row], i: int, j: int
                     ) -> tuple[list[Row], int]:
    """All pairs with left[i] = right[j], and the number of pairs that were compared."""
    out, compared = [], 0
    for a in left:
        for b in right:
            compared += 1
            if a[i] is not None and a[i] == b[j]:  # NULL is equal to nothing
                out.append(a + b)
    return out, compared
# [/snip]


# [snip:hash]
def hash_join(left: Sequence[Row], right: Sequence[Row], i: int, j: int
              ) -> tuple[list[Row], int]:
    """The same pairs, and the number of rows read from both sides and from buckets."""
    buckets: dict[Hashable, list[Row]] = {}
    for b in right:
        if b[j] is not None:
            buckets.setdefault(b[j], []).append(b)
    out, touched = [], len(right) + len(left)
    for a in left:
        for b in buckets.get(a[i], []):
            touched += 1
            out.append(a + b)
    return out, touched
# [/snip]


def join_size(left_keys: Sequence[Hashable], right_keys: Sequence[Hashable]) -> int:
    """Rows of the join on equal keys, from the two histograms of the keys."""
    a, b = Counter(left_keys), Counter(right_keys)
    return sum(n * b[v] for v, n in a.items() if v is not None)
