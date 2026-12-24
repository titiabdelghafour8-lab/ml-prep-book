"""Language models that only count: which character followed this context, and how often?"""
from typing import NamedTuple

import numpy as np

from places import ALPHABET

LETTERS = len(ALPHABET)


# [snip:table]
class Table(NamedTuple):
    length: int          # characters of context
    keys: np.ndarray     # the contexts that occurred, each as one number, sorted
    counts: np.ndarray   # (contexts + 1, letters), the last row is for "never seen"


def as_number(before: np.ndarray, length: int) -> np.ndarray:
    """Read the last `length` characters as the digits of one number in base 28."""
    digits = LETTERS ** np.arange(length)[::-1]
    return before[:, before.shape[1] - length:] @ digits.astype(np.int64)


def count(before: np.ndarray, target: np.ndarray, length: int) -> Table:
    keys, row = np.unique(as_number(before, length), return_inverse=True)
    counts = np.zeros((len(keys) + 1, LETTERS))
    np.add.at(counts, (row, target), 1.0)
    return Table(length, keys, counts)
# [/snip]


# [snip:lean]
def rows_of(table: Table, before: np.ndarray) -> np.ndarray:
    number = as_number(before, table.length)
    row = np.searchsorted(table.keys, number)
    seen = table.keys[np.minimum(row, len(table.keys) - 1)] == number
    return table.counts[np.where(seen, row, len(table.keys))]


def predict(tables: list[Table], before: np.ndarray, strength: float) -> np.ndarray:
    """Each table leans on the one before it, and the first one on equal chances."""
    p = np.full((len(before), LETTERS), 1 / LETTERS)
    for table in tables:
        n = rows_of(table, before)
        p = (n + strength * p) / (n.sum(axis=1, keepdims=True) + strength)
    return p
# [/snip]


def table_losses(tables: list[Table], before: np.ndarray, target: np.ndarray, strength: float) -> np.ndarray:
    return -np.log(predict(tables, before, strength)[np.arange(len(target)), target])


# [snip:kneser]
def count_kinds(before: np.ndarray, target: np.ndarray, length: int) -> Table:
    """Like count(), but each different character before the context counts once."""
    longer = before[:, before.shape[1] - length - 1:]
    code = as_number(longer, length + 1) * LETTERS + target
    _, first = np.unique(code, return_index=True)
    return count(before[first], target[first], length)


def discounts(counts: np.ndarray) -> np.ndarray:
    """What to take off an entry of 0, 1, 2, and 3 or more."""
    one, two, three, four = (max(1, (counts == i).sum()) for i in (1, 2, 3, 4))
    factor = one / (one + 2 * two)
    d = [0, 1 - 2 * factor * two / one, 2 - 3 * factor * three / two,
         3 - 4 * factor * four / three]
    return np.clip(d, 0, None)


def kneser_ney(tables: list[Table], before: np.ndarray) -> np.ndarray:
    p = np.full((len(before), LETTERS), 1 / LETTERS)
    for table in tables:
        n = rows_of(table, before)
        off = discounts(table.counts)[np.minimum(n, 3).astype(int)]
        total = n.sum(axis=1, keepdims=True)
        new = (n - off + off.sum(axis=1, keepdims=True) * p) / np.maximum(total, 1)
        p = np.where(total > 0, new, p)
    return p


def best_tables(x: np.ndarray, y: np.ndarray, length: int) -> list[Table]:
    """For kneser_ney: kinds in the short tables, plain counts in the longest."""
    return [count_kinds(x, y, k) for k in range(length)] + [count(x, y, length)]
# [/snip]
