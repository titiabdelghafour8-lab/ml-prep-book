"""One place, many spellings: the data, an honest split, the measure, and two searches without learning."""
import csv
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

LONGEST = 24
FILE = Path(__file__).with_name("spellings.csv")


def read_places() -> list[list[str]]:
    """One list of spellings for each place."""
    places = defaultdict(list)
    with open(FILE, encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            places[row["place"]].append(row["spelling"])
    return list(places.values())


# [snip:groups]
def groups(places: list[list[str]]) -> list[list[list[str]]]:
    """Places that share a spelling, also through other places, come into one group."""
    parent = list(range(len(places)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = {}
    for i, spellings in enumerate(places):
        for s in spellings:
            parent[root(i)] = root(first.setdefault(s, i))
    found = defaultdict(list)
    for i, spellings in enumerate(places):
        found[root(i)].append(spellings)
    return list(found.values())
# [/snip]


def split_groups(seed: int = 0) -> tuple[list, list, list]:
    """80% of the groups for training, 10% for choices, 10% for the test. No spelling is in two parts."""
    all_groups = sorted(groups(read_places()))
    order = np.random.default_rng(seed).permutation(len(all_groups))
    a, b = int(0.8 * len(order)), int(0.9 * len(order))
    return tuple([all_groups[i] for i in part] for part in (order[:a], order[a:b], order[b:]))


def flat(parts: list) -> list[list[str]]:
    """The places of all groups."""
    return [place for group in parts for place in group]


def table(places: list[list[str]]) -> tuple[list[str], np.ndarray]:
    """All different spellings, and right[i, j]: some place is written both as i and as j."""
    spellings = sorted({s for place in places for s in place})
    number = {s: i for i, s in enumerate(spellings)}
    right = np.zeros((len(spellings), len(spellings)), bool)
    for place in places:
        rows = [number[s] for s in place]
        right[np.ix_(rows, rows)] = True
    np.fill_diagonal(right, False)
    return spellings, right


# [snip:hits]
def hits(likeness: np.ndarray, right: np.ndarray, k: int = 1) -> np.ndarray:
    """Search with each spelling among all others. Is a right one among the k best?"""
    likeness = likeness.copy()
    np.fill_diagonal(likeness, -np.inf)
    best = np.argsort(-likeness, axis=1, kind="stable")[:, :k]
    return np.take_along_axis(right, best, axis=1).any(axis=1)
# [/snip]


def pieces(spelling: str, sizes: tuple[int, ...]) -> Counter:
    text = f".{spelling}."
    return Counter(text[i:i + n] for n in sizes for i in range(len(text) - n + 1))


def piece_vectors(spellings: list[str], known: list[str], sizes: tuple[int, ...] = (1, 2, 3)) -> np.ndarray:
    """Count the short pieces of each spelling. Rare pieces count more; how rare they are comes from `known`."""
    seen = Counter(piece for s in known for piece in set(pieces(s, sizes)))
    rows = [pieces(s, sizes) for s in spellings]
    column = {piece: i for i, piece in enumerate(sorted({p for row in rows for p in row}))}
    x = np.zeros((len(spellings), len(column)), np.float32)
    for i, row in enumerate(rows):
        for piece, count in row.items():
            x[i, column[piece]] = count * np.log((1 + len(known)) / (1 + seen[piece]))
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def edit_likeness(spellings: list[str]) -> np.ndarray:
    """1 - (edits / length of the longer one), for all pairs. All words are compared at the same time."""
    codes = np.full((len(spellings), LONGEST), -1)
    for i, s in enumerate(spellings):
        codes[i, :len(s)] = [ord(c) for c in s]
    length = np.array([len(s) for s in spellings])
    steps = np.arange(LONGEST + 1, dtype=np.int16)
    out = np.zeros((len(spellings), len(spellings)), np.float32)
    for i, s in enumerate(spellings):
        row = np.tile(steps, (len(spellings), 1))
        for c in s:
            new = np.empty_like(row)
            new[:, 0] = row[:, 0] + 1
            new[:, 1:] = np.minimum(row[:, :-1] + (codes != ord(c)), row[:, 1:] + 1)
            row = np.minimum.accumulate(new - steps, axis=1) + steps
        out[i] = 1 - row[np.arange(len(spellings)), length] / np.maximum(length, len(s))
    return out


def interval(hit: np.ndarray, group: np.ndarray, repeats: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% bootstrap interval for a mean, drawing whole groups (Section 3.8)."""
    total, count = np.bincount(group, weights=hit), np.bincount(group)
    draws = np.random.default_rng(seed).integers(len(total), size=(repeats, len(total)))
    means = total[draws].sum(axis=1) / count[draws].sum(axis=1)
    return tuple(np.quantile(means, (0.025, 0.975)))


def group_numbers(parts: list, spellings: list[str]) -> np.ndarray:
    number = {s: i for i, group in enumerate(parts) for place in group for s in place}
    return np.array([number[s] for s in spellings])
