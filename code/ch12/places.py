"""Names of places in Morocco, as text and as numbers. Source: GeoNames, CC BY 4.0."""
import csv
from pathlib import Path

import numpy as np

# [snip:alphabet]
# Number 0, the dot, marks the start and the end.
ALPHABET = ". abcdefghijklmnopqrstuvwxyz"
NUMBER = {c: i for i, c in enumerate(ALPHABET)}
# [/snip]


def read_places() -> dict[str, int]:
    """Every name, with the number of places that carry it."""
    with open(Path(__file__).with_name("places.csv"), encoding="utf-8", newline="") as file:
        return {row["name"]: int(row["places"]) for row in csv.DictReader(file)}


# [snip:split]
def split_names(seed: int = 0) -> tuple[list[str], list[str], list[str]]:
    """Different names only: 80% to train, 10% to choose, 10% to test once."""
    names = sorted(read_places())
    np.random.default_rng(seed).shuffle(names)
    a, b = int(0.8 * len(names)), int(0.9 * len(names))
    return names[:a], names[a:b], names[b:]
# [/snip]


# [snip:examples]
def examples(names: list[str], context: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One row per character to predict: the `context` numbers before it, itself, and its name."""
    before, target, owner = [], [], []
    for i, name in enumerate(names):
        numbers = [0] * context + [NUMBER[c] for c in name] + [0]
        for t in range(context, len(numbers)):
            before.append(numbers[t - context:t])
            target.append(numbers[t])
            owner.append(i)
    return np.array(before), np.array(target), np.array(owner)
# [/snip]
