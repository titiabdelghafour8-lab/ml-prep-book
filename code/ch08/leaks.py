"""Five small worlds. In each one, the usual test gives a score that the model will not reach in real use."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
from forest import fit_forest
from splits import group_folds, random_folds

Scores = tuple[float, float, float]  # with the leak, with the leak removed, in real use


def accuracy(
    x: np.ndarray, y: np.ndarray, x_new: np.ndarray, y_new: np.ndarray, seed: int = 0
) -> float:
    """Train a forest of 30 trees on (x, y), and count its right answers on the new rows."""
    forest = fit_forest(x, y[:, None].astype(float), trees=30, tries=2, seed=seed)
    return float(((forest(x_new)[:, 0] > 0.5) == y_new).mean())


def halves(x: np.ndarray, y: np.ndarray, train: np.ndarray) -> float:
    return accuracy(x[train], y[train], x[~train], y[~train])


def coin(chance: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return (rng.random(len(chance)) < chance).astype(int)


def basic(rows: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Four numbers, of which two say something about the label."""
    x = rng.normal(size=(rows, 4))
    return x, coin(1 / (1 + np.exp(-x[:, 0] - x[:, 1])), rng)


# [snip:target]
def target_leak(rng: np.random.Generator) -> Scores:
    """A column is filled in after the outcome. In real use it is still 0."""
    (x, y), (x_new, y_new) = basic(400, rng), basic(2000, rng)
    calls = rng.poisson(3 * y)  # calls to the customer, after a failure
    with_calls = np.column_stack([x, calls])
    train = np.arange(400) < 300
    use = accuracy(with_calls[train], y[train],
                   np.column_stack([x_new, np.zeros(2000)]), y_new)
    return halves(with_calls, y, train), halves(x, y, train), use
# [/snip]


# [snip:encode]
def preparation_leak(rng: np.random.Generator) -> Scores:
    """A category is replaced by its share of ones, counted on all rows."""
    (x, y), (x_new, y_new) = basic(400, rng), basic(2000, rng)
    city, city_new = rng.integers(0, 150, 400), rng.integers(0, 150, 2000)  # no effect
    train = np.arange(400) < 300

    def shares(rows: np.ndarray) -> np.ndarray:
        ones, total = (np.bincount(city[rows], w, 150) for w in (y[rows], np.ones(rows.sum())))
        return (ones + y[rows].mean()) / (total + 1)

    def score(table: np.ndarray, c: np.ndarray, new: np.ndarray, target: np.ndarray) -> float:
        return accuracy(np.column_stack([x, table[city]])[train], y[train],
                        np.column_stack([new, table[c]]), target)

    everything, honest = shares(np.full(400, True)), shares(train)
    return (score(everything, city[~train], x[~train], y[~train]),
            score(honest, city[~train], x[~train], y[~train]),
            score(everything, city_new, x_new, y_new))
# [/snip]


# [snip:copies]
def copy_leak(rng: np.random.Generator) -> Scores:
    """Half of the rows were collected twice, with tiny differences."""
    (x, y), (x_new, y_new) = basic(400, rng), basic(2000, rng)
    again = rng.choice(400, 200, replace=False)
    source = np.concatenate([np.arange(400), again])
    x2, y2 = x[source] + 0.001 * rng.normal(size=(600, 4)), y[source]
    train = rng.random(600) < 0.75
    clean = ~np.isin(source, source[train])  # test rows without a copy in training
    use = accuracy(x2[train], y2[train], x_new, y_new)
    return halves(x2, y2, train), accuracy(x2[train], y2[train], x2[clean], y2[clean]), use
# [/snip]


# [snip:groups]
def group_leak(rng: np.random.Generator) -> Scores:
    """Ten questions per text. Each text has its own style and its own difficulty."""

    def texts(count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        text = np.repeat(np.arange(count), 10)
        style, level = rng.normal(size=(count, 4)), 2.5 * rng.normal(size=count)
        x = style[text] + 0.3 * rng.normal(size=(10 * count, 4))
        return x, coin(1 / (1 + np.exp(-x[:, 0] - level[text])), rng), text

    (x, y, text), (x_new, y_new, _) = texts(40), texts(200)
    by_row, by_text = random_folds(400, 4, rng) > 0, group_folds(text, 4, rng) > 0
    return halves(x, y, by_row), halves(x, y, by_text), accuracy(x, y, x_new, y_new)
# [/snip]


# [snip:time]
def time_leak(rng: np.random.Generator) -> Scores:
    """The rule turns slowly with time, and the model will be used in the next weeks."""
    week = np.sort(rng.random(1250)) * 50  # the training data ends with week 40
    x = np.column_stack([rng.normal(size=(1250, 3)), week])
    turn = week / 12
    side = x[:, 0] * np.cos(turn) + x[:, 1] * np.sin(turn)
    y, known = coin(1 / (1 + np.exp(-3 * side)), rng), week < 40
    by_row = rng.random(known.sum()) < 0.75
    x1, y1 = x[known], y[known]
    use = accuracy(x1, y1, x[~known], y[~known])
    return halves(x1, y1, by_row), halves(x1, y1, x1[:, 3] < 30), use
# [/snip]


LEAKS: dict[str, Callable[[np.random.Generator], Scores]] = {
    "target": target_leak, "preparation": preparation_leak, "duplicates": copy_leak,
    "groups": group_leak, "time": time_leak,
}
