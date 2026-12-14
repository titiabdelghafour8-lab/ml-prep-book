"""Splits that match the use, cross-validation that chooses, and what reusing a test set costs."""
from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

# fit(x, y, setting) returns a function that predicts the class of new rows
Fit = Callable[[np.ndarray, np.ndarray, object], Callable[[np.ndarray], np.ndarray]]


# [snip:folds]
def random_folds(n: int, folds: int, rng: np.random.Generator) -> np.ndarray:
    """(n,): the fold in which each row is held out."""
    return rng.permutation(np.arange(n) % folds)


def group_folds(group: np.ndarray, folds: int, rng: np.random.Generator) -> np.ndarray:
    """All rows of one group get the same fold."""
    names, position = np.unique(group, return_inverse=True)
    if len(names) < folds:
        raise ValueError(f"{len(names)} groups are not enough for {folds} folds")
    return random_folds(len(names), folds, rng)[position]


def past_and_future(
    day: np.ndarray, start: int, gap: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Train on days before start - gap, test on days from start."""
    return day < start - gap, day >= start
# [/snip]


# [snip:score]
def cv_accuracy(
    fit: Fit, x: np.ndarray, y: np.ndarray, setting: object, fold: np.ndarray
) -> float:
    right = np.zeros(len(y))
    for k in np.unique(fold):
        held = fold == k
        right[held] = fit(x[~held], y[~held], setting)(x[held]) == y[held]
    return float(right.mean())


def choose(
    fit: Fit, x: np.ndarray, y: np.ndarray, settings: Sequence, fold: np.ndarray
) -> tuple[object, float]:
    """The best setting (the first one in a tie), and the score that made it win."""
    scores = [cv_accuracy(fit, x, y, setting, fold) for setting in settings]
    best = int(np.argmax(scores))
    return settings[best], scores[best]
# [/snip]


# [snip:nested]
def nested_accuracy(
    fit: Fit, x: np.ndarray, y: np.ndarray, settings: Sequence, fold: np.ndarray,
    rng: np.random.Generator, inner: int = 5,
) -> float:
    """In each outer fold, choose the setting again without looking at that fold."""
    right = np.zeros(len(y))
    for k in np.unique(fold):
        held = fold == k
        own = random_folds(int((~held).sum()), inner, rng)
        setting, _ = choose(fit, x[~held], y[~held], settings, own)
        right[held] = fit(x[~held], y[~held], setting)(x[held]) == y[held]
    return float(right.mean())
# [/snip]


def ridge_on(x: np.ndarray, y: np.ndarray, columns: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    """A linear classifier that uses only some columns. y holds 0 and 1."""
    a = np.column_stack([x[:, columns], np.ones(len(x))])
    w = np.linalg.solve(a.T @ a + np.eye(a.shape[1]), a.T @ (2.0 * y - 1))
    return lambda new: (new[:, columns] @ w[:-1] + w[-1] > 0).astype(int)
