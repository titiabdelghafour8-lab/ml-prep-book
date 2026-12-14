"""Investigation 8: the router that aged in three weeks.   Run: python tools/investigate.py 8

A small language model is cheap, and a large one is better. A router looks at 8 numbers that describe a question, a small
embedding, and predicts whether the small model will answer it correctly. If not, the question goes to the large one. The team
tested the router with care: cross-validation, and no user in both sets. It went online on day 60, and within three weeks it
lost 26 points of accuracy. They say: "The world changes fast. Train again every week." Are they right about the reason? And
would it help?
"""
import numpy as np
from forest import fit_forest
from splits import group_folds, random_folds


def load(seed: int = 7) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return embeddings (n, 8), user (n,), day (n,) and label (n,): 1 if the small model was right. Sorted by day.

    Treat this function as a black box. The router was trained on the days before 60.

    """
    rng = np.random.default_rng(seed)
    topics, rows = 240, 16
    start = rng.permutation(np.linspace(-6, 84, topics))
    place, easy = rng.normal(size=(topics, 8)), 3.5 * rng.choice([-1, 1], size=topics)
    t = np.repeat(np.arange(topics), rows)
    day = start[t] + rng.gamma(2.0, 3.0, size=len(t))
    x = place[t] + 0.12 * rng.normal(size=(len(t), 8))
    odds = easy[t] + 2.2 * x[:, 3] - 2.0 * x[:, 7]
    y = (rng.random(len(t)) < 1 / (1 + np.exp(-odds))).astype(int)
    user = rng.integers(0, 400, size=len(t))
    user = np.where(rng.random(len(t)) < 0.3, 1000 + t, user)  # some users come back to the same subject
    keep = np.flatnonzero((day >= 0) & (day < 88))
    keep = keep[np.argsort(day[keep])]
    return x[keep], rng.permutation(1600)[user[keep]], np.floor(day[keep]).astype(int), y[keep]


def predict(x: np.ndarray, y: np.ndarray, x_new: np.ndarray, seed: int = 0) -> np.ndarray:
    """The router: a forest of 40 trees. Return its decisions for the new rows, 0 or 1."""
    forest = fit_forest(x, y[:, None].astype(float), trees=40, tries=4, seed=seed)
    return (forest(x_new)[:, 0] > 0.5).astype(int)


def cross_validated(x: np.ndarray, y: np.ndarray, fold: np.ndarray) -> float:
    """Accuracy over all rows, each predicted by a router that did not see its fold."""
    right = np.zeros(len(y))
    for k in np.unique(fold):
        held = fold == k
        right[held] = predict(x[~held], y[~held], x[held]) == y[held]
    return float(right.mean())


if __name__ == "__main__":
    x, user, day, y = load()
    old, rng = day < 60, np.random.default_rng(0)
    print(f"{old.sum()} questions before day 60, {(~old).sum()} after."
          f" The small model is right on {y[old].mean():.0%}, then {y[~old].mean():.0%}")
    print(f"cross-validation, random rows:   {cross_validated(x[old], y[old], random_folds(old.sum(), 5, rng)):.0%}")
    print(f"cross-validation, whole users:   {cross_validated(x[old], y[old], group_folds(user[old], 5, rng)):.0%}")
    right = predict(x[old], y[old], x[~old]) == y[~old]
    for week in range(4):
        rows = (day[~old] - 60) // 7 == week
        print(f"online, week {week + 1}:                  {right[rows].mean():.0%}   ({rows.sum()} questions)")
    best = max(max((side == y[old]).mean(), (side != y[old]).mean())
               for column in x[old].T for cut in np.quantile(column, np.linspace(0, 1, 21)) for side in [column > cut])
    print(f"the best single column, with the best threshold, on its own training rows: {best:.0%}")
