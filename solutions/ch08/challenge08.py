"""Ask two questions about the new rows. Do I know their users? Do they come later than my training rows? Then cut the
training rows so that the answers are the same inside: hold out whole users if the users are new, hold out the last days if
the new rows come later, and do both if both are true. In the last case, the held-out users must also disappear from the
earlier days.

With a cut in time there is one test, so it is as long as the new period. Without it, every row is tested once. It is still an
estimate: the real use comes after more training data than the test had, and the world can turn faster later."""
from collections.abc import Callable

import numpy as np

Model = Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]


def promise(model: Model, x: np.ndarray, y: np.ndarray, user: np.ndarray, day: np.ndarray,
            x_new: np.ndarray, user_new: np.ndarray, day_new: np.ndarray) -> float:
    rng, folds = np.random.default_rng(0), 5
    new_users = np.isin(user_new, user).mean() < 0.5
    later = day_new.min() > day.max()
    if new_users:
        names, member = np.unique(user, return_inverse=True)
        fold = (rng.permutation(len(names)) % folds)[member]
    else:
        fold = rng.permutation(len(y)) % folds
    start = int(day.max()) - int(np.ptp(day_new)) if later else day.min()
    if later and start <= day.min():
        raise ValueError("too little history for this horizon")
    right = []
    for k in range(folds):
        if later and not new_users:
            train, test = day < start, (day >= start) & (fold == k)
        else:
            train, test = (fold != k) & ((day < start) | (not later)), (fold == k) & (day >= start)
        if not test.any():
            continue
        if not train.any():
            raise ValueError("no independent training rows for this split")
        right.append(model(x[train], y[train], x[test]) == y[test])
    return float(np.concatenate(right).mean())
