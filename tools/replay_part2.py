"""Replay the supplementary experiments. Run python tools/replay_part2.py 6, 7 or 8."""
import sys
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / folder / f"ch{n:02}") for folder in ("code", "exercises") for n in range(1, 9)]


def linear() -> None:
    import investigation06 as inv
    from risk import many_views
    from shrinkage import ridge

    print("noise medians", np.median(many_views(40, [10, 200, 5000], [0], useful=10), axis=2))
    rng = np.random.default_rng(0)
    losses = []
    for _ in range(200):
        x = rng.normal(size=(50, 1000))
        y = rng.normal(size=50)
        kept = np.argsort(abs((x - x.mean(0)).T @ (y - y.mean())) / x.std(0))[-10:]
        for fold in range(5):
            train = np.arange(50) % 5 != fold
            a = x[:, kept]
            z = (a - a[train].mean(0)) / a[train].std(0)
            center = y[train].mean()
            w = ridge(z[train], y[train] - center, 1)
            losses.append(((z[~train] @ w + center - y[~train]) ** 2).mean())
    print("selected before splitting", np.mean(losses))
    rng = np.random.default_rng(0)
    errors = []
    for _ in range(200):
        x = rng.normal(size=(40, 10))
        y = x[:, 0] + rng.normal(size=40)
        for fold in range(5):
            train = np.arange(40) % 5 != fold
            center = y[train].mean()
            row = []
            for scale in (x[train].std(0), x.std(0)):
                z = (x - x[train].mean(0)) / scale
                w = ridge(z[train], y[train] - center, 10)
                row.append(((z[~train] @ w + center - y[~train]) ** 2).mean())
            errors.append(row)
    print("scaling, train then global", np.mean(errors, axis=0))

    rng = np.random.default_rng(0)
    m, y, _ = inv.load()
    test, target, _ = inv.load(5000, 99)
    x, z = inv.featurize(m), inv.featurize(test)

    def error(rows: np.ndarray) -> float:
        w = np.linalg.lstsq(x[rows], y[rows])[0]
        return float(np.mean((z @ w - target)**2))

    print("retain 32", np.median([error(rng.choice(36, 32, replace=False)) for _ in range(200)]))
    orders = [rng.permutation(len(y)) for _ in range(200)]
    print("prefix medians", [np.median([error(a[:n]) for a in orders]) for n in [28, 32, 36, 40, 60]])


def trees() -> None:
    import investigation07 as inv
    from forest import fit_forest, split_importance

    rows = []
    for seed in range(5):
        x, y, plant = inv.load(500, seed)
        z, target, new_plant = inv.load(2000, 100 + seed)
        rng = np.random.default_rng(seed)
        full = inv.fit(x, y, seed)

        def loss(a: np.ndarray, b: np.ndarray, leaf: int = 1) -> tuple[float, float]:
            model = fit_forest(a, y[:, None], trees=40, tries=2, min_leaf=leaf, seed=seed)
            return float(((model(b)[:, 0] - target)**2).mean()), float(split_importance(model.trees, a.shape[1])[-1])

        def shuffle(a: np.ndarray, b: np.ndarray, j: int, groups: np.ndarray) -> float:
            mixed = a.copy()
            for g in np.unique(groups):
                mask = groups == g
                mixed[mask, j] = rng.permutation(a[mask, j])
            return float(((full(mixed)[:, 0] - b)**2).mean() - ((full(a)[:, 0] - b)**2).mean())

        base = loss(x, z)[0]
        rand, rand_share = loss(np.c_[x[:, :5], rng.random(len(y))], np.c_[z[:, :5], rng.random(len(z))])
        no_serial = [0, 1, 2, 3, 5]
        binary = loss(np.c_[x[:, :5], x[:, 5] > 55000], np.c_[z[:, :5], z[:, 5] > 55000])[1]
        replaced = loss(np.c_[x[:, :4], plant, x[:, 5]], np.c_[z[:, :4], new_plant, z[:, 5]])[0]
        humid = rng.permutation(z[:, 2])
        zz = z.copy()
        zz[:, 2] = humid
        fewer = inv.fit(x[:, no_serial], y, seed)
        removed = loss(x[:, no_serial], z[:, no_serial])[0]
        rows.append([base, rand, loss(x[:, :5], z[:, :5])[0], removed, replaced,
                     shuffle(z, target, 4, new_plant), shuffle(z, target, 4, np.zeros(len(target))),
                     shuffle(x, y, 5, np.zeros(len(y))), shuffle(z, target, 5, np.zeros(len(target))),
                     rand_share, binary, loss(x, z, 20)[1],
                     ((full(zz)[:, 0] - target)**2).mean() - base,
                     ((fewer(zz[:, no_serial])[:, 0] - target)**2).mean() - removed])
    print("base random drop_ticket drop_serial plant within global train_ticket new_ticket random_share "
          "binary_share leaf_share humidity_full humidity_reduced")
    print(np.mean(rows, axis=0))


def router() -> None:
    from investigation08 import cross_validated, group_folds, load, predict, random_folds
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial.distance import cdist

    x, user, day, y = load()
    old = day < 60
    week = (day - 60) // 7
    distance = cdist(x, x)
    count, group = connected_components(distance < .7)
    known = np.isin(group, group[old])
    print("groups, overlap after gap", count, np.isin(group[(day >= 46) & old], group[day < 32]).sum())
    _, early = connected_components(distance[old][:, old] < .7)
    first_split = group_folds(early, 5, np.random.default_rng(0))
    print("training-only grouping", cross_validated(x[old], y[old], first_split))
    results = []
    for seed in range(3):
        rng = np.random.default_rng(seed)

        def score(train: np.ndarray, test: np.ndarray) -> np.ndarray:
            return predict(x[train], y[train], x[test], seed) == y[test]

        fixed = score(old, ~old)
        print("seed, week, rows, known, correct known, correct total")
        for w in range(4):
            test = week == w
            frozen = fixed[test[~old]]
            print(seed, w + 1, test.sum(), known[test].sum(), frozen[known[test]].sum(), frozen.sum())
            if w == 0:
                continue
            prior = week < w
            exclude = prior & ~np.isin(group, group[test])
            matched = rng.choice(np.flatnonzero(prior), exclude.sum(), replace=False)
            fresh = ~np.isin(group[test], group[prior])
            update = score(prior, test)
            results.append([frozen.mean(), update.mean(), score(exclude, test).mean(),
                            score(matched, test).mean(), frozen[fresh].mean(), update[fresh].mean()])
        print("time", *[score(day < cut, (day >= 46) & old).mean() for cut in [46, 32]])
    print("fixed updated excluded matched fresh_fixed fresh_updated", np.mean(results, axis=0))

    print("age random/grouped, coin random/grouped, then random/user/group/first")
    for seed in range(3):
        rng = np.random.default_rng(seed)
        coin = rng.integers(2, size=count)[group]
        random = random_folds(len(x), 5, rng)
        grouped = group_folds(group, 5, rng)
        for label in (old.astype(int), coin):
            print(seed, *[cross_validated(x, label, fold) for fold in (random, grouped)])
        first = np.unique(group[old], return_index=True)[1]
        folds = (random_folds(old.sum(), 5, rng), group_folds(user[old], 5, rng),
                 group_folds(group[old], 5, rng))
        print(*[cross_validated(x[old], y[old], fold) for fold in folds],
              cross_validated(x[first], y[first], random_folds(len(first), 5, rng)))


if __name__ == "__main__":
    {"6": linear, "7": trees, "8": router}[sys.argv[1]]()
