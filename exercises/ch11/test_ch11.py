"""Separate slow answers, changed futures, and worlds whose rule is known."""
import ast
import inspect
import json
import math
import time
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("sklearn", reason="Chapter 11 needs scikit-learn: python -m pip install pandas scikit-learn")


def imports_of(module) -> set[str]:
    """Names imported anywhere in the file."""
    names = set()
    for node in ast.walk(ast.parse(Path(inspect.getsourcefile(module)).read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names |= {a.name for a in node.names}
        if isinstance(node, ast.ImportFrom):
            names |= {f"{node.module}.{a.name}" for a in node.names}
    return names


# ---------------------------------------------------------------- 11.2
def test_ex2_refits():
    from ex2_refits import refits

    rng = np.random.default_rng(0)
    small = np.array([0, 1, 2], dtype=np.uint8)
    assert [w for w, _, _ in refits(small, np.array([1.0, 2.0, 3.0]), 0, 1)] == [1, 2]
    assert refits(np.array([], dtype=int), np.array([]), 0, 1) == []
    seen = 0
    for _ in range(300):
        n = int(rng.integers(1, 40))
        origin = rng.integers(-3, 12, size=n)
        published = origin + rng.integers(1, 9, size=n) + rng.choice([0.0, 0.5], size=n)
        published[rng.random(n) < 0.2] = np.nan
        first, every = int(rng.integers(-2, 14)), int(rng.integers(1, 5))
        before = origin.copy(), published.copy()
        got = refits(origin, published, first, every)
        want, week = [], first
        while week <= origin.max():
            train = [i for i in range(n) if published[i] <= week]
            test = [i for i in range(n) if week <= origin[i] < week + every and not math.isnan(published[i])]
            if train and test:
                want.append((week, train, test))
            week += every
        assert [(w, list(a), list(b)) for w, a, b in got] == want
        assert np.array_equal(before[0], origin) and np.array_equal(before[1], published, equal_nan=True)
        seen += len(want)
    assert seen > 300


# ---------------------------------------------------------------- 11.3
def by_rule(x, y, name, smooth):
    mine = [t for c, t in zip(x, y) if c == name]
    return (sum(mine) + smooth * np.mean(y)) / (len(mine) + smooth) if mine else np.mean(y)


def test_ex3_new_rows():
    from ex3_target_mean import TargetMean

    x, y = np.array(["a", "b", "a", "c", "a", "b"]), np.array([1.0, 5, 3, 10, 2, 0])
    for smooth in (0.0, 1.0, 7.5):
        model = TargetMean(smooth=smooth, folds=2).fit(x, y)
        want = [[by_rule(x, y, c, smooth)] for c in ("c", "a", "new", "b")]
        np.testing.assert_allclose(model.transform(np.array(["c", "a", "new", "b"])), want)
        again = TargetMean(smooth=smooth, folds=2)
        again.fit_transform(x[:, None], y)
        np.testing.assert_allclose(again.transform(np.array([["c"], ["a"], ["new"], ["b"]])), want)


def test_ex3_a_row_never_sees_its_own_target():
    from ex3_target_mean import TargetMean

    rng = np.random.default_rng(0)
    x, y = rng.choice(["a", "b", "c", "d"], size=43), rng.normal(size=43)
    x[7] = "e"  # alone in its category: it gets the overall mean of the OTHER parts
    start = TargetMean(smooth=3.0, folds=5, seed=4).fit_transform(x, y)
    assert start.shape == (43, 1)
    same_part = np.zeros((43, 43), dtype=bool)
    for i in range(43):
        changed = y.copy()
        changed[i] += 100
        moved = TargetMean(smooth=3.0, folds=5, seed=4).fit_transform(x, changed)[:, 0] != start[:, 0]
        assert not moved[i], "the number of a row contains its own target"
        same_part[i] = ~moved
    parts = {tuple(row) for row in same_part}
    assert len(parts) == 5 and sorted(map(sum, parts)) == [8, 8, 9, 9, 9], "parts of nearly equal size, and also the overall mean from the others"
    for i in range(43):
        others = ~same_part[i]
        assert start[i, 0] == pytest.approx(by_rule(x[others], y[others], x[i], 3.0))
    two = TargetMean(smooth=0.0, folds=2, seed=1).fit_transform(np.array(["a"] * 10), np.arange(10.0))
    assert len(np.unique(two)) == 2, "folds is not used"
    assert not np.array_equal(start, TargetMean(smooth=3.0, folds=5, seed=5).fit_transform(x, y)), "the seed is not used"


def test_ex3_inside_a_pipeline():
    import ex3_target_mean
    from ex3_target_mean import TargetMean
    from sklearn.base import clone
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import make_pipeline

    assert not any("TargetEncoder" in name for name in imports_of(ex3_target_mean))
    rng = np.random.default_rng(1)
    x, y = rng.choice([f"c{k}" for k in range(150)], size=(400, 1)), rng.normal(size=400)  # the category says nothing
    model = make_pipeline(TargetMean(smooth=1.0), LinearRegression()).fit(x, y)
    assert abs(model[-1].coef_[0]) < 0.35, "with its own targets in the column, the model trusts it"
    twin = clone(TargetMean(smooth=2.0, folds=3, seed=9))
    assert (twin.smooth, twin.folds, twin.seed) == (2.0, 3, 9)


# ---------------------------------------------------------------- 11.4
def test_ex4_the_gain():
    from ex4_relative_gain import relative_gain

    date = np.array([7, 3, 7, 3, 3, 9])
    real = np.zeros(6)
    base, model = np.array([4.0, 1, 2, 1, -1, 2]), np.array([1.0, 1, -1, 1, 1, 0])
    gain, low, high = relative_gain(date, real, base, model, block=1, rounds=500)  # means by date: base 1, 3, 2, model 1, 1, 0
    assert gain == pytest.approx(1 - 2 / 6) and low <= gain <= high
    assert relative_gain(date, real, base, base, block=2)[0:3] == (0.0, 0.0, 0.0)
    for kind in (np.uint8, np.int8):
        far = 100 if kind is np.int8 else 0  # differences that do not fit into the type
        found = relative_gain(np.array([0, 1]), *(np.array([v, v], dtype=kind) for v in (-far, far or 2, far or 1)), block=1)
        assert found == pytest.approx((0.0, 0.0, 0.0) if far else (0.5, 0.5, 0.5))
    for kind in (np.int64, np.uint64):  # a float cannot tell 2**60 from 2**60 + 1
        large = np.array([2**60] * 2, dtype=kind)
        found = relative_gain(np.array([0, 1]), large, np.array([2**60 + 2] * 2), np.array([2**60 + 1] * 2), block=1)
        assert found == pytest.approx((0.5, 0.5, 0.5))
    one = relative_gain(date, real, base, base / 2, block=2)
    assert one == pytest.approx((0.5, 0.5, 0.5)), "both systems must be drawn on the same dates"
    assert relative_gain(date, real, base, model, block=3) == pytest.approx((gain, gain, gain)), "a circle of all dates is always the whole"


def test_ex4_every_sample_of_a_small_case():
    """Three dates and blocks of two: nine equally likely samples, so the two quantiles are the smallest and the largest."""
    from ex4_relative_gain import relative_gain

    rng = np.random.default_rng(2)
    for _ in range(8):
        base, model = rng.uniform(1, 9, size=3), rng.uniform(1, 9, size=3)
        ways = [[a, (a + 1) % 3, b] for a in range(3) for b in range(3)]
        values = [1 - model[w].sum() / base[w].sum() for w in ways]
        _, low, high = relative_gain(np.array([5, 6, 9]), np.zeros(3), base, model, block=2, rounds=3000)
        assert (low, high) == pytest.approx((min(values), max(values)))


def test_ex4_the_interval():
    from ex4_relative_gain import relative_gain

    rng = np.random.default_rng(0)
    shock = np.repeat(rng.normal(size=20), 6)
    date = np.repeat(np.arange(120), rng.integers(1, 9, size=120))
    base = 5 + rng.normal(size=len(date))
    model = base * (0.9 + 0.3 * shock[date])
    order = rng.permutation(len(date))
    args = (10 * date[order] - 500, np.zeros(len(date)), base[order], model[order])

    a = np.array([abs(model[date == d]).mean() for d in range(120)])
    b = np.array([abs(base[date == d]).mean() for d in range(120)])
    for block in (1, 7, 12):
        draws = []
        for _ in range(12_000):
            days = np.concatenate([(rng.integers(120) + np.arange(block)) % 120 for _ in range(-(-120 // block))])[:120]
            draws.append(1 - a[days].sum() / b[days].sum())
        want = np.quantile(draws, [0.025, 0.975])
        gain, low, high = relative_gain(*args, block=block, rounds=20_000)
        assert gain == pytest.approx(1 - a.sum() / b.sum())
        assert np.allclose([low, high], want, atol=0.045 * (want[1] - want[0])), block
    assert relative_gain(*args, block=5, seed=1) == relative_gain(*args, block=5, seed=1) != relative_gain(*args, block=5, seed=2)
    start = time.perf_counter()
    relative_gain(*args, block=5, rounds=20_000)
    assert time.perf_counter() - start < 2.5


# ---------------------------------------------------------------- 11.5
def usage(seed: int, weeks: int = 60, teams: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.exp(4 + np.cumsum(rng.normal(0, 0.1, size=(weeks, teams)), axis=0))


@pytest.mark.parametrize("lead,delay", [(4, 2), (1, 0), (3, 5), (2, 1)])
def test_ex5_the_future_changes_nothing(lead, delay):
    from ex5_broken_backtest import backtest

    hours, first = usage(lead), 30
    start = backtest(hours, lead, delay, first)
    assert list(start) == list(range(first, 60 - lead))
    for t in (30, 41, 60 - lead - 1):
        other = hours.copy()
        other[t - delay + 1:] = usage(99)[t - delay + 1:]
        assert np.allclose(backtest(other, lead, delay, first)[t], start[t], rtol=1e-12), f"the forecast of week {t} knows the future"


def test_ex5_uses_all_that_is_known():
    from ex5_broken_backtest import backtest

    hours, lead, delay = usage(5), 3, 2
    y, found = np.log(hours), backtest(hours, lead, delay, 25)
    for t in (25, 40, 56):
        rows, targets = [], []
        for k in range(4 + delay, t - lead - delay + 1):
            n = k - delay
            rows += [[y[n, j] - y[n - 1, j], y[n, j] - y[n - 4, j]] for j in range(7)]
            targets += [y[k + lead, j] - y[n, j] for j in range(7)]
        rows, targets = np.array(rows), np.array(targets)
        mean, scale = rows.mean(axis=0), rows.std(axis=0)
        z = (rows - mean) / scale
        w = np.linalg.solve(z.T @ z + 10 * np.eye(2), z.T @ (targets - targets.mean()))
        n = t - delay
        now = np.column_stack([y[n] - y[n - 1], y[n] - y[n - 4]])
        want = hours[n] * np.exp((now - mean) / scale @ w + targets.mean())
        assert np.allclose(found[t], want), f"week {t}: a row that is known was not used, or the model changed"


# ---------------------------------------------------------------- 11.6
def test_ex6_same_forecast_without_the_library():
    pd = pytest.importorskip("pandas")
    from demand import NUMBERS
    from ex6_ridge_as_numbers import forecast, to_json
    from models import ridge_pipeline

    rng = np.random.default_rng(0)
    for seed in range(6):
        table = pd.DataFrame(rng.normal(3, 10.0 ** rng.integers(-3, 4, size=5), size=(80, 5)), columns=NUMBERS)
        table["kind"] = rng.choice(["data", "é\"x", "support"][: 1 + seed % 3], size=80)
        table.iloc[rng.integers(0, 80, 9), rng.integers(0, 4, 9)] = np.nan
        if seed == 2:
            table["change_4"] = 7.0  # a constant column
        model = ridge_pipeline(alpha=10.0 ** (seed - 2)).fit(table, rng.normal(size=80))
        text = to_json(model)
        assert "NaN" not in text and json.loads(text) and isinstance(text, str) and "pickle" not in text
        new = table.sample(20, random_state=seed).reset_index(drop=True)
        new.loc[:3, "kind"] = "robotics"
        new.loc[2:6, NUMBERS[seed % 5]] = np.nan
        rows = new.assign(other=1).to_dict("records")
        rows[5][NUMBERS[seed % 5]] = None
        want = model.predict(new)
        got = forecast(text, rows)
        assert isinstance(got, np.ndarray) and np.allclose(got, want, rtol=1e-9, atol=1e-9)
        assert np.allclose(forecast(text, rows[::-1]), want[::-1], rtol=1e-9, atol=1e-9) and len(forecast(text, [])) == 0
    for empty in (NUMBERS[0], NUMBERS[2]):  # nobody ever had a value here: the pipeline drops the column
        table = pd.DataFrame({n: [1.0, 2.0, 3.0] for n in NUMBERS}).assign(kind=["a", "b", "b"], **{empty: np.nan})
        with pytest.warns(UserWarning):
            model = ridge_pipeline(alpha=1.0).fit(table, [1.0, 7.0, 4.0])
            new = pd.concat([table, table.assign(kind="new", **{empty: 5.0, NUMBERS[1]: np.nan})], ignore_index=True)
            want = model.predict(new)
        assert np.allclose(forecast(to_json(model), new.to_dict("records")), want, rtol=1e-9, atol=1e-9)
    used = {n.id for n in ast.walk(ast.parse(inspect.getsource(forecast))) if isinstance(n, ast.Name)}
    assert not used & {"Pipeline", "Ridge", "sklearn", "pickle", "pd", "eval", "exec"}


# ---------------------------------------------------------------- 11.8
def pinball(w, x, y, q):
    e = y - x @ w[:-1] - w[-1]
    return np.where(e > 0, q * e, (q - 1) * e).sum()


def test_ex8_quantile_fit():
    from ex8_capacity import quantile_fit

    rng = np.random.default_rng(0)
    assert quantile_fit(np.zeros((5, 1)), np.array([1.0, 2, 3, 4, 100]), 0.5)[-1] == pytest.approx(3)
    for q in (0.1, 0.5, 0.9):
        for _ in range(6):
            x = rng.normal(size=(60, 2))
            y = x @ [1.0, -2.0] + rng.exponential(2.0, size=60) - 4
            w = quantile_fit(x, y, q)
            assert w.shape == (3,)
            best = pinball(w, x, y, q)
            for step in (1e-3, 0.1, 1.0):
                for _ in range(30):
                    assert best <= pinball(w + step * rng.normal(size=3), x, y, q) + 1e-7
            below = (y < x @ w[:-1] + w[-1] - 1e-9).mean()
            assert abs(below - q) <= 3 / 60 + 1e-9
    x = rng.normal(size=(2000, 10))
    start = time.perf_counter()
    quantile_fit(x, x.sum(axis=1) + rng.normal(size=2000), 0.8)
    assert time.perf_counter() - start < 8


def test_ex8_capacity():
    from ex8_capacity import capacity

    rng = np.random.default_rng(1)
    x = rng.uniform(0, 1, size=(800, 1))
    y = 10 + 5 * x[:, 0] + rng.gamma(2.0, 2.0, size=800)
    new = np.array([[0.0], [0.5], [1.0]])
    for shortage, idle in ((9.0, 1.0), (1.0, 1.0), (1.0, 4.0)):
        real = 10 + 5 * new[:, :1] + rng.gamma(2.0, 2.0, size=(3, 40_000))
        bought = capacity(x, y, new, shortage, idle)

        def cost(amount):
            return (shortage * np.maximum(real - amount[:, None], 0) + idle * np.maximum(amount[:, None] - real, 0)).mean()

        best = min(cost(10 + 5 * new[:, 0] + c) for c in np.linspace(0, 14, 71))
        assert cost(bought) < 1.05 * best
        assert np.allclose(bought, capacity(x, y, new, 10 * shortage, 10 * idle), atol=1e-6)
    assert (capacity(x, y - 40, new, 1.0, 1.0) == 0).all(), "nobody can buy less than nothing"


# ---------------------------------------------------------------- the stream challenge
def past(world: str, rng: np.random.Generator, months: int) -> np.ndarray:
    level = np.exp(rng.normal(4, 1, size=30))
    t = np.arange(months)[:, None]
    noise = rng.normal(0, 0.05, size=(months, 30))
    if world == "random walk":
        logs = np.cumsum(rng.normal(0, 0.08, size=(months, 30)), axis=0)
    elif world == "season":
        shape = rng.normal(0, 0.35, size=(12, 30))
        logs = shape[(t[:, 0] + 5) % 12] + noise
    elif world == "level":
        logs = 5 * noise
    else:
        logs = rng.uniform(0.03, 0.05, size=30) * t + noise
    return level * np.exp(logs)


@pytest.mark.parametrize("world,limit", [("random walk", 1.04), ("season", 0.40), ("level", 0.85), ("trend", 0.60)])
def test_challenge(world, limit):
    import challenge11
    from challenge11 import forecast

    assert not any(name.split(".")[0] in {"sklearn", "statsmodels", "models", "backtest", "blocks", "demand"} for name in imports_of(challenge11))
    rng = np.random.default_rng(["random walk", "season", "level", "trend"].index(world))
    mine = base = 0.0
    start = time.perf_counter()
    for _ in range(60):
        months, distance = int(rng.integers(60, 121)), int(rng.integers(1, 7))
        table = past(world, rng, months + distance)
        history = table[:months].copy()
        guess = forecast(history, distance)
        assert guess.shape == (30,) and np.array_equal(history, table[:months])
        mine += abs(guess / table[-1] - 1).mean()
        base += abs(table[months - 1] / table[-1] - 1).mean()
    assert mine / base < limit, f"error {mine / base:.2f} of that of the last value"
    assert time.perf_counter() - start < 30
