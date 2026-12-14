import ast
import inspect
import time

import numpy as np
import pytest


def names_in(module) -> set[str]:
    tree = ast.walk(ast.parse(inspect.getsource(module)))
    return {str(getattr(n, "attr", getattr(n, "id", getattr(n, "module", getattr(n, "name", ""))))) for n in tree}


# ---------------------------------------------------------------- 6.2
def refit_without(x, y, i, lam):
    rest = np.arange(len(x)) != i
    mean = x[rest].mean(axis=0)
    c = x[rest] - mean
    w = np.linalg.solve(c.T @ c + lam * np.eye(x.shape[1]), c.T @ y[rest])
    return y[i] - y[rest].mean() - (x[i] - mean) @ w


@pytest.mark.parametrize("n, d", [(25, 4), (12, 30)])
def test_ex2_leave_one_out(n, d):
    from ex2_leave_one_out import leave_one_out

    rng = np.random.default_rng(0)
    x = rng.normal(size=(n, d)) * np.linspace(0.5, 3, d) + 5
    y = x[:, 0] - 2 * x[:, 1] + 50 + rng.normal(size=n)
    strengths = [5.0, 0.3, 200.0]  # in any order
    want = [[refit_without(x, y, i, lam) for i in range(n)] for lam in strengths]
    np.testing.assert_allclose(leave_one_out(x, y, strengths), want, rtol=1e-6)


def test_ex2_one_decomposition_is_enough():
    from ex2_leave_one_out import leave_one_out

    rng = np.random.default_rng(1)
    x, y = rng.normal(size=(3000, 40)), rng.normal(size=3000)
    start = time.perf_counter()
    out = leave_one_out(x, y, np.logspace(-2, 4, 30))
    assert out.shape == (30, 3000) and time.perf_counter() - start < 2.0, "do not refit"


# ---------------------------------------------------------------- 6.3
def test_ex3_add_and_remove():
    from ex3_online_ridge import OnlineRidge

    rng = np.random.default_rng(0)
    x, y, lam = rng.normal(size=(30, 6)), rng.normal(size=30), 0.7
    model = OnlineRidge(6, lam)
    np.testing.assert_allclose(model.weights(), np.zeros(6))

    def direct(rows):
        return np.linalg.solve(x[rows].T @ x[rows] + lam * np.eye(6), x[rows].T @ y[rows])

    for i in range(30):
        before = x[i].copy()
        model.add(x[i], y[i])
        np.testing.assert_array_equal(x[i], before)
        np.testing.assert_allclose(model.weights(), direct(np.arange(i + 1)), atol=1e-9)
    for i in (3, 17, 0, 29):
        model.remove(x[i], y[i])
    np.testing.assert_allclose(model.weights(), direct(np.setdiff1d(np.arange(30), [3, 17, 0, 29])), atol=1e-9)
    two = [OnlineRidge(6, lam), OnlineRidge(6, lam)]  # models must not share their state
    two[0].add(x[0], y[0])
    np.testing.assert_allclose(two[1].weights(), np.zeros(6))
    two[0].remove(x[0], y[0])  # empty again, and still usable
    two[0].add(x[1], y[1])
    np.testing.assert_allclose(two[0].weights(), direct([1]), atol=1e-9)


def test_ex3_never_solves_again():
    import ex3_online_ridge

    model = ex3_online_ridge.OnlineRidge(400, 1.0)
    x, start = np.random.default_rng(0).normal(size=(300, 400)), time.perf_counter()
    for row in x:
        model.add(row, 1.0)
    assert time.perf_counter() - start < 3.0 and np.isfinite(model.weights()).all()
    used = names_in(ex3_online_ridge) & {"solve", "inv", "pinv", "lstsq", "svd", "eigh", "cho_solve", "append", "vstack"}
    assert not used, f"each call must cost O(D^2), and no row is stored: found {used}"


# ---------------------------------------------------------------- 6.4
def elastic_problem(seed=0):
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(60, 1))
    x = 0.7 * base + rng.normal(size=(60, 20))  # correlated columns
    x[:, 7] = 0.0
    y = x[:, :3] @ [3.0, -2.0, 1.0] + rng.normal(size=60)
    return x, y, np.abs(x.T @ y).max()


@pytest.mark.parametrize("ratio", [1.0, 0.4])
def test_ex4_every_solution_is_optimal(ratio):
    from ex4_elastic_net import elastic_net_path

    x, y, top = elastic_problem()
    strengths = np.geomspace(1.01 * top / ratio, 0.01 * top, 12)
    x0, y0 = x.copy(), y.copy()
    path, sweeps = elastic_net_path(x, y, strengths, ratio)
    np.testing.assert_array_equal(x, x0)
    np.testing.assert_array_equal(y, y0)
    assert np.shape(path) == (12, 20) and len(sweeps) == 12
    assert (path[0] == 0).all() and (path[:, 7] == 0).all()
    assert 0 < (path[5] == 0).sum() < 19, "the first penalty gives exact zeros"
    for s, w in zip(strengths, path):
        pull = x.T @ (y - x @ w) - s * (1 - ratio) * w  # minus the slope of everything except the corners
        on = w != 0
        np.testing.assert_allclose(pull[on], s * ratio * np.sign(w[on]), atol=1e-5)
        assert (np.abs(pull[~on]) <= s * ratio + 1e-5).all()


def test_ex4_counts_sweeps_and_obeys_tol():
    from ex4_elastic_net import elastic_net_path

    # two separate columns: the first strength gives zeros at once, the second needs one sweep and one more to see that it is done
    path, sweeps = elastic_net_path(np.eye(2), np.array([2.0, 1.0]), np.array([3.0, 0.5]), 1.0)
    np.testing.assert_allclose(path, [[0, 0], [1.5, 0.5]])
    assert list(sweeps) == [1, 2]
    x, y, top = elastic_problem()
    loose, tight = (elastic_net_path(x, y, np.array([0.01 * top]), 1.0, tol=tol)[1][0] for tol in (0.1, 1e-8))
    assert loose < tight


def test_ex4_warm_starts_save_work():
    from ex4_elastic_net import elastic_net_path

    x, y, top = elastic_problem(1)
    strengths = np.geomspace(top, 0.01 * top, 60)
    _, warm = elastic_net_path(x, y, strengths, 0.9, tol=1e-4)
    cold = [elastic_net_path(x, y, strengths[i : i + 1], 0.9, tol=1e-4)[1][0] for i in range(60)]
    assert sum(warm) < 0.85 * sum(cold), f"{sum(warm)} sweeps, and {sum(cold)} when each strength starts from 0"


# ---------------------------------------------------------------- 6.5
def softmax(s):
    e = np.exp(s - s.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def test_ex5_gradient_is_zero():
    from ex5_softmax import fit_softmax

    rng = np.random.default_rng(0)
    centers = rng.normal(size=(4, 5)) * 1.5
    labels = rng.choice(4, size=300, p=[0.6, 0.2, 0.15, 0.05])  # unequal classes
    x = centers[labels] + rng.normal(size=(300, 5)) + 3.0
    w, b = fit_softmax(x, labels, 4, lam=2.0)
    assert w.shape == (5, 4) and b.shape == (4,)
    wrong = softmax(x @ w + b) - np.eye(4)[labels]
    np.testing.assert_allclose(x.T @ wrong + 2.0 * w, 0, atol=1e-3)
    np.testing.assert_allclose(wrong.sum(axis=0), 0, atol=1e-3)


def test_ex5_one_feature():
    from ex5_softmax import fit_softmax

    w, b = fit_softmax(np.array([[0.0], [1.0], [2.0]]), np.array([0, 1, 0]), 2, lam=1.0)
    assert np.shape(w) == (1, 2) and np.shape(b) == (2,)


def test_ex5_huge_scores_do_not_overflow():
    from ex5_softmax import fit_softmax

    x = np.array([[1000.0, 0.0], [900.0, 1.0], [-1000.0, 0.0], [-900.0, 1.0], [0.0, 2.0], [1.0, 2.0]])
    labels = np.array([0, 0, 1, 1, 0, 1])
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        w, b = fit_softmax(x, labels, 2, lam=0.1)
    wrong = softmax(x @ w + b) - np.eye(2)[labels]
    np.testing.assert_allclose(x.T @ wrong + 0.1 * w, 0, atol=1e-3)


# ---------------------------------------------------------------- 6.6
def tuning_data():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(30, 3)) * [1.0, 20.0, 0.1] + [0.0, 5.0, 1.0]
    y = x @ [1.0, 0.1, -10.0] + 40 + rng.normal(size=30)
    return x, y, np.repeat([0, 1, 2], [14, 10, 6])


def test_ex6_intercept_is_free():
    from ex6_broken_tuning import tune_and_fit

    x, y, fold = tuning_data()
    scores, w, b = tune_and_fit(x, y, fold, [3.0])
    moved, w2, b2 = tune_and_fit(x, y + 1000, fold, [3.0])
    np.testing.assert_allclose(moved, scores)  # adding 1000 to every target must change the intercept only
    np.testing.assert_allclose(w2, w)
    assert b2 - b == pytest.approx(1000)


def test_ex6_final_model_uses_every_row():
    from ex6_broken_tuning import tune_and_fit

    x, y, fold = tuning_data()
    scores, w, b = tune_and_fit(x, y, fold, [0.5, 500.0])
    assert scores[0] < scores[1]
    residual = y - x @ w - b
    z = (x - x.mean(axis=0)) / x.std(axis=0)
    assert residual.sum() == pytest.approx(0, abs=1e-8)
    np.testing.assert_allclose(z.T @ residual, 0.5 * w * x.std(axis=0), atol=1e-8)
    _, w2, b2 = tune_and_fit(x, y, fold, [500.0, 0.5])  # the best strength is now the last one
    np.testing.assert_allclose([*w2, b2], [*w, b])


def test_ex6_held_out_rows_stay_unseen():
    from ex6_broken_tuning import tune_and_fit

    # one column, so the model of each fold fits in two lines
    x, y = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 50.0]), np.array([1.0, 1.0, 3.0, 2.0, 5.0, 4.0])
    fold, squared = np.array([0, 0, 1, 1, 1, 2]), []
    for k in range(3):
        a, t = x[fold != k], y[fold != k]
        slope = ((a - a.mean()) / a.std()) @ (t - t.mean()) / (len(a) + 2.0)
        squared += list((t.mean() + slope * (x[fold == k] - a.mean()) / a.std() - y[fold == k]) ** 2)
    scores, _, _ = tune_and_fit(x[:, None], y, fold, [2.0])
    np.testing.assert_allclose(scores, [np.mean(squared)])


# ---------------------------------------------------------------- 6.7
def test_ex7_same_as_explicit_features():
    from ex7_unseen_features import quadratic_ridge

    rng = np.random.default_rng(0)
    x, y, x_new = rng.normal(size=(15, 4)), rng.normal(size=15), rng.normal(size=(7, 4))

    def phi(a):
        i, j = np.triu_indices(4, k=1)
        return np.column_stack([np.ones(len(a)), np.sqrt(2) * a, a**2, np.sqrt(2) * a[:, i] * a[:, j]])

    f = phi(x)
    for lam in (0.1, 10.0):
        w = np.linalg.solve(f.T @ f + lam * np.eye(15), f.T @ y)
        np.testing.assert_allclose(quadratic_ridge(x, y, x_new, lam), phi(x_new) @ w, rtol=1e-7)


def test_ex7_millions_of_features():
    from ex7_unseen_features import quadratic_ridge

    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 3000))
    start = time.perf_counter()
    pred = quadratic_ridge(x, rng.normal(size=200), x[:50], 1.0)
    assert pred.shape == (50,) and np.isfinite(pred).all()
    assert time.perf_counter() - start < 3.0, "never build the features"


# ---------------------------------------------------------------- challenge
def contest(world):
    """Return training data, new inputs, the part of the new targets that can be predicted, and the variance of the noise."""
    rng = np.random.default_rng({"few": 11, "many": 23, "messy": 33}[world])
    if world == "few":  # 6 useful columns of 150
        n, d, w = 100, 150, np.zeros(150)
        w[rng.permutation(150)[:6]] = [2, -2, 1.5, -1.5, 1, 1]
        x = rng.normal(size=(n + 3000, d))
    elif world == "many":  # many noisy views of 30 hidden numbers: every column helps a little
        n, d, w = 100, 200, None
        z = rng.normal(size=(n + 3000, 30))
        x = 2 / np.sqrt(30) * z @ rng.normal(size=(30, d)) + rng.normal(size=(n + 3000, d))
        truth = z @ rng.choice([-1, 1], size=30) * np.sqrt(8 / 30)
    else:  # a constant column, wild units, a target far from 0, and not many more rows than columns
        n, d, w = 80, 60, rng.normal(size=60) * 0.4
        x = rng.normal(size=(n + 3000, d))
    if w is not None:
        truth = x @ w
    if world == "messy":
        x = x * np.logspace(-4, 4, d) + 10
        x[:, 5] = 7.0
        truth = truth + 5000
    y = truth + rng.normal(size=len(x))
    return x[:n], y[:n], x[n:], truth[n:]


@pytest.mark.parametrize("world, limit", [("few", 2.0), ("many", 2.6), ("messy", 4.3)])
def test_challenge_blind_contest(world, limit):
    import challenge06

    used = names_in(challenge06) & {"shrinkage", "logit", "risk", "sklearn", "ex4_elastic_net", "ex2_leave_one_out"}
    assert not used, f"write it yourself: found {used}"
    x, y, x_new, truth = contest(world)
    start = time.perf_counter()
    pred = challenge06.fit_predict(x.copy(), y.copy(), x_new.copy())
    assert time.perf_counter() - start < 30
    assert np.shape(pred) == (3000,)
    error = ((pred - truth) ** 2).mean() + 1.0  # the noise has variance 1
    assert error < limit, f"error on new data {error:.2f}, limit {limit}"
