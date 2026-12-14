import ast
import inspect
import time

import numpy as np
import pytest


def names_in(module) -> set[str]:
    tree = ast.walk(ast.parse(inspect.getsource(module)))
    return {str(getattr(n, "attr", getattr(n, "id", getattr(n, "module", getattr(n, "name", ""))))) for n in tree}


def sigmoid(s: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-s))


# ---------------------------------------------------------------- 8.2
def auc_by_pairs(score, y, weight):
    win = (score[:, None] > score) + 0.5 * (score[:, None] == score)
    pairs = np.outer(weight * y, weight * (1 - y))
    return (win * pairs).sum() / pairs.sum()


@pytest.mark.parametrize("seed", range(8))
def test_ex2_auc_against_all_pairs(seed):
    from ex2_auc_groups import weighted_auc

    rng = np.random.default_rng(seed)
    n = int(rng.integers(3, 60))
    score = rng.integers(0, 6, size=n) / 3 - 1 if seed % 2 else rng.normal(size=n)  # many ties, or none
    y = np.r_[0, 1, rng.integers(0, 2, size=n - 2)]
    weight = np.r_[1, 2, rng.integers(0, 4, size=n - 2)]
    before = (score.copy(), y.copy(), weight.copy())
    assert weighted_auc(score, y, weight) == pytest.approx(auc_by_pairs(score, y, weight))
    assert weighted_auc(score, y, np.ones(n)) == pytest.approx(auc_by_pairs(score, y, np.ones(n)))
    assert weighted_auc(score, y, weight / 7) == pytest.approx(auc_by_pairs(score, y, weight))  # weights need not be whole
    for a, b in zip(before, (score, y, weight)):
        np.testing.assert_array_equal(a, b)


def grouped_scores(groups, per, seed, shared=1.5):
    """Rows of one group share their label and a part of their score."""
    rng = np.random.default_rng(seed)
    size = rng.integers(1, 2 * per, size=groups)
    g = np.repeat(np.arange(groups), size)
    y = rng.integers(0, 2, size=groups)[g]
    score = 1.2 * y + shared * rng.normal(size=groups)[g] + 0.5 * rng.normal(size=len(g))
    order = rng.permutation(len(g))
    return score[order], y[order], 1000 - 7 * g[order]


def test_ex2_interval_respects_the_groups():
    from ex2_auc_groups import auc_interval

    score, y, group = grouped_scores(150, 8, seed=0)
    auc, low, high = auc_interval(score, y, group, rounds=600)
    assert auc == pytest.approx(auc_by_pairs(score, y, np.ones(len(y))))
    # the truth, from many new data sets of the same kind: the 95% range of the AUC is about 0.16 wide
    spread = np.array([auc_by_pairs(s, t, np.ones(len(t))) for s, t, _ in (grouped_scores(150, 8, 100 + k) for k in range(40))]).std()
    assert 0.65 * 3.92 * spread < high - low < 1.45 * 3.92 * spread, "a bootstrap over rows gives a much narrower interval"
    assert low < auc < high
    assert auc_interval(score, y, group, rounds=100, seed=3) == auc_interval(score, y, group, rounds=100, seed=3)
    assert auc_interval(score, y, group, rounds=100, seed=3)[1:] != auc_interval(score, y, group, rounds=100, seed=4)[1:]
    _, low, high = auc_interval(score, y, group, rounds=1)
    assert low == pytest.approx(high)  # one sample, one value


def test_ex2_interval_with_few_groups():
    from ex2_auc_groups import auc_interval

    score, y, group = np.array([0.1, 0.9, 0.4, 0.3]), np.array([0, 1, 0, 1]), np.array([5, 9, 5, 9])
    auc, low, high = auc_interval(score, y, group, rounds=50)  # half of the samples have one class only
    assert auc == pytest.approx(0.75) and low == pytest.approx(0.75) and high == pytest.approx(0.75)


def test_ex2_is_fast():
    from ex2_auc_groups import auc_interval, weighted_auc

    score, y, group = grouped_scores(2000, 10, seed=1)
    start = time.perf_counter()
    auc_interval(score, y, group, rounds=1000)
    weighted_auc(np.random.default_rng(0).random(300_000), np.arange(300_000) % 2, np.ones(300_000))
    assert time.perf_counter() - start < 12.0, "no loop over the rows"


# ---------------------------------------------------------------- 8.3
def lumpy(seed, groups=200, classes=3):
    """Groups of 1 to 40 rows, most of them with one main class, and a rare class."""
    rng = np.random.default_rng(seed)
    size = np.minimum(rng.geometric(0.08, size=groups), 40)
    main = rng.choice(classes, size=groups, p=[0.55, 0.30, 0.15])
    group = np.repeat(rng.permutation(5 * groups)[:groups], size)
    y = np.where(rng.random(len(group)) < 0.85, np.repeat(main, size), rng.choice(classes, len(group), p=[0.55, 0.30, 0.15]))
    order = rng.permutation(len(y))
    return y[order], group[order]


def imbalance(y, fold, folds):
    """The largest relative error of a class count in a fold."""
    counts = np.array([np.bincount(y[fold == f], minlength=y.max() + 1) for f in range(folds)])
    return float(abs(counts / (counts.sum(axis=0) / folds) - 1).max())


def test_ex3_whole_groups_and_balanced_classes():
    from ex3_splitter import balanced_group_folds

    errors = []
    for seed in range(10):
        y, group = lumpy(seed)
        y0, g0 = y.copy(), group.copy()
        fold = np.asarray(balanced_group_folds(y, group, 5))
        np.testing.assert_array_equal(y, y0)
        np.testing.assert_array_equal(group, g0)
        assert fold.shape == y.shape and set(fold.tolist()) == set(range(5))
        for g in np.unique(group):
            assert len(set(fold[group == g].tolist())) == 1, "a group is cut in two"
        np.testing.assert_array_equal(fold, balanced_group_folds(y, group, 5))
        errors.append(imbalance(y, fold, 5))
    assert np.mean(errors) < 0.08, f"on average, the worst class count of a data set is {np.mean(errors):.0%} away from its target"


def test_ex3_the_rare_class_counts():
    from ex3_splitter import balanced_group_folds

    # 40 groups of class 0 with 50 rows, and 5 groups of class 1 with 2 rows: one per fold
    y, group = np.r_[np.zeros(2000, dtype=int), np.ones(10, dtype=int)], np.r_[np.arange(2000) // 50, 100 + np.arange(10) // 2]
    fold = np.asarray(balanced_group_folds(y, group, 5))
    assert np.bincount(fold[y == 1], minlength=5).tolist() == [2] * 5
    assert np.bincount(fold[y == 0], minlength=5).tolist() == [400] * 5


@pytest.mark.parametrize("folds", [2, 3, 7])
def test_ex3_other_numbers_of_folds_and_a_missing_class(folds):
    from ex3_splitter import balanced_group_folds

    y, group = lumpy(20 + folds, groups=400)
    y = np.where(y == 1, 0, y)  # class 1 has no rows
    fold = np.asarray(balanced_group_folds(y, -group, folds))
    assert sorted(set(fold.tolist())) == list(range(folds))
    for k in (0, 2):
        assert np.bincount(fold[y == k], minlength=folds) == pytest.approx((y == k).sum() / folds, rel=0.08)
    alone = np.asarray(balanced_group_folds(np.array([0, 2, 0]), np.array([4, -1, 9]), 3))  # one row per group, one group per fold
    assert alone.shape == (3,) and set(alone.tolist()) <= {0, 1, 2} and alone[0] != alone[2], "two rows of class 0, two folds"


def test_ex3_is_fast():
    from ex3_splitter import balanced_group_folds

    rng = np.random.default_rng(0)
    group = rng.integers(0, 20_000, size=200_000)
    start = time.perf_counter()
    balanced_group_folds(rng.integers(0, 4, size=200_000), group, 10)
    assert time.perf_counter() - start < 10.0, "count the classes of all groups at once"


# ---------------------------------------------------------------- 8.4
def band_cost(p, y, low, high, false_alarm, miss, ask):
    no, yes = p < low, p >= high
    return (miss * y[no].sum() + false_alarm * (1 - y[yes]).sum() + ask * (~no & ~yes).sum()) / len(p)


@pytest.mark.parametrize("seed", range(12))
def test_ex4_against_all_bands(seed):
    from ex4_ask_a_human import cheapest_band

    rng = np.random.default_rng(seed)
    p = rng.random(40).round(1 if seed % 2 else 6)  # with ties, and without
    y = (rng.random(40) < (p if seed % 3 else 1 - p)).astype(int)  # sometimes the scores are the wrong way round
    costs = [(1, 1, 0.2), (1, 10, 0.5), (5, 1, 0.3), (1, 1, 3.0)][seed % 4]
    low, high, cost = cheapest_band(p, y, *costs)
    limits = [*np.unique(p), np.inf]
    best = min(band_cost(p, y, a, b, *costs) for i, a in enumerate(limits) for b in limits[i:])
    assert low <= high and cost == pytest.approx(best)
    assert band_cost(p, y, low, high, *costs) == pytest.approx(cost), "the limits do not have the cost you return"
    if costs[2] == 3.0:
        assert low == high, "asking costs more than any mistake"


def test_ex4_many_small_cases():
    from ex4_ask_a_human import cheapest_band

    rng = np.random.default_rng(0)
    for _ in range(400):
        n = int(rng.integers(1, 9))
        p, y = rng.integers(0, 6, size=n) / 5, rng.integers(0, 2, size=n)  # no relation between score and label
        costs = (float(rng.integers(1, 4)), float(rng.integers(1, 4)), float(rng.choice([0.3, 0.7, 1.3])))
        low, high, cost = cheapest_band(p, y, *costs)
        limits = [*np.unique(p), np.inf]
        assert low <= high and cost == pytest.approx(band_cost(p, y, low, high, *costs))
        assert cost == pytest.approx(min(band_cost(p, y, a, b, *costs) for i, a in enumerate(limits) for b in limits[i:]))


def test_ex4_agrees_with_theory():
    from ex4_ask_a_human import cheapest_band

    rng = np.random.default_rng(0)
    p = rng.random(400_000)
    start = time.perf_counter()
    low, high, cost = cheapest_band(p, (rng.random(400_000) < p).astype(int), 1.0, 4.0, 0.4)
    assert time.perf_counter() - start < 5.0, "no loop over the rows"
    assert low == pytest.approx(0.1, abs=0.03) and high == pytest.approx(0.6, abs=0.04)


# ---------------------------------------------------------------- 8.5
def graded_answers(seed, texts=60, per=5):
    """Features and labels that rows of one text share, and a topic for each text that says nothing about new texts."""
    rng = np.random.default_rng(seed)
    t = np.repeat(np.arange(texts), per)
    t = np.r_[t, np.zeros(9, dtype=int), texts + np.arange(4)]  # one long text, and four with a single question
    texts += 4
    x = rng.normal(size=(texts, 12))[t] + 0.2 * rng.normal(size=(len(t), 12))
    y = (rng.random(len(t)) < sigmoid(x[:, 0] + 2 * rng.normal(size=texts)[t])).astype(float)
    order = rng.permutation(len(t))
    return x[order], rng.integers(0, 100, size=texts)[t][order], 7 * t[order] + 3, y[order]


def test_ex5_new_texts_in_the_test():
    from ex5_broken_report import evaluate

    for seed in range(5):
        x, topic, text, y = graded_answers(seed)
        part = np.asarray(evaluate(x, topic, text, y, seed=seed)["part"])
        assert set(part.tolist()) == {0, 1, 2, 3, 4}
        for t in np.unique(text):
            assert len(set(part[text == t].tolist())) == 1, "one text is in two parts"
    # the repaired version must still do its job
    rng = np.random.default_rng(0)
    topic = np.repeat(rng.integers(0, 6, size=200), 3)  # few topics, and the topic decides
    y, x = ((topic % 2) ^ (rng.random(600) < 0.1)).astype(float), rng.normal(size=(600, 3))
    runs = [evaluate(x, topic, np.arange(600) // 3, y, seed=seed) for seed in range(3)]
    assert min(r["accuracy"] for r in runs) > 0.8, "the topic shares are still needed"
    assert np.shape(runs[0]["p"]) == np.shape(runs[0]["part"]) == (600,)
    assert (np.asarray(runs[0]["part"]) != np.asarray(runs[1]["part"])).any(), "the seed does nothing"


def test_ex5_test_labels_do_not_reach_the_model():
    from ex5_broken_report import evaluate

    for seed in range(5):
        x, topic, text, y = graded_answers(seed)
        first = evaluate(x, topic, text, y, seed=seed)
        later = np.asarray(first["part"]) >= 3
        second = evaluate(x, topic, text, np.where(later, 1 - y, y), seed=seed)  # other labels outside the training rows
        np.testing.assert_allclose(second["p"], first["p"], err_msg="the probabilities depend on labels outside the training rows")


def test_ex5_test_labels_do_not_choose_the_threshold():
    from ex5_broken_report import evaluate

    moved = False
    for seed in range(12):
        x, topic, text, y = graded_answers(seed)
        first = evaluate(x, topic, text, y, seed=seed)
        part, p = np.asarray(first["part"]), np.asarray(first["p"])
        valid, test, t = part == 3, part == 4, first["threshold"]
        assert first["accuracy"] == pytest.approx(((p[test] >= t) == y[test]).mean())
        best = max(((p[valid] >= u) == y[valid]).mean() for u in np.append(np.unique(p[valid]), np.inf))
        # an independent choice on the validation rows must give the same score there
        assert ((p[valid] >= t) == y[valid]).mean() == pytest.approx(best), "this threshold is not the best one on part 3"
        moved |= t != 0.5
    assert moved


# ---------------------------------------------------------------- 8.6
def three_classes(n, share, seed):
    """Labels, and the exact probabilities of each class under the OLD shares."""
    rng = np.random.default_rng(seed)
    old, means = np.array([0.6, 0.3, 0.1]), np.array([[0.0, 0], [2, 0], [0, 2.5]])
    y = rng.choice(3, size=n, p=share)
    x = means[y] + rng.normal(size=(n, 2))
    log_p = np.log(old) - ((x[:, None] - means) ** 2).sum(axis=2) / 2
    p = np.exp(log_p - log_p.max(axis=1, keepdims=True))
    return p / p.sum(axis=1, keepdims=True), old, y


def test_ex6_finds_the_new_shares():
    from ex6_no_labels import forecast, new_shares

    for seed, share in enumerate(([0.2, 0.3, 0.5], [0.6, 0.3, 0.1], [0.05, 0.9, 0.05])):
        p, old, y = three_classes(20_000, share, seed)
        before = (p.copy(), old.copy())
        got, q = new_shares(p, old)
        np.testing.assert_array_equal(p, before[0])
        np.testing.assert_array_equal(old, before[1])
        np.testing.assert_allclose(got, share, atol=0.015)
        np.testing.assert_allclose(np.sum(q, axis=1), 1.0)
        accuracy, precision, recall = forecast(q)
        said = np.argmax(q, axis=1)
        assert accuracy == pytest.approx((said == y).mean(), abs=0.015)
        for k in range(3):
            assert precision[k] == pytest.approx((y[said == k] == k).mean(), abs=0.04)
            assert recall[k] == pytest.approx((said[y == k] == k).mean(), abs=0.04)
        if seed == 0:
            assert forecast(p)[0] - (np.argmax(p, axis=1) == y).mean() > 0.03  # without the correction, the forecast is wrong


def test_ex6_by_hand():
    from ex6_no_labels import forecast, new_shares

    p, old = np.array([[0.9, 0.1], [0.5, 0.5], [0.2, 0.8]]), np.array([0.5, 0.5])
    share, q = new_shares(p, old, steps=1)
    np.testing.assert_allclose(share, [1.6 / 3, 1.4 / 3])  # the mean of p, since the first guess is the old share
    np.testing.assert_allclose(q[1], share)  # a row without evidence follows the shares
    accuracy, precision, recall = forecast(np.array([[0.7, 0.2, 0.1], [0.6, 0.3, 0.1], [0.1, 0.8, 0.1]]))
    assert accuracy == pytest.approx(0.7)
    np.testing.assert_allclose(precision, [0.65, 0.8, np.nan])
    np.testing.assert_allclose(recall, [1.3 / 1.4, 0.8 / 1.3, 0.0])


def test_ex6_one_row_and_certain_answers():
    from ex6_no_labels import forecast, new_shares

    share, q = new_shares(np.array([[0.4, 0.6]]), np.array([0.25, 0.75]), steps=1)
    np.testing.assert_allclose(share, [0.4, 0.6])
    np.testing.assert_allclose(q, [[0.64 / 1.12, 0.48 / 1.12]])
    p = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 1.0, 0], [0, 1.0, 0]])
    share, q = new_shares(p, np.array([0.2, 0.2, 0.6]))
    np.testing.assert_allclose(share, [0.25, 0.75, 0], atol=1e-12)
    np.testing.assert_allclose(q, p, atol=1e-12)
    accuracy, precision, recall = forecast(p)
    assert accuracy == pytest.approx(1.0) and np.shape(precision) == np.shape(recall) == (3,)
    np.testing.assert_allclose(precision, [1, 1, np.nan])
    np.testing.assert_allclose(recall, [1, 1, np.nan])


# ---------------------------------------------------------------- 8.7
def judged(rng, n, m, quality, shift=0.2):
    truth = rng.normal(size=n + m)
    human = 0.6 + truth
    judge = shift + 3 * (quality * truth + np.sqrt(1 - quality**2) * rng.normal(size=n + m))
    return human[:n], judge[:n], judge[n:]


@pytest.mark.parametrize("quality", [0.9, 0.0, -0.8])
def test_ex7_honest_and_narrower(quality):
    from ex7_cheap_judge import combined_mean

    rng, hits, widths, values = np.random.default_rng(0), 0, [], []
    for _ in range(1500):
        human, same, rest = judged(rng, 200, 3000, quality)
        value, low, high = combined_mean(human, same, rest)
        hits += low <= 0.6 <= high
        widths.append(high - low)
        values.append(value)
    assert 0.93 < hits / 1500 < 0.975, f"a 95% interval that is right {hits / 1500:.1%} of the time"
    assert np.mean(values) == pytest.approx(0.6, abs=0.01)
    best = 2 * 1.96 * np.sqrt((1 - quality**2 / (1 + 200 / 3000)) / 200)
    assert np.mean(widths) == pytest.approx(best, rel=0.03), "not the best weight, or not its variance"


def test_ex7_equal_sizes_and_a_constant_judge():
    from ex7_cheap_judge import combined_mean

    rng = np.random.default_rng(1)
    widths = []
    for _ in range(300):
        _, low, high = combined_mean(*judged(rng, 300, 300, 0.9))
        widths.append(high - low)
    assert np.mean(widths) == pytest.approx(3.92 * np.sqrt((1 - 0.81 / 2) / 300), rel=0.03)  # the judge's own noise counts
    right, said, rest = (rng.integers(0, 2, size=k) for k in (200, 200, 900))  # scores can be whole numbers
    said = np.where(rng.random(200) < 0.7, right, said)
    value, low, high = combined_mean(right, said, rest)
    value1, low1, high1 = combined_mean(right, said, rest, z=1.0)
    assert value1 == pytest.approx(value) and high - low == pytest.approx(1.96 * (high1 - low1))
    assert (low + high) / 2 == pytest.approx(value) and 0.3 < value < 0.7
    human = rng.normal(size=200)
    value, low, high = combined_mean(human, np.ones(200), np.ones(500))
    assert value == pytest.approx(human.mean()) and high - low == pytest.approx(3.92 * human.std(ddof=1) / np.sqrt(200), rel=0.01)


# ---------------------------------------------------------------- challenge
def neighbours(x, y, x_new):
    """The model: the majority among the 7 nearest training rows. It remembers everything it saw."""
    distance = (x_new**2).sum(axis=1)[:, None] - 2 * x_new @ x.T + (x**2).sum(axis=1)
    near = np.argpartition(distance, min(7, len(x)) - 1, axis=1)[:, :7]
    return (y[near].mean(axis=1) > 0.5).astype(int)


def real_use(kind, seed):
    """Each user has a style and a habit, and the rule turns with time."""
    rng = np.random.default_rng(seed)
    style, habit = rng.normal(size=(600, 4)), 5.0 * rng.choice([-1, 1], size=600)

    def rows(count, users, days):
        user, day = rng.choice(users, size=count), rng.integers(*days, size=count)
        x, turn = style[user] + 0.2 * rng.normal(size=(count, 4)), 5.5 * day / 60
        odds = 4 * (x[:, 0] * np.cos(turn) + x[:, 1] * np.sin(turn)) + habit[user]
        return np.column_stack([x, day / 15]), (rng.random(count) < sigmoid(odds)).astype(int), user, day

    names = rng.permutation(600)
    new_users = names[300:] if kind in ("new users", "new users, later") else names[:300]
    later = (60, 80) if kind in ("later", "new users, later") else (0, 60)
    return rows(3000, names[:300], (0, 60)), rows(3000, new_users, later)


@pytest.mark.parametrize("kind", ["same", "new users", "later", "new users, later"])
def test_challenge_promise(kind):
    import challenge08

    used = names_in(challenge08) & {"splits", "leaks", "ranking", "calibration", "sklearn", "test_ch08"}
    assert not used, f"write it yourself: found {used}"
    promised, real = [], []
    for seed in range(8):
        (x, y, user, day), (x_new, y_new, user_new, day_new) = real_use(kind, seed)
        real.append((neighbours(x, y, x_new) == y_new).mean())
        promised.append(float(challenge08.promise(neighbours, x, y, user, day, x_new, user_new, day_new)))
    gap = np.mean(promised) - np.mean(real)
    assert abs(gap) < 0.05, f"{kind}: you promise {np.mean(promised):.1%} on average, and the model reaches {np.mean(real):.1%}"



def test_ex2_small_and_large_class_weights() -> None:
    from ex2_auc_groups import weighted_auc

    for scale in (1e-200, 1e200):
        assert weighted_auc(np.arange(2), np.arange(2), np.full(2, scale)) == pytest.approx(1)


def test_ex2_percentile_tails() -> None:
    from ex2_auc_groups import auc_interval

    # Each group has both classes. Only drawing the reversed group three
    # times gives area zero (1/27, between the 2.5% and 5% quantiles).
    group = np.repeat([0, 1, 2], 2)
    score, y = np.array([1, 0, 0, 1, 0, 1]), np.tile([0, 1], 3)
    for values in (score, -score):
        _, lo, hi = auc_interval(values, y, group, rounds=10000, seed=41)
        assert (lo, hi) == pytest.approx((0, 1))


def test_ex3_signed_groups_and_wide_fold_ids() -> None:
    from ex3_splitter import balanced_group_folds

    for n in (2, 129):
        ids = np.arange(n) if n > 2 else np.array([-1, 1])
        result = np.asarray(balanced_group_folds(np.zeros(n, dtype=np.uint64), ids, n))
        assert set(result.tolist()) == set(range(n))


def test_ex4_fractional_costs_and_distinct_scores() -> None:
    from ex4_ask_a_human import cheapest_band

    for p, y, costs, expected in [
        ([.5, .5], [1, 0], (1, .5, 2), .25),
        ([.50000001, .50000002], [0, 1], (1, 1, 3), 0),
        ([.1, .9], [1, 0], (1e-9, 1e-9, 2e-10), 2e-10),
    ]:
        scores, truth = np.array(p), np.array(y)
        lo, hi, cost = cheapest_band(scores, truth, *costs)
        assert lo <= hi and cost == pytest.approx(expected, abs=1e-18)
        assert band_cost(scores, truth, lo, hi, *costs) == pytest.approx(expected, abs=1e-18)


def test_ex5_isolation_and_tied_winners() -> None:
    from ex5_broken_report import evaluate

    for seed in range(12):
        x, topic, text, y = graded_answers(seed)
        report = evaluate(x, topic, text, y, seed)
        part = np.asarray(report["part"])
        train, test = part < 3, part == 4
        altered = x.copy()
        altered[test, 0] += 10000
        fitted = evaluate(altered, topic, text, y, seed)
        np.testing.assert_allclose(np.asarray(fitted["p"])[train], np.asarray(report["p"])[train])
        flipped = evaluate(x, topic, text, np.where(test, 1 - y, y), seed)
        assert flipped["threshold"] == report["threshold"], "test labels broke a validation tie"


def test_ex5_all_negative_validation() -> None:
    from ex5_broken_report import evaluate

    text = np.arange(10)
    topic = np.zeros(10, int)
    x = text[:, None]
    y = text % 2
    part = np.asarray(evaluate(x, topic, text, y)["part"])
    y[part == 3] = 0
    result = evaluate(x, topic, text, y)
    np.testing.assert_array_equal(result["part"], part)
    assert np.all(np.asarray(result["p"])[part == 3] < result["threshold"])


def test_ex6_first_tie_and_slow_em() -> None:
    from ex6_no_labels import forecast, new_shares

    _, precision, _ = forecast(np.array([[.5, .5]]))
    np.testing.assert_allclose(precision, [.5, np.nan])
    p = np.array([[.5001, .4999]])
    share, q = new_shares(p, np.array([.5, .5]))
    for value, steps in ((share[0], 500), (q[0, 0], 501)):
        assert value == pytest.approx(1 / (1 + (.4999 / .5001)**steps))


def test_challenge_same_day() -> None:
    from challenge08 import promise

    def always_one(x: np.ndarray, y: np.ndarray, new: np.ndarray) -> np.ndarray:
        assert len(y) > 0
        return np.ones(len(new), int)

    x, y = np.arange(20.).reshape(10, 2), np.ones(10, int)
    users, days = np.arange(10), np.zeros(10, int)
    assert promise(always_one, x, y, users, days, x, users, days) == 1


def test_ex5_requires_enough_texts() -> None:
    from ex5_broken_report import evaluate

    ids = np.arange(4)
    with pytest.raises(ValueError):
        evaluate(ids[:, None], ids * 0, ids, np.array([1, 0, 0, 1]))
