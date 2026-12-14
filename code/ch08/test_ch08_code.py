import numpy as np
import pytest
from calibration import brier_parts, ece, fit_temperature, reliability
from judge import train_judge
from leaks import LEAKS
from ranking import average_precision, cheapest_threshold, confusion, counts_by_threshold, precision_recall_f1, roc
from scipy.special import expit
from splits import choose, group_folds, nested_accuracy, past_and_future, random_folds, ridge_on


def test_filter_of_chapter_3():
    precision, recall, f1 = precision_recall_f1(95, 495, 5)
    assert (round(precision, 2), recall, round(f1, 2)) == (0.16, 0.95, 0.28)
    assert f1 == pytest.approx(2 * precision * recall / (precision + recall))
    assert precision_recall_f1(0, 0, 5) == (0, 0, 0)
    assert confusion(np.array([1, 1, 0, 0, 1]), np.array([1, 0, 1, 0, 1])) == (2, 1, 1, 1)


def test_auc_is_a_probability():
    score, y = np.array([0.9, 0.8, 0.7, 0.5, 0.4, 0.3, 0.2]), np.array([1, 0, 1, 0, 1, 0, 0])
    assert roc(score, y)[2] == pytest.approx(9 / 12)
    rng = np.random.default_rng(0)
    for _ in range(20):
        score, y = rng.integers(0, 5, 30) / 4, np.r_[0, 1, rng.integers(0, 2, 28)]
        win = (score[y == 1][:, None] > score[y == 0]) + 0.5 * (score[y == 1][:, None] == score[y == 0])
        assert roc(score, y)[2] == pytest.approx(win.mean())


def test_same_results_as_scikit_learn():
    metrics = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(0)
    for digits in (1, 8):
        y = rng.integers(0, 2, 400)
        score = (expit(rng.normal(size=400) + y)).round(digits)
        assert roc(score, y)[2] == pytest.approx(metrics.roc_auc_score(y, score))
        assert average_precision(score, y) == pytest.approx(metrics.average_precision_score(y, score))
        first, second, third = brier_parts(score, y)
        assert first - second + third == pytest.approx(metrics.brier_score_loss(y, score))
        assert precision_recall_f1(*confusion(score > 0.6, y)[:3]) == pytest.approx(
            metrics.precision_recall_fscore_support(y, score > 0.6, average="binary")[:3])


def test_precision_follows_the_base_rate_and_auc_does_not():
    rng = np.random.default_rng(0)
    positive, negative = rng.normal(1.5, 1, 40_000), rng.normal(0, 1, 40_000)
    auc, ap = [], []
    for count in (40_000, 400):
        score, y = np.r_[positive[:count], negative], np.r_[np.ones(count), np.zeros(40_000)]
        auc.append(roc(score, y)[2])
        ap.append(average_precision(score, y))
    assert auc[0] == pytest.approx(auc[1], abs=0.03) and ap[0] > 0.8 and ap[1] < 0.2
    y = rng.integers(0, 2, 40_000)
    assert average_precision(rng.random(40_000), y) == pytest.approx(y.mean(), abs=0.02)  # random scores


def test_threshold_from_costs():
    rng = np.random.default_rng(0)
    p = rng.random(200_000)
    y = (rng.random(200_000) < p).astype(int)
    assert cheapest_threshold(p, y, 1, 4)[0] == pytest.approx(0.2, abs=0.03)
    few_p, few_y = rng.integers(0, 5, 30) / 4, rng.integers(0, 2, 30)
    best = min(((few_p >= t) & (few_y == 0)).sum() + 3 * ((few_p < t) & (few_y == 1)).sum() for t in [*few_p, np.inf])
    assert cheapest_threshold(few_p, few_y, 1, 3)[1] == pytest.approx(best / 30)
    tp, fp = counts_by_threshold(few_p, few_y)
    assert tp[-1] == few_y.sum() and fp[-1] == 30 - few_y.sum()


def test_brier_example_of_the_chapter():
    p, y = np.repeat([0.2, 0.8], 5), np.array([1, 0, 0, 0, 0, 1, 1, 1, 0, 0])
    np.testing.assert_allclose(brier_parts(p, y), (0.02, 0.04, 0.24))
    assert ((p - y) ** 2).mean() == pytest.approx(0.22)


def test_ece_of_a_perfect_model_is_not_zero():
    rng = np.random.default_rng(0)
    for bins in (10, 50):
        found = []
        for _ in range(100):
            p = rng.random(1000)
            found.append(ece(p, rng.random(1000) < p, bins))
        q = (np.arange(1000) + 0.5) / 1000
        spread = np.sqrt((q * (1 - q)).reshape(bins, -1).mean(axis=1)).mean()
        assert np.mean(found) == pytest.approx(np.sqrt(2 * bins / (np.pi * 1000)) * spread, rel=0.06)
    assert reliability(np.array([0.0, 1.0, 0.95]), np.array([0, 1, 1]))[:, 0].tolist() == [1, 2]
    y = rng.integers(0, 2, 5000)
    assert ece(np.full(5000, y.mean()), y) == pytest.approx(0)  # useless, and perfectly calibrated


def test_temperature():
    rng = np.random.default_rng(0)
    scores = 2 * rng.normal(size=(20_000, 4))
    p = np.exp(scores) / np.exp(scores).sum(axis=1, keepdims=True)
    label = (rng.random(20_000)[:, None] > p.cumsum(axis=1)).sum(axis=1).clip(0, 3)
    assert fit_temperature(3 * scores, label) == pytest.approx(3, rel=0.05)
    out = train_judge(0)
    log_odds, good = out["validation"]
    t = fit_temperature(np.column_stack([np.zeros(500), log_odds]), good)
    log_odds, good = out["test"]
    sure, right = expit(abs(log_odds)), (log_odds > 0) == good
    assert t > 1.5 and ece(expit(abs(log_odds) / t), right) < 0.5 * ece(sure, right)


def test_splits():
    rng = np.random.default_rng(0)
    group = rng.integers(0, 20, 200)
    fold = group_folds(group, 5, rng)
    assert all(len(set(fold[group == g])) == 1 for g in range(20))
    assert np.bincount(random_folds(103, 5, rng)).max() == 21
    train, test = past_and_future(np.arange(10), start=7, gap=2)
    assert np.flatnonzero(train).tolist() == [0, 1, 2, 3, 4] and np.flatnonzero(test).tolist() == [7, 8, 9]


def test_choosing_makes_a_score_too_good():
    chosen, nested = [], []
    for seed in range(12):
        rng = np.random.default_rng(seed)
        x, y, fold = rng.normal(size=(60, 30)), rng.integers(0, 2, 60), random_folds(60, 5, rng)
        settings = [rng.choice(30, 4, replace=False) for _ in range(30)]
        chosen.append(choose(ridge_on, x, y, settings, fold)[1])
        nested.append(nested_accuracy(ridge_on, x, y, settings, fold, rng))
    assert np.mean(chosen) > 0.6 and np.mean(nested) == pytest.approx(0.5, abs=0.06)


def test_no_model_beats_the_noise_of_the_duplicates_world():
    """Section 8.3: knowing the true probabilities, you are right about 73% of the time."""
    total = np.random.default_rng(0).normal(size=(1_000_000, 2)).sum(axis=1)  # as in `basic`
    assert expit(abs(total)).mean() == pytest.approx(0.725, abs=0.002)


def test_edges():
    for bad in (np.zeros(4, dtype=int), np.ones(4, dtype=int)):
        with pytest.raises(ValueError):
            roc(np.arange(4.0), bad)
    with pytest.raises(ValueError):
        average_precision(np.arange(4.0), np.zeros(4, dtype=int))
    assert average_precision(np.arange(4.0), np.ones(4, dtype=int)) == 1
    with pytest.raises(ValueError):
        group_folds(np.array([1, 1, 2]), 3, np.random.default_rng(0))
    same = np.full(4, 0.5)
    assert roc(same, np.array([0, 1, 1, 0]))[2] == 0.5  # all tied
    assert cheapest_threshold(same, np.zeros(4, dtype=int), 1, 1) == (np.inf, 0)
    assert cheapest_threshold(same, np.ones(4, dtype=int), 1, 1) == (0.5, 0)
    assert brier_parts(np.array([0.0, 1.0]), np.array([0, 1])) == (0, 0.25, 0.25)
    assert ece(np.array([0.0, 1.0]), np.array([1, 0])) == 1
    x, y = np.random.default_rng(0).normal(size=(6, 3)), np.array([1, 0, 0, 0, 0, 0])
    assert np.isfinite(nested_accuracy(ridge_on, x, y, [np.array([0]), np.array([1, 2])], np.arange(6), np.random.default_rng(0)))
    sure = np.array([[0.0, 30.0], [0.0, 40.0]])
    assert 0.04 < fit_temperature(sure, np.array([1, 1])) and fit_temperature(sure, np.array([0, 0])) < 149


@pytest.mark.parametrize("name", LEAKS)
def test_leaks(name):
    leak, honest, use = np.mean([LEAKS[name](np.random.default_rng(seed)) for seed in range(4)], axis=0)
    assert leak > use + 0.05
    if name != "target":  # there, the honest model is a different one
        assert honest == pytest.approx(use, abs=0.12)  # four small tests of 100 rows



def test_score_and_label_dtypes() -> None:
    scores, y = np.arange(2, dtype=np.uint8), np.arange(2.)
    assert roc(scores, y)[2] == average_precision(scores, y) == 1
    assert cheapest_threshold(scores, y, 1, 1) == (1, 0)
    assert cheapest_threshold(np.array([.1, .9]), y, 1, 1) == (.9, 0)


def test_temperature_search_bounds() -> None:
    scores = np.array([[0., 1.], [0., 1.]])
    for label, log_t in [(0, 5), (1, -3)]:
        assert np.log(fit_temperature(scores, np.full(2, label))) == pytest.approx(log_t, abs=1e-4)
