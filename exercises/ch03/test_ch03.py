import ast
import inspect

import numpy as np
import pytest


# ---------------------------------------------------------------- 3.2
def test_ex2_frequencies():
    import ex2_gumbel as m

    z = np.array([[1.0, 2.0, 0.0, -np.inf], [1000.0, 1000.0, 999.0, 0.0]])
    want = np.array([np.exp([1, 2, 0]) / np.exp([1, 2, 0]).sum(), np.exp([1, 1, 0]) / np.exp([1, 1, 0]).sum()])
    n = 200_000
    s = m.sample_categorical(np.broadcast_to(z, (n, 2, 4)), np.random.default_rng(0))
    assert s.shape == (n, 2)
    for row in range(2):
        freq = np.bincount(s[:, row], minlength=4) / n
        np.testing.assert_allclose(freq[:3], want[row], atol=0.006)
        assert freq[3] == 0
    tree = ast.parse(inspect.getsource(m))
    assert not any(isinstance(t, (ast.For, ast.While, ast.ListComp, ast.GeneratorExp)) for t in ast.walk(tree))


# ---------------------------------------------------------------- 3.3
def test_ex3_failures():
    from ex3_failures import fit_rate, fit_rate_naive

    assert fit_rate(np.array([2.0, 4.0, 10.0]), np.array([True, True, False])) == pytest.approx(2 / 16)
    life = np.random.default_rng(0).exponential(1000.0, size=20_000)
    times, failed = np.minimum(life, 300.0), life <= 300.0
    assert 1 / fit_rate(times, failed) == pytest.approx(1000, rel=0.05)
    assert 1 / fit_rate_naive(times, failed) < 200  # more than five times too pessimistic


# ---------------------------------------------------------------- 3.4
def test_ex4_gaussian_kl():
    from ex4_gaussian_kl import gaussian_kl, gaussian_kl_monte_carlo

    rng = np.random.default_rng(0)
    m1, v1, m2, v2 = rng.normal(size=(4, 5))
    assert gaussian_kl(m1, v1, m1, v1) == pytest.approx(0)
    assert gaussian_kl(np.array([1.0]), np.zeros(1), np.zeros(1), np.zeros(1)) == pytest.approx(0.5)
    estimate, se = gaussian_kl_monte_carlo(m1, v1, m2, v2, 200_000, rng)
    exact = gaussian_kl(m1, v1, m2, v2)
    assert abs(estimate - exact) < 4 * se and se < 0.05 * exact
    batch = gaussian_kl(np.stack([m1, m2]), np.stack([v1, v2]), m2, v2)
    np.testing.assert_allclose(batch, [exact, 0], atol=1e-12)


# ---------------------------------------------------------------- 3.5
def test_ex5_small_case():
    from ex5_clusters import clustered_difference

    a, b = np.array([1, 1, 0, 1]), np.array([0, 0, 0, 1])
    m, lo, hi = clustered_difference(a, b, np.array([7, 7, 3, 3]))
    # d = 1, 1, 0, 0 and m = 0.5: R = 1 and -1, so the variance is 2 / 16
    assert m == 0.5 and hi - m == pytest.approx(1.96 * np.sqrt(2) / 4) and m - lo == pytest.approx(hi - m)


def test_ex5_texts_of_different_sizes():
    from ex5_clusters import clustered_difference

    m, lo, hi = clustered_difference(np.array([1, 0, 0, 0]), np.zeros(4), np.array([5, 9, 9, 9]))
    # the mean is over questions, not over texts: m = 1/4. R = 3/4 and -3/4, so the variance is (9/8) / 16
    assert m == pytest.approx(0.25) and hi - m == pytest.approx(1.96 * np.sqrt(9 / 8) / 4)
    assert m - lo == pytest.approx(hi - m)


def test_ex5_interval_covers_the_truth():
    from ex5_clusters import clustered_difference

    rng, hits, rounds = np.random.default_rng(0), 0, 600
    text = np.repeat(np.arange(80), 10)
    for _ in range(rounds):
        effect = rng.normal(0.05, 0.2, size=80)[text]  # each text favours one model
        a, b = 0.5 + effect + rng.normal(0, 0.2, 800), 0.5 + rng.normal(0, 0.2, 800)
        _, lo, hi = clustered_difference(a, b, text)
        hits += lo <= 0.05 <= hi
    assert 0.92 < hits / rounds < 0.98, "a 95% interval must contain the truth about 95% of the time"


# ---------------------------------------------------------------- 3.6
def test_ex6_perplexity():
    from ex6_broken_perplexity import perplexity

    probs = np.full((3, 8), 1 / 50)
    assert perplexity(probs, np.array([8, 8, 8])) == pytest.approx(50)
    want = np.exp(-(2 * np.log(0.5) + 4 * np.log(0.1)) / 6)
    for pad in (0.001, 0.0):
        probs = np.array([[0.5, 0.5, pad, pad], [0.1, 0.1, 0.1, 0.1]])
        with np.errstate(divide="ignore", invalid="ignore"):
            assert perplexity(probs, np.array([2, 4])) == pytest.approx(want), f"padding {pad}"


# ---------------------------------------------------------------- 3.7
def test_ex7_importance():
    from ex7_importance import importance_estimate

    x = np.random.default_rng(0).normal(0, 2, size=100_000)  # q = N(0, 2), p = N(1, 1)
    log_p, log_q = -0.5 * (x - 1) ** 2 + 5000, -0.5 * (x / 2) ** 2
    mean, ess = importance_estimate(x, log_p, log_q)
    assert mean == pytest.approx(1, abs=0.03) and 20_000 < ess < 80_000
    _, same = importance_estimate(x, log_q, log_q)
    assert same == pytest.approx(100_000)


# ---------------------------------------------------------------- challenge
def test_challenge_naive_bayes():
    from challenge03 import NaiveBayes

    messages = [["win", "cash", "now"], ["cash", "prize"], ["see", "you", "now"], ["lunch", "now"], ["see", "lunch"]]
    labels = ["spam", "spam", "ham", "ham", "ham"]
    model = NaiveBayes().fit(messages, labels)
    p = model.predict_proba(["cash", "now", "unseen"])
    # vocabulary of 7 words, 5 spam words, 7 ham words
    spam, ham = 2 * (3 / 12) * (2 / 12), 3 * (1 / 14) * (3 / 14)
    assert p["spam"] == pytest.approx(spam / (spam + ham)) and sum(p.values()) == pytest.approx(1)
    long = model.predict_proba(["see", "you", "lunch"] * 4000)
    assert long["ham"] == pytest.approx(1)
    assert model.predict_proba([])["ham"] == pytest.approx(3 / 5)
