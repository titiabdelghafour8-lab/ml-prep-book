import numpy as np
from information import cross_entropy, entropy, kl
from intervals import (
    bootstrap_interval,
    paired_difference,
    questions_needed,
    wald_interval,
    wilson_interval,
)


def test_information():
    p, q = np.array([0.5, 0.25, 0.125, 0.125]), np.full(4, 0.25)
    np.testing.assert_allclose(entropy(p) / np.log(2), 1.75)
    np.testing.assert_allclose(kl(p, q) / np.log(2), 0.25)
    np.testing.assert_allclose(cross_entropy(p, q), np.log(4))
    assert kl(p, p) == 0 and kl(q, p) > 0
    assert cross_entropy(np.array([0.5, 0.5]), np.array([1.0, 0.0])) == np.inf
    assert entropy(np.array([1.0, 0.0])) == 0


def test_wilson_ends_satisfy_their_definition():
    for k, n in [(0, 10), (7, 10), (50, 50), (160, 200)]:
        for p in wilson_interval(k, n):
            assert -1e-12 <= p <= 1 + 1e-12
            np.testing.assert_allclose((k / n - p) ** 2, 1.96**2 * p * (1 - p) / n, atol=1e-12)
    assert wald_interval(10, 10) == (1.0, 1.0)


def test_paired_and_bootstrap_agree():
    rng = np.random.default_rng(0)
    a, b = rng.random(1000) < 0.8, rng.random(1000) < 0.7
    _, lo, hi = paired_difference(a, b)
    d = a.astype(float) - b
    np.testing.assert_allclose(bootstrap_interval(d, np.mean), (lo, hi), atol=0.005)


def test_questions_needed_gives_80_percent_power():
    n = questions_needed(gain=0.04, disagreement=0.25)
    rng, found = np.random.default_rng(0), 0
    for _ in range(3000):
        only_a, only_b, _ = rng.multinomial(n, [0.145, 0.105, 0.75])
        mean = (only_a - only_b) / n
        found += mean - 1.96 * np.sqrt(((only_a + only_b) / n - mean**2) / n) > 0
    assert 0.77 < found / 3000 < 0.83
