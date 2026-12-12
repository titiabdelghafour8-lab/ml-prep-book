import numpy as np
from spectral import low_rank, randomized_low_rank, top_eigenvector

rng = np.random.default_rng(0)


def decaying(m, n, rate):
    u, _ = np.linalg.qr(rng.normal(size=(m, n)))
    v, _ = np.linalg.qr(rng.normal(size=(n, n)))
    return u * rate ** np.arange(n) @ v.T


def test_top_eigenvector():
    b = rng.normal(size=(6, 6))
    a = b + b.T
    value, v = top_eigenvector(a, steps=5000)
    want = max(np.linalg.eigvalsh(a), key=abs)
    np.testing.assert_allclose(value, want)
    np.testing.assert_allclose(a @ v, value * v, atol=1e-6)


def test_low_rank_error_is_the_next_singular_value():
    a = rng.normal(size=(30, 20))
    s = np.linalg.svd(a, compute_uv=False)
    for k in (1, 5, 19):
        left, right = low_rank(a, k)
        assert left.shape == (30, k) and right.shape == (k, 20)
        np.testing.assert_allclose(np.linalg.norm(a - left @ right, 2), s[k])
        np.testing.assert_allclose(np.linalg.norm(a - left @ right), np.sqrt((s[k:] ** 2).sum()))


def test_randomized_is_close_to_optimal():
    a = decaying(200, 100, 0.8)
    best = np.linalg.norm(a - np.matmul(*low_rank(a, 10)), 2)
    got = np.linalg.norm(a - np.matmul(*randomized_low_rank(a, 10)), 2)
    assert best <= got * (1 + 1e-9) and got < 1.01 * best
