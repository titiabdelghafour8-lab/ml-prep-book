import inspect

import numpy as np
import pytest
from used import names_used


def rng():
    return np.random.default_rng(0)


# ---------------------------------------------------------------- 2.2
def test_ex2_remove_directions():
    from ex2_remove_directions import remove_directions

    r = rng()
    x, d = r.normal(size=(20, 6)), r.normal(size=(2, 6))
    d[1] += 3 * d[0]  # far from orthogonal
    out = remove_directions(x, d)
    np.testing.assert_allclose(out @ d.T, 0, atol=1e-10)
    np.testing.assert_allclose(remove_directions(out, d), out, atol=1e-10)
    basis = np.linalg.qr(d.T)[0]
    np.testing.assert_allclose(out, x - x @ basis @ basis.T, atol=1e-10)


def test_ex2_dependent_directions():
    from ex2_remove_directions import remove_directions

    r = rng()
    x, d = r.normal(size=(20, 6)), r.normal(size=(2, 6))
    more = np.vstack([d, d[0] - 2 * d[1], 100 * d[1]])
    np.testing.assert_allclose(remove_directions(x, more), remove_directions(x, d), atol=1e-10)
    out = remove_directions(np.array([[1.0, 2.0, 3.0]]), np.array([[1, 0, 0], [1, 1, 0]]))  # integers
    np.testing.assert_allclose(out, [[0, 0, 3]], atol=1e-10)


# ---------------------------------------------------------------- 2.3
def test_ex3_top_eigenpairs():
    from ex3_top_eigenpairs import top_eigenpairs

    q, _ = np.linalg.qr(rng().normal(size=(8, 8)))
    a = q * np.array([1, -9, 3, 0.5, 7, -5, 0.1, 2]) @ q.T

    def matvec(v):
        assert v.shape == (8,)
        return a @ v

    values, vectors = top_eigenpairs(matvec, 8, 4)
    np.testing.assert_allclose(values, [-9, 7, -5, 3], atol=1e-8)
    np.testing.assert_allclose(a @ vectors, vectors * values, atol=1e-6)
    np.testing.assert_allclose(vectors.T @ vectors, np.eye(4), atol=1e-8)


# ---------------------------------------------------------------- 2.4
def test_ex4_least_squares():
    import ex4_householder as m

    assert not {n for n in names_used(inspect.getsource(m)) if n.startswith("numpy.linalg.")} - {"numpy.linalg.norm"}, "only np.linalg.norm is allowed"
    r = rng()
    x, y = r.normal(size=(30, 5)), r.normal(size=30)
    np.testing.assert_allclose(m.least_squares(x, y), np.linalg.lstsq(x, y)[0], atol=1e-10)
    t = np.linspace(0, 1, 50)
    hard = np.vander(t, 11, increasing=True)  # condition number 2e7
    w = m.least_squares(hard, hard @ np.ones(11))
    assert np.abs(w - 1).max() < 1e-6, "the normal equations are not accurate enough here"


@pytest.mark.parametrize("first", [2.0, -2.0])
@pytest.mark.parametrize("tiny", [0.0, 1e-9])
def test_ex4_nothing_cancels(first, tiny):
    from ex4_householder import least_squares

    x = np.array([[first, 1.0], [tiny, 3.0], [0.0, 1.0]])  # first column (almost) on the axis
    y = np.array([1.0, 2.0, 5.0])
    np.testing.assert_allclose(least_squares(x, y), np.linalg.lstsq(x, y)[0], rtol=1e-9)


# ---------------------------------------------------------------- 2.5
@pytest.mark.parametrize("n, d", [(40, 6), (5, 12)])
def test_ex5_ridge_path(n, d, monkeypatch):
    from ex5_ridge_path import ridge_path

    r = rng()
    x, y, lams = r.normal(size=(n, d)), r.normal(size=n), [0.01, 1.0, 100.0]
    want = [np.linalg.solve(x.T @ x + lam * np.eye(d), x.T @ y) for lam in lams]
    calls = []
    for name in ("svd", "eigh", "eig", "qr", "solve", "inv", "lstsq", "pinv", "cholesky"):
        f = getattr(np.linalg, name)
        monkeypatch.setattr(np.linalg, name, lambda *a, f=f, **k: (calls.append(1), f(*a, **k))[1])
    got = ridge_path(x, y, lams)
    np.testing.assert_allclose(got, want, atol=1e-10)
    assert len(calls) <= 1, "one decomposition is enough"


# ---------------------------------------------------------------- 2.6
def test_ex6_compress():
    from ex6_broken_compression import compress

    r = rng()
    x = r.normal(size=(200, 5)) * [5, 4, 1, 0.5, 0.1] @ np.linalg.qr(r.normal(size=(5, 5)))[0]
    x = x + [50, 0, -20, 0, 10]
    mean, directions, codes = compress(x, 2)
    assert directions.shape == (2, 5) and codes.shape == (200, 2)
    np.testing.assert_allclose(directions @ directions.T, np.eye(2), atol=1e-10)
    assert codes[:, 0].var() > codes[:, 1].var()
    s = np.linalg.svd(x - x.mean(0), compute_uv=False)
    error = np.linalg.norm(x - mean - codes @ directions)
    np.testing.assert_allclose(error, np.sqrt((s[2:] ** 2).sum()), rtol=1e-6)


# ---------------------------------------------------------------- 2.7
def test_ex7_conjugate_gradient():
    from ex7_conjugate_gradient import conjugate_gradient

    r = rng()
    q, _ = np.linalg.qr(r.normal(size=(50, 50)))
    b = r.normal(size=50)
    for eigenvalues, most in [(np.linspace(1, 20, 50), 60), (np.repeat([1.0, 5.0, 9.0], [20, 20, 10]), 5)]:
        a, calls = q * eigenvalues @ q.T, []
        x = conjugate_gradient(lambda v: (calls.append(1), a @ v)[1], b)
        np.testing.assert_allclose(a @ x, b, atol=1e-8)
        assert len(calls) <= most


# ---------------------------------------------------------------- challenge
def test_challenge_complete():
    from challenge02 import complete

    r = rng()
    truth = r.normal(size=(60, 3)) @ r.normal(size=(3, 40))
    mask = r.random(truth.shape) < 0.5
    pred = complete(np.where(mask, truth, np.nan), mask, k=3)
    hidden = ~mask
    error = np.sqrt(((pred - truth)[hidden] ** 2).mean()) / truth[hidden].std()
    assert error < 0.05
