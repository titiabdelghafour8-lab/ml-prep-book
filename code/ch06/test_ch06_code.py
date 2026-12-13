import numpy as np
import pytest
from logit import fit_logistic
from risk import decompose, gaussian_errors, many_views, powers
from scipy.special import expit
from shrinkage import cross_validate, fit, lasso, ridge, soft_threshold


def make(n=40, d=6, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, d)) * np.linspace(0.5, 4, d) + 3
    return x, x[:, 0] - x[:, 2] + 10 + rng.normal(size=n)


def test_bias_variance_and_noise_add_up():
    t, new = np.linspace(0, 1, 12), np.linspace(0, 1, 50)
    parts = decompose(powers(t, 3), np.sin(t), powers(new, 3), np.sin(new), sigma=0.5)
    assert parts["new error"] == pytest.approx(parts["bias^2"] + parts["variance"] + 0.25, rel=0.01)
    assert parts["train error"] == pytest.approx(0.25 * (1 - 4 / 12), rel=0.02)  # a cubic follows sin(t) closely


def test_gaussian_formulas():
    train, new = gaussian_errors(50, 20)
    assert train == pytest.approx(1 - 20 / 50, rel=0.02) and new == pytest.approx(1 + 20 / 29, rel=0.02)


def test_error_peaks_when_features_match_examples():
    errors = np.median(many_views(30, [10, 30, 300], [0.0, 30.0], rounds=40), axis=2)
    assert errors[0, 1] > 5 * errors[0, 0] and errors[0, 2] < errors[0, 0]
    assert errors[1, 0] > errors[1, 1] > errors[1, 2]


def test_ridge_solves_its_equations():
    x, y = make()
    w = ridge(x, y, 2.0)
    np.testing.assert_allclose(x.T @ (y - x @ w), 2.0 * w)
    wide = np.random.default_rng(0).normal(size=(5, 12))
    w = ridge(wide, np.arange(5.0), 2.0)
    np.testing.assert_allclose(wide.T @ (np.arange(5.0) - wide @ w), 2.0 * w)


def test_soft_threshold_is_the_minimum():
    grid = np.linspace(-5, 5, 100_001)
    for z in (-3.0, -0.4, 0.0, 0.4, 1.0, 2.5):
        best = grid[(0.5 * (grid - z) ** 2 + np.abs(grid)).argmin()]
        assert soft_threshold(z, 1.0) == pytest.approx(best, abs=1e-4)


def test_lasso_is_optimal():
    x, y = make()
    x[:, 4] = 0.0
    w = lasso(x, y, 20.0)
    pull = x.T @ (y - x @ w)
    assert 0 < (w != 0).sum() < 6 and w[4] == 0
    np.testing.assert_allclose(pull[w != 0], 20.0 * np.sign(w[w != 0]), atol=1e-3)
    assert (np.abs(pull[w == 0]) <= 20.0).all()


def test_fit_leaves_the_intercept_alone():
    x, y = make()
    a, b = fit(ridge, x, y, 50.0), fit(ridge, x, y + 1000, 50.0)
    np.testing.assert_allclose(b.w, a.w)
    assert b.bias - a.bias == pytest.approx(1000)
    np.testing.assert_allclose(fit(ridge, x * 1000, y, 50.0)(x * 1000), a(x))  # units do not matter


def test_cross_validation_by_hand():
    x, y = make()
    errors = cross_validate(ridge, x, y, [1.0, 100.0], folds=4, seed=3)
    held = np.array_split(np.random.default_rng(3).permutation(40), 4)[1]
    rest = np.setdiff1d(np.arange(40), held)
    model = fit(ridge, x[rest], y[rest], 100.0)
    assert errors.shape == (2, 4)
    assert errors[1, 1] == pytest.approx(((model(x[held]) - y[held]) ** 2).mean())


def test_logistic_gradient_is_zero():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 3))
    y = (rng.random(200) < expit(x @ [1.0, -2.0, 0.0] + 1)).astype(float)
    w, b = fit_logistic(x, y, 0.5)
    wrong = expit(x @ w + b) - y
    np.testing.assert_allclose(x.T @ wrong + 0.5 * w, 0, atol=1e-3)
    assert wrong.sum() == pytest.approx(0, abs=1e-3)  # the average prediction equals the share of ones
