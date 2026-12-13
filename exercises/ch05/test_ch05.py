import ast
import inspect

import numpy as np
import pytest


# ---------------------------------------------------------------- 5.2
def test_ex2_largest_stable_lr():
    from ex2_largest_step import largest_stable_lr

    q, _ = np.linalg.qr(np.random.default_rng(0).normal(size=(30, 30)))
    h = q * np.concatenate([[40.0, -12.0], np.linspace(0, 10, 28)]) @ q.T
    b = np.arange(30.0)
    assert largest_stable_lr(lambda w: h @ w - b, np.ones(30)) == pytest.approx(0.05, rel=1e-4)
    # not quadratic: f = sum exp(a_i w_i), so the Hessian is diagonal, a_i^2 exp(a_i w_i)
    a, w = np.linspace(0.5, 2, 10), np.linspace(-1, 1, 10)
    assert largest_stable_lr(lambda w: a * np.exp(a * w), w) == pytest.approx(2 / (4 * np.exp(2)), rel=1e-3)


# ---------------------------------------------------------------- 5.3
def test_ex3_accumulate():
    from ex3_accumulate import accumulated_gradient

    rng = np.random.default_rng(0)
    data, returned = rng.normal(size=(17, 4)), []

    def grad_mean(piece):  # loss = mean of |x - w|^2 / 2 at w = 1, and a second parameter
        g = [(1 - piece).mean(axis=0), np.array([[piece.mean()]])]
        returned.append((g, [a.copy() for a in g]))
        return g

    pieces = [data[:8], data[8:16], data[16:]]
    want = [(1 - data).mean(axis=0), np.array([[data.mean()]])]
    for got, w in zip(accumulated_gradient(grad_mean, pieces, 1e9), want):
        np.testing.assert_allclose(got, w)
    norm = np.sqrt(sum((w**2).sum() for w in want))
    for got, w in zip(accumulated_gradient(grad_mean, pieces, 0.1), want):
        np.testing.assert_allclose(got, w * 0.1 / norm)
    for g, before in returned:
        for p, q in zip(g, before):
            np.testing.assert_array_equal(p, q)


# ---------------------------------------------------------------- 5.4
def make_params():
    rng = np.random.default_rng(0)
    return [rng.normal(size=(3, 2)), rng.normal(size=2)]


def grads_at(t):
    rng = np.random.default_rng(100 + t)
    return [rng.normal(size=(3, 2)), rng.normal(size=2)]


def test_ex4_decay_groups():
    from ex4_resume import TrainableAdamW

    params = make_params()
    before = [p.copy() for p in params]
    TrainableAdamW(params, weight_decay=0.1).step([np.zeros((3, 2)), np.zeros(2)], lr=0.5)
    np.testing.assert_allclose(params[0], before[0] * 0.95)
    np.testing.assert_allclose(params[1], before[1])


def test_ex4_restart_is_exact():
    from ex4_resume import TrainableAdamW

    params = make_params()
    opt = TrainableAdamW(params)
    for t in range(20):
        opt.step(grads_at(t), 0.01)
        if t == 9:
            saved, state = [p.copy() for p in params], opt.state_dict()
    for _ in range(2):  # restart twice from the same snapshot
        again = [p.copy() for p in saved]
        opt = TrainableAdamW(again)
        opt.load_state_dict(state)
        for t in range(10, 20):
            opt.step(grads_at(t), 0.01)
        for p, q in zip(params, again):
            np.testing.assert_array_equal(p, q)


# ---------------------------------------------------------------- 5.5
def test_ex5_newton():
    from ex5_newton import newton_logistic

    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 3)) * [1, 30, 0.05]  # a hard problem for gradient descent
    y = (rng.random(400) < 1 / (1 + np.exp(-x @ [1.0, 0.1, -10.0]))).astype(float)
    w = newton_logistic(x, y, reg=1e-3, steps=12)
    p = 1 / (1 + np.exp(-x @ w))
    np.testing.assert_allclose(x.T @ (p - y) / 400 + 1e-3 * w, 0, atol=1e-10)


def test_ex5_huge_scores_do_not_overflow():
    from ex5_newton import newton_logistic

    z = np.random.default_rng(0).normal(size=(200, 1))
    x = np.vstack([z, [[1e5], [-1e5]]])  # two extreme but correctly labelled examples
    y = (x[:, 0] + 0.5 * np.random.default_rng(1).normal(size=202) > 0).astype(float)
    with np.errstate(over="raise", invalid="raise"):
        w = newton_logistic(x, y, reg=1e-3, steps=12)
    assert np.abs(x @ w).max() > 1000 and np.isfinite(w).all()


# ---------------------------------------------------------------- 5.6
def test_ex6_one_step_by_hand():
    from ex6_broken_adamw import BrokenAdamW

    params = [np.array([1.0, -2.0]), np.array([4.0])]
    opt = BrokenAdamW(params, weight_decay=0.1)
    opt.step([np.array([100.0, 0.01]), np.array([0.0])], lr=0.01)
    # the first Adam step is lr * sign(gradient), after shrinking by 1 - 0.001
    np.testing.assert_allclose(params[0], [0.999 - 0.01, -1.998 - 0.01], atol=1e-6)
    np.testing.assert_allclose(params[1], [3.996])


def test_ex6_many_steps():
    from ex6_broken_adamw import BrokenAdamW

    g = [np.array([2.0]), np.array([0.5])]
    params = [np.array([0.0]), np.array([0.0])]
    opt = BrokenAdamW(params)
    for _ in range(10):  # a constant gradient moves Adam by exactly lr each step
        opt.step(g, lr=0.1)
    np.testing.assert_allclose(params, [[-1.0], [-1.0]], atol=1e-6)


# ---------------------------------------------------------------- 5.7
@pytest.mark.parametrize("shape", [(6, 6), (4, 9), (9, 4)])
def test_ex7_orthogonalize(shape):
    import ex7_newton_schulz as m

    names = {getattr(n, "attr", getattr(n, "id", "")) for n in ast.walk(ast.parse(inspect.getsource(m)))}
    assert "svd" not in names, "matrix products and norms only"
    g = np.random.default_rng(1).normal(size=shape)
    u, _, vt = np.linalg.svd(g, full_matrices=False)
    np.testing.assert_allclose(m.orthogonalize(g), u @ vt, atol=1e-6)


# ---------------------------------------------------------------- challenge
def quadratic():
    rng = np.random.default_rng(3)
    q, _ = np.linalg.qr(rng.normal(size=(20, 20)))
    h, target = q * np.logspace(0, 4, 20) @ q.T, rng.normal(size=20)
    return lambda w: (0.5 * (w - target) @ h @ (w - target), h @ (w - target)), np.zeros(20), 300, 0.0


def logistic():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(200, 5)) * [1, 10, 0.1, 1, 1]
    y = np.sign(x @ [1, 0.2, 5, -1, 0] + rng.normal(size=200))

    def f(w):
        z = y * (x @ w)
        p = 0.5 * (1 - np.tanh(z / 2))
        return np.logaddexp(0, -z).mean() + 5e-4 * w @ w, -(x.T @ (y * p)) / 200 + 1e-3 * w

    return f, np.zeros(5), 150, 0.24467


def valley():
    def f(w):
        a, b = w
        return (1 - a) ** 2 + 100 * (b - a * a) ** 2, np.array(
            [-2 * (1 - a) - 400 * a * (b - a * a), 200 * (b - a * a)]
        )

    return f, np.array([-1.2, 1.0]), 200, 0.0


@pytest.mark.parametrize("problem", [quadratic, logistic, valley])
def test_challenge_minimize(problem):
    from challenge05 import minimize

    f, w0, budget, best = problem()
    calls = 0

    def counted(w):
        nonlocal calls
        calls += 1
        assert calls <= budget, "budget exceeded"
        return f(w)

    w = minimize(counted, w0.copy(), budget)
    assert f(w)[0] < best + 1e-3, f"loss {f(w)[0]:.5f}, target {best + 1e-3:.5f}"
