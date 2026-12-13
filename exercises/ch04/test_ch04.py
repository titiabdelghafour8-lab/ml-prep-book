"""Tests for the chapter 4 exercises. Run one with: pytest exercises/ch04 -k ex5"""
import math

import numpy as np
import pytest

rng = np.random.default_rng(7)


@pytest.fixture(autouse=True)
def same_numbers():
    """Each test draws the same numbers, alone or with the others."""
    global rng
    rng = np.random.default_rng(7)


def numeric_grad(f, x, h=1e-5):
    """Central differences for a scalar function f of an array x."""
    x = np.array(x, dtype=float)
    out = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        old = x[i]
        x[i] = old + h
        up = f(x)
        x[i] = old - h
        down = f(x)
        x[i] = old
        out[i] = (up - down) / (2 * h)
    return out


# ---------------------------------------------------------------- 4.2
def test_ex2_div():
    from ex2_vjps import vjp_div

    a, b, g = rng.normal(size=(3, 2)), rng.uniform(1, 2, (3, 2)), rng.normal(size=(3, 2))
    da, db = vjp_div(g, a, b)
    np.testing.assert_allclose(da, numeric_grad(lambda a: (g * a / b).sum(), a), atol=1e-7)
    np.testing.assert_allclose(db, numeric_grad(lambda b: (g * a / b).sum(), b), atol=1e-7)


def test_ex2_sigmoid():
    from ex2_vjps import vjp_sigmoid

    x, g = rng.normal(size=5), rng.normal(size=5)
    sig = lambda x: 1 / (1 + np.exp(-x))
    np.testing.assert_allclose(
        vjp_sigmoid(g, sig(x)), numeric_grad(lambda x: (g * sig(x)).sum(), x), atol=1e-7
    )


def test_ex2_max():
    from ex2_vjps import vjp_max

    x, g = rng.normal(size=(4, 5)), rng.normal(size=4)
    np.testing.assert_allclose(
        vjp_max(g, x), numeric_grad(lambda x: (g * x.max(axis=1)).sum(), x), atol=1e-7
    )


def test_ex2_max_shares_ties():
    from ex2_vjps import vjp_max

    got = vjp_max(np.array([6.0]), np.array([[2.0, 5.0, 5.0, 5.0]]))
    np.testing.assert_allclose(got, [[0, 2, 2, 2]])


# ---------------------------------------------------------------- 4.3
def test_ex3_distances_and_gradient():
    from ex3_pairwise import pairwise_sq_dists, vjp_pairwise_sq_dists

    x, y, g = rng.normal(size=(4, 3)), rng.normal(size=(5, 3)), rng.normal(size=(4, 5))
    want = np.array([[((a - b) ** 2).sum() for b in y] for a in x])
    np.testing.assert_allclose(pairwise_sq_dists(x, y), want)
    dx, dy = vjp_pairwise_sq_dists(g, x, y)
    f = lambda x, y: (g * ((x[:, None] - y[None]) ** 2).sum(-1)).sum()
    np.testing.assert_allclose(dx, numeric_grad(lambda v: f(v, y), x), atol=1e-6)
    np.testing.assert_allclose(dy, numeric_grad(lambda v: f(x, v), y), atol=1e-6)


def test_ex3_memory():
    import tracemalloc

    from ex3_pairwise import pairwise_sq_dists, vjp_pairwise_sq_dists

    x, y, g = rng.normal(size=(300, 200)), rng.normal(size=(300, 200)), np.ones((300, 300))
    tracemalloc.start()
    pairwise_sq_dists(x, y)
    vjp_pairwise_sq_dists(g, x, y)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 20e6, "an (N, M, D) array here would need 144 MB"


# ---------------------------------------------------------------- 4.4
def check_order(order, graph, root):
    position = {n: i for i, n in enumerate(order)}
    reachable, todo = set(), [root]
    while todo:
        n = todo.pop()
        if n not in reachable:
            reachable.add(n)
            todo.extend(graph[n])
    assert len(order) == len(position) == len(reachable)
    assert set(order) == reachable
    assert all(position[n] < position[p] for n in reachable for p in graph[n])


@pytest.mark.parametrize(
    "graph",
    [
        {0: []},
        {0: [1, 2], 1: [3], 2: [3], 3: []},  # diamond
        {0: [1, 2], 1: [2], 2: []},  # shortcut
        {0: [2, 1], 1: [2], 2: []},  # same shortcut, other order
        {0: [1, 1], 1: []},  # a parent used twice
        {0: [1], 1: [], 9: [1]},  # node 9 is not reachable
    ],
)
def test_ex4_small_graphs(graph):
    from ex4_toposort import backward_order

    check_order(list(backward_order(0, graph.__getitem__)), graph, 0)


def test_ex4_random_dags():
    from ex4_toposort import backward_order

    for _ in range(50):
        graph = {i: [j for j in range(i + 1, 12) if rng.random() < 0.3] for i in range(12)}
        check_order(list(backward_order(0, graph.__getitem__)), graph, 0)


def test_ex4_long_chain():
    from ex4_toposort import backward_order

    n = 100_000
    order = list(backward_order(0, lambda i: [i + 1] if i + 1 < n else []))
    assert order == list(range(n))


# ---------------------------------------------------------------- 4.5
def test_ex5_loss_and_gradient():
    from ex5_cross_entropy import cross_entropy_and_grad as ce

    z, t = rng.normal(size=(6, 4)), np.array([0, 3, 1, 1, 2, 0])
    z0 = z.copy()
    loss, grad = ce(z, t)
    p = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
    assert loss == pytest.approx(-np.log(p[np.arange(6), t]).mean())
    np.testing.assert_allclose(grad, numeric_grad(lambda z: ce(z, t)[0], z), atol=1e-7)
    np.testing.assert_array_equal(z, z0)


def test_ex5_large_logits():
    from ex5_cross_entropy import cross_entropy_and_grad as ce

    loss, grad = ce(np.array([[1e4, 0.0], [-1e4, 0.0]]), np.array([1, 1]))
    assert loss == pytest.approx(5000.0)
    np.testing.assert_allclose(grad, [[0.5, -0.5], [0.0, 0.0]], atol=1e-12)


def test_ex5_ignored_rows():
    from ex5_cross_entropy import cross_entropy_and_grad as ce

    z = rng.normal(size=(4, 3))
    loss, grad = ce(z, np.array([2, -100, 0, -100]))
    want_loss, want_grad = ce(z[[0, 2]], np.array([2, 0]))
    assert loss == pytest.approx(want_loss)
    np.testing.assert_allclose(grad[[0, 2]], want_grad)
    np.testing.assert_array_equal(grad[[1, 3]], 0)


def test_ex5_everything_ignored():
    from ex5_cross_entropy import cross_entropy_and_grad as ce

    loss, grad = ce(rng.normal(size=(2, 3)), np.array([-100, -100]))
    assert loss == 0.0 and np.array_equal(grad, np.zeros((2, 3)))


# ---------------------------------------------------------------- 4.6 and the challenge
def engine_checks(Value):
    a, b = Value(0.5), Value(-1.5)
    (a * b).tanh().backward()
    slope = 1 - math.tanh(-0.75) ** 2
    assert a.grad == pytest.approx(-1.5 * slope) and b.grad == pytest.approx(0.5 * slope)

    x = Value(3.0)
    (x * x + x).backward()
    assert x.grad == pytest.approx(7.0)

    for swap in (False, True):  # same expression, both operand orders
        x = Value(0.7)
        h = x * x
        y = h * h + h if swap else h + h * h
        y.backward()
        assert x.grad == pytest.approx(2 * 0.7 + 4 * 0.7**3)

    x = Value(2.0)
    y = x * x
    y.backward()
    y.backward()
    assert x.grad == pytest.approx(8.0)


def test_ex6_repaired_engine():
    from ex6_broken_engine import Value

    engine_checks(Value)


def test_challenge_engine():
    from challenge04 import Value

    engine_checks(Value)
    x = Value(2.0)
    (3 * x**3 + 1 + x * 2).backward()
    assert x.grad == pytest.approx(38.0)
    for v, value, slope in [(0.0, math.log(2), 0.5), (1000.0, 1000.0, 1.0), (-1000.0, 0.0, 0.0)]:
        x = Value(v)
        y = x.softplus()
        y.backward()
        assert y.data == pytest.approx(value) and x.grad == pytest.approx(slope)


# ---------------------------------------------------------------- 4.7
def test_ex7_layernorm():
    from ex7_layernorm import layernorm_backward, layernorm_forward

    x, gamma, beta = rng.normal(2, 3, (4, 6)), rng.normal(size=6), rng.normal(size=6)
    g = rng.normal(size=(4, 6))
    out, cache = layernorm_forward(x, np.ones(6), np.zeros(6), eps=0.0)
    np.testing.assert_allclose(out.mean(axis=1), 0, atol=1e-12)
    np.testing.assert_allclose(out.var(axis=1), 1)

    _, cache = layernorm_forward(x, gamma, beta)
    f = lambda x, gamma, beta: (g * layernorm_forward(x, gamma, beta)[0]).sum()
    dx, dgamma, dbeta = layernorm_backward(g, cache)
    np.testing.assert_allclose(dx, numeric_grad(lambda v: f(v, gamma, beta), x), atol=1e-6)
    np.testing.assert_allclose(dgamma, numeric_grad(lambda v: f(x, v, beta), gamma), atol=1e-6)
    np.testing.assert_allclose(dbeta, numeric_grad(lambda v: f(x, gamma, v), beta), atol=1e-6)


# ---------------------------------------------------------------- 4.8
def test_ex8_checkpoint():
    from ex8_checkpoint import checkpoint
    from tensor import Tensor
    from value import topological_order

    calls = 0

    def block(x, w):
        nonlocal calls
        calls += 1
        for _ in range(10):
            x = (x @ w).tanh()
        return x

    x0, w0 = rng.normal(size=(3, 4)), rng.normal(size=(4, 4))
    grads, sizes = [], []
    for use_checkpoint in (False, True):
        x, w = Tensor(x0, True), Tensor(w0, True)
        calls = 0
        h = checkpoint(block, x, w) if use_checkpoint else block(x, w)
        assert calls == 1
        loss = (h * h).sum()
        sizes.append(len(topological_order(loss)))
        loss.backward()
        assert calls == (2 if use_checkpoint else 1)
        grads.append((x.grad, w.grad))
    np.testing.assert_allclose(grads[0][0], grads[1][0])
    np.testing.assert_allclose(grads[0][1], grads[1][1])
    assert sizes[1] <= 6 < sizes[0], "the inner graph is still being kept"
