"""Tests for the reference engine used in the chapter."""
import numpy as np
import pytest
from gradcheck import gradcheck
from tensor import Tensor, cross_entropy, unbroadcast
from train_spiral import MLP, accuracy, make_spirals, train
from value import Value

rng = np.random.default_rng(1)
A, B = rng.normal(size=(3, 4)), rng.normal(size=(4, 2))
POS = rng.uniform(0.5, 2.0, size=(3, 4))
OFF_KINK = np.where(np.abs(A) < 0.05, 0.1, A)
Y = np.array([0, 3, 1])

CASES = {
    "add_broadcast_row": (lambda a, b: a + b, (A, rng.normal(size=4))),
    "add_broadcast_col": (lambda a, b: a + b, (A, rng.normal(size=(3, 1)))),
    "add_scalar": (lambda a, b: a + b, (A, np.array(0.7))),
    "mul_broadcast": (lambda a, b: a * b, (A, rng.normal(size=(3, 1)))),
    "mul_both_stretch": (lambda a, b: a * b, (rng.normal(size=(3, 1)), rng.normal(size=(1, 4)))),
    "mul_self": (lambda a: a * a, (A,)),
    "sub": (lambda a, b: a - b, (A, POS)),
    "rsub": (lambda a: 1.0 - a, (A,)),
    "div": (lambda a, b: a / b, (A, POS)),
    "pow": (lambda a: a**3, (A,)),
    "matmul": (lambda a, b: a @ b, (A, B)),
    "sum_all": (lambda a: a.sum(), (A,)),
    "sum_axis": (lambda a: a.sum(axis=1), (A,)),
    "sum_axis_keep": (lambda a: a.sum(axis=0, keepdims=True), (A,)),
    "mean": (lambda a: a.mean(), (A,)),
    "relu": (lambda a: a.relu(), (OFF_KINK,)),
    "tanh": (lambda a: a.tanh(), (A,)),
    "exp": (lambda a: a.exp(), (A,)),
    "log": (lambda a: a.log(), (POS,)),
    "cross_entropy": (lambda a: cross_entropy(a, Y), (A,)),
    "fan_out": (lambda a, b: (a @ b).tanh() * (a @ b) + (a @ b), (A, B)),
}


@pytest.mark.parametrize("name", CASES)
def test_gradients_match_finite_differences(name):
    f, args = CASES[name]
    assert gradcheck(f, *args) < 1e-7


def test_gradcheck_detects_a_wrong_gradient():
    def wrong(x):
        return Tensor(x.data**2, parents=(x,), vjp=lambda g: (g * x.data,))  # missing 2

    assert gradcheck(wrong, A) > 0.1


def test_scalar_worked_example():
    a, b = Value(2.0), Value(-3.0)
    loss = (a * b + a) ** 2
    loss.backward()
    assert (loss.data, a.grad, b.grad) == (16.0, 16.0, -16.0)


def test_scalar_ops_against_math():
    x = Value(0.3)
    ((1 - x) / (x + 2.0) - x.tanh()).backward()
    want = -3.0 / 2.3**2 - (1 - np.tanh(0.3) ** 2)
    assert x.grad == pytest.approx(want, rel=1e-12)


def test_backward_twice_accumulates_exactly_twice():
    a = Value(2.0)
    loss = (a * a) * a
    loss.backward()
    loss.backward()
    assert a.grad == 24.0


def test_deep_graph_does_not_hit_the_recursion_limit():
    x = y = Value(1.0)
    for _ in range(50_000):
        y = y + 1.0
    y.backward()
    assert x.grad == 1.0


def test_no_graph_without_requires_grad():
    out = Tensor(A) @ Tensor(B)
    assert out._parents == () and out._vjp is None


def test_ndarray_on_the_left():
    t = Tensor(A, requires_grad=True)
    assert isinstance(A + t, Tensor) and isinstance(A * t, Tensor)


def test_cross_entropy_survives_huge_logits():
    t = Tensor([[1000.0, 0.0], [0.0, 1000.0]], requires_grad=True)
    loss = cross_entropy(t, np.array([0, 0]))
    loss.backward()
    assert loss.data == 500.0 and np.isfinite(t.grad).all()


def test_unbroadcast_shapes():
    assert unbroadcast(np.ones((5, 3, 4)), (3, 1)).tolist() == [[20.0]] * 3
    assert unbroadcast(np.ones((2, 2)), ()).shape == ()


def test_backward_rejects_non_scalar():
    with pytest.raises(ValueError):
        (Tensor(A, True) * 2.0).backward()


def test_mlp_learns_spirals_and_linear_model_does_not():
    x, y = make_spirals(100, seed=0)
    xt, yt = make_spirals(100, seed=1)
    mlp, linear = MLP([2, 32, 32, 3]), MLP([2, 3])
    train(mlp, x, y)
    train(linear, x, y)
    assert accuracy(mlp, xt, yt) > 0.9 and accuracy(linear, xt, yt) < 0.7
