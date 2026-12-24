"""Every gradient is compared with numerical differences, on inputs where a shortcut gives another answer."""
import ast
import copy
import inspect
import time
import tracemalloc
import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest


def numerical(f: Callable[[], float], array: np.ndarray, h: float = 1e-5) -> np.ndarray:
    """Central differences of f at every entry of array, which f reads."""
    out = np.zeros(array.shape)
    for i in np.ndindex(array.shape):
        old = array[i]
        array[i] = old + h
        up = f()
        array[i] = old - h
        down = f()
        array[i] = old
        out[i] = (up - down) / (2 * h)
    return out


def close(got: np.ndarray, want: np.ndarray, tolerance: float = 1e-7) -> bool:
    return np.shape(got) == np.shape(want) and np.abs(got - want).max(initial=0) <= tolerance * max(1.0, np.abs(want).max(initial=0))


def imports_only_numpy(function: Callable) -> None:
    tree = ast.parse(Path(inspect.getsourcefile(function)).read_text(encoding="utf-8"))
    names = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    names |= {(n.module or "").split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert not names & {"torch", "tensor", "value", "jax", "autograd", "checks12", "gradcheck", "scipy"}, "NumPy only"


# ---------------------------------------------------------------- 12.2
def test_ex2_pair_gradient():
    from ex2_pair_gradient import loss_and_gradient

    rng = np.random.default_rng(0)
    n = rng.integers(0, 6, size=(4, 5))
    n[2] = 0  # a character that nothing followed
    W = rng.normal(size=(4, 5))
    before = W.copy(), n.copy()
    pairs = [(a, b) for a in range(4) for b in range(5) for _ in range(n[a, b])]

    def slowly(decay: float) -> float:
        z = W - np.log(np.exp(W).sum(axis=1, keepdims=True))
        return -np.mean([z[a, b] for a, b in pairs]) + decay / 2 * (W**2).sum()

    for decay in (0.0, 0.3):
        loss, grad = loss_and_gradient(W, n, decay)
        assert loss == pytest.approx(slowly(decay), abs=1e-12)
        assert close(grad, numerical(lambda: slowly(decay), W))
    assert np.array_equal(before[0], W) and np.array_equal(before[1], n)
    big = n.astype(np.int64) * 1_000_000_000
    assert loss_and_gradient(W, big)[0] == pytest.approx(slowly(0.0), abs=1e-12)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        loss, grad = loss_and_gradient(np.array([[1000.0, 0.0]]), np.array([[0, 1]]))
    assert loss == pytest.approx(1000) and close(grad, np.array([[1.0, -1.0]]))
    loss, grad = loss_and_gradient(np.array([[1000.0, 0.0], [0.0, 0.0]]), np.array([[1, 0], [1, 1]]))
    assert loss == pytest.approx(2 * np.log(2) / 3) and close(grad, np.zeros((2, 2))), "each row has its own largest score"
    for small in (np.array([[1000, -1000]], dtype=np.float16), np.array([[100, -100]], dtype=np.int8)):
        loss, grad = loss_and_gradient(small, np.array([[1, 0]]))
        assert abs(loss) < 1e-12 and close(grad, np.zeros((1, 2))), f"{small.dtype} is too small for the way"
        assert loss_and_gradient(small, np.array([[1, 0]]), 1.0)[0] == pytest.approx(float(small[0, 0]) ** 2)


# ---------------------------------------------------------------- 12.3
def test_ex3_tied():
    from ex3_tied import tied_gradients

    imports_only_numpy(tied_gradients)
    rng = np.random.default_rng(1)
    E, U = rng.normal(size=(6, 3)), rng.normal(size=(6, 3))
    x, y = np.array([[1, 1], [0, 1], [4, 2], [1, 0], [1, 4]]), np.array([1, 5, 1, 0, 2])  # 3 is never used, 5 only as an answer
    before = E.copy(), U.copy()

    def loss() -> float:
        z = np.tanh(E[x].reshape(5, -1) @ U) @ E.T
        z = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        return -z[np.arange(5), y].mean()

    got, dE, dU = tied_gradients(E, U, x, y)
    assert got == pytest.approx(loss(), abs=1e-12)
    assert close(dU, numerical(loss, U)), "the gradient of U"
    assert close(dE, numerical(loss, E)), "the gradient of E"
    assert np.array_equal(E, before[0]) and np.array_equal(U, before[1])


# ---------------------------------------------------------------- 12.4
def small_model(seed: int = 2) -> tuple:
    rng = np.random.default_rng(seed)
    p = {"E": rng.normal(size=(5, 2)), "W": rng.normal(size=(6, 4)), "g": rng.normal(1, 0.3, size=4), "b": rng.normal(size=4),
         "V": rng.normal(size=(4, 5)), "c": rng.normal(size=5)}
    p["W"][:, 1] *= 0.03  # a unit that hardly moves: here EPS matters
    x = np.array([[0, 0, 1], [0, 1, 1], [2, 1, 0], [1, 1, 1], [3, 0, 2], [0, 2, 3], [3, 3, 0]])
    return p, x, np.array([1, 0, 2, 4, 1, 1, 3])


def test_ex4_by_hand(monkeypatch):
    from ex4_by_hand import ORDER, WEIGHTS, backward, forward

    imports_only_numpy(backward)
    p, x, y = small_model()
    s = forward(p, x, y)
    before = copy.deepcopy((p, s))
    g = backward(p, s, x, y)
    right = []
    for name in ORDER + WEIGHTS:
        if name in p:
            want = numerical(lambda: forward(p, x, y)["loss"], p[name])
        else:
            nudge = {name: np.zeros(s[name].shape)}
            want = numerical(lambda: forward(p, x, y, nudge)["loss"], nudge[name], h=1e-7)
        assert name in g, f"no gradient for {name}. Right so far: {right}"
        assert close(g[name], want, 1e-6), f"the gradient of {name} is wrong. Right so far: {right}"
        right.append(name)
    for old, new in zip(before, (p, s)):
        assert all(np.array_equal(old[k], new[k]) for k in old), "do not change the inputs"

    def forbidden(*inputs: object) -> None:
        raise AssertionError("backward works from the saved arrays, without another forward pass")

    monkeypatch.setitem(backward.__globals__, "forward", forbidden)
    backward(p, s, x, y)


def test_ex4_through_the_norm():
    from ex4_by_hand import EPS, through_the_norm

    rng = np.random.default_rng(3)
    for scale in (1.0, 0.003):
        u, ds = rng.normal(size=(6, 3)) * scale, rng.normal(size=(6, 3))
        d = u - u.mean(axis=0)
        r = ((d**2).mean(axis=0) + EPS) ** -0.5

        def value() -> float:
            d = u - u.mean(axis=0)
            return float((ds * d * ((d**2).mean(axis=0) + EPS) ** -0.5).sum())

        assert close(through_the_norm(ds, d * r, r), numerical(value, u, h=1e-7), 1e-5)


def test_ex4_against_pytorch():
    """The same numbers from the most used engine. Skipped without PyTorch: Chapter 13 installs it."""
    torch = pytest.importorskip("torch")
    from ex4_by_hand import EPS, WEIGHTS, backward, forward

    p, x, y = small_model(4)
    g = backward(p, forward(p, x, y), x, y)
    t = {k: torch.tensor(v, requires_grad=True) for k, v in p.items()}
    u = t["E"][torch.tensor(x)].reshape(len(x), -1) @ t["W"]
    a = torch.nn.functional.batch_norm(u, None, None, t["g"], t["b"], training=True, eps=EPS)
    torch.nn.functional.cross_entropy(torch.tanh(a) @ t["V"] + t["c"], torch.tensor(y)).backward()
    for name in WEIGHTS:
        assert close(g[name], t[name].grad.numpy(), 1e-12), name


# ---------------------------------------------------------------- 12.5
def test_ex5_broken_step():
    from ex5_broken_step import step

    imports_only_numpy(step)
    rng = np.random.default_rng(5)
    p = {"E": rng.normal(size=(4, 2)), "W": rng.normal(size=(6, 3)), "b": rng.normal(size=3), "V": rng.normal(size=(3, 4)), "c": rng.normal(size=4)}
    x, y = np.array([[0, 0, 1], [2, 1, 1], [0, 1, 0], [1, 1, 1], [2, 0, 2]]), np.array([1, 3, 0, 1, 0])

    def loss() -> float:
        z = np.tanh(p["E"][x].reshape(5, -1) @ p["W"] + p["b"]) @ p["V"] + p["c"]
        z = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        return -z[np.arange(5), y].mean()

    want, start = {k: numerical(loss, v) for k, v in p.items()}, copy.deepcopy(p)
    first = loss()
    assert step(p, x, y, 0.7) == pytest.approx(first, abs=1e-12)
    for name in p:
        assert close((start[name] - p[name]) / 0.7, want[name], 1e-6), f"the step of {name} does not follow the gradient"


# ---------------------------------------------------------------- 12.6
def test_ex6_mixture():
    from ex6_mixture import best_share

    rng = np.random.default_rng(6)
    grid = np.linspace(0, 1, 2001)
    inside = 0
    for _ in range(60):
        n = int(rng.integers(1, 9))
        a, b = rng.uniform(0.01, 1, size=(2, n))
        w = best_share(a, b)
        cost = lambda w: -np.log(w * a + (1 - w) * b).mean()
        assert 0 <= w <= 1 and cost(w) <= min(cost(g) for g in grid) + 1e-12
        inside += 0 < w < 1
    assert inside > 10
    # Chances q for the first model alone being right, 1 - q for the second: the best share is q itself.
    first = np.array([1.0] * 3 + [1e-300] * 7)
    second = np.array([1e-300] * 3 + [1.0] * 7)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert best_share(first, second) == pytest.approx(0.3, abs=1e-6)
        assert best_share(np.array([0.5, 0.4]), np.array([0.2, 0.4])) == pytest.approx(1, abs=1e-6)
        assert best_share(np.array([0.2, 0.4]), np.array([0.5, 0.4])) == pytest.approx(0, abs=1e-6)
        assert best_share(np.array([0.3, 0.2]), np.array([0.3, 0.2])) == 0.5
        assert best_share(np.array([3e-300, 1e-300]), np.array([1e-300, 3e-300])) == pytest.approx(0.5, abs=1e-6)
        for near in (np.nextafter(0.5, 1), 0.5 + 1e-12, 0.5 + 1e-5):  # almost equal models: judge the loss, not the place
            a = np.array([0.5, near])
            w = best_share(a, a[::-1])
            assert 0 <= w <= 1 and -np.log(w * a + (1 - w) * a[::-1]).mean() <= -np.log(a.mean()) + 1e-12
    a, b = rng.uniform(0.01, 1, size=(2, 1_000_000))
    begin = time.perf_counter()
    best_share(a, b)
    assert time.perf_counter() - begin < 5


# ---------------------------------------------------------------- 12.8
def test_ex8_skip_grams():
    from ex8_skip_grams import sampled_gradients

    imports_only_numpy(sampled_gradients)
    rng = np.random.default_rng(8)
    E, C = rng.normal(size=(5, 3)), rng.normal(size=(5, 3))
    centre, near = np.array([0, 0, 2, 1]), np.array([1, 1, 0, 2])
    wrong = np.array([[3, 3], [1, 0], [4, 0], [2, 3]])  # repeats, and twice the neighbour itself

    def loss() -> float:
        s = lambda t: 1 / (1 + np.exp(-t))
        total = 0.0
        for i in range(4):
            total -= np.log(s(E[centre[i]] @ C[near[i]])) + sum(np.log(s(-E[centre[i]] @ C[k])) for k in wrong[i])
        return total / 4

    got, dE, dC = sampled_gradients(E, C, centre, near, wrong)
    assert got == pytest.approx(loss(), abs=1e-12)
    assert close(dE, numerical(loss, E)) and close(dC, numerical(loss, C))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for sign in (1, -1):
            got, dE, dC = sampled_gradients(np.array([[1000.0 * sign]]), np.array([[1.0], [1.0]]), np.array([0]), np.array([0]), np.array([[1]]))
            assert got == pytest.approx(1000) and np.isfinite(dE).all() and np.isfinite(dC).all()
    words = 200_000
    E, C = np.zeros((words, 8)), np.zeros((words, 8))
    i, j, k = rng.integers(words, size=200), rng.integers(words, size=200), rng.integers(words, size=(200, 5))
    tracemalloc.start()
    sampled_gradients(E, C, i, j, k)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < E.nbytes + C.nbytes + 2_000_000, "memory for every word"


# ---------------------------------------------------------------- challenge
@pytest.mark.parametrize("hidden", [[], [7], [6, 5, 4]])
def test_challenge_gradients(hidden):
    from challenge12 import loss_and_gradients, start

    imports_only_numpy(loss_and_gradients)
    arrays = start(5, 3, 2, hidden, seed=0)
    sizes = [6, *hidden, 5]
    want = [(5, 2)] + [shape for a, b in zip(sizes, sizes[1:]) for shape in ((a, b), (b,))]
    assert [a.shape for a in arrays] == want
    rng = np.random.default_rng(1)
    arrays = [a + rng.normal(size=a.shape) * 0.5 for a in arrays]
    x, y = rng.integers(5, size=(9, 3)), rng.integers(5, size=9)
    before = copy.deepcopy(arrays)

    def loss() -> float:
        h = arrays[0][x].reshape(9, -1)
        for i in range(1, len(arrays), 2):
            h = h @ arrays[i] + arrays[i + 1]
            h = np.tanh(h) if i < len(arrays) - 2 else h
        return -(h - np.log(np.exp(h).sum(axis=1, keepdims=True)))[np.arange(9), y].mean()

    got, grads = loss_and_gradients(arrays, x, y)
    assert got == pytest.approx(loss(), abs=1e-12) and len(grads) == len(arrays)
    for i, (array, grad) in enumerate(zip(arrays, grads)):
        assert close(grad, numerical(loss, array), 1e-6), f"array {i} of {[a.shape for a in arrays]}"
    assert all(np.array_equal(a, b) for a, b in zip(before, arrays))


def test_challenge_training():
    """The next number is (first + 2 * last) mod 7. No table of single characters can know it."""
    from challenge12 import loss_and_gradients, start

    rng = np.random.default_rng(2)
    x = rng.integers(7, size=(3000, 3))
    y = (x[:, 0] + 2 * x[:, 2]) % 7
    arrays = start(7, 3, 8, [64, 32], seed=3)
    assert abs(loss_and_gradients(arrays, x, y)[0] - np.log(7)) < 0.3
    for seed in range(10):
        assert abs(loss_and_gradients(start(7, 3, 8, [], seed=seed), x, y)[0] - np.log(7)) < 0.3, "a small last layer"
    for _ in range(2500):
        rows = rng.integers(3000, size=64)
        for array, grad in zip(arrays, loss_and_gradients(arrays, x[rows], y[rows])[1]):
            array -= 0.3 * grad
    assert loss_and_gradients(arrays, x, y)[0] < 0.1
