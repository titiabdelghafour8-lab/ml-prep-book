import ast
import inspect
import itertools
import warnings

import numpy as np
import pytest


def assert_no_loops(module):
    loops = (ast.For, ast.While, ast.ListComp, ast.GeneratorExp, ast.SetComp, ast.DictComp)
    tree = ast.parse(inspect.getsource(module))
    assert not any(isinstance(n, loops) for n in ast.walk(tree)), "no Python loops here"


# ---------------------------------------------------------------- 1.2
def test_ex2_shape():
    from ex2_broadcast import broadcast_shape

    shapes = [(), (1,), (3,), (4,), (0,), (3, 1), (1, 4), (3, 4), (2, 3, 4), (2, 1, 1), (5, 3, 1)]
    for a, b in itertools.product(shapes, repeat=2):
        try:
            want = np.broadcast_shapes(a, b)
        except ValueError:
            with pytest.raises(ValueError):
                broadcast_shape(a, b)
        else:
            assert tuple(broadcast_shape(a, b)) == want, (a, b)


def test_ex2_strides():
    from ex2_broadcast import broadcast_strides

    cases = [((3,), (2, 3)), ((3, 1), (3, 4)), ((2, 1, 4), (5, 2, 3, 4)), ((), (2, 2)), ((2, 3), (2, 3)),
             ((1, 3), (1, 3)), ((1, 3), (2, 1, 3))]
    for shape, target in cases:
        x = np.zeros(shape)
        got = broadcast_strides(shape, x.strides, target)
        want = np.broadcast_to(x, target).strides
        assert len(got) == len(target)
        assert all(g == w for g, w, n in zip(got, want, target) if n != 1), (shape, target)


# ---------------------------------------------------------------- 1.3
def test_ex3_batch():
    import ex3_windows as m

    tokens = np.arange(100) * 10
    x, y = m.lm_batch(tokens, np.array([0, 5, 95]), 4)
    np.testing.assert_array_equal(x, [[0, 10, 20, 30], [50, 60, 70, 80], [950, 960, 970, 980]])
    np.testing.assert_array_equal(y, x + 10)
    for bad in ([96], [-1]):
        with pytest.raises(ValueError):
            m.lm_batch(tokens, np.array(bad), 4)
    assert_no_loops(m)


def test_ex3_windows_is_a_view():
    from ex3_windows import all_windows

    tokens = np.arange(50)
    w = all_windows(tokens, 8)
    np.testing.assert_array_equal(w, [tokens[i : i + 8] for i in range(43)])
    assert np.shares_memory(w, tokens)


# ---------------------------------------------------------------- 1.4
def test_ex4_group_means():
    import ex4_group_means as m

    rng = np.random.default_rng(0)
    x, labels = rng.normal(size=(500, 3)), rng.integers(0, 6, 500)
    labels[labels == 4] = 2  # group 4 is empty
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = m.group_means(x, labels, 6)
    assert got.shape == (6, 3) and np.isnan(got[4]).all()
    for g in (0, 1, 2, 3, 5):
        np.testing.assert_allclose(got[g], x[labels == g].mean(0))
    assert_no_loops(m)


# ---------------------------------------------------------------- 1.5
def feed(x, sizes):
    from ex5_running_stats import RunningStats

    s = RunningStats(x.shape[1])
    for part in np.split(x, np.cumsum(sizes)):
        s.update(part)
    return s


def test_ex5_matches_numpy():
    x = np.random.default_rng(0).normal(3, [1, 5], size=(1000, 2)).astype(np.float32)
    s = feed(x, [1, 300, 299])
    np.testing.assert_allclose(s.mean, x.astype("f8").mean(0), rtol=1e-10)
    np.testing.assert_allclose(s.std, x.astype("f8").std(0), rtol=1e-10)


def test_ex5_large_offset():
    noise = np.random.default_rng(1).normal(size=(1000, 2))
    s = feed(1e9 + noise, [10, 490])
    np.testing.assert_allclose(s.std, noise.std(0), rtol=1e-5)


def test_ex5_merge():
    from ex5_running_stats import RunningStats

    x = np.random.default_rng(2).normal(size=(900, 2)) + np.linspace(0, 9, 900)[:, None]
    a, b = feed(x[:200], [100]), feed(x[200:], [400])
    a.merge(b)
    a.merge(RunningStats(2))  # a worker that saw no data
    np.testing.assert_allclose(a.mean, x.mean(0))
    np.testing.assert_allclose(a.std, x.std(0))


# ---------------------------------------------------------------- 1.6
def reference(images):
    x = images.reshape(len(images), -1).astype(float) - 128
    return x / np.sqrt((x**2).sum(1))[:, None]


@pytest.mark.parametrize("shape", [(64, 8, 8), (10, 8, 8)])
def test_ex6_rows_are_correct_and_match_labels(shape):
    from ex6_broken_pipeline import prepare

    images = np.random.default_rng(0).integers(0, 256, size=shape, dtype=np.uint8)
    labels = np.arange(len(images))
    x, y = prepare(images, labels, seed=3)
    assert sorted(y) == list(labels) and list(y) != list(labels)
    np.testing.assert_allclose(x, reference(images)[y])


# ---------------------------------------------------------------- 1.7
def test_ex7_mini_array():
    from ex7_mini_array import MiniArray

    n = np.arange(24).reshape(2, 3, 4)
    m = MiniArray(list(range(24)), (2, 3, 4))
    keys = [0, -1, (1, 2), (slice(None), 1), (slice(None), slice(None, None, -1), 2),
            (1, slice(0, 3, 2), slice(1, 3)), (slice(None), slice(2, 2))]
    for k in keys:
        assert m[k].tolist() == n[k].tolist(), k
        assert m[k].buffer is m.buffer
        assert m[k].T.tolist() == n[k].T.tolist(), k
    assert m[1, 2, 3] == 23 and m.T[3, 2, 1] == 23
    assert m.reshape(6, 4).tolist() == n.reshape(6, 4).tolist()
    assert m[1].reshape(12).tolist() == n[1].reshape(12).tolist()
    for bad in (lambda: m.T.reshape(24), lambda: m[:, 1].reshape(8), lambda: m.reshape(5, 5)):
        with pytest.raises(ValueError):
            bad()
    with pytest.raises(IndexError):
        m[2]


# ---------------------------------------------------------------- challenge
def test_challenge_conv2d():
    import challenge01 as c

    rng = np.random.default_rng(0)
    x, w = rng.normal(size=(2, 3, 7, 9)), rng.normal(size=(4, 3, 3, 2))
    for stride in (1, 2):
        got = c.conv2d(x, w, stride)
        assert got.shape == (2, 4, (7 - 3) // stride + 1, (9 - 2) // stride + 1)
        for n, k, i, j in np.ndindex(got.shape):
            patch = x[n, :, i * stride : i * stride + 3, j * stride : j * stride + 2]
            assert got[n, k, i, j] == pytest.approx((patch * w[k]).sum())
    assert_no_loops(c)
