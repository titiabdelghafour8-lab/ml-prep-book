import numpy as np
import pytest
from loader import BatchLoader
from numerics import log_softmax
from standardize import Standardizer


# [snip:test_loader]
def make_loader(n=10, **options):
    x = np.arange(n)
    return BatchLoader(x=x, y=x * 100, batch_size=3, **options)


def test_every_row_appears_exactly_once():
    seen = np.concatenate([x for x, _ in make_loader().epoch(0)])
    assert sorted(seen) == list(range(10))


def test_inputs_stay_with_their_targets():
    for x, y in make_loader().epoch(0):
        np.testing.assert_array_equal(y, x * 100)


def test_order_is_reproducible_but_changes_between_epochs():
    def order(epoch):
        return [int(v) for x, _ in make_loader(seed=7).epoch(epoch) for v in x]

    assert order(3) == order(3)
    assert order(3) != order(4)
# [/snip]


@pytest.mark.parametrize("drop_last, sizes", [(False, [3, 3, 3, 1]), (True, [3, 3, 3])])
def test_last_batch(drop_last, sizes):
    assert [len(x) for x, _ in make_loader(drop_last=drop_last).epoch(0)] == sizes


def test_loader_rejects_bad_input():
    with pytest.raises(ValueError):
        BatchLoader(np.zeros(3), np.zeros(4), 2)
    with pytest.raises(ValueError):
        BatchLoader(np.zeros(3), np.zeros(3), 0)


def test_standardizer():
    rng = np.random.default_rng(0)
    x = rng.normal(5, 3, size=(200, 4))
    x[:, 2] = 7.0  # a constant column must not divide by zero
    z = Standardizer.fit(x)(x)
    np.testing.assert_allclose(z.mean(0), 0, atol=1e-12)
    np.testing.assert_allclose(z.std(0), [1, 1, 0, 1], atol=1e-12)
    one = rng.normal(size=(3, 4))
    s = Standardizer.fit(x)
    np.testing.assert_allclose(s(one)[1], s(one[1:2])[0])  # rows do not affect each other


def test_log_softmax():
    z = np.random.default_rng(0).normal(size=(4, 5))
    want = np.log(np.exp(z) / np.exp(z).sum(-1, keepdims=True))
    np.testing.assert_allclose(log_softmax(z), want)
    np.testing.assert_allclose(log_softmax(z, axis=0).T, log_softmax(z.T))
    big = log_softmax(np.array([1000.0, 0.0, -1000.0]))
    np.testing.assert_allclose(big, [0, -1000, -2000])
