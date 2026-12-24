"""Tests for the timed problems of chapter 13."""
import itertools
import math
import random
import time

import pytest


def test_timed_memory():
    from timed13 import Memory

    m = Memory(10)
    assert [m.take(4), m.take(3), m.take(3), m.take(1)] == [0, 4, 7, None]
    m.give(4)
    assert m.take(4) is None and m.take(2) == 4 and m.take(1) == 6
    for wrong in (5, 10, -1):
        with pytest.raises(KeyError):
            m.give(wrong)
    m.give(0)
    with pytest.raises(KeyError):
        m.give(0)
    m.give(6), m.give(4), m.give(7)
    assert m.take(11) is None and m.take(10) == 0
    assert Memory(0).take(1) is None

    rng = random.Random(0)
    for _ in range(300):
        size = rng.randint(1, 14)
        m, cells, blocks = Memory(size), [0] * size, {}
        for _ in range(40):
            if blocks and rng.random() < 0.5:
                first = rng.choice(list(blocks))
                n = blocks.pop(first)
                m.give(first)
                cells[first:first + n] = [0] * n
            else:
                n = rng.randint(1, 5)
                want = next((i for i in range(size - n + 1) if not any(cells[i:i + n])), None)
                assert m.take(n) == want
                if want is not None:
                    cells[want:want + n], blocks[want] = [1] * n, n
    m, start = Memory(10**15), time.perf_counter()
    places = [m.take(10**9) for _ in range(20_000)]
    for p in places:
        m.give(p)
    assert m.take(10**15) == 0 and time.perf_counter() - start < 2


def test_timed_peak():
    from timed13 import peak

    assert peak([]) == 0 and peak([(3, 3, 9)]) == 0
    assert peak([(0, 5, 10), (5, 9, 10)]) == 10, "freed at 5, so not there at 5"
    assert peak([(0, 10, 1), (2, 4, 5), (3, 6, 7), (4, 5, 20)]) == 28
    rng = random.Random(1)
    for _ in range(300):
        tensors = [(a, a + rng.randint(0, 5), rng.randint(1, 9)) for a in (rng.randint(0, 12) for _ in range(rng.randint(1, 8)))]
        copy = list(tensors)
        assert peak(tensors) == max(sum(s for a, b, s in tensors if a <= t < b) for t in range(20))
        assert tensors == copy
    many = [(rng.randrange(10**12), 0, 1) for _ in range(3000)]
    start = time.perf_counter()
    peak([(a, a + 10**11, s) for a, _, s in many * 20])
    assert time.perf_counter() - start < 2


def addresses(shape: list[int], strides: list[int]) -> list[int]:
    return [sum(i * s for i, s in zip(index, strides)) for index in itertools.product(*map(range, shape))]


def shapes_of(n: int) -> list[list[int]]:
    return [[]] if n == 1 else [[d, *rest] for d in range(2, n + 1) if n % d == 0 for rest in shapes_of(n // d)]


def test_timed_new_strides():
    from timed13 import new_strides

    assert new_strides([2, 3], [3, 1], [6]) == [1] and new_strides([3, 2], [1, 3], [6]) is None
    assert new_strides([4, 6], [12, 2], [2, 2, 6]) == [24, 12, 2]
    rng = random.Random(2)
    seen = {True: 0, False: 0}
    for _ in range(1500):
        n = rng.choice([4, 8, 12, 16, 24, 36])
        shape, new_shape = rng.choice(shapes_of(n)), rng.choice(shapes_of(n))
        strides, step = [], rng.randint(1, 3)
        for size in reversed(shape):
            strides.insert(0, step)
            step *= size * rng.choice([1, 1, 1, 2])
        if rng.random() < 0.4:
            order = rng.sample(range(len(shape)), len(shape))
            shape, strides = [shape[i] for i in order], [strides[i] for i in order]
        where = addresses(shape, strides)
        steps = [math.prod(new_shape[i + 1:]) for i in range(len(new_shape))]
        guess = [where[s] - where[0] for s in steps]  # the only strides that can be right
        want = guess if addresses(new_shape, guess) == where else None
        assert new_strides(list(shape), list(strides), list(new_shape)) == want, (shape, strides, new_shape)
        seen[want is None] += 1
    assert min(seen.values()) > 100
    assert new_strides([2] * 40, [2**i for i in range(39, -1, -1)], [2**20, 2**20]) == [2**20, 1]
