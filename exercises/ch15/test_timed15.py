"""Tests for the timed problems of chapter 15."""
import math
import random
import statistics

import pytest
from timing import seconds


def test_timed_first_bad():
    from timed15 import first_bad

    for n in [*range(2, 70), 1000, 1024, 1025]:
        for first in {1, 2, n // 3 + 1, n // 2, n - 2, n - 1} & set(range(1, n)):
            asked = []
            assert first_bad(n, lambda i: asked.append(i) or i >= first) == first
            assert len(asked) <= math.ceil(math.log2(n)) and all(0 < i < n - 1 for i in asked), (n, first, asked)


def test_timed_spikes():
    from timed15 import spikes

    assert spikes([], 3, 2.0) == [] and spikes([1.0, 9.0, 1.0], 3, 2.0) == [] and spikes([1.0, 1.0, 1.0, 2.0, 2.1], 3, 2.0) == [4]
    rng = random.Random(0)
    for _ in range(500):
        k, factor = rng.choice([1, 3, 5]), rng.choice([1.0, 1.5, 2.0])
        losses = [float(rng.randint(1, 6)) for _ in range(rng.randint(0, 25))]
        want = [i for i in range(k, len(losses)) if losses[i] > factor * statistics.median(losses[i - k:i])]
        assert spikes(list(losses), k, factor) == want, (losses, k, factor)
    many = [rng.random() for _ in range(100_000)]
    assert seconds(lambda: spikes(many, 501, 1.9)) < 2


def test_timed_changed():
    from timed15 import changed

    old = {"rate": 0.1, "model": {"depth": 4, "norm": "layer", "drop": 0.1}, "seed": 1, "data": {}, "x": {"y": 1}, "same": {"z": [1]}}
    new = {"rate": 0.2, "model": {"depth": 4, "norm": None, "width": 16}, "seed": True, "data": {"path": "a"}, "x": 3, "same": {"z": [1]}, "e": {}}
    assert changed(old, new) == ["data.path: added 'a'", "e: added {}", "model.drop: removed 0.1", "model.norm: 'layer' -> None",
                                 "model.width: added 16", "rate: 0.1 -> 0.2", "seed: 1 -> True", "x: {'y': 1} -> 3"]
    assert changed(old, old) == [] and changed({}, {}) == [] and changed({"a": 1}, {"a": 1.0}) == ["a: 1 -> 1.0"]
    assert changed({"a": {"b": 1}}, {}) == ["a: removed {'b': 1}"]
