import random

import pytest
from timing import seconds


def test_timed_count_groups():
    from timed04 import count_groups

    assert count_groups(5, [(0, 1), (2, 1)]) == 3 and count_groups(0, []) == 0 and count_groups(2, [(1, 1), (0, 1), (1, 0)]) == 1
    n = 100_000
    links = [(i, i + 1) for i in range(n - 1)]
    random.Random(0).shuffle(links)
    assert count_groups(n, links) == 1
    assert seconds(lambda: count_groups(n, links)) < 3.0, "O(n + links) is possible"


def test_timed_finish_time():
    from timed04 import finish_time

    hours = {"clean": 2, "split": 1, "train": 8, "eval": 1, "report": 1}
    needs = {"split": ["clean"], "train": ["split"], "eval": ["train", "split"], "report": ["clean"]}
    assert finish_time(hours, needs) == 12 and finish_time({}, {}) == 0 and finish_time({"a": 3, "b": 5}, {}) == 5
    with pytest.raises(ValueError):
        finish_time({"a": 1, "b": 1, "c": 1}, {"a": ["b"], "b": ["a"]})
    with pytest.raises(ValueError):
        finish_time({"a": 1, "b": 1}, {"a": ["a"]})
    rng = random.Random(0)
    for _ in range(100):
        h = {str(i): rng.randint(1, 9) for i in range(8)}
        d = {str(i): [str(j) for j in range(i) if rng.random() < 0.3] for i in range(8)}

        def end(job):
            return h[job] + max((end(b) for b in d[job]), default=0)

        shuffled = rng.sample(list(h), 8)
        assert finish_time({k: h[k] for k in shuffled}, d) == max(map(end, h))
    layers = {f"{i}{s}": 1 for i in range(2_000) for s in "ab"}
    links = {f"{i}{s}": [f"{i - 1}a", f"{i - 1}b"] for i in range(1, 2_000) for s in "ab"}
    assert finish_time(layers, links) == 2_000, "visit each job once: there are 2^2000 paths here"


def test_timed_convert():
    from timed04 import convert

    large = [("a", "b", 1e200), ("b", "c", 1e200), ("c", "d", 1e-200)]
    assert convert(large, 1, "a", "d") == pytest.approx(1e200)
    assert convert(large, 1e200, "d", "a") == pytest.approx(1)

    rates = [("km", "m", 1000.0), ("m", "cm", 100.0), ("hour", "s", 3600.0), ("mile", "km", 1.609344)]
    assert convert(rates, 2, "km", "cm") == pytest.approx(200_000)
    assert convert(rates, 100, "cm", "mile") == pytest.approx(1 / 1609.344)
    assert convert(rates, 5, "m", "m") == pytest.approx(5) and convert(rates, 0.5, "km", "m") == pytest.approx(500)
    assert convert(rates, 0, "km", "m") == 0  # 0 is an answer, None is not
    assert convert(rates, 1, "km", "s") is None and convert(rates, 1, "kg", "kg") is None
    assert convert(rates + [("mile", "m", 1609.344)], 1, "mile", "cm") == pytest.approx(160_934.4)  # two paths
    chain = [(str(i), str(i + 1), 2.0 if i % 2 else 0.5) for i in range(20_000)]
    assert convert(chain, 3, "0", "20000") == pytest.approx(3)
