import random
import statistics
from functools import lru_cache

import pytest
from timing import seconds


def test_timed_top_words():
    from timed05 import top_words

    assert top_words("b a c a b d".split(), 3) == ["a", "b", "c"]
    assert top_words("z a z b".split(), 2) == ["z", "a"]
    assert top_words(["x"], 5) == ["x"] and top_words([], 2) == []


def test_timed_running_median():
    from timed05 import RunningMedian

    for v in (1e308, -1e308, 5e-324):
        pair = RunningMedian()
        pair.add(v)
        pair.add(v)
        assert pair.median() == v

    rng, m, seen = random.Random(0), RunningMedian(), []
    for _ in range(500):
        v = rng.randint(-50, 50) / 4
        m.add(v)
        seen.append(v)
        assert m.median() == pytest.approx(statistics.median(seen))

    def many():
        big = RunningMedian()
        for i in range(20_000):
            big.add(-i)
            big.median()

    assert seconds(many) < 1.0, "do not sort at each step"


def test_timed_edit_distance():
    from timed05 import edit_distance

    assert edit_distance("kitten", "sitting") == 3 and edit_distance("", "abc") == 3 and edit_distance("ab", "") == 2
    assert edit_distance("the cat sat".split(), "a cat sat down".split()) == 2 and edit_distance([1, 2], ["1", 2]) == 1
    rng = random.Random(0)
    for _ in range(100):
        a, b = ("".join(rng.choice("ab") for _ in range(rng.randint(0, 8))) for _ in range(2))

        @lru_cache(None)
        def d(i, j):
            if min(i, j) == 0:
                return i + j
            return min(d(i - 1, j) + 1, d(i, j - 1) + 1, d(i - 1, j - 1) + (a[i - 1] != b[j - 1]))

        assert edit_distance(a, b) == d(len(a), len(b)), (a, b)
    assert edit_distance("ab" * 400, "ba" * 400) == 2
