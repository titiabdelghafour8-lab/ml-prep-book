import itertools
import random
from collections import Counter

import pytest
from timing import seconds


def test_timed_pick():
    from timed03 import pick

    assert pick([5e-324, 5e-324], .75) == 0

    assert [pick([1, 3, 4], u) for u in (0.0, 0.2, 0.25, 0.7, 0.75, 0.99)] == [0, 0, 1, 1, 2, 2]
    assert pick([0, 0, 2, 2], 0.0) == 2 and pick([0, 2, 2], 0.999) == 1 and pick([5], 0.5) == 0
    assert pick([0.25, 1.0], 0.5) == 1 and pick([0.25, 0.5, 1.0], 0.3) == 1
    big = list(range(1, 1_000_001))
    assert seconds(lambda: [pick(big, i / 1000) for i in range(1000)]) < 0.5, "O(log N) is possible"


def test_timed_reservoir():
    from timed03 import reservoir

    rng = random.Random(0)
    assert sorted(reservoir(iter([4, 5]), 3, rng)) == [4, 5] and reservoir(iter([4, 4]), 2, rng) == [4, 4]
    count = Counter(tuple(sorted(reservoir(iter(range(5)), 2, rng))) for _ in range(20_000))
    for pair in itertools.combinations(range(5), 2):
        assert count[pair] / 20_000 == pytest.approx(0.1, abs=0.012), f"{pair} is not equally likely"


class Item(int):
    """An integer that counts how many of its kind are alive."""

    alive = most = 0

    def __new__(cls, value):
        Item.alive += 1
        Item.most = max(Item.most, Item.alive)
        return super().__new__(cls, value)

    def __del__(self):
        Item.alive -= 1


def test_timed_reservoir_keeps_k_items():
    from timed03 import reservoir

    assert len(reservoir((Item(i) for i in range(1000)), 3, random.Random(0))) == 3
    assert Item.most < 10, f"{Item.most} items were in memory at once, for k = 3"


def test_timed_smallest_limit():
    from timed03 import smallest_limit

    assert smallest_limit([7, 2, 5, 10, 8], 2) == 18 and smallest_limit([4], 3) == 4
    rng = random.Random(0)
    for _ in range(200):
        s = [rng.randint(1, 9) for _ in range(rng.randint(1, 7))]
        k, best = rng.randint(1, 4), sum(s)
        for cuts in range(min(k, len(s))):
            for c in itertools.combinations(range(1, len(s)), cuts):
                ends = [0, *c, len(s)]
                best = min(best, max(sum(s[i:j]) for i, j in zip(ends, ends[1:])))
        assert smallest_limit(s, k) == best, (s, k)
    assert seconds(lambda: smallest_limit([1_000_000] * 5_000, 70)) < 1.0, "search for the limit, do not try them all"
