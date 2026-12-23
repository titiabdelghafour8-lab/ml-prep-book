import itertools
import random

import pytest
from timing import seconds


class Counting(list):
    reads = 0

    def __getitem__(self, i):
        assert not isinstance(i, slice), "slicing copies the list"
        Counting.reads += 1
        return super().__getitem__(i)


def test_timed_find_rotated():
    from timed11 import find_rotated

    assert find_rotated([6, 8, 9, 1, 3], 1) == 3 and find_rotated([], 5) == -1 and find_rotated([4], 4) == 0 and find_rotated([4], 0) == -1
    for n in range(1, 9):
        for cut in range(n):
            values = [3 * k - 7 for k in range(n)]
            values = values[cut:] + values[:cut]
            for target in range(-9, 3 * n - 5):
                assert find_rotated(values, target) == (values.index(target) if target in values else -1), (values, target)
    big = Counting(list(range(70_000, 1_000_000)) + list(range(70_000)))
    Counting.reads = 0
    assert find_rotated(big, 12_345) == 930_000 + 12_345 and Counting.reads < 200, "O(log N) reads"


def test_timed_rebuild():
    from timed11 import rebuild

    assert rebuild([1, 2, 4, 5, 3], [4, 2, 5, 1, 3]) == [4, 5, 2, 3, 1] and rebuild([], []) == [] and rebuild([7], [7]) == [7]

    def orders(tree):
        if tree is None:
            return [], [], []
        node, left, right = tree
        a, b = orders(left), orders(right)
        return [node, *a[0], *b[0]], [*a[1], node, *b[1]], [*a[2], *b[2], node]

    rng = random.Random(0)

    def grow(numbers):
        if not numbers:
            return None
        k = rng.randint(0, len(numbers) - 1)
        return numbers[0], grow(numbers[1:k + 1]), grow(numbers[k + 1:])

    for _ in range(500):
        numbers = rng.sample(range(-20, 20), rng.randint(0, 9))
        before, between, after = orders(grow(numbers))
        given = list(before), list(between)
        assert rebuild(before, between) == after and given == (before, between)
    for a, b in (([1], [2]), ([1, 2], [1]), ([1, 1], [1, 1]), ([1, 2, 3], [3, 1, 2])):
        with pytest.raises(ValueError):
            rebuild(a, b)
    fits = sum(1 for p in itertools.permutations(range(4)) for _ in [0] if not raises(rebuild, [0, 1, 2, 3], list(p)))
    assert fits == 14  # the number of binary trees with four nodes
    n = 100_000
    chain = list(range(n))
    assert seconds(lambda: (rebuild(chain, chain), rebuild(chain, chain[::-1]))) < 2.0


def raises(function, *arguments) -> bool:
    try:
        function(*arguments)
    except ValueError:
        return True
    return False


def test_timed_fair_split():
    from timed11 import fair_split

    assert fair_split([5, 4, 3, 3, 3], 2) == 9 and fair_split([], 3) == 0 and fair_split([7], 3) == 7 and fair_split([0, 0], 1) == 0
    rng = random.Random(0)
    for _ in range(300):
        hours, workers = [rng.randint(0, 9) for _ in range(rng.randint(0, 6))], rng.randint(1, 3)
        ways = itertools.product(range(workers), repeat=len(hours))
        want = min(max(sum(h for h, w in zip(hours, way) if w == k) for k in range(workers)) for way in ways)
        before = list(hours)
        assert fair_split(hours, workers) == want and hours == before, (hours, workers)
    hard = [([rng.randint(1, 99) for _ in range(13)], w) for w in (3, 4, 5, 5)]
    assert seconds(lambda: [fair_split(h, w) for h, w in hard]) < 12.0, "cut the search"
