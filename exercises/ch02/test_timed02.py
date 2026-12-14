import random
from collections import Counter

from timing import seconds


def test_timed_closest_pair():
    from timed02 import closest_pair

    assert closest_pair([9e307, 1e308, 1.1e308], 1e308) == (0, 1)

    rng = random.Random(0)
    for _ in range(300):
        v, t = sorted(rng.randint(-20, 20) / 4 for _ in range(rng.randint(2, 9))), rng.randint(-45, 45) / 4
        i, j = closest_pair(v, t)
        assert 0 <= i < j < len(v)
        best = min(abs(v[a] + v[b] - t) for a in range(len(v)) for b in range(a + 1, len(v)))
        assert abs(v[i] + v[j] - t) == best
    big = list(range(20_000))
    assert seconds(lambda: closest_pair(big, 19_999)) < 0.5, "O(N) is possible"


def test_timed_sliding_max():
    from timed02 import sliding_max

    rng = random.Random(0)
    for _ in range(300):
        v = [rng.randint(-9, 4) / 2 for _ in range(rng.randint(1, 12))]
        k = rng.randint(1, len(v))
        assert sliding_max(v, k) == [max(v[i : i + k]) for i in range(len(v) - k + 1)]
    for v in (list(range(20_000)), list(range(20_000, 0, -1))):
        assert seconds(lambda: sliding_max(v, 10_000)) < 0.5, "the cost must not depend on k"


def test_timed_shortest_span():
    from timed02 import shortest_span

    assert shortest_span(list("xaybab"), list("aab")) == (1, 5)
    assert shortest_span(list("abc"), ["z"]) is None and shortest_span([], ["a"]) is None
    assert shortest_span(["x", "the", "cat"], ["cat", "the"]) == (1, 3)  # tokens are words, not letters
    rng = random.Random(0)
    for _ in range(400):
        t = [rng.choice("abcd") for _ in range(rng.randint(0, 11))]
        need = [rng.choice("abc") for _ in range(rng.randint(1, 4))]
        spans = [(j - i, i, j) for i in range(len(t)) for j in range(i + 1, len(t) + 1) if not Counter(need) - Counter(t[i:j])]
        assert shortest_span(t, need) == (min(spans)[1:] if spans else None), (t, need)
    long = ["a"] * 10_000 + ["b"] + ["a"] * 10_000
    assert seconds(lambda: shortest_span(long, ["a"] * 5_000 + ["b"])) < 0.5, "each token should enter and leave once"
